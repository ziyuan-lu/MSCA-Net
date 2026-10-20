"""MSCA-Net final version: cropped training + multi-seed ensemble.

Supports both BCI IV 2a/2b and within-/cross-session protocols.

Improvements over train_mscanet_cropped.py:
  1. Full trial window 0-4 s (tmin=0, tmax=4) by default.
  2. Multi-seed ensemble: average softmax of models trained with different seeds.
  3. Saves per-trial predictions for kappa / confusion-matrix analysis.

Ablation variants via --variant:
  full | no_eca | single_scale | no_augment | no_crop

Baselines under the same recipe via --model (controls for the training
protocol, so gains can be attributed to cropping rather than the backbone):
  mscanet (default) | eegnet | shallow
  eegnet/shallow accept --variant full | no_augment | no_crop

Each fold is written to CSV immediately (atomic temp+replace). Re-running the
same command skips completed folds. Use --no-resume to start over.

Usage:
    python scripts/train_mscanet_final.py
    python scripts/train_mscanet_final.py --dataset 2b --protocol cross_session
    python scripts/train_mscanet_final.py --variant no_eca
    python scripts/train_mscanet_final.py --model shallow --variant no_crop
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from braindecode.models import EEGNet, ShallowFBCSPNet
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DATASETS,
    RESULTS_DIR,
    annotate_results,
    clamp_crop,
    encode_labels,
    get_dataset,
    make_paradigm,
    session_mask,
    setup_paths,
    split_sessions,
    standardize,
    standardize_per_subject,
)
from classical_recipe import CLASSICAL_MODELS, LAST_PROBS, train_classical_fold
from train_mscanet import MSCANet, augment_batch, count_params
from train_mscanet_cropped import make_crops

warnings.filterwarnings("ignore", category=UserWarning)

VARIANTS = {
    "full": {"kernels": (16, 32, 64), "use_eca": True, "augment": True, "crop": True},
    "no_eca": {"kernels": (16, 32, 64), "use_eca": False, "augment": True, "crop": True},
    "single_scale": {"kernels": (64,), "use_eca": True, "augment": True, "crop": True},
    "no_augment": {"kernels": (16, 32, 64), "use_eca": True, "augment": False, "crop": True},
    # Same recipe as full (0–4 s, ensemble, ECA) but one window per trial.
    "no_crop": {"kernels": (16, 32, 64), "use_eca": True, "augment": True, "crop": False},
}

# Display names for pipelines; baselines ignore kernels / use_eca.
MODELS = {"mscanet": "MSCANet", "eegnet": "EEGNet", "shallow": "ShallowConvNet",
          "csp": "CSP+LDA", "fbcsp": "FBCSP+LDA"}
# Sampling rate of the data in this run; set in main(), used by the classical models.
SFREQ = [250.0]
BASELINE_VARIANTS = ("full", "no_augment", "no_crop")


def build_model(
    model_name: str,
    n_chans: int,
    n_times: int,
    n_classes: int,
    kernels: tuple[int, ...],
    use_eca: bool,
) -> nn.Module:
    if model_name == "mscanet":
        return MSCANet(
            n_chans=n_chans,
            n_times=n_times,
            n_classes=n_classes,
            kernels=kernels,
            use_eca=use_eca,
        )
    if model_name == "eegnet":
        # Same settings as scripts/baseline_eegnet.py.
        return EEGNet(
            n_chans=n_chans,
            n_outputs=n_classes,
            n_times=n_times,
            final_conv_length="auto",
            drop_prob=0.25,
        )
    if model_name == "shallow":
        # Same settings as scripts/baseline_shallow.py.
        return ShallowFBCSPNet(
            n_chans=n_chans,
            n_outputs=n_classes,
            n_times=n_times,
            final_conv_length="auto",
            drop_prob=0.5,
        )
    raise ValueError(f"Unknown model: {model_name}")


def _fold_key(subject, session, fold) -> tuple[int, str, int]:
    return int(subject), str(session), int(fold)


def atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    """Write CSV via a temp file so a kill mid-write cannot truncate the real file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_progress(out_csv: Path, out_pred: Path) -> tuple[pd.DataFrame, pd.DataFrame, set[tuple[int, str, int]]]:
    results = pd.read_csv(out_csv) if out_csv.exists() and out_csv.stat().st_size else pd.DataFrame()
    preds = pd.read_csv(out_pred) if out_pred.exists() and out_pred.stat().st_size else pd.DataFrame()
    done: set[tuple[int, str, int]] = set()
    if results.empty:
        return results, preds, done
    score_keys = {
        _fold_key(r.subject, r.session, r.fold)
        for r in results.itertuples(index=False)
    }
    if preds.empty:
        # Scores without preds are treated as incomplete (kappa needs both).
        return results, preds, done
    pred_keys = {
        _fold_key(r.subject, r.session, r.fold)
        for r in preds.itertuples(index=False)
    }
    return results, preds, score_keys & pred_keys


def drop_fold(df: pd.DataFrame, subject, session, fold) -> pd.DataFrame:
    if df is None or df.empty:
        return df if df is not None else pd.DataFrame()
    key = _fold_key(subject, session, fold)
    mask = [
        _fold_key(s, sess, f) != key
        for s, sess, f in zip(df["subject"], df["session"], df["fold"])
    ]
    return df.loc[mask].reset_index(drop=True)


def save_progress(
    results: pd.DataFrame,
    preds: pd.DataFrame,
    out_csv: Path,
    out_pred: Path,
    dataset: str,
    protocol: str,
) -> None:
    if results is None or results.empty:
        return
    results = annotate_results(results, dataset, protocol)
    atomic_to_csv(results, out_csv)
    if preds is not None and not preds.empty:
        preds = annotate_results(preds, dataset, protocol)
        atomic_to_csv(preds, out_pred)


def attach_probs(df: pd.DataFrame) -> pd.DataFrame:
    """Add the fold's trial posteriors (columns p0..) in the row order of the fold's test set."""
    probs = LAST_PROBS[0]
    if probs is None or len(probs) != len(df):
        return df
    for c in range(probs.shape[1]):
        df[f"p{c}"] = probs[:, c]
    return df


def train_ensemble_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    device: str,
    lr: float,
    max_epochs: int,
    batch_size: int,
    crop_len: int,
    stride: int,
    seeds: list[int],
    kernels: tuple[int, ...],
    use_eca: bool,
    use_augment: bool,
    use_crop: bool = True,
    model_name: str = "mscanet",
) -> tuple[float, np.ndarray]:
    """Train ``len(seeds)`` models and average softmax over crops and seeds.

    If ``use_crop`` is False, each trial is used as a single window (controlled
    ablation of cropped training). Returns trial-level accuracy and labels.
    """
    if model_name in CLASSICAL_MODELS:
        return train_classical_fold(
            X_tr, y_tr, X_te, y_te, model_name, SFREQ[0], crop_len, stride,
            seeds, use_augment, use_crop,
        )
    n_classes = int(np.max(y_tr)) + 1
    if use_crop:
        Xc_tr, yc_tr, _ = make_crops(X_tr, y_tr, crop_len, stride)
        Xc_te, _, trial_idx_te = make_crops(X_te, y_te, crop_len, stride)
        n_times = crop_len
    else:
        Xc_tr, yc_tr = X_tr, y_tr
        Xc_te = X_te
        trial_idx_te = np.arange(len(y_te))
        n_times = X_tr.shape[2]

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(Xc_tr),
            torch.from_numpy(yc_tr.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    prob_sum = np.zeros((len(Xc_te), n_classes), dtype=np.float64)
    for seed in seeds:
        torch.manual_seed(seed)
        model = build_model(
            model_name, X_tr.shape[1], n_times, n_classes, kernels, use_eca
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

        model.train()
        for _ in range(max_epochs):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                if use_augment:
                    xb = augment_batch(xb, max_shift=15, noise_std=0.1)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(Xc_te).to(device))
            prob_sum += torch.softmax(logits, dim=1).cpu().numpy()

    n_trials = len(y_te)
    trial_prob = np.stack([prob_sum[trial_idx_te == i].mean(axis=0) for i in range(n_trials)])
    trial_prob /= trial_prob.sum(axis=1, keepdims=True)
    LAST_PROBS[0] = trial_prob
    preds = trial_prob.argmax(axis=1).astype(np.int64)
    return float((preds == y_te).mean()), preds


def run_within_session(X, y, meta, args, cfg, pipeline_name, device, ckpt):
    results, preds_df, done = ckpt
    n_skip = 0
    for subject in sorted(meta["subject"].unique()):
        sessions = sorted(meta.loc[meta["subject"] == subject, "session"].unique())
        for session in sessions:
            session = str(session)
            mask = (meta["subject"] == subject) & (meta["session"].astype(str) == session)
            Xs = X[mask].astype(np.float32)
            (ys0,) = encode_labels(y[mask])
            skf = StratifiedKFold(
                n_splits=args.folds, shuffle=True, random_state=args.seeds[0]
            )
            pending = [
                (fold, tr, te)
                for fold, (tr, te) in enumerate(skf.split(Xs, ys0))
                if _fold_key(subject, session, fold) not in done
            ]
            if not pending:
                existing = results.loc[
                    (results["subject"].astype(int) == int(subject))
                    & (results["session"].astype(str) == session)
                ]
                print(
                    f"Skip subject {subject} session {session} "
                    f"({len(existing)} folds already saved)",
                    flush=True,
                )
                n_skip += len(existing)
                continue
            if len(pending) < args.folds:
                print(
                    f"Resume subject {subject} session {session}: "
                    f"{args.folds - len(pending)} folds saved, {len(pending)} left",
                    flush=True,
                )
            for fold, tr, te in pending:
                X_tr, X_te = standardize(Xs[tr], Xs[te])
                acc, preds = train_ensemble_fold(
                    X_tr, ys0[tr], X_te, ys0[te],
                    device=device,
                    lr=args.lr,
                    max_epochs=args.epochs,
                    batch_size=args.batch_size,
                    crop_len=args.crop_len,
                    stride=args.stride,
                    seeds=[s + fold for s in args.seeds],
                    kernels=cfg["kernels"],
                    use_eca=cfg["use_eca"],
                    use_augment=cfg["augment"],
                    use_crop=cfg["crop"],
                    model_name=args.model,
                )
                results = drop_fold(results, subject, session, fold)
                preds_df = drop_fold(preds_df, subject, session, fold)
                new_score = pd.DataFrame(
                    [
                        {
                            "pipeline": pipeline_name,
                            "subject": int(subject),
                            "session": session,
                            "fold": fold,
                            "score": acc,
                        }
                    ]
                )
                new_preds = pd.DataFrame(
                    [
                        {
                            "pipeline": pipeline_name,
                            "subject": int(subject),
                            "session": session,
                            "fold": fold,
                            "trial": int(te[trial_pos]),
                            "y_true": int(true_label),
                            "y_pred": int(pred_label),
                        }
                        for trial_pos, (true_label, pred_label) in enumerate(
                            zip(ys0[te], preds)
                        )
                    ]
                )
                results = new_score if results.empty else pd.concat([results, new_score], ignore_index=True)
                new_preds = attach_probs(new_preds)
                preds_df = new_preds if preds_df.empty else pd.concat([preds_df, new_preds], ignore_index=True)
                done.add(_fold_key(subject, session, fold))
                save_progress(
                    results, preds_df, args.out_csv, args.out_pred,
                    args.dataset, args.protocol,
                )
                print(
                    f"Saved subject {subject} session {session} fold {fold}: {acc:.3f}",
                    flush=True,
                )
            sess_rows = results.loc[
                (results["subject"].astype(int) == int(subject))
                & (results["session"].astype(str) == session)
            ]
            fold_scores = sess_rows["score"].to_numpy()
            print(
                f"Subject {subject} session {session}: "
                f"{np.mean(fold_scores):.3f} ± {np.std(fold_scores):.3f}",
                flush=True,
            )
    if n_skip:
        print(f"Resumed: skipped {n_skip} already-saved folds.", flush=True)
    return results, preds_df


def run_cross_session(X, y, meta, args, cfg, pipeline_name, device, ckpt):
    results, preds_df, done = ckpt
    for subject in sorted(meta["subject"].unique()):
        sub = meta["subject"] == subject
        train_sess, test_sess = split_sessions(meta.loc[sub, "session"].unique())
        sess_tag = f"{'+'.join(train_sess)}->{'+'.join(test_sess)}"
        if _fold_key(subject, sess_tag, 0) in done:
            acc = float(
                results.loc[
                    (results["subject"].astype(int) == int(subject))
                    & (results["session"].astype(str) == sess_tag),
                    "score",
                ].iloc[0]
            )
            print(f"Skip subject {subject} ({acc:.3f} already saved)", flush=True)
            continue
        tr_mask = session_mask(meta, subject, train_sess)
        te_mask = session_mask(meta, subject, test_sess)
        y_tr, y_te = encode_labels(y[tr_mask], y[te_mask])
        X_tr, X_te = standardize(
            X[tr_mask].astype(np.float32), X[te_mask].astype(np.float32)
        )
        acc, preds = train_ensemble_fold(
            X_tr, y_tr, X_te, y_te,
            device=device,
            lr=args.lr,
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            crop_len=args.crop_len,
            stride=args.stride,
            seeds=args.seeds,
            kernels=cfg["kernels"],
            use_eca=cfg["use_eca"],
            use_augment=cfg["augment"],
            use_crop=cfg["crop"],
            model_name=args.model,
        )
        results = drop_fold(results, subject, sess_tag, 0)
        preds_df = drop_fold(preds_df, subject, sess_tag, 0)
        new_score = pd.DataFrame(
            [
                {
                    "pipeline": pipeline_name,
                    "subject": int(subject),
                    "session": sess_tag,
                    "fold": 0,
                    "score": acc,
                }
            ]
        )
        new_preds = pd.DataFrame(
            [
                {
                    "pipeline": pipeline_name,
                    "subject": int(subject),
                    "session": sess_tag,
                    "fold": 0,
                    "trial": i,
                    "y_true": int(true_label),
                    "y_pred": int(pred_label),
                }
                for i, (true_label, pred_label) in enumerate(zip(y_te, preds))
            ]
        )
        results = new_score if results.empty else pd.concat([results, new_score], ignore_index=True)
        new_preds = attach_probs(new_preds)
        preds_df = new_preds if preds_df.empty else pd.concat([preds_df, new_preds], ignore_index=True)
        done.add(_fold_key(subject, sess_tag, 0))
        save_progress(
            results, preds_df, args.out_csv, args.out_pred,
            args.dataset, args.protocol,
        )
        print(f"Subject {subject}: {acc:.3f}", flush=True)
    return results, preds_df


def run_cross_subject(X, y, meta, args, cfg, pipeline_name, device, ckpt):
    """Leave-one-subject-out: train on the other 8 subjects, test on the held-out one.

    All sessions of the held-out subject form the test set, all sessions of
    the other subjects the training set. Signals are z-scored per subject
    (label-free), see ``common.standardize_per_subject``.
    """
    results, preds_df, done = ckpt
    subj = meta["subject"].to_numpy()
    Xn = standardize_per_subject(X, subj)
    (y_all,) = encode_labels(y)
    tag = "LOSO"
    for subject in sorted(np.unique(subj)):
        if _fold_key(subject, tag, 0) in done:
            acc = float(
                results.loc[
                    (results["subject"].astype(int) == int(subject))
                    & (results["session"].astype(str) == tag),
                    "score",
                ].iloc[0]
            )
            print(f"Skip subject {subject} ({acc:.3f} already saved)", flush=True)
            continue
        te_mask = subj == subject
        X_tr, y_tr = Xn[~te_mask], y_all[~te_mask]
        X_te, y_te = Xn[te_mask], y_all[te_mask]
        acc, preds = train_ensemble_fold(
            X_tr, y_tr, X_te, y_te,
            device=device,
            lr=args.lr,
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            crop_len=args.crop_len,
            stride=args.stride,
            seeds=args.seeds,
            kernels=cfg["kernels"],
            use_eca=cfg["use_eca"],
            use_augment=cfg["augment"],
            use_crop=cfg["crop"],
            model_name=args.model,
        )
        results = drop_fold(results, subject, tag, 0)
        preds_df = drop_fold(preds_df, subject, tag, 0)
        new_score = pd.DataFrame(
            [{"pipeline": pipeline_name, "subject": int(subject),
              "session": tag, "fold": 0, "score": acc}]
        )
        new_preds = pd.DataFrame(
            [
                {"pipeline": pipeline_name, "subject": int(subject),
                 "session": tag, "fold": 0, "trial": i,
                 "y_true": int(t), "y_pred": int(p)}
                for i, (t, p) in enumerate(zip(y_te, preds))
            ]
        )
        results = new_score if results.empty else pd.concat([results, new_score], ignore_index=True)
        new_preds = attach_probs(new_preds)
        preds_df = new_preds if preds_df.empty else pd.concat([preds_df, new_preds], ignore_index=True)
        done.add(_fold_key(subject, tag, 0))
        save_progress(
            results, preds_df, args.out_csv, args.out_pred,
            args.dataset, args.protocol,
        )
        print(f"Subject {subject}: {acc:.3f}", flush=True)
    return results, preds_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="*", default=None)
    parser.add_argument("--dataset", choices=list(DATASETS), default="2a")
    parser.add_argument(
        "--protocol",
        choices=["within_session", "cross_session", "cross_subject"],
        default="within_session",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--crop-len", type=int, default=500)
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument("--tmin", type=float, default=0.0)
    parser.add_argument("--tmax", type=float, default=4.0)
    parser.add_argument("--seeds", type=int, nargs="*", default=[42, 43, 44])
    parser.add_argument("--variant", choices=list(VARIANTS), default="full")
    parser.add_argument("--model", choices=list(MODELS), default="mscanet")
    parser.add_argument(
        "--probs-dir", default="",
        help="Sub-folder of results/ for the outputs (trial posteriors p0.. are always saved in *_preds.csv)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing CSVs and retrain from scratch",
    )
    args = parser.parse_args()

    if args.model != "mscanet" and args.variant not in BASELINE_VARIANTS:
        parser.error(
            f"--variant {args.variant} only applies to mscanet; "
            f"use one of {BASELINE_VARIANTS} with --model {args.model}"
        )
    cfg = VARIANTS[args.variant]
    pipeline_name = f"{MODELS[args.model]}-final-{args.variant}"

    setup_paths()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seeds[0])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Device: {device} | dataset: {args.dataset} | protocol: {args.protocol} | "
        f"model: {args.model} | variant: {args.variant} | seeds: {args.seeds}",
        flush=True,
    )

    dataset, tag, n_classes, _ = get_dataset(args.dataset, args.subjects)
    stem = f"{tag}_{args.model}_final_{args.variant}_{args.protocol}"
    # --probs-dir keeps probability-bearing re-runs apart from the main result files
    out_dir = RESULTS_DIR / args.probs_dir if args.probs_dir else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    args.out_csv = out_dir / f"{stem}.csv"
    args.out_pred = out_dir / f"{stem}_preds.csv"
    if args.no_resume:
        ckpt = (pd.DataFrame(), pd.DataFrame(), set())
        print("Resume disabled: training from scratch.", flush=True)
    else:
        ckpt = load_progress(args.out_csv, args.out_pred)
        n_done = len(ckpt[2])
        if n_done:
            print(f"Resume: {n_done} completed folds in {args.out_csv.name}", flush=True)

    paradigm = make_paradigm(
        n_classes=n_classes, fmin=4.0, fmax=40.0, tmin=args.tmin, tmax=args.tmax,
        resample=DATASETS[args.dataset].get("resample"),
    )
    X, y, meta = paradigm.get_data(dataset=dataset, return_epochs=False)
    args.crop_len, args.stride = clamp_crop(X.shape[2], args.crop_len, args.stride)
    n_crops = (X.shape[2] - args.crop_len) // args.stride + 1
    print(f"Data: X={X.shape}, crops/trial={n_crops}", flush=True)
    SFREQ[0] = float(DATASETS[args.dataset].get("resample") or 250.0)
    if args.model not in CLASSICAL_MODELS:
        probe = build_model(
            args.model,
            X.shape[1],
            X.shape[2] if not cfg["crop"] else args.crop_len,
            n_classes,
            cfg["kernels"],
            cfg["use_eca"],
        )
        print(f"Parameters: {count_params(probe):,}", flush=True)

    if args.protocol == "within_session":
        results, preds_df = run_within_session(
            X, y, meta, args, cfg, pipeline_name, device, ckpt
        )
    elif args.protocol == "cross_subject":
        results, preds_df = run_cross_subject(
            X, y, meta, args, cfg, pipeline_name, device, ckpt
        )
    else:
        results, preds_df = run_cross_session(
            X, y, meta, args, cfg, pipeline_name, device, ckpt
        )

    save_progress(results, preds_df, args.out_csv, args.out_pred, args.dataset, args.protocol)

    summary = results.groupby(["pipeline", "subject"], as_index=False)["score"].mean()
    overall = results.groupby("pipeline")["score"].agg(["mean", "std"]).reset_index()
    print("\n=== Per-subject mean accuracy ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("\n=== Overall ===", flush=True)
    print(overall.to_string(index=False), flush=True)
    print(f"\nSaved: {args.out_csv}\nSaved: {args.out_pred}", flush=True)


if __name__ == "__main__":
    main()

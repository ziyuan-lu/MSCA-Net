"""MSCA-Net with cropped (sliding-window) training on BNCI2014_001.

Each 3 s trial is sliced into overlapping 2 s crops (label inherited).
At test time, predictions from all crops of a trial are averaged.
Protocol otherwise identical to baselines: within-session, 5-fold CV.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_mscanet import MSCANet, augment_batch, count_params, setup_paths, standardize
from common import clamp_crop

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"

warnings.filterwarnings("ignore", category=UserWarning)


def make_crops(
    X: np.ndarray, y: np.ndarray, crop_len: int, stride: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice trials into overlapping windows.

    Parameters
    ----------
    X : array, shape (n_trials, n_chans, n_times)
    y : array, shape (n_trials,)
    crop_len, stride : window length and hop, in samples.

    Returns
    -------
    crops : (n_trials * n_crops, n_chans, crop_len)
    labels : crop labels (inherited from the parent trial)
    trial_idx : parent-trial index of each crop, used to average at test time
    """
    n_trials, _, t = X.shape
    crop_len = min(int(crop_len), t)
    stride = max(1, min(int(stride), crop_len))
    starts = list(range(0, t - crop_len + 1, stride))
    if not starts:
        starts = [0]
    crops = np.stack([X[:, :, s : s + crop_len] for s in starts], axis=1)
    crops = crops.reshape(n_trials * len(starts), X.shape[1], crop_len)
    labels = np.repeat(y, len(starts))
    trial_idx = np.repeat(np.arange(n_trials), len(starts))
    return crops.astype(np.float32), labels, trial_idx


def train_one_cropped(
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
    seed: int,
) -> float:
    torch.manual_seed(seed)
    n_classes = int(np.max(y_tr)) + 1

    Xc_tr, yc_tr, _ = make_crops(X_tr, y_tr, crop_len, stride)
    Xc_te, _, trial_idx_te = make_crops(X_te, y_te, crop_len, stride)

    model = MSCANet(
        n_chans=X_tr.shape[1],
        n_times=crop_len,
        n_classes=n_classes,
    ).to(device)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(Xc_tr),
            torch.from_numpy(yc_tr.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    model.train()
    for _ in range(max_epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb = augment_batch(xb, max_shift=15, noise_std=0.1)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    # Trial-level prediction: average softmax over crops
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(Xc_te).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    n_trials = len(y_te)
    pred = np.zeros(n_trials, dtype=np.int64)
    for i in range(n_trials):
        pred[i] = probs[trial_idx_te == i].mean(axis=0).argmax()
    return float((pred == y_te).mean())


def eval_within_session(
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    device: str,
    n_splits: int,
    lr: float,
    max_epochs: int,
    batch_size: int,
    crop_len: int,
    stride: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for subject in sorted(meta["subject"].unique()):
        sessions = sorted(meta.loc[meta["subject"] == subject, "session"].unique())
        for session in sessions:
            mask = (meta["subject"] == subject) & (meta["session"] == session)
            Xs = X[mask].astype(np.float32)
            _, ys0 = np.unique(y[mask], return_inverse=True)
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            fold_scores = []
            for fold, (tr, te) in enumerate(skf.split(Xs, ys0)):
                X_tr, X_te = standardize(Xs[tr], Xs[te])
                acc = train_one_cropped(
                    X_tr,
                    ys0[tr],
                    X_te,
                    ys0[te],
                    device=device,
                    lr=lr,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    crop_len=crop_len,
                    stride=stride,
                    seed=seed + fold,
                )
                fold_scores.append(acc)
                rows.append(
                    {
                        "pipeline": "MSCANet-crop",
                        "subject": int(subject),
                        "session": str(session),
                        "fold": fold,
                        "score": acc,
                    }
                )
            print(
                f"Subject {subject} session {session}: "
                f"{np.mean(fold_scores):.3f} ± {np.std(fold_scores):.3f}",
                flush=True,
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="*", default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--crop-len", type=int, default=500, help="samples (2 s @ 250 Hz)")
    parser.add_argument("--stride", type=int, default=62, help="samples (~0.25 s)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_paths()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    dataset = BNCI2014_001()
    if args.subjects:
        dataset.subject_list = args.subjects

    paradigm = MotorImagery(
        n_classes=4,
        fmin=4.0,
        fmax=40.0,
        tmin=0.5,
        tmax=3.5,
        resample=None,
    )
    X, y, meta = paradigm.get_data(dataset=dataset, return_epochs=False)
    args.crop_len, args.stride = clamp_crop(X.shape[2], args.crop_len, args.stride)
    n_crops = (X.shape[2] - args.crop_len) // args.stride + 1
    print(
        f"Data: X={X.shape}, crops/trial={n_crops} (len={args.crop_len}, stride={args.stride})",
        flush=True,
    )
    probe = MSCANet(n_chans=X.shape[1], n_times=args.crop_len, n_classes=4)
    print(f"MSCANet parameters: {count_params(probe):,}", flush=True)

    results = eval_within_session(
        X,
        y,
        meta,
        device,
        args.folds,
        args.lr,
        args.epochs,
        args.batch_size,
        args.crop_len,
        args.stride,
        args.seed,
    )
    out_csv = RESULTS_DIR / "bnci2014_001_mscanet_cropped_within_session.csv"
    results["dataset"] = "2a"
    results["protocol"] = "within_session"
    results.to_csv(out_csv, index=False)

    summary = results.groupby(["pipeline", "subject"], as_index=False)["score"].mean()
    overall = results.groupby("pipeline")["score"].agg(["mean", "std"]).reset_index()

    cmp = summary.rename(columns={"score": "MSCANet-crop"})[["subject", "MSCANet-crop"]]
    for name, path in [
        ("CSP+LDA", RESULTS_DIR / "bnci2014_001_csp_lda_within_session.csv"),
        ("EEGNet", RESULTS_DIR / "bnci2014_001_eegnet_within_session.csv"),
        ("MSCANet", RESULTS_DIR / "bnci2014_001_mscanet_within_session.csv"),
        ("SpikeMINet", RESULTS_DIR / "bnci2014_001_snn_within_session.csv"),
    ]:
        if path.exists():
            other = pd.read_csv(path)
            other_sum = (
                other.groupby("subject", as_index=False)["score"]
                .mean()
                .rename(columns={"score": name})
            )
            cmp = cmp.merge(other_sum, on="subject", how="left")

    print("\n=== vs baselines (per-subject mean) ===", flush=True)
    print(cmp.to_string(index=False), flush=True)
    print("\n=== Overall ===", flush=True)
    print(overall.to_string(index=False), flush=True)
    print(f"\nSaved: {out_csv}", flush=True)


if __name__ == "__main__":
    main()

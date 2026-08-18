"""Baseline: ShallowConvNet on BCI Competition IV 2a/2b (braindecode).

Usage:
    python scripts/baseline_shallow.py
    python scripts/baseline_shallow.py --dataset 2b --protocol cross_session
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
from braindecode.models import ShallowFBCSPNet
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    RESULTS_DIR,
    annotate_results,
    encode_labels,
    get_dataset,
    make_paradigm,
    session_mask,
    setup_paths,
    split_sessions,
    standardize,
)

warnings.filterwarnings("ignore", category=UserWarning)


def train_shallow(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    device: str,
    lr: float,
    max_epochs: int,
    batch_size: int,
    seed: int,
) -> float:
    torch.manual_seed(seed)
    n_classes = int(np.max(y_tr)) + 1
    model = ShallowFBCSPNet(
        n_chans=X_tr.shape[1],
        n_outputs=n_classes,
        n_times=X_tr.shape[2],
        final_conv_length="auto",
        drop_prob=0.5,
    ).to(device)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_tr),
            torch.from_numpy(y_tr.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(max_epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X_te).to(device)).argmax(dim=1).cpu().numpy()
    return float((pred == y_te).mean())


def eval_within_session(
    X, y, meta, device, n_splits, lr, max_epochs, batch_size, seed
) -> pd.DataFrame:
    rows = []
    for subject in sorted(meta["subject"].unique()):
        sessions = sorted(meta.loc[meta["subject"] == subject, "session"].unique())
        for session in sessions:
            mask = (meta["subject"] == subject) & (meta["session"] == session)
            Xs = X[mask].astype(np.float32)
            (ys0,) = encode_labels(y[mask])
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            fold_scores = []
            for fold, (tr, te) in enumerate(skf.split(Xs, ys0)):
                X_tr, X_te = standardize(Xs[tr], Xs[te])
                acc = train_shallow(
                    X_tr, ys0[tr], X_te, ys0[te],
                    device, lr, max_epochs, batch_size, seed + fold,
                )
                fold_scores.append(acc)
                rows.append(
                    {
                        "pipeline": "ShallowConvNet",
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


def eval_cross_session(X, y, meta, device, lr, max_epochs, batch_size, seed) -> pd.DataFrame:
    rows = []
    for subject in sorted(meta["subject"].unique()):
        sub = meta["subject"] == subject
        train_sess, test_sess = split_sessions(meta.loc[sub, "session"].unique())
        tr_mask = session_mask(meta, subject, train_sess)
        te_mask = session_mask(meta, subject, test_sess)
        y_tr, y_te = encode_labels(y[tr_mask], y[te_mask])
        X_tr, X_te = standardize(X[tr_mask].astype(np.float32), X[te_mask].astype(np.float32))
        acc = train_shallow(
            X_tr, y_tr, X_te, y_te,
            device, lr, max_epochs, batch_size, seed + int(subject),
        )
        rows.append(
            {
                "pipeline": "ShallowConvNet",
                "subject": int(subject),
                "session": f"{'+'.join(train_sess)}->{'+'.join(test_sess)}",
                "fold": 0,
                "score": acc,
            }
        )
        print(f"Subject {subject}: {acc:.3f}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="*", default=None)
    parser.add_argument("--dataset", choices=["2a", "2b"], default="2a")
    parser.add_argument(
        "--protocol",
        choices=["within_session", "cross_session"],
        default="within_session",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tmin", type=float, default=0.5)
    parser.add_argument("--tmax", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_paths()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    dataset, tag, n_classes, _ = get_dataset(args.dataset, args.subjects)
    paradigm = make_paradigm(
        n_classes=n_classes, fmin=4.0, fmax=40.0, tmin=args.tmin, tmax=args.tmax
    )
    X, y, meta = paradigm.get_data(dataset=dataset, return_epochs=False)
    print(f"Dataset: {tag} | protocol: {args.protocol} | X={X.shape}", flush=True)

    if args.protocol == "within_session":
        results = eval_within_session(
            X, y, meta, device, args.folds, args.lr, args.epochs, args.batch_size, args.seed
        )
    else:
        results = eval_cross_session(
            X, y, meta, device, args.lr, args.epochs, args.batch_size, args.seed
        )

    out_csv = RESULTS_DIR / f"{tag}_shallow_{args.protocol}.csv"
    results = annotate_results(results, args.dataset, args.protocol)
    results.to_csv(out_csv, index=False)
    summary = results.groupby(["pipeline", "subject"], as_index=False)["score"].mean()
    overall = results.groupby("pipeline")["score"].agg(["mean", "std"]).reset_index()
    print("\n=== Per-subject mean accuracy ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("\n=== Overall ===", flush=True)
    print(overall.to_string(index=False), flush=True)
    print(f"\nSaved: {out_csv}", flush=True)


if __name__ == "__main__":
    main()

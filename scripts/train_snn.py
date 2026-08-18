"""SNN for BNCI2014_001: EEGNet-like frontend + LIF readout.

Pipeline matches previous baselines (within-session, 4-class MI).
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import snntorch as snn
import torch
import torch.nn as nn
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from sklearn.model_selection import StratifiedKFold
from snntorch import surrogate
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
REL_DATA_ROOT = Path("data") / "mne_data"
RESULTS_DIR = REPO_ROOT / "results"

warnings.filterwarnings("ignore", category=UserWarning)


def setup_paths() -> None:
    os.chdir(REPO_ROOT)
    (REPO_ROOT / REL_DATA_ROOT).mkdir(parents=True, exist_ok=True)
    mne.set_config("MNE_DATA", str(REL_DATA_ROOT))
    mne.set_config("MNE_DATASETS_BNCI_PATH", str(REL_DATA_ROOT))


def standardize(X_train: np.ndarray, X_other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    return ((X_train - mean) / std).astype(np.float32), ((X_other - mean) / std).astype(
        np.float32
    )


class SpikeMINet(nn.Module):
    """Temporal-spatial CNN features driven into LIF layers (rate coding)."""

    def __init__(
        self,
        n_chans: int,
        n_times: int,
        n_classes: int,
        n_steps: int = 25,
        F1: int = 8,
        D: int = 2,
        drop_prob: float = 0.25,
        beta: float = 0.9,
    ) -> None:
        super().__init__()
        self.n_steps = n_steps
        F2 = F1 * D
        spike_grad = surrogate.fast_sigmoid(slope=25)

        # EEGNet-style continuous feature extractor
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1, F2, kernel_size=(n_chans, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(drop_prob),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(F2, F2, kernel_size=(1, 16), padding=(0, 8), groups=F2, bias=False),
            nn.Conv2d(F2, F2, kernel_size=1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(drop_prob),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_chans, n_times)
            feat_dim = self._cnn(dummy).shape[1]

        self.fc1 = nn.Linear(feat_dim, 64)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(64, n_classes)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def _cnn(self, x: torch.Tensor) -> torch.Tensor:
        # Keep time dim aligned after padded convs by cropping to input T.
        t = x.shape[-1]
        x = self.block1(x)
        if x.shape[-1] > t:
            x = x[..., :t]
        elif x.shape[-1] < t:
            x = nn.functional.pad(x, (0, t - x.shape[-1]))
        x = self.block2(x)
        x = self.block3(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        feat = self._cnn(x.unsqueeze(1))
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        out = torch.zeros(feat.size(0), self.fc2.out_features, device=feat.device)
        for _ in range(self.n_steps):
            spk1, mem1 = self.lif1(self.fc1(feat), mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            out = out + spk2
        return out / float(self.n_steps)


def train_snn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    device: str,
    lr: float,
    max_epochs: int,
    batch_size: int,
    n_steps: int,
    seed: int,
) -> float:
    torch.manual_seed(seed)
    n_classes = int(np.max(y_tr)) + 1
    model = SpikeMINet(
        n_chans=X_tr.shape[1],
        n_times=X_tr.shape[2],
        n_classes=n_classes,
        n_steps=n_steps,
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
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_te).to(device))
        pred = logits.argmax(dim=1).cpu().numpy()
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
    n_steps: int,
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
                acc = train_snn(
                    X_tr,
                    ys0[tr],
                    X_te,
                    ys0[te],
                    device=device,
                    lr=lr,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    n_steps=n_steps,
                    seed=seed + fold,
                )
                fold_scores.append(acc)
                rows.append(
                    {
                        "pipeline": "SpikeMINet",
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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-steps", type=int, default=25)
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
    print(f"Data: X={X.shape}, subjects={sorted(meta['subject'].unique())}", flush=True)

    results = eval_within_session(
        X,
        y,
        meta,
        device,
        args.folds,
        args.lr,
        args.epochs,
        args.batch_size,
        args.n_steps,
        args.seed,
    )
    out_csv = RESULTS_DIR / "bnci2014_001_snn_within_session.csv"
    results["dataset"] = "2a"
    results["protocol"] = "within_session"
    results.to_csv(out_csv, index=False)

    summary = results.groupby(["pipeline", "subject"], as_index=False)["score"].mean()
    overall = results.groupby("pipeline")["score"].agg(["mean", "std"]).reset_index()

    cmp = summary.rename(columns={"score": "SpikeMINet"})[["subject", "SpikeMINet"]]
    for name, path in [
        ("CSP+LDA", RESULTS_DIR / "bnci2014_001_csp_lda_within_session.csv"),
        ("EEGNet", RESULTS_DIR / "bnci2014_001_eegnet_within_session.csv"),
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
    print("\n=== Per-subject mean accuracy ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("\n=== Overall ===", flush=True)
    print(overall.to_string(index=False), flush=True)
    print(f"\nSaved: {out_csv}", flush=True)


if __name__ == "__main__":
    main()

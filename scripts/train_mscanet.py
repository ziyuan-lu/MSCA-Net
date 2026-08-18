"""MSCA-Net: Multi-Scale temporal convolution + Efficient Channel Attention
for 4-class motor imagery on BNCI2014_001 (BCI IV 2a).

Design goals (paper story):
  1. Multi-scale temporal kernels capture mu/beta rhythms at different scales.
  2. ECA attention re-weights feature maps with ~10 extra parameters.
  3. Light data augmentation (time shift + Gaussian noise) fights small-sample
     overfitting.
Protocol identical to baselines: within-session, 5-fold stratified CV.
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from sklearn.model_selection import StratifiedKFold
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


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020).

    Global-average-pool each feature map, mix neighbouring channels with a
    cheap 1-D convolution of kernel size ``k`` (default 5 → only 5 parameters),
    then sigmoid-gate the original maps. Unlike Squeeze-and-Excitation this
    does not add a dense bottleneck that would dominate a <10k-parameter net.
    """

    def __init__(self, k: int = 5) -> None:
        super().__init__()
        # k should stay odd so `padding = k // 2` preserves the channel length.
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, F, H, W)
        w = x.mean(dim=(2, 3))  # (B, F)
        w = torch.sigmoid(self.conv(w.unsqueeze(1)).squeeze(1))
        return x * w.unsqueeze(-1).unsqueeze(-1)


class MSCANet(nn.Module):
    """Multi-scale EEGNet-style CNN with optional ECA attention.

    Input is a trial or crop ``(batch, n_chans, n_times)``. Internally we add
    a dummy spatial dim so Conv2d kernels are ``(1, k)`` (temporal) and
    ``(n_chans, 1)`` (spatial), matching the EEGNet convention.

    Parameters
    ----------
    kernels : tuple of ints
        Temporal kernel widths in samples at 250 Hz. Default ``(16, 32, 64)``
        ≈ 64 / 128 / 256 ms, covering beta transients, mu cycles, and a
        slower envelope.
    use_eca : bool
        Ablation switch — ``False`` replaces ECA with ``nn.Identity``.
    """

    def __init__(
        self,
        n_chans: int,
        n_times: int,
        n_classes: int,
        F1: int = 8,
        D: int = 2,
        kernels: tuple[int, ...] = (16, 32, 64),
        drop_prob: float = 0.3,
        use_eca: bool = True,
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(1, F1, kernel_size=(1, k), padding=(0, k // 2), bias=False),
                    nn.BatchNorm2d(F1),
                )
                for k in kernels
            ]
        )
        F_cat = F1 * len(kernels)
        F2 = F_cat * D

        self.spatial = nn.Sequential(
            nn.Conv2d(F_cat, F2, kernel_size=(n_chans, 1), groups=F_cat, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(drop_prob),
        )
        self.eca = ECA(k=5) if use_eca else nn.Identity()
        self.separable = nn.Sequential(
            nn.Conv2d(F2, F2, kernel_size=(1, 16), padding=(0, 8), groups=F2, bias=False),
            nn.Conv2d(F2, F2, kernel_size=1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(drop_prob),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_chans, n_times)
            flat = self._features(dummy).shape[1]
        self.classifier = nn.Linear(flat, n_classes)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[-1]
        outs = []
        for branch in self.branches:
            z = branch(x)
            # padded convs may differ by 1 sample; crop to input length
            outs.append(z[..., :t])
        z = torch.cat(outs, dim=1)
        z = self.spatial(z)
        z = self.eca(z)
        z = self.separable(z)
        return torch.flatten(z, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        return self.classifier(self._features(x.unsqueeze(1)))


def augment_batch(xb: torch.Tensor, max_shift: int = 25, noise_std: float = 0.1) -> torch.Tensor:
    """Cheap EEG augmentation: circular time shift + Gaussian noise.

    Circular ``roll`` is not physiologically realistic; it is only a small
    regularizer for the tiny per-subject calibration sets used here.
    """
    shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
    if shift != 0:
        xb = torch.roll(xb, shifts=shift, dims=-1)
    return xb + noise_std * torch.randn_like(xb)


def random_crop_batch(xb: torch.Tensor, crop_len: int) -> torch.Tensor:
    """Per-sample random temporal crop: (B, C, T) -> (B, C, crop_len)."""
    b, c, t = xb.shape
    offsets = torch.randint(0, t - crop_len + 1, (b,), device=xb.device)
    idx = offsets[:, None] + torch.arange(crop_len, device=xb.device)[None, :]
    return xb.gather(2, idx.unsqueeze(1).expand(-1, c, -1))


def fixed_crop_offsets(t: int, crop_len: int, n_crops: int) -> list[int]:
    if n_crops == 1:
        return [(t - crop_len) // 2]
    return [round(i * (t - crop_len) / (n_crops - 1)) for i in range(n_crops)]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    device: str,
    lr: float,
    max_epochs: int,
    batch_size: int,
    seed: int,
    use_augment: bool = True,
) -> float:
    torch.manual_seed(seed)
    n_classes = int(np.max(y_tr)) + 1
    model = MSCANet(
        n_chans=X_tr.shape[1],
        n_times=X_tr.shape[2],
        n_classes=n_classes,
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    model.train()
    for _ in range(max_epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            if use_augment:
                xb = augment_batch(xb)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X_te).to(device)).argmax(dim=1).cpu().numpy()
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
    seed: int,
    use_augment: bool,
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
                acc = train_one(
                    X_tr,
                    ys0[tr],
                    X_te,
                    ys0[te],
                    device=device,
                    lr=lr,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    seed=seed + fold,
                    use_augment=use_augment,
                )
                fold_scores.append(acc)
                rows.append(
                    {
                        "pipeline": "MSCANet",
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
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true")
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

    probe = MSCANet(n_chans=X.shape[1], n_times=X.shape[2], n_classes=4)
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
        args.seed,
        use_augment=not args.no_augment,
    )
    results["dataset"] = "2a"
    results["protocol"] = "within_session"
    out_csv = RESULTS_DIR / "bnci2014_001_mscanet_within_session.csv"
    results.to_csv(out_csv, index=False)

    summary = results.groupby(["pipeline", "subject"], as_index=False)["score"].mean()
    overall = results.groupby("pipeline")["score"].agg(["mean", "std"]).reset_index()

    cmp = summary.rename(columns={"score": "MSCANet"})[["subject", "MSCANet"]]
    for name, path in [
        ("CSP+LDA", RESULTS_DIR / "bnci2014_001_csp_lda_within_session.csv"),
        ("EEGNet", RESULTS_DIR / "bnci2014_001_eegnet_within_session.csv"),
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

"""Interpretability visualizations for a trained MSCA-Net.

Produces two figures used in the paper:
  1. Frequency responses of the three multi-scale temporal convolution kernels
     (FFT of each (1, k) filter) — should peak near mu / beta / slow envelope.
  2. Scalp topomaps of the depthwise spatial filters — should show contralateral
     sensorimotor patterns for left/right-hand classes when available.

Usage:
    # Train a single-subject model and save weights, then visualize:
    python scripts/viz_interpretability.py --subject 1 --epochs 80
    python scripts/viz_interpretability.py --subject 3 --dataset 2a --ckpt results/ckpt_s3.pt

If --ckpt is omitted, the script trains a fresh model on the chosen subject
(session 0train, all trials) and saves the checkpoint before plotting.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS_DIR, clamp_crop, get_dataset, make_paradigm, setup_paths, standardize
from train_mscanet import MSCANet, augment_batch, count_params
from train_mscanet_cropped import make_crops

warnings.filterwarnings("ignore", category=UserWarning)

VIZ_DIR = RESULTS_DIR / "viz"


def train_and_save(
    X: np.ndarray,
    y: np.ndarray,
    crop_len: int,
    stride: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    ckpt_path: Path,
) -> MSCANet:
    n_classes = int(np.max(y)) + 1
    Xc, yc, _ = make_crops(X, y, crop_len, stride)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xc), torch.from_numpy(yc.astype(np.int64))),
        batch_size=batch_size,
        shuffle=True,
    )
    model = MSCANet(
        n_chans=X.shape[1],
        n_times=crop_len,
        n_classes=n_classes,
        kernels=(16, 32, 64),
        use_eca=True,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = augment_batch(xb, max_shift=15, noise_std=0.1)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_chans": X.shape[1],
            "crop_len": crop_len,
            "n_classes": n_classes,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint: {ckpt_path} ({count_params(model):,} params)", flush=True)
    return model


def load_model(ckpt_path: Path, device: str) -> MSCANet:
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:  # torch < 2.0 has no weights_only
        ckpt = torch.load(ckpt_path, map_location=device)
    model = MSCANet(
        n_chans=ckpt["n_chans"],
        n_times=ckpt["crop_len"],
        n_classes=ckpt["n_classes"],
        kernels=(16, 32, 64),
        use_eca=True,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def plot_temporal_freq_response(model: MSCANet, sfreq: float, out_path: Path) -> None:
    """FFT magnitude of each multi-scale temporal convolution kernel."""
    n_branches = len(model.branches)
    fig, axes = plt.subplots(1, n_branches, figsize=(4.0 * n_branches, 3.2), sharey=True)
    if n_branches == 1:
        axes = [axes]
    for ax, branch in zip(axes, model.branches):
        # Conv2d weight: (F1, 1, 1, k)
        w = branch[0].weight.detach().cpu().numpy()[:, 0, 0, :]
        k = w.shape[-1]
        n_fft = max(256, k * 4)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sfreq)
        specs = []
        for fi in range(w.shape[0]):
            pad = np.zeros(n_fft)
            pad[:k] = w[fi]
            specs.append(np.abs(np.fft.rfft(pad)))
        specs = np.stack(specs, axis=0)
        mean_spec = specs.mean(axis=0)
        std_spec = specs.std(axis=0)
        ax.plot(freqs, mean_spec, color="C0", lw=1.5)
        ax.fill_between(freqs, mean_spec - std_spec, mean_spec + std_spec, alpha=0.25)
        ax.axvspan(8, 13, color="C1", alpha=0.15, label="mu")
        ax.axvspan(13, 30, color="C2", alpha=0.15, label="beta")
        ax.set_xlim(0, 40)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_title(f"Branch k={k} ({1000 * k / sfreq:.0f} ms)")
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("|FFT| (a.u.)")
    fig.suptitle("MSCA-Net multi-scale temporal kernels — frequency response", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}", flush=True)


def plot_spatial_topomaps(
    model: MSCANet,
    ch_names: list[str],
    out_path: Path,
    n_maps: int = 8,
) -> None:
    """Scalp topomaps of depthwise spatial filter weights."""
    # spatial[0] is depthwise Conv2d: weight (F2, 1, C, 1)
    w = model.spatial[0].weight.detach().cpu().numpy()[:, 0, :, 0]  # (F2, C)
    n_maps = min(n_maps, w.shape[0])
    info = mne.create_info(ch_names=ch_names, sfreq=250.0, ch_types="eeg")
    try:
        info.set_montage("standard_1020", match_case=False, on_missing="ignore")
    except Exception:
        pass

    ncols = 4
    nrows = int(np.ceil(n_maps / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.6 * nrows))
    axes = np.atleast_2d(axes)
    for i in range(nrows * ncols):
        ax = axes[i // ncols, i % ncols]
        if i < n_maps:
            mne.viz.plot_topomap(
                w[i], info, axes=ax, show=False, contours=0, cmap="RdBu_r"
            )
            ax.set_title(f"filter {i}", fontsize=9)
        else:
            ax.axis("off")
    fig.suptitle("MSCA-Net depthwise spatial filters", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--dataset", choices=["2a", "2b"], default="2a")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--crop-len", type=int, default=500)
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument("--tmin", type=float, default=0.0)
    parser.add_argument("--tmax", type=float, default=4.0)
    parser.add_argument("--ckpt", type=str, default=None, help="Optional checkpoint path")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_paths()
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset, tag, n_classes, _ = get_dataset(args.dataset, [args.subject])
    paradigm = make_paradigm(
        n_classes=n_classes, fmin=4.0, fmax=40.0, tmin=args.tmin, tmax=args.tmax
    )
    # Need channel names: load as Epochs.
    epochs, y, meta = paradigm.get_data(dataset=dataset, return_epochs=True)
    ch_names = list(epochs.ch_names)
    X = epochs.get_data(copy=False).astype(np.float32)
    # Prefer the first training session for interpretability.
    sessions = sorted(meta["session"].unique())
    train_sess = next((s for s in sessions if "train" in str(s)), sessions[0])
    mask = meta["session"] == train_sess
    Xs = X[mask]
    _, ys = np.unique(y[mask], return_inverse=True)
    Xs, _ = standardize(Xs, Xs)  # visualization-only; no held-out test set
    args.crop_len, args.stride = clamp_crop(Xs.shape[2], args.crop_len, args.stride)

    ckpt_path = (
        Path(args.ckpt)
        if args.ckpt
        else RESULTS_DIR / f"ckpt_{tag}_s{args.subject}.pt"
    )
    if ckpt_path.exists():
        print(f"Loading checkpoint: {ckpt_path}", flush=True)
        model = load_model(ckpt_path, device)
    else:
        print(
            f"Training subject {args.subject} session {train_sess} "
            f"({Xs.shape[0]} trials) for interpretability…",
            flush=True,
        )
        model = train_and_save(
            Xs, ys, args.crop_len, args.stride, args.epochs,
            args.batch_size, args.lr, device, ckpt_path,
        )

    plot_temporal_freq_response(
        model, sfreq=250.0,
        out_path=VIZ_DIR / f"freq_response_{tag}_s{args.subject}.png",
    )
    if len(ch_names) >= 8:
        # Topomaps need enough channels for a meaningful montage (2a has 22).
        plot_spatial_topomaps(
            model, ch_names,
            out_path=VIZ_DIR / f"spatial_topo_{tag}_s{args.subject}.png",
        )
    else:
        print(
            f"Skipping topomap (only {len(ch_names)} channels; need montage-friendly 2a).",
            flush=True,
        )


if __name__ == "__main__":
    main()

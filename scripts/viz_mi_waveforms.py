"""Visualize MI epochs vs ground-truth labels on BNCI2014_001."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from moabb.datasets import BNCI2014_001
from scipy.signal import hilbert

REPO_ROOT = Path(__file__).resolve().parents[1]
REL_DATA_ROOT = Path("data") / "mne_data"
OUT_DIR = REPO_ROOT / "results" / "viz"

CLASSES = ["left_hand", "right_hand", "feet", "tongue"]
CLASS_COLORS = {
    "left_hand": "#1f77b4",
    "right_hand": "#d62728",
    "feet": "#2ca02c",
    "tongue": "#ff7f0e",
}
CLASS_CN = {
    "left_hand": "Left hand",
    "right_hand": "Right hand",
    "feet": "Feet",
    "tongue": "Tongue",
}


def setup_paths() -> None:
    os.chdir(REPO_ROOT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mne.set_config("MNE_DATA", str(REL_DATA_ROOT))
    mne.set_config("MNE_DATASETS_BNCI_PATH", str(REL_DATA_ROOT))


def load_epochs(subject: int = 1, tmin: float = -0.5, tmax: float = 4.0) -> mne.Epochs:
    dataset = BNCI2014_001()
    data = dataset.get_data(subjects=[subject])
    raws = []
    for session in data[subject].values():
        for raw in session.values():
            raws.append(raw.copy())
    raw = mne.concatenate_raws(raws)
    raw.pick(picks="eeg")
    raw.filter(8.0, 30.0, fir_design="firwin", verbose=False)

    events, event_id = mne.events_from_annotations(raw, verbose=False)
    # Keep only the 4 MI classes present in this dataset.
    event_id = {k: v for k, v in event_id.items() if k in CLASSES}
    keep = np.isin(events[:, 2], list(event_id.values()))
    events = events[keep]

    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        preload=True,
        detrend=1,
        verbose=False,
    )
    return epochs


def plot_single_trials(epochs: mne.Epochs, subject: int) -> Path:
    """One trial per class at C3/Cz/C4, annotated with GT."""
    chs = ["C3", "Cz", "C4"]
    fig, axes = plt.subplots(len(CLASSES), len(chs), figsize=(11, 9), sharex=True, sharey=True)
    times = epochs.times

    for row, cls in enumerate(CLASSES):
        ep = epochs[cls]
        # Pick a mid trial so it is less edge-case.
        idx = min(5, len(ep) - 1)
        data = ep.get_data(copy=True)[idx]  # (n_ch, n_times)
        picks = [epochs.ch_names.index(ch) for ch in chs]
        for col, ch in enumerate(chs):
            ax = axes[row, col]
            ax.plot(times, data[picks[col]] * 1e6, color=CLASS_COLORS[cls], lw=1.0)
            ax.axvline(0.0, color="k", ls="--", lw=0.8)
            ax.axvspan(0.5, 3.5, color="0.85", alpha=0.5, zorder=0)
            if row == 0:
                ax.set_title(ch)
            if col == 0:
                ax.set_ylabel(f"{CLASS_CN[cls]}\nµV")
            if row == len(CLASSES) - 1:
                ax.set_xlabel("Time (s)")

    fig.suptitle(
        f"Subject {subject}: single-trial EEG (8–30 Hz) with GT class labels\n"
        "dashed line = cue onset; gray = typical MI window (0.5–3.5 s)",
        fontsize=12,
    )
    fig.tight_layout()
    out = OUT_DIR / f"sub{subject:02d}_single_trials_gt.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_class_averages(epochs: mne.Epochs, subject: int) -> Path:
    """Class-average waveforms at motor channels."""
    chs = ["C3", "Cz", "C4"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    times = epochs.times

    for ax, ch in zip(axes, chs):
        for cls in CLASSES:
            ep = epochs[cls]
            avg = ep.copy().pick([ch]).average().get_data()[0] * 1e6
            ax.plot(times, avg, color=CLASS_COLORS[cls], label=CLASS_CN[cls], lw=1.4)
        ax.axvline(0.0, color="k", ls="--", lw=0.8)
        ax.axvspan(0.5, 3.5, color="0.9", alpha=0.6, zorder=0)
        ax.set_title(ch)
        ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Amplitude (µV)")
    axes[-1].legend(frameon=False, fontsize=9)
    fig.suptitle(
        f"Subject {subject}: class-average EEG (GT = imagined movement class)",
        fontsize=12,
    )
    fig.tight_layout()
    out = OUT_DIR / f"sub{subject:02d}_class_average_waveforms.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_mu_erd(epochs: mne.Epochs, subject: int) -> Path:
    """Mu-band power over time: classic left/right hand lateralization."""
    # Narrow to mu for ERD visualization.
    epochs_mu = epochs.copy().filter(8.0, 12.0, fir_design="firwin", verbose=False)
    chs = ["C3", "C4"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    times = epochs_mu.times

    for ax, cls in zip(axes, ["left_hand", "right_hand"]):
        ep = epochs_mu[cls]
        data = ep.get_data(copy=True)  # (n_epochs, n_ch, n_times)
        # Instantaneous power via Hilbert envelope squared.
        power = np.abs(hilbert(data, axis=-1)) ** 2
        # Baseline: -0.5–0 s
        bmask = (times >= -0.5) & (times < 0.0)
        base = power[:, :, bmask].mean(axis=-1, keepdims=True)
        erd = 100.0 * (power - base) / (base + 1e-12)
        erd_mean = erd.mean(axis=0)

        for ch, color in zip(chs, ["#1f77b4", "#d62728"]):
            idx = epochs_mu.ch_names.index(ch)
            ax.plot(times, erd_mean[idx], color=color, label=ch, lw=1.6)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.axvline(0.0, color="k", ls="--", lw=0.8)
        ax.axvspan(0.5, 3.5, color="0.9", alpha=0.6, zorder=0)
        ax.set_title(f"GT: {CLASS_CN[cls]}")
        ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)

    axes[0].set_ylabel("Mu power change (%)")
    fig.suptitle(
        f"Subject {subject}: mu-band (8–12 Hz) ERD/ERS\n"
        "Imagining left hand → expect stronger desync near right motor cortex (C4); "
        "right hand → near C3",
        fontsize=11,
    )
    fig.tight_layout()
    out = OUT_DIR / f"sub{subject:02d}_mu_erd_left_vs_right.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_gt_timeline(epochs: mne.Epochs, subject: int) -> Path:
    """Show GT label sequence for one continuous run-like view from event order."""
    # Reconstruct a simple label strip from first session-like chunk of events.
    events = epochs.events
    id_to_name = {v: k for k, v in epochs.event_id.items()}
    n = min(40, len(events))
    labels = [id_to_name[e] for e in events[:n, 2]]

    fig, ax = plt.subplots(figsize=(12, 2.2))
    for i, lab in enumerate(labels):
        ax.barh(0, 1, left=i, height=0.6, color=CLASS_COLORS[lab], edgecolor="white", linewidth=0.5)
        ax.text(i + 0.5, 0, CLASS_CN[lab].split()[0], ha="center", va="center", fontsize=7, color="white")
    ax.set_yticks([])
    ax.set_xlim(0, n)
    ax.set_xlabel("Trial index (in loaded order)")
    ax.set_title(f"Subject {subject}: ground-truth class sequence (first {n} trials)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c], label=CLASS_CN[c]) for c in CLASSES
    ]
    ax.legend(handles=handles, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.35))
    fig.tight_layout()
    out = OUT_DIR / f"sub{subject:02d}_gt_label_timeline.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    setup_paths()
    subject = 3  # Strong CSP+LDA subject → clearer class structure
    epochs = load_epochs(subject=subject)
    print(epochs)
    print("Counts:", {k: len(epochs[k]) for k in CLASSES})

    paths = [
        plot_gt_timeline(epochs, subject),
        plot_single_trials(epochs, subject),
        plot_class_averages(epochs, subject),
        plot_mu_erd(epochs, subject),
    ]
    print("Saved:")
    for p in paths:
        print(" ", p)


if __name__ == "__main__":
    main()

"""Bar chart of mean accuracy across the four evaluation settings.

Reads ``results/summary_per_subject.csv`` (written by ``analyze_results.py``)
and writes ``paper/figures/protocol_bars.{pdf,png}``. Hatched bars are
EEGNet / ShallowConvNet trained with the exact MSCA-Net recipe.

Usage:
    python scripts/analyze_results.py
    python scripts/plot_protocol_bars.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, RESULTS_DIR

FIG_DIR = REPO_ROOT / "paper" / "figures"

SETTINGS = [
    ("2a", "within_session", "2a within"),
    ("2a", "cross_session", "2a cross"),
    ("2b", "within_session", "2b within"),
    ("2b", "cross_session", "2b cross"),
]

# (pipeline name in the CSVs, legend label, colour, hatch)
BARS = [
    ("CSP+LDA", "CSP+LDA", "#7B8C9B", ""),
    ("FBCSP+LDA", "FBCSP", "#5A7C99", ""),
    ("ShallowConvNet", "Shallow", "#C47C5A", ""),
    ("EEGNet", "EEGNet", "#8E6BB0", ""),
    ("ShallowConvNet-final-full", "Shallow (same recipe)", "#C47C5A", "///"),
    ("EEGNet-final-full", "EEGNet (same recipe)", "#8E6BB0", "///"),
    ("MSCANet-final-full", "MSCA-Net", "#2A6A9E", ""),
]


def main() -> None:
    scores = pd.read_csv(RESULTS_DIR / "summary_per_subject.csv")
    means = (
        scores.groupby(["dataset", "protocol", "pipeline"])["score"].mean() * 100.0
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "text.color": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "axes.edgecolor": "black",
            "axes.grid": False,
        }
    )
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    width = 0.8 / len(BARS)
    x0 = np.arange(len(SETTINGS))
    for i, (pipeline, label, colour, hatch) in enumerate(BARS):
        vals = [means[(ds, proto, pipeline)] for ds, proto, _ in SETTINGS]
        ax.bar(
            x0 + (i - (len(BARS) - 1) / 2) * width,
            vals,
            width,
            label=label,
            color=colour,
            hatch=hatch,
            edgecolor="white" if not hatch else "#ffffffcc",
            linewidth=0.4,
        )

    ax.set_xticks(x0)
    ax.set_xticklabels([name for _, _, name in SETTINGS])
    ax.set_ylim(50, 90)
    ax.set_ylabel("Mean accuracy (%)")
    ax.yaxis.grid(True, linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        frameon=False,
        fontsize=8.5,
        columnspacing=1.2,
    )
    fig.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"protocol_bars.{ext}"
        fig.savefig(out, dpi=200 if ext == "png" else None, bbox_inches="tight")
        print(f"Saved: {out}", flush=True)


if __name__ == "__main__":
    main()

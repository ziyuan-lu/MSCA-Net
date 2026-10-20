"""Probability-level ensembles of the MSCA-recipe models.

Reads the trial posteriors written to ``results/prob/*_preds.csv`` (columns
``p0..``) by ``train_mscanet_final.py --probs-dir prob`` and averages them over
model subsets. Fold, session and subject structure is identical across models
(same seeds, same splits), so rows are aligned on (subject, session, fold, trial).

Accuracy is computed per (subject, session, fold) and then averaged per subject,
as in the main tables. Wilcoxon tests compare each ensemble with the best single
model of that setting (chosen on the same data, so the test is optimistic for
the single model) and with MSCA-Net. All p-values are uncorrected.

No weights or subsets are tuned: the subsets below are fixed in advance.

Usage:
    python scripts/ensemble_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS_DIR

PROB_DIR = RESULTS_DIR / "prob"
TAGS = {"2a": "bnci2014_001", "2b": "bnci2014_004"}
MODELS = {
    "MSCA-Net": "mscanet_final_full",
    "ShallowConvNet-R": "shallow_final_full",
    "EEGNet-R": "eegnet_final_full",
    "CSP+LDA-R": "csp_final_full",
    "FBCSP-R": "fbcsp_final_full",
}
SUBSETS = {
    "MSCA-Net + FBCSP-R": ["MSCA-Net", "FBCSP-R"],
    "deep three": ["MSCA-Net", "ShallowConvNet-R", "EEGNet-R"],
    "deep three + FBCSP-R": ["MSCA-Net", "ShallowConvNet-R", "EEGNet-R", "FBCSP-R"],
    "all five": list(MODELS),
}
KEY = ["subject", "session", "fold", "trial"]


def load(tag: str, protocol: str) -> dict[str, pd.DataFrame] | None:
    out = {}
    for name, stem in MODELS.items():
        path = PROB_DIR / f"{tag}_{stem}_{protocol}_preds.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path)
        if "p0" not in df.columns:
            return None
        out[name] = df.sort_values(KEY).reset_index(drop=True)
    return out


def subject_scores(frame: pd.DataFrame, pred: np.ndarray) -> pd.Series:
    ok = (pred == frame["y_true"].to_numpy()).astype(float)
    per_fold = pd.Series(ok).groupby([frame[k] for k in ["subject", "session", "fold"]]).mean()
    return per_fold.groupby(level="subject").mean()


def main() -> None:
    lines = ["# Probability-level ensembles", "",
             "Mean accuracy (%) over subjects; p = paired Wilcoxon, uncorrected.", ""]
    for ds, tag in TAGS.items():
        for protocol in ("within_session", "cross_session"):
            data = load(tag, protocol)
            if data is None:
                continue
            base = data["MSCA-Net"]
            bad = [name for name, df in data.items()
                   if not df[KEY].equals(base[KEY]) or not df["y_true"].equals(base["y_true"])]
            if bad:  # runs still in progress, or genuinely misaligned folds
                print(f"Skipping {ds} {protocol}: not aligned with MSCA-Net: {bad}", file=sys.stderr)
                continue
            ncls = sum(c.startswith("p") and c[1:].isdigit() for c in base.columns)
            pcols = [f"p{i}" for i in range(ncls)]
            scores = {n: subject_scores(base, d[pcols].to_numpy().argmax(1)) for n, d in data.items()}
            best_single = max(scores, key=lambda n: scores[n].mean())
            rows = [{"model": n, "acc": s.mean() * 100, "std": s.std() * 100,
                     "vs MSCA (pts)": (s - scores["MSCA-Net"]).mean() * 100,
                     "p vs MSCA": (wilcoxon(s, scores["MSCA-Net"]).pvalue if n != "MSCA-Net" else np.nan)}
                    for n, s in scores.items()]
            for sub, members in SUBSETS.items():
                prob = np.mean([data[m][pcols].to_numpy() for m in members], axis=0)
                s = subject_scores(base, prob.argmax(1))
                scores[sub] = s
                rows.append({"model": "ENSEMBLE: " + sub, "acc": s.mean() * 100, "std": s.std() * 100,
                             "vs MSCA (pts)": (s - scores["MSCA-Net"]).mean() * 100,
                             "p vs MSCA": wilcoxon(s, scores["MSCA-Net"]).pvalue,
                             "vs best single (pts)": (s - scores[best_single]).mean() * 100,
                             "p vs best single": wilcoxon(s, scores[best_single]).pvalue})
            table = pd.DataFrame(rows)
            lines += [f"## {ds} {protocol} (best single: {best_single})", "",
                      table.to_markdown(index=False, floatfmt=".3f"), ""]
    out = RESULTS_DIR / "ensemble_summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()

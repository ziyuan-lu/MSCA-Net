"""Cross-subject (leave-one-subject-out) CSP+LDA and FBCSP+LDA.

For every held-out subject, fit on all trials of the other 8 subjects and test
on all trials of the held-out one. Windows and filters follow the default-
protocol baselines (CSP: 8-30 Hz, FBCSP: nine 4 Hz bands, both 0.5-3.5 s).
Signals are z-scored per subject (label-free), see
``common.standardize_per_subject``.

Usage:
    python scripts/baseline_classical_cross_subject.py --method csp --dataset 2a
    python scripts/baseline_classical_cross_subject.py --method fbcsp --dataset 2b
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_csp_lda import _csp_pipeline
from baseline_fbcsp import make_pipeline as fbcsp_pipeline
from common import (
    DATASETS,
    RESULTS_DIR,
    annotate_results,
    encode_labels,
    get_dataset,
    make_paradigm,
    setup_paths,
    standardize_per_subject,
)

warnings.filterwarnings("ignore", category=UserWarning)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["csp", "fbcsp"], required=True)
    parser.add_argument("--dataset", choices=list(DATASETS), default="2a")
    parser.add_argument("--tmin", type=float, default=0.5)
    parser.add_argument("--tmax", type=float, default=3.5)
    args = parser.parse_args()

    setup_paths()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset, tag, n_classes, _ = get_dataset(args.dataset)

    # Same component counts as the within/cross-session baselines.
    if args.method == "csp":
        n_comp = 2 if args.dataset == "2b" else 8
        paradigm = make_paradigm(
            n_classes, fmin=8, fmax=30, tmin=args.tmin, tmax=args.tmax,
            resample=DATASETS[args.dataset].get("resample"),
        )
        make = lambda: _csp_pipeline(n_comp)  # noqa: E731
        name, stem = "CSP+LDA", "csp_lda"
    else:
        n_comp = 2 if args.dataset == "2b" else 4  # components per band
        paradigm = make_paradigm(
            n_classes, fmin=4, fmax=40, tmin=args.tmin, tmax=args.tmax,
            resample=DATASETS[args.dataset].get("resample"),
        )
        make = lambda: fbcsp_pipeline(n_comp, 16, 250.0)  # noqa: E731
        name, stem = "FBCSP+LDA", "fbcsp"

    X, y, meta = paradigm.get_data(dataset=dataset, return_epochs=False)
    subj = meta["subject"].to_numpy()
    X = standardize_per_subject(X, subj)
    (y_all,) = encode_labels(y)
    print(f"{name} | {tag} | X={X.shape} | LOSO", flush=True)

    rows = []
    for s in sorted(np.unique(subj)):
        te = subj == s
        pipe = make()
        pipe.fit(X[~te], y_all[~te])
        acc = float(pipe.score(X[te], y_all[te]))
        rows.append(
            {"pipeline": name, "subject": int(s), "session": "LOSO", "fold": 0, "score": acc}
        )
        print(f"Subject {s}: {acc:.3f}", flush=True)

    out = RESULTS_DIR / f"{tag}_{stem}_cross_subject.csv"
    df = annotate_results(pd.DataFrame(rows), args.dataset, "cross_subject")
    df.to_csv(out, index=False)
    print(f"Mean: {df['score'].mean():.4f} +- {df['score'].std():.4f}\nSaved: {out}")


if __name__ == "__main__":
    main()

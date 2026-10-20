"""Baseline: Filter-Bank CSP (FBCSP) + LDA on BCI Competition IV 2a/2b.

Implements the classic Ang et al. (2008) recipe:
  - Band-pass filter bank (default 4–8, 8–12, ..., 36–40 Hz)
  - CSP per band, log-variance features, concatenated
  - Mutual-information feature selection (top-k)
  - LDA classifier

Usage:
    python scripts/baseline_fbcsp.py
    python scripts/baseline_fbcsp.py --dataset 2b --protocol cross_session
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from mne.decoding import CSP
from mne.filter import filter_data
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DATASETS,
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

DEFAULT_BANDS = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 36), (36, 40)]


class FilterBankCSP(BaseEstimator, TransformerMixin):
    """CSP log-variance features from each filter-bank band, concatenated.

    Inherits sklearn's ``BaseEstimator`` so ``Pipeline`` can clone the step
    when caching is enabled.
    """

    def __init__(
        self,
        bands: list[tuple[float, float]] | None = None,
        n_components: int = 4,
        sfreq: float = 250.0,
    ) -> None:
        self.bands = bands if bands is not None else DEFAULT_BANDS
        self.n_components = n_components
        self.sfreq = sfreq
        self.csps: list[CSP] = []

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "FilterBankCSP":
        if y is None:
            raise ValueError("FilterBankCSP requires labels to fit CSP per band.")
        n_comp = min(self.n_components, max(1, X.shape[1] - 1 if X.shape[1] > 2 else X.shape[1]))
        self.csps = []
        # MNE filter_data rejects float32 on some versions; promote to float64.
        X64 = np.asarray(X, dtype=np.float64)
        for fmin, fmax in self.bands:
            Xb = filter_data(X64, self.sfreq, fmin, fmax, verbose=False)
            csp = CSP(n_components=n_comp, reg=None, log=True, norm_trace=False)
            csp.fit(Xb, y)
            self.csps.append(csp)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        feats = []
        X64 = np.asarray(X, dtype=np.float64)
        for (fmin, fmax), csp in zip(self.bands, self.csps):
            Xb = filter_data(X64, self.sfreq, fmin, fmax, verbose=False)
            feats.append(csp.transform(Xb))
        return np.concatenate(feats, axis=1)


class MutualInfoSelect(BaseEstimator, TransformerMixin):
    """Keep the top-k features ranked by mutual information with the label."""

    def __init__(self, k: int = 16) -> None:
        self.k = k
        self.idx_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "MutualInfoSelect":
        if y is None:
            raise ValueError("MutualInfoSelect requires labels.")
        k = min(self.k, X.shape[1])
        scores = mutual_info_classif(X, y, discrete_features=False, random_state=42)
        self.idx_ = np.argsort(scores)[::-1][:k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.idx_ is not None
        return X[:, self.idx_]


def make_pipeline(n_components: int, n_select: int, sfreq: float) -> Pipeline:
    return Pipeline(
        [
            ("fbcsp", FilterBankCSP(DEFAULT_BANDS, n_components=n_components, sfreq=sfreq)),
            ("select", MutualInfoSelect(k=n_select)),
            ("scaler", StandardScaler()),
            ("clf", LDA()),
        ]
    )


def eval_within_session(
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    n_splits: int,
    n_components: int,
    n_select: int,
    sfreq: float,
    seed: int,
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
                pipe = make_pipeline(n_components, n_select, sfreq)
                pipe.fit(X_tr, ys0[tr])
                acc = float(pipe.score(X_te, ys0[te]))
                fold_scores.append(acc)
                rows.append(
                    {
                        "pipeline": "FBCSP+LDA",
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


def eval_cross_session(
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    n_components: int,
    n_select: int,
    sfreq: float,
) -> pd.DataFrame:
    rows = []
    for subject in sorted(meta["subject"].unique()):
        sub = meta["subject"] == subject
        train_sess, test_sess = split_sessions(meta.loc[sub, "session"].unique())
        tr_mask = session_mask(meta, subject, train_sess)
        te_mask = session_mask(meta, subject, test_sess)
        y_tr, y_te = encode_labels(y[tr_mask], y[te_mask])
        X_tr, X_te = standardize(X[tr_mask].astype(np.float32), X[te_mask].astype(np.float32))
        pipe = make_pipeline(n_components, n_select, sfreq)
        pipe.fit(X_tr, y_tr)
        acc = float(pipe.score(X_te, y_te))
        rows.append(
            {
                "pipeline": "FBCSP+LDA",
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
    parser.add_argument("--dataset", choices=list(DATASETS), default="2a")
    parser.add_argument(
        "--protocol",
        choices=["within_session", "cross_session"],
        default="within_session",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-components", type=int, default=4, help="CSP comps per band")
    parser.add_argument("--n-select", type=int, default=16, help="MI-selected features")
    parser.add_argument("--tmin", type=float, default=0.5)
    parser.add_argument("--tmax", type=float, default=3.5)
    parser.add_argument(
        "--out-suffix", default="",
        help="Appended to the pipeline name and output file (e.g. '_w04' for the window control)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_paths()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)

    dataset, tag, n_classes, _ = get_dataset(args.dataset, args.subjects)
    # 2b: only 3 channels → at most 2 CSP components per band.
    n_components = min(args.n_components, 2 if args.dataset == "2b" else 8)

    paradigm = make_paradigm(
        n_classes=n_classes, fmin=4.0, fmax=40.0, tmin=args.tmin, tmax=args.tmax,
        resample=DATASETS[args.dataset].get("resample"),
    )
    # Broad band for raw; FBCSP re-filters internally.
    X, y, meta = paradigm.get_data(dataset=dataset, return_epochs=False)
    sfreq = float(paradigm.resample) if paradigm.resample else 250.0
    print(
        f"Dataset: {tag} | protocol: {args.protocol} | X={X.shape} | "
        f"CSP/band={n_components} | select={args.n_select}",
        flush=True,
    )

    if args.protocol == "within_session":
        results = eval_within_session(
            X, y, meta, args.folds, n_components, args.n_select, sfreq, args.seed
        )
    else:
        results = eval_cross_session(X, y, meta, n_components, args.n_select, sfreq)

    out_csv = RESULTS_DIR / f"{tag}_fbcsp{args.out_suffix}_{args.protocol}.csv"
    results = annotate_results(results, args.dataset, args.protocol)
    results["pipeline"] = results["pipeline"] + args.out_suffix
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

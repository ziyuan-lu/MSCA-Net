"""Baseline: CSP + LDA on BCI Competition IV 2a/2b.

Within-session uses MOABB's ``WithinSessionEvaluation`` (5-fold CV per
session) so numbers stay comparable to the published MOABB table.

Cross-session does **not** use MOABB's ``CrossSessionEvaluation`` (that
is leave-one-session-out, including training on the evaluation day).
Instead we follow the original contest split: train on ``*train``
sessions, test on ``*test`` sessions — the same protocol as the deep
models.

Usage::

    python scripts/baseline_csp_lda.py
    python scripts/baseline_csp_lda.py --dataset 2b --protocol cross_session
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from mne.decoding import CSP
from moabb.evaluations import WithinSessionEvaluation
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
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


def _csp_pipeline(n_components: int) -> Pipeline:
    return Pipeline(
        [
            ("csp", CSP(n_components=n_components, reg=None, log=True, norm_trace=False)),
            ("scaler", StandardScaler()),
            ("clf", LDA()),
        ]
    )


def eval_cross_session(
    X, y, meta: pd.DataFrame, n_components: int, dataset: str
) -> pd.DataFrame:
    """Train on *train sessions, test on *test sessions (contest protocol)."""
    rows = []
    for subject in sorted(meta["subject"].unique()):
        sub = meta["subject"] == subject
        train_sess, test_sess = split_sessions(meta.loc[sub, "session"].unique())
        tr_mask = session_mask(meta, subject, train_sess)
        te_mask = session_mask(meta, subject, test_sess)
        y_tr, y_te = encode_labels(y[tr_mask], y[te_mask])
        X_tr, X_te = standardize(
            X[tr_mask].astype("float32"), X[te_mask].astype("float32")
        )
        n_comp = min(n_components, max(1, X_tr.shape[1] - 1 if X_tr.shape[1] > 2 else X_tr.shape[1]))
        pipe = _csp_pipeline(n_comp)
        pipe.fit(X_tr, y_tr)
        acc = float(pipe.score(X_te, y_te))
        rows.append(
            {
                "pipeline": "CSP+LDA",
                "dataset": dataset,
                "protocol": "cross_session",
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
    parser.add_argument("--n-components", type=int, default=8, help="CSP components")
    parser.add_argument("--tmin", type=float, default=0.5)
    parser.add_argument("--tmax", type=float, default=3.5)
    parser.add_argument(
        "--out-suffix", default="",
        help="Appended to the pipeline name and output file (e.g. '_w04' for the window control)",
    )
    args = parser.parse_args()

    setup_paths()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset, tag, n_classes, _ = get_dataset(args.dataset, args.subjects)
    # 2b has 3 channels; using all of them as CSP components is ill-conditioned.
    n_chans = 3 if args.dataset == "2b" else 22
    n_components = min(args.n_components, max(1, n_chans - 1 if n_chans > 2 else n_chans))

    paradigm = make_paradigm(
        n_classes=n_classes, fmin=8, fmax=30, tmin=args.tmin, tmax=args.tmax,
        resample=DATASETS[args.dataset].get("resample"),
    )

    print(f"Dataset: {tag} | protocol: {args.protocol} | subjects: {dataset.subject_list}")
    print(f"Pipeline: CSP({n_components}) + StandardScaler + LDA")

    if args.protocol == "within_session":
        evaluation = WithinSessionEvaluation(
            paradigm=paradigm,
            datasets=[dataset],
            overwrite=True,
            hdf5_path=None,
            n_jobs=1,
            random_state=42,
        )
        results = evaluation.process({"CSP+LDA": _csp_pipeline(n_components)})
        results = annotate_results(results, args.dataset, args.protocol)
    else:
        X, y, meta = paradigm.get_data(dataset=dataset, return_epochs=False)
        results = eval_cross_session(X, y, meta, n_components, args.dataset)

    results["pipeline"] = results["pipeline"] + args.out_suffix
    out_csv = RESULTS_DIR / f"{tag}_csp_lda{args.out_suffix}_{args.protocol}.csv"
    results.to_csv(out_csv, index=False)

    summary = (
        results.groupby(["pipeline", "subject"], as_index=False)["score"]
        .mean()
        .sort_values(["pipeline", "subject"])
    )
    overall = results.groupby("pipeline")["score"].agg(["mean", "std"]).reset_index()

    print("\n=== Per-subject mean accuracy ===")
    print(summary.to_string(index=False))
    print("\n=== Overall ===")
    print(overall.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()

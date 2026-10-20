"""Statistical analysis for the MI classification experiments.

Aggregates result CSVs under ``results/``, **separately per dataset and
protocol**, so 2a (4-class) and 2b (2-class) scores are never averaged
together. For each group:

1. Per-subject mean accuracy table
2. Wilcoxon signed-rank test of a target pipeline vs every other pipeline
   (paired over subjects)
3. If ``*_preds.csv`` files exist: Cohen's kappa and a pooled confusion matrix

Outputs
-------
``results/summary_per_subject.csv``
``results/summary_stats.md``
``results/viz/confusion_<pipeline>.png``

Usage::

    python scripts/analyze_results.py
    python scripts/analyze_results.py --target MSCANet-final-full
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    RESULTS_DIR,
    infer_dataset_from_filename,
    infer_protocol_from_filename,
)

VIZ_DIR = RESULTS_DIR / "viz"

CLASS_NAMES_4 = ["feet", "left_hand", "right_hand", "tongue"]
CLASS_NAMES_2 = ["left_hand", "right_hand"]


def class_names_for(preds: pd.DataFrame) -> list[str]:
    n = int(preds[["y_true", "y_pred"]].to_numpy().max()) + 1
    if n <= 2:
        return CLASS_NAMES_2[:n]
    return CLASS_NAMES_4[:n]


def df_to_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Markdown table; falls back if the optional ``tabulate`` extra is missing."""
    keep_index = df.index.name is not None or not isinstance(df.index, pd.RangeIndex)
    try:
        return df.to_markdown(index=keep_index, floatfmt=floatfmt)
    except Exception:
        pass
    work = df.reset_index() if keep_index else df

    def fmt(v) -> str:
        if isinstance(v, (float, np.floating)):
            return format(float(v), floatfmt)
        return str(v)

    cols = [str(c) for c in work.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join(fmt(row[c]) for c in work.columns) + " |"
        for _, row in work.iterrows()
    ]
    return "\n".join([header, sep, *body])


def normalize_dataset(value: object) -> str:
    """Map MOABB codes (``BNCI2014-001``) and filenames onto ``2a`` / ``2b``."""
    s = str(value).lower().replace("_", "-")
    if "004" in s or s in {"2b", "bci-iv-2b"}:
        return "2b"
    if "001" in s or s in {"2a", "bci-iv-2a"}:
        return "2a"
    return str(value)


def normalize_protocol(value: object) -> str:
    s = str(value).lower().replace("-", "_")
    if "subject" in s:
        return "cross_subject"
    if "cross" in s:
        return "cross_session"
    return "within_session"


def load_all_scores() -> pd.DataFrame:
    """Load every result CSV; infer dataset/protocol from filename if missing."""
    frames = []
    for csv in sorted(RESULTS_DIR.glob("*.csv")):
        if csv.name.endswith("_preds.csv") or csv.name.startswith("summary"):
            continue
        df = pd.read_csv(csv)
        if not {"pipeline", "subject", "score"}.issubset(df.columns):
            continue
        if "dataset" not in df.columns:
            df["dataset"] = infer_dataset_from_filename(csv)
        else:
            df["dataset"] = df["dataset"].map(normalize_dataset)
        if "protocol" not in df.columns:
            df["protocol"] = infer_protocol_from_filename(csv)
        else:
            df["protocol"] = df["protocol"].map(normalize_protocol)
        frames.append(df[["pipeline", "dataset", "protocol", "subject", "score"]])
    if not frames:
        raise SystemExit(f"No result CSVs found in {RESULTS_DIR}")
    return pd.concat(frames, ignore_index=True)


def wilcoxon_table(per_subject: pd.DataFrame, target: str) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank: target vs every other pipeline."""
    wide = per_subject.pivot(index="subject", columns="pipeline", values="score")
    if target not in wide.columns:
        return pd.DataFrame(
            columns=["comparison", "n_subjects", "mean_diff", "W", "p_value", "significant(p<0.05)"]
        )
    rows = []
    for other in wide.columns:
        if other == target:
            continue
        pair = wide[[target, other]].dropna()
        if len(pair) < 5:
            continue
        diff = pair[target] - pair[other]
        if np.allclose(diff, 0):
            stat, p = np.nan, 1.0
        else:
            stat, p = wilcoxon(pair[target], pair[other])
        rows.append(
            {
                "comparison": f"{target} vs {other}",
                "n_subjects": len(pair),
                "mean_diff": diff.mean(),
                "W": stat,
                "p_value": p,
                "significant(p<0.05)": bool(p < 0.05),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("p_value").reset_index(drop=True)


def analyze_predictions() -> tuple[pd.DataFrame, list[Path]]:
    """Kappa per subject and pooled confusion matrices from ``*_preds.csv``."""
    kappa_rows = []
    figures = []
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    for csv in sorted(RESULTS_DIR.glob("*_preds.csv")):
        preds = pd.read_csv(csv)
        pipeline = preds["pipeline"].iloc[0]
        dataset = normalize_dataset(
            preds["dataset"].iloc[0] if "dataset" in preds.columns else infer_dataset_from_filename(csv)
        )
        protocol = normalize_protocol(
            preds["protocol"].iloc[0]
            if "protocol" in preds.columns
            else infer_protocol_from_filename(csv)
        )

        for subject, grp in preds.groupby("subject"):
            kappa_rows.append(
                {
                    "pipeline": pipeline,
                    "dataset": dataset,
                    "protocol": protocol,
                    "subject": int(subject),
                    "kappa": cohen_kappa_score(grp["y_true"], grp["y_pred"]),
                    "accuracy": (grp["y_true"] == grp["y_pred"]).mean(),
                    "n_trials": len(grp),
                }
            )

        names = class_names_for(preds)
        labels = list(range(len(names)))
        cm = confusion_matrix(
            preds["y_true"], preds["y_pred"], labels=labels, normalize="true"
        )
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{pipeline} ({dataset}, {protocol}) — row-normalized")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color=color)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        safe = f"{dataset}_{protocol}_{pipeline}".replace("/", "_").replace(" ", "_")
        out = VIZ_DIR / f"confusion_{safe}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        figures.append(out)

    return pd.DataFrame(kappa_rows), figures


def pick_target(overall: pd.DataFrame, requested: str | None) -> str:
    if requested and requested in set(overall["pipeline"]):
        return requested
    return str(overall.iloc[0]["pipeline"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        default=None,
        help="Pipeline to test against all others (default: best mean accuracy in each group)",
    )
    args = parser.parse_args()

    scores = load_all_scores()
    kappa_df, figures = analyze_predictions()

    per_subject_all = scores.groupby(
        ["dataset", "protocol", "pipeline", "subject"], as_index=False
    )["score"].mean()
    per_subject_all.to_csv(RESULTS_DIR / "summary_per_subject.csv", index=False)

    lines = ["# MI classification — statistical summary", ""]
    for (dataset, protocol), grp in scores.groupby(["dataset", "protocol"], sort=True):
        per_subject = (
            grp.groupby(["pipeline", "subject"], as_index=False)["score"].mean()
        )
        overall = (
            per_subject.groupby("pipeline")["score"]
            .agg(["mean", "std", "count"])
            .sort_values("mean", ascending=False)
            .reset_index()
        )
        target = pick_target(overall, args.target)
        stats = wilcoxon_table(per_subject, target)
        wide = per_subject.pivot(index="subject", columns="pipeline", values="score")

        heading = f"## Dataset {dataset} — {protocol}"
        print(heading)
        print(overall.to_string(index=False))
        if not stats.empty:
            print(stats.to_string(index=False))
        print()

        lines += [
            heading,
            "",
            "### Overall accuracy (mean over subjects)",
            "",
            df_to_markdown(overall.reset_index(drop=True)),
            "",
            "### Per-subject mean accuracy",
            "",
            df_to_markdown(wide),
            "",
            f"### Wilcoxon signed-rank test — target: {target}",
            "",
            df_to_markdown(stats.reset_index(drop=True)) if not stats.empty else "_not enough paired subjects_",
            "",
        ]

        if not kappa_df.empty:
            ksub = kappa_df[
                (kappa_df["dataset"] == dataset) & (kappa_df["protocol"] == protocol)
            ]
            if not ksub.empty:
                kappa_summary = (
                    ksub.groupby("pipeline")[["kappa", "accuracy"]]
                    .mean()
                    .sort_values("kappa", ascending=False)
                    .reset_index()
                )
                lines += [
                    "### Cohen's kappa (mean over subjects)",
                    "",
                    df_to_markdown(kappa_summary),
                    "",
                ]

    if figures:
        lines += ["## Confusion matrices", ""]
        lines += [f"- `{fig}`" for fig in figures]

    out_md = RESULTS_DIR / "summary_stats.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {out_md}")
    print(f"Saved: {RESULTS_DIR / 'summary_per_subject.csv'}")
    for fig in figures:
        print(f"Saved: {fig}")


if __name__ == "__main__":
    main()

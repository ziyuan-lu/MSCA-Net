"""Summary and clinical analysis for the acute-stroke MI-EEG experiments.

Reads ``results/liu2024_*.csv`` (written by the stroke stage of
``run_tier1.py``) and the patient table ``participants.tsv`` shipped with the
dataset, then writes ``results/stroke_summary.md``:

1. Mean accuracy per pipeline and protocol (within-patient CV, leave-one-patient-out)
   with the number of patients above the single-patient chance threshold
   (exact binomial, one-sided 5 %, 40 trials).
2. Paired Wilcoxon tests between pipelines.
3. Associations between per-patient accuracy and clinical variables (NIHSS, MBI,
   mRS, days since stroke, age) and coarse lesion descriptors derived from the
   text field ``StrokeLocation`` (hemisphere, cortical / subcortical /
   infratentorial). These are exploratory: n = 50, no multiplicity correction.

There is no imaging in this dataset, so lesion descriptors are text-derived.

Usage:
    python scripts/analyze_stroke.py
"""

from __future__ import annotations

import re
import sys
import urllib.request
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, kruskal, mannwhitneyu, spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REL_DATA_ROOT, REPO_ROOT, RESULTS_DIR

CLINICAL_DIR = REPO_ROOT / REL_DATA_ROOT / "MNE-liu2024-data" / "clinical"
PARTICIPANTS_URL = "https://ndownloader.figshare.com/files/42345150"  # figshare 21679035 v5
N_TRIALS = 40

CORTICAL = ("cortex", "lobe", "frontal", "parietal", "temporal", "occipital", "insula", "watershed")
SUBCORTICAL = ("paraventricular", "basal ganglia", "corona radiata", "centrum semiovale",
               "internal capsule", "thalamus", "ventricle", "subcortical")
INFRATENTORIAL = ("pons", "medulla", "cerebell", "midbrain")


def load_participants() -> pd.DataFrame:
    path = CLINICAL_DIR / "participants.tsv"
    if not path.exists():
        CLINICAL_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PARTICIPANTS_URL, path)
    df = pd.read_csv(path, sep="\t")
    df["subject"] = df["Participant_ID"].str.extract(r"(\d+)").astype(int)
    return df.rename(columns={"Duration": "DaysSinceStroke"})


def lesion_hemisphere(text: str) -> str:
    t = text.lower()
    left, right = bool(re.search(r"\bleft\b", t)), bool(re.search(r"\bright\b", t))
    if "bilateral" in t or (left and right):
        return "bilateral"
    if left:
        return "left"
    if right:
        return "right"
    return "unspecified"  # e.g. "Pons"


def lesion_site(text: str) -> str:
    t = text.lower()
    if any(k in t for k in CORTICAL):
        return "cortical"
    if any(k in t for k in SUBCORTICAL):
        return "subcortical"
    if any(k in t for k in INFRATENTORIAL):
        return "infratentorial"
    return "other"


def load_scores() -> pd.DataFrame:
    frames = []
    for csv in sorted(RESULTS_DIR.glob("liu2024_*.csv")):
        if csv.name.endswith("_preds.csv"):
            continue
        df = pd.read_csv(csv)
        if not {"pipeline", "subject", "score"}.issubset(df.columns):
            continue
        protocol = "cross_subject" if "cross_subject" in csv.name else "within_session"
        df["protocol"] = protocol
        frames.append(df[["pipeline", "protocol", "subject", "score"]])
    if not frames:
        raise SystemExit("No liu2024_*.csv result files found; run the stroke stage first.")
    scores = pd.concat(frames, ignore_index=True)
    return scores.groupby(["protocol", "pipeline", "subject"], as_index=False)["score"].mean()


def md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def main() -> None:
    clin = load_participants()
    clin["LesionHemisphere"] = clin["StrokeLocation"].map(lesion_hemisphere)
    clin["LesionSite"] = clin["StrokeLocation"].map(lesion_site)
    scores = load_scores()

    thr = int(binom.isf(0.05, N_TRIALS, 0.5)) + 1  # smallest k with P(X >= k) < 0.05
    thr_acc = thr / N_TRIALS
    out = ["# Acute-stroke MI-EEG (Liu et al. 2024): summary", "",
           f"Single-patient chance threshold: {thr}/{N_TRIALS} correct = {thr_acc:.1%} "
           "(exact binomial, one-sided 5 %). Chance level is 50 %.", ""]

    # ---- 1. overall ------------------------------------------------------
    for protocol, g in scores.groupby("protocol"):
        piv = g.pivot(index="subject", columns="pipeline", values="score")
        rows = []
        for name in piv.columns:
            v = piv[name].dropna()
            p_chance = wilcoxon(v - 0.5).pvalue if (v != 0.5).any() else 1.0
            rows.append({"pipeline": name, "mean_acc": v.mean(), "std": v.std(),
                         "patients_above_chance": f"{int((v >= thr_acc).sum())}/{len(v)}",
                         "wilcoxon_vs_0.5_p": p_chance})
        res = pd.DataFrame(rows).sort_values("mean_acc", ascending=False)
        out += [f"## {protocol}", "", md(res, ".4f"), ""]

        names = list(piv.columns)
        if len(names) >= 2:
            tests = []
            for a, b in combinations(names, 2):
                x = piv[[a, b]].dropna()
                if len(x) < 6 or (x[a] == x[b]).all():
                    continue
                tests.append({"A": a, "B": b, "mean_diff": (x[a] - x[b]).mean(),
                              "p": wilcoxon(x[a], x[b]).pvalue, "n": len(x)})
            if tests:
                out += [f"### Paired Wilcoxon ({protocol}, uncorrected)", "",
                        md(pd.DataFrame(tests).sort_values("p"), ".4f"), ""]

    # ---- 2. clinical associations (best pipeline per protocol) ---------------
    cat_cols = ["ParalysisSide", "LesionHemisphere", "LesionSite", "IsFirstTime", "Gender"]
    num_cols = ["NIHSS", "MBI", "mRS", "DaysSinceStroke", "Age"]
    out += ["## Clinical associations (exploratory)", "",
            "Lesion descriptors come from the free-text `StrokeLocation` field; there is no imaging.", "",
            "Cohort: " + ", ".join(f"{c}: " + ", ".join(f"{k}={v}" for k, v in
                                  clin[c].value_counts().items()) for c in
                                  ["ParalysisSide", "LesionHemisphere", "LesionSite"]), ""]
    for protocol, g in scores.groupby("protocol"):
        means = g.groupby("pipeline")["score"].mean().sort_values(ascending=False)
        best = means.index[0]
        acc = g[g.pipeline == best].set_index("subject")["score"].rename("acc")
        data = clin.set_index("subject").join(acc, how="inner").dropna(subset=["acc"])
        out += [f"### {protocol}: {best} (mean {means.iloc[0]:.3f}, n={len(data)})", ""]
        rows = []
        for c in num_cols:
            rho, p = spearmanr(data[c], data["acc"])
            rows.append({"variable": c, "spearman_rho": rho, "p": p})
        out += [md(pd.DataFrame(rows), ".3f"), ""]
        rows = []
        for c in cat_cols:
            groups = {k: v["acc"].to_numpy() for k, v in data.groupby(c) if len(v) >= 3}
            if len(groups) < 2:
                continue
            if len(groups) == 2:
                (ka, a), (kb, b) = groups.items()
                p = mannwhitneyu(a, b).pvalue
            else:
                p = kruskal(*groups.values()).pvalue
            rows.append({"variable": c, "p": p,
                         "group means (n)": "; ".join(f"{k}={v.mean():.3f} ({len(v)})" for k, v in groups.items())})
        out += [md(pd.DataFrame(rows), ".3f"), ""]

    path = RESULTS_DIR / "stroke_summary.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()

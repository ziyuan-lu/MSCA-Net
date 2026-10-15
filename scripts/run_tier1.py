"""Orchestrate all paper experiments (download → baselines → MSCA-Net → stats).

Cross-session stages use the **contest** train→test split implemented in
each script, not MOABB's leave-one-session-out evaluator.

Usage:
    python scripts/run_tier1.py --dry-run
    python scripts/run_tier1.py --stage download
    python scripts/run_tier1.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


STAGES = {
    "download": [
        [PY, "-u", "scripts/download_bnci2014_004.py"],
    ],
    "baselines_2a_within": [
        # CSP+LDA and EEGNet already completed earlier; keep FBCSP + Shallow.
        [PY, "-u", "scripts/baseline_fbcsp.py", "--dataset", "2a", "--protocol", "within_session"],
        [PY, "-u", "scripts/baseline_shallow.py", "--dataset", "2a", "--protocol", "within_session"],
    ],
    "baselines_2a_cross": [
        [PY, "-u", "scripts/baseline_csp_lda.py", "--dataset", "2a", "--protocol", "cross_session"],
        [PY, "-u", "scripts/baseline_fbcsp.py", "--dataset", "2a", "--protocol", "cross_session"],
        [PY, "-u", "scripts/baseline_eegnet.py", "--dataset", "2a", "--protocol", "cross_session"],
        [PY, "-u", "scripts/baseline_shallow.py", "--dataset", "2a", "--protocol", "cross_session"],
    ],
    "baselines_2b": [
        [PY, "-u", "scripts/baseline_csp_lda.py", "--dataset", "2b", "--protocol", "within_session"],
        [PY, "-u", "scripts/baseline_fbcsp.py", "--dataset", "2b", "--protocol", "within_session"],
        [PY, "-u", "scripts/baseline_eegnet.py", "--dataset", "2b", "--protocol", "within_session"],
        [PY, "-u", "scripts/baseline_shallow.py", "--dataset", "2b", "--protocol", "within_session"],
        [PY, "-u", "scripts/baseline_csp_lda.py", "--dataset", "2b", "--protocol", "cross_session"],
        [PY, "-u", "scripts/baseline_fbcsp.py", "--dataset", "2b", "--protocol", "cross_session"],
        [PY, "-u", "scripts/baseline_eegnet.py", "--dataset", "2b", "--protocol", "cross_session"],
        [PY, "-u", "scripts/baseline_shallow.py", "--dataset", "2b", "--protocol", "cross_session"],
    ],
    "mscanet": [
        [PY, "-u", "scripts/train_mscanet_final.py", "--dataset", "2a", "--protocol", "within_session"],
        [PY, "-u", "scripts/train_mscanet_final.py", "--dataset", "2a", "--protocol", "cross_session"],
        [PY, "-u", "scripts/train_mscanet_final.py", "--dataset", "2b", "--protocol", "within_session"],
        [PY, "-u", "scripts/train_mscanet_final.py", "--dataset", "2b", "--protocol", "cross_session"],
    ],
    # EEGNet / ShallowConvNet trained with the exact MSCA-Net recipe (crops,
    # augmentation, label smoothing, cosine LR, 3-seed ensemble), plus a
    # no_crop control on 2a, so the effect of cropping is measured per backbone.
    "recipe_baselines": [
        [PY, "-u", "scripts/train_mscanet_final.py", "--model", model,
         "--dataset", ds, "--protocol", proto, "--variant", variant]
        for model in ("eegnet", "shallow")
        for ds, proto, variant in (
            ("2a", "within_session", "full"),
            ("2a", "within_session", "no_crop"),
            ("2a", "cross_session", "full"),
            ("2b", "within_session", "full"),
            ("2b", "cross_session", "full"),
        )
    ],
    "ablation": [
        # Skip `full` — that CSV is produced by the mscanet stage.
        [
            PY, "-u", "scripts/run_ablation.py",
            "--dataset", "2a", "--protocol", "within_session",
            "--variants", "no_eca", "single_scale", "no_augment", "no_crop",
        ],
    ],
    "interpretability": [
        [PY, "-u", "scripts/viz_interpretability.py", "--subject", "1"],
        [PY, "-u", "scripts/viz_interpretability.py", "--subject", "3"],
        [PY, "-u", "scripts/viz_interpretability.py", "--subject", "8"],
    ],
    "analyze": [
        [PY, "-u", "scripts/analyze_results.py"],
    ],
}

STAGE_ORDER = [
    "download",
    "baselines_2a_within",
    "baselines_2a_cross",
    "baselines_2b",
    "mscanet",
    "recipe_baselines",
    "ablation",
    "interpretability",
    "analyze",
]


def run_cmd(cmd: list[str], dry_run: bool) -> int:
    pretty = " ".join(cmd)
    print(f"\n>>> {pretty}", flush=True)
    if dry_run:
        return 0
    t0 = time.time()
    ret = subprocess.run(cmd, cwd=str(ROOT)).returncode
    print(f"<<< exit {ret} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return ret


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=STAGE_ORDER + ["all"],
        default="all",
        help="Run a single stage or everything",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    args = parser.parse_args()

    stages = STAGE_ORDER if args.stage == "all" else [args.stage]
    for stage in stages:
        print(f"\n{'=' * 60}\nSTAGE: {stage}\n{'=' * 60}", flush=True)
        for cmd in STAGES[stage]:
            ret = run_cmd(cmd, args.dry_run)
            if ret != 0:
                print(f"Stage {stage} FAILED on: {' '.join(cmd)}", flush=True)
                sys.exit(ret)
    print("\nAll requested stages complete.", flush=True)


if __name__ == "__main__":
    main()

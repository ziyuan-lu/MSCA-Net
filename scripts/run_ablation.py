"""Run MSCA-Net ablation study sequentially.

Variants: full / no_eca / single_scale / no_augment / no_crop.
Each run trains all subjects with the same protocol and saves its own CSV.

Usage:
    python scripts/run_ablation.py
    python scripts/run_ablation.py --dataset 2b --protocol cross_session
    python scripts/run_ablation.py --variants no_eca single_scale
    python scripts/run_ablation.py --quick
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "train_mscanet_final.py"
ALL_VARIANTS = ["full", "no_eca", "single_scale", "no_augment", "no_crop"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="*", default=ALL_VARIANTS, choices=ALL_VARIANTS)
    parser.add_argument("--dataset", choices=["2a", "2b"], default="2a")
    parser.add_argument(
        "--protocol",
        choices=["within_session", "cross_session"],
        default="within_session",
    )
    parser.add_argument("--quick", action="store_true", help="1 seed + 60 epochs")
    parser.add_argument("--subjects", type=int, nargs="*", default=None)
    args = parser.parse_args()

    for variant in args.variants:
        cmd = [
            sys.executable, "-u", str(SCRIPT),
            "--variant", variant,
            "--dataset", args.dataset,
            "--protocol", args.protocol,
        ]
        if args.quick:
            cmd += ["--seeds", "42", "--epochs", "60"]
        if args.subjects:
            cmd += ["--subjects", *map(str, args.subjects)]

        print(f"\n{'=' * 60}\nRunning variant: {variant}\n{'=' * 60}", flush=True)
        t0 = time.time()
        ret = subprocess.run(cmd).returncode
        mins = (time.time() - t0) / 60
        print(f"Variant {variant} finished in {mins:.1f} min (exit {ret})", flush=True)
        if ret != 0:
            print(f"Variant {variant} FAILED, aborting remaining runs.", flush=True)
            sys.exit(ret)

    print("\nAll ablation variants complete. Run scripts/analyze_results.py next.", flush=True)


if __name__ == "__main__":
    main()

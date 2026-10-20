"""Download the acute-stroke motor-imagery EEG dataset (MOABB: Liu2024).

50 acute stroke patients (1-30 days post-stroke), left/right hand grip imagery,
29 EEG channels at 500 Hz, 40 trials per patient. Figshare DOI
10.6084/m9.figshare.21679035, paper DOI 10.1038/s41597-023-02787-8 (CC BY 4.0).
There is no MRI / lesion imaging in this release, only clinical scores.

Run from the repository root; data go to the relative folder ``data/mne_data``
(see ``common.py`` for why the path must be relative on Windows).

Usage:
    python scripts/download_liu2024.py
    python scripts/download_liu2024.py --subjects 1 2 3
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REL_DATA_ROOT, REPO_ROOT, setup_paths

warnings.filterwarnings("ignore", category=UserWarning)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="*", default=None)
    parser.add_argument("--retries", type=int, default=8)
    args = parser.parse_args()

    setup_paths()
    from moabb.datasets import Liu2024

    dataset = Liu2024()
    subjects = args.subjects or list(dataset.subject_list)
    print(f"Dataset: {dataset.code} | subjects: {len(subjects)} | root: {REPO_ROOT / REL_DATA_ROOT}", flush=True)

    # Subject by subject, so a dropped connection only repeats one patient.
    for subject in subjects:
        for attempt in range(1, args.retries + 1):
            try:
                dataset.download(
                    subject_list=[subject],
                    path=str(REL_DATA_ROOT),
                    update_path=False,
                    accept=True,
                    verbose=False,
                )
                print(f"subject {subject}: ok", flush=True)
                break
            except Exception as exc:  # network resets are the usual cause
                print(f"subject {subject}: attempt {attempt} failed: {exc!r}", flush=True)
                time.sleep(15)
        else:
            raise SystemExit(f"subject {subject}: giving up after {args.retries} attempts")

    probe = subjects[0]
    data = dataset.get_data(subjects=[probe])
    session = next(iter(data[probe].values()))
    raw = next(iter(session.values()))
    print(f"Verified subject {probe}: {raw.info['nchan']} channels, sfreq {raw.info['sfreq']} Hz", flush=True)
    print("Download complete.", flush=True)


if __name__ == "__main__":
    main()

"""Download BCI Competition IV dataset 2b (MOABB: BNCI2014_004).

9 subjects, 3 EEG channels (C3, Cz, C4), 2 classes (left/right hand),
5 sessions per subject (3 training + 2 evaluation).

On Windows, MOABB sanitizes ':' in paths, so we keep a *relative* data root
under the repo and always run this script from the repository root.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import mne
from moabb.datasets import BNCI2014_004

REPO_ROOT = Path(__file__).resolve().parents[1]
# Relative on purpose — absolute Windows paths break MOABB's path sanitizer.
REL_DATA_ROOT = Path("data") / "mne_data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="*",
        default=None,
        help="Subject IDs to download (default: all 1-9)",
    )
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    data_root = REPO_ROOT / REL_DATA_ROOT
    data_root.mkdir(parents=True, exist_ok=True)

    mne.set_config("MNE_DATA", str(REL_DATA_ROOT))
    mne.set_config("MNE_DATASETS_BNCI_PATH", str(REL_DATA_ROOT))

    dataset = BNCI2014_004()
    subject_list = args.subjects or list(dataset.subject_list)

    print(f"Dataset: {dataset.code}")
    print(f"Subjects: {subject_list}")
    print(f"Repo root: {REPO_ROOT}")
    print(f"Data root: {data_root}")

    dataset.download(
        subject_list=subject_list,
        path=str(REL_DATA_ROOT),
        update_path=False,
        accept=True,
        verbose=True,
    )

    probe = subject_list[0]
    data = dataset.get_data(subjects=[probe])
    sessions = list(data[probe].keys())
    n_runs = sum(len(runs) for runs in data[probe].values())
    raw = next(iter(next(iter(data[probe].values())).values()))
    print(f"Verified subject {probe}: sessions={sessions}, runs={n_runs}")
    print(f"Example raw: {raw}")
    print("Download complete.")


if __name__ == "__main__":
    main()

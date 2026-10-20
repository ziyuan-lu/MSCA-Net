"""Shared helpers used by every training / baseline script.

Windows note
------------
MOABB's downloader sanitizes ``:`` in paths, which breaks Windows drive
letters (``D:\\...`` becomes ``D-\\...``). All scripts therefore:

1. ``chdir`` to the repository root, and
2. point MNE/MOABB at the *relative* folder ``data/mne_data``.

Label encoding
--------------
``np.unique(..., return_inverse=True)`` maps class names to integers in
**alphabetical** order. Keep ``DATASETS[*]["class_names"]`` in that same
order so confusion-matrix ticks stay aligned with ``y_true`` / ``y_pred``.
"""

from __future__ import annotations

import os
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001, BNCI2014_004, Liu2024
from moabb.paradigms import MotorImagery

REPO_ROOT = Path(__file__).resolve().parents[1]
REL_DATA_ROOT = Path("data") / "mne_data"
RESULTS_DIR = REPO_ROOT / "results"

# Alphabetical class names — must match np.unique encoding.
DATASETS = {
    "2a": {
        "cls": BNCI2014_001,
        "tag": "bnci2014_001",
        "n_classes": 4,
        "class_names": ["feet", "left_hand", "right_hand", "tongue"],
    },
    "2b": {
        "cls": BNCI2014_004,
        "tag": "bnci2014_004",
        "n_classes": 2,
        "class_names": ["left_hand", "right_hand"],
    },
    # Acute stroke patients (Liu et al. 2024): 50 patients, 29 EEG channels at
    # 500 Hz, 40 hand-imagery trials each, single session. Resampled to 250 Hz so
    # crop lengths and kernel sizes (in samples) keep the same time scale as 2a/2b.
    "stroke": {
        "cls": Liu2024,
        "tag": "liu2024",
        "n_classes": 2,
        "class_names": ["left_hand", "right_hand"],
        "resample": 250.0,
    },
}


def setup_paths() -> None:
    """Point MNE/MOABB at the repo-local data folder and cd to repo root."""
    os.chdir(REPO_ROOT)
    (REPO_ROOT / REL_DATA_ROOT).mkdir(parents=True, exist_ok=True)
    mne.set_config("MNE_DATA", str(REL_DATA_ROOT))
    mne.set_config("MNE_DATASETS_BNCI_PATH", str(REL_DATA_ROOT))


def get_dataset(name: str, subjects: list[int] | None = None):
    """Return ``(dataset, file_tag, n_classes, class_names)`` for ``'2a'`` or ``'2b'``."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; expected one of {list(DATASETS)}")
    spec = DATASETS[name]
    dataset = spec["cls"]()
    if subjects:
        dataset.subject_list = subjects
    return dataset, spec["tag"], spec["n_classes"], spec["class_names"]


class AccuracyMotorImagery(MotorImagery):
    """MotorImagery that always scores with accuracy.

    MOABB's default for 2-class paradigms is ROC-AUC, which is not comparable
    with the accuracies the other pipelines report (it only matters for
    evaluators that read ``paradigm.scoring``, e.g. WithinSessionEvaluation).
    """

    @property
    def scoring(self) -> str:
        return "accuracy"


def make_paradigm(
    n_classes: int,
    fmin: float = 4.0,
    fmax: float = 40.0,
    tmin: float = 0.0,
    tmax: float = 4.0,
    resample: float | None = None,
) -> MotorImagery:
    """MOABB MotorImagery paradigm. ``resample=None`` keeps the native rate."""
    return AccuracyMotorImagery(
        n_classes=n_classes,
        fmin=fmin,
        fmax=fmax,
        tmin=tmin,
        tmax=tmax,
        resample=resample,
    )


def standardize(X_train: np.ndarray, X_other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel z-score using **training** mean/std only (no test leakage)."""
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    return (
        ((X_train - mean) / std).astype(np.float32),
        ((X_other - mean) / std).astype(np.float32),
    )


def standardize_per_subject(X: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Per-subject, per-channel z-score for cross-subject (LOSO) transfer.

    Each subject's trials are normalised with that subject's *own* channel mean
    and std (over all of its trials and time samples). No labels are used, so
    the held-out subject's statistics never see its labels; it only needs its
    own unlabeled recording, as in standard subject-wise normalisation.
    Without it, amplitude differences between people dominate the signal.
    """
    out = np.empty(X.shape, dtype=np.float32)
    subjects = np.asarray(subjects)
    for s in np.unique(subjects):
        m = subjects == s
        xs = X[m].astype(np.float32)
        mean = xs.mean(axis=(0, 2), keepdims=True)
        std = xs.std(axis=(0, 2), keepdims=True) + 1e-8
        out[m] = (xs - mean) / std
    return out


def split_sessions(sessions: list) -> tuple[list[str], list[str]]:
    """Split session names into (train, test) following the original contests.

    * 2a (MOABB names ``0train`` / ``1test``): train on T, test on E.
    * 2b (``0train``–``2train`` / ``3test``–``4test``): train on 01T–03T,
      test on 04E–05E — **not** leave-one-session-out.

    Fallback if names have no ``train``/``test`` suffix: first half / second half.
    """
    sessions = sorted(str(s) for s in sessions)
    train = [s for s in sessions if "train" in s]
    test = [s for s in sessions if "test" in s]
    if not train or not test:
        half = max(1, len(sessions) // 2)
        train, test = sessions[:half], sessions[half:]
    return train, test


def session_mask(meta: pd.DataFrame, subject, sessions: list[str]) -> pd.Series:
    """Boolean mask for one subject and a list of session names (string-safe)."""
    return (meta["subject"] == subject) & meta["session"].astype(str).isin(sessions)


def encode_labels(*label_arrays: np.ndarray) -> list[np.ndarray]:
    """Integer-encode several label arrays with a **shared** alphabet.

    Needed for cross-session splits so train and test use the same class ids.
    """
    concat = np.concatenate([np.asarray(a) for a in label_arrays])
    _, encoded = np.unique(concat, return_inverse=True)
    out: list[np.ndarray] = []
    start = 0
    for arr in label_arrays:
        n = len(arr)
        out.append(encoded[start : start + n])
        start += n
    return out


def clamp_crop(n_times: int, crop_len: int, stride: int) -> tuple[int, int]:
    """Ensure crop length/stride fit inside a trial (avoids empty sliding windows)."""
    if n_times < 1:
        raise ValueError(f"n_times must be positive, got {n_times}")
    crop_len = int(min(max(crop_len, 1), n_times))
    stride = int(min(max(stride, 1), crop_len))
    return crop_len, stride


def annotate_results(df: pd.DataFrame, dataset: str, protocol: str) -> pd.DataFrame:
    """Attach dataset/protocol columns so 2a and 2b scores are never mixed."""
    out = df.copy()
    out["dataset"] = dataset
    out["protocol"] = protocol
    return out


def infer_dataset_from_filename(path: Path) -> str:
    name = path.name.lower()
    if "bnci2014_004" in name or "_2b_" in name:
        return "2b"
    return "2a"


def infer_protocol_from_filename(path: Path) -> str:
    name = path.name.lower()
    if "cross_subject" in name:
        return "cross_subject"
    if "cross_session" in name:
        return "cross_session"
    return "within_session"

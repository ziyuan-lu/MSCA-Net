"""CSP+LDA and FBCSP+LDA trained with the MSCA-Net recipe.

The deep models get cropped training, time-shift / noise augmentation and a
three-seed ensemble. This module gives the classical pipelines the same three
ingredients so that the comparison is not confounded by the recipe:

* **crops**: every trial is cut into overlapping windows (same ``crop_len`` and
  ``stride`` as the deep models); windows inherit the trial label and are fitted
  as independent samples;
* **augmentation**: for each seed one extra copy of the training windows with a
  random circular shift (+-``max_shift`` samples, drawn per window) and Gaussian
  noise (``noise_std``) is added to the original windows;
* **ensemble**: one pipeline per seed (the seeds change the augmentation draw);
  the trial posterior is the mean of ``predict_proba`` over windows and seeds.

``use_crop=False`` fits on whole trials, ``use_augment=False`` drops the
augmented copies. Called from ``train_mscanet_final.py`` via ``--model csp`` or
``--model fbcsp``, so folds, normalisation and metrics are identical to the
deep runs.
"""

from __future__ import annotations

import numpy as np
from mne.decoding import CSP
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline_fbcsp import DEFAULT_BANDS, FilterBankCSP, MutualInfoSelect
from train_mscanet_cropped import make_crops

CLASSICAL_MODELS = ("csp", "fbcsp")
# Trial-level posteriors of the last fold, (n_trials, n_classes); read by the runner.
LAST_PROBS: list = [None]
CSP_BAND = (8.0, 30.0)  # same band as the default CSP+LDA baseline
CSP_COMPONENTS = 8
FBCSP_COMPONENTS = 4
FBCSP_SELECT = 16


def _n_components(n_chans: int, wanted: int) -> int:
    return min(wanted, max(1, n_chans - 1 if n_chans > 2 else n_chans))


def augment_windows(
    X: np.ndarray, rng: np.random.Generator, max_shift: int = 15, noise_std: float = 0.1
) -> np.ndarray:
    """Per-window circular time shift plus Gaussian noise (NumPy twin of ``augment_batch``)."""
    out = np.empty_like(X)
    shifts = rng.integers(-max_shift, max_shift + 1, size=len(X))
    for i, s in enumerate(shifts):
        out[i] = np.roll(X[i], int(s), axis=-1)
    return out + noise_std * rng.standard_normal(X.shape).astype(X.dtype)


def bandpass(X: np.ndarray, sfreq: float, fmin: float, fmax: float) -> np.ndarray:
    """Zero-phase 4th-order Butterworth band-pass along time.

    The MNE FIR filter used by the default baselines is too slow for tens of
    thousands of windows, so the recipe versions use this IIR filter instead.
    """
    sos = butter(4, [fmin, fmax], btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


class FastFilterBankCSP(FilterBankCSP):
    """``FilterBankCSP`` with the IIR band-pass and a single filtering pass in ``fit_transform``."""

    def _bank(self, X: np.ndarray) -> list[np.ndarray]:
        X64 = np.asarray(X, dtype=np.float64)
        return [bandpass(X64, self.sfreq, lo, hi) for lo, hi in self.bands]

    def _fit_bank(self, banks: list[np.ndarray], y: np.ndarray) -> None:
        n_comp = min(self.n_components, max(1, banks[0].shape[1] - 1 if banks[0].shape[1] > 2 else banks[0].shape[1]))
        self.csps = []
        for Xb in banks:
            csp = CSP(n_components=n_comp, reg=None, log=True, norm_trace=False)
            csp.fit(Xb, y)
            self.csps.append(csp)

    def fit(self, X, y=None):
        self._fit_bank(self._bank(X), y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        banks = self._bank(X)
        self._fit_bank(banks, y)
        return np.concatenate([c.transform(Xb) for c, Xb in zip(self.csps, banks)], axis=1)

    def transform(self, X):
        return np.concatenate(
            [c.transform(Xb) for c, Xb in zip(self.csps, self._bank(X))], axis=1
        )


def _make_pipeline(model_name: str, n_chans: int, sfreq: float) -> Pipeline:
    if model_name == "csp":
        return Pipeline(
            [
                ("csp", CSP(n_components=_n_components(n_chans, CSP_COMPONENTS),
                            reg=None, log=True, norm_trace=False)),
                ("scaler", StandardScaler()),
                ("clf", LDA()),
            ]
        )
    return Pipeline(
        [
            ("fbcsp", FastFilterBankCSP(DEFAULT_BANDS, n_components=_n_components(n_chans, FBCSP_COMPONENTS), sfreq=sfreq)),
            ("select", MutualInfoSelect(k=FBCSP_SELECT)),
            ("scaler", StandardScaler()),
            ("clf", LDA()),
        ]
    )


def _prepare(model_name: str, X: np.ndarray, sfreq: float) -> np.ndarray:
    """float64 windows; CSP additionally gets its 8-30 Hz band (FBCSP filters internally)."""
    X = np.asarray(X, dtype=np.float64)
    if model_name == "csp":
        X = bandpass(X, sfreq, CSP_BAND[0], CSP_BAND[1])
    return X


def train_classical_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    model_name: str,
    sfreq: float,
    crop_len: int,
    stride: int,
    seeds: list[int],
    use_augment: bool,
    use_crop: bool,
) -> tuple[float, np.ndarray]:
    """Fit one pipeline per seed on (augmented) windows, average posteriors."""
    n_classes = int(np.max(y_tr)) + 1
    if use_crop:
        Xc_tr, yc_tr, _ = make_crops(X_tr, y_tr, crop_len, stride)
        Xc_te, _, trial_idx_te = make_crops(X_te, y_te, crop_len, stride)
    else:
        Xc_tr, yc_tr = X_tr, y_tr
        Xc_te, trial_idx_te = X_te, np.arange(len(y_te))
    Xc_te = _prepare(model_name, Xc_te, sfreq)

    prob_sum = np.zeros((len(Xc_te), n_classes), dtype=np.float64)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        if use_augment:
            Xa = np.concatenate([Xc_tr, augment_windows(Xc_tr, rng)])
            ya = np.concatenate([yc_tr, yc_tr])
        else:
            Xa, ya = Xc_tr, yc_tr
        pipe = _make_pipeline(model_name, X_tr.shape[1], sfreq)
        pipe.fit(_prepare(model_name, Xa, sfreq), ya)
        prob_sum += pipe.predict_proba(Xc_te)

    trial_prob = np.stack([prob_sum[trial_idx_te == i].mean(axis=0) for i in range(len(y_te))])
    trial_prob /= trial_prob.sum(axis=1, keepdims=True)
    LAST_PROBS[0] = trial_prob
    preds = trial_prob.argmax(axis=1).astype(np.int64)
    return float((preds == y_te).mean()), preds

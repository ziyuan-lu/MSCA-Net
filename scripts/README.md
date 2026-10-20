# Scripts

Run everything from the **repository root** (`python scripts/...`).
Shared path handling, dataset selection, and session splits live in
[`common.py`](common.py).

## Data

| Script | Dataset |
|---|---|
| `download_bnci2014_001.py` | BCI IV 2a (BNCI2014-001) |
| `download_bnci2014_004.py` | BCI IV 2b (BNCI2014-004) |

## Baselines

Every baseline accepts `--dataset {2a,2b}` and `--protocol {within_session,cross_session}`.

| Script | Pipeline |
|---|---|
| `baseline_csp_lda.py` | CSP + LDA (mu/beta 8–30 Hz). Within-session uses MOABB; cross-session uses the contest train→test split. |
| `baseline_fbcsp.py` | Filter-bank CSP (4–40 Hz, 4 Hz bands) + MI feature selection + LDA |
| `baseline_eegnet.py` | EEGNet-8,2 (braindecode), pure PyTorch loop |
| `baseline_shallow.py` | ShallowConvNet / ShallowFBCSPNet (braindecode) |
| `train_snn.py` | SpikeMINet (EEGNet frontend + LIF readout), 2a within-session only |

## MSCA-Net

| Script | Role |
|---|---|
| `train_mscanet.py` | Architecture + first within-session 2a run (full-trial, no cropping) |
| `train_mscanet_cropped.py` | Sliding-window training on 2a |
| `train_mscanet_final.py` | Paper model: 0–4 s window, crops, multi-seed ensemble, 2a/2b, both protocols, `--variant` ablations |
| `classical_recipe.py` | CSP+LDA / FBCSP with the MSCA-Net recipe (crops, augmented copies, ensemble); used through `train_mscanet_final.py --model csp\|fbcsp` |
| `download_liu2024.py`, `analyze_stroke.py` | Acute-stroke dataset download (per-patient retry) and its summary + exploratory clinical associations (`results/stroke_summary.md`) |
| `ensemble_analysis.py` | Probability-level ensembles of the recipe models from `results/prob/` (`results/ensemble_summary.md`) |
| `plot_protocol_bars.py` | Draws `paper/figures/protocol_bars.*` from `results/summary_per_subject.csv` |
| `run_ablation.py` | Sequential runner for `full` / `no_eca` / `single_scale` / `no_augment` |
| `run_tier1.py` | End-to-end orchestrator (`--dry-run`, `--stage`) |

Ablation flags on `train_mscanet_final.py --variant`:

- `full` — three temporal scales + ECA + augmentation + cropped training
- `no_eca` — identity instead of ECA
- `single_scale` — only the 64-sample kernel
- `no_augment` — no time-shift / noise
- `no_crop` — full trial as one window (same 0–4 s / ensemble recipe as `full`)

`--model eegnet|shallow` swaps the backbone for braindecode's EEGNet or
ShallowConvNet under the *same* recipe (variants `full`, `no_augment`,
`no_crop`). Outputs are named `*_eegnet_final_*` / `*_shallow_final_*` and
appear as `EEGNet-final-*` / `ShallowConvNet-final-*` in the summaries.

## Figures and stats

| Script | Output |
|---|---|
| `viz_mi_waveforms.py` | Raw / class-average / mu-band ERD plots |
| `viz_interpretability.py` | Learned temporal FFT + spatial topomaps |
| `analyze_results.py` | Wilcoxon, kappa, confusion matrices, grouped **by dataset and protocol** |

## Output files

CSV names look like `{bnci2014_001|bnci2014_004}_{model}_{protocol}.csv`.
MSCA-Net final also writes `*_preds.csv` (per-trial `y_true` / `y_pred`) for kappa
and confusion matrices. Checkpoints from the interpretability script are
`results/ckpt_*.pt` (gitignored).

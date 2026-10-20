# MSCA-Net

Lightweight **cropped-training** recipe for compact motor-imagery EEG
decoders, plus classical and deep baselines, on BCI Competition IV
datasets **2a** and **2b**. The backbone (MSCA-Net) is a compact CNN used to
study the training method; it is not a claim of a new state-of-the-art
architecture.

This repository accompanies the paper draft in [`paper/main.tex`](paper/main.tex)
([PDF](paper/MSCA-Net.pdf)).
Clone: <https://github.com/ziyuan-lu/MSCA-Net>.
The experiments are meant to be reproduced from a clean checkout: download the
public datasets with MOABB, then run the scripts.

## Why this method

Cropped training is the main ingredient. MSCA-Net stays under ~10k parameters
and is only the compact backbone used to study that recipe:

1. **Multi-scale temporal convolution** (64 / 128 / 256 ms kernels) for mu, beta, and slower ERD envelopes
2. **Efficient channel attention (ECA)** — 5 extra parameters, not a dense SE bottleneck
3. **Cropped training** with test-time crop aggregation and a small multi-seed ensemble

## Setup

Python 3.10+ recommended. A CUDA GPU is optional but much faster for the CNN/SNN scripts.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**Windows path note.** MOABB sanitizes `:` in paths, which breaks drive letters.
All scripts `chdir` to the repo root and store data under the *relative* folder
`data/mne_data/` (gitignored). Always run commands from the repository root.

## Data

```bash
python scripts/download_bnci2014_001.py   # BCI IV 2a (22 ch, 4-class)
python scripts/download_bnci2014_004.py   # BCI IV 2b (3 ch, 2-class)
```

Details: [`data/README.md`](data/README.md).

## Reproduce the experiments

Preview every command without running it:

```bash
python scripts/run_tier1.py --dry-run
```

Full suite (hours on a GPU; a day on CPU):

```bash
python scripts/run_tier1.py
```

Or one stage at a time:

| Stage | What it does |
|---|---|
| `download` | Fetch BCI IV 2b |
| `baselines_2a_within` | CSP, FBCSP, EEGNet, ShallowConvNet on 2a (within-session) |
| `baselines_2a_cross` | Same models, contest cross-session split |
| `baselines_2b` | All of the above on 2b |
| `mscanet` | MSCA-Net final (cropped + ensemble) on 2a/2b, both protocols |
| `recipe_baselines` | EEGNet and ShallowConvNet trained with the exact MSCA-Net recipe (`--model eegnet\|shallow`), plus a no-crop control on 2a |
| `classical_recipe` | CSP+LDA and FBCSP trained with the MSCA-Net recipe (`--model csp\|fbcsp`: crops, augmented copies, 3-seed ensemble), plus 0–4 s window controls (`--out-suffix _w04`) |
| `cross_subject` | Leave-one-subject-out (train on 8 subjects, test on the 9th) for CSP+LDA, FBCSP, MSCA-Net, EEGNet-R, ShallowConvNet-R on 2a/2b; deep models use 20 epochs |
| `stroke` | Acute-stroke patients (Liu et al. 2024, 50 patients, MOABB `Liu2024`, downloaded by `scripts/download_liu2024.py`): CSP/FBCSP and deep models, within-patient and leave-one-patient-out; summarised by `scripts/analyze_stroke.py` |
| `ablation` | `no_eca` / `single_scale` / `no_augment` / `no_crop` (2a within-session; `full` already comes from `mscanet`) |
| `interpretability` | Temporal-kernel FFT + spatial topomaps (subjects 1, 3, 8) |
| `analyze` | Wilcoxon, kappa, confusion matrices → `results/summary_stats.md` |

The protocol figure in the paper is drawn from those tables with
`python scripts/plot_protocol_bars.py`.

Probability-level ensembles (outside the stages): re-run the five recipe models
with `train_mscanet_final.py ... --probs-dir prob` (writes the trial posteriors
`p0..` to `results/prob/`) and then `python scripts/ensemble_analysis.py`
(→ `results/ensemble_summary.md`).

Individual examples:

```bash
python scripts/baseline_csp_lda.py --dataset 2a --protocol within_session
python scripts/train_mscanet_final.py --dataset 2a --protocol within_session
python scripts/train_mscanet_final.py --variant no_eca
python scripts/viz_interpretability.py --subject 1
python scripts/analyze_results.py --target MSCANet-final-full
```

Evaluation protocols:

- **within-session** — stratified 5-fold CV inside each session
- **cross-session** — train on `*train` sessions, test on `*test` sessions
  (original contest split, **not** MOABB leave-one-session-out)
- **cross-subject** — leave-one-subject-out: train on all sessions of the
  other 8 subjects, test on all sessions of the held-out one. Each subject is
  z-scored with its own (label-free) channel statistics.

## Repository layout

```
scripts/     training, baselines, plots, stats
paper/       LaTeX manuscript + BibTeX
data/        downloaded EEG (gitignored) + README
results/     CSV scores, figures, statistical summary
```

Script-by-script notes: [`scripts/README.md`](scripts/README.md).

## Citation

Draft — replace with the published entry when available:

```bibtex
@article{ren2026mscanet,
  author  = {Ren, Fang},
  title   = {Cropped Training of Compact Convolutional Decoders
             for Motor Imagery EEG Classification},
  year    = {2026},
  note    = {Code: https://github.com/ziyuan-lu/MSCA-Net}
}
```

## License

Code is released under the [MIT License](LICENSE). The BCI Competition IV
datasets are redistributed by BNCI Horizon 2020 / MOABB under their own terms;
this repository does not include the raw recordings.

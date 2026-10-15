# Results

CSV scores, Markdown summaries, and figures produced by the training /
analysis scripts. Raw EEG is **not** stored here (see `data/`).

## Tracked vs generated

| Keep in git | Gitignored |
|---|---|
| `*.csv` accuracy tables from completed runs | `*.pt` model checkpoints |
| `summary_stats.md` | `snn_train_log.txt` |
| this README | `viz/*.png` (regenerate with the viz scripts) |

## File naming

```
bnci2014_001_csp_lda_within_session.csv
bnci2014_004_mscanet_final_full_cross_session.csv
bnci2014_001_mscanet_final_full_within_session_preds.csv
```

`bnci2014_001` = BCI IV 2a, `bnci2014_004` = BCI IV 2b.

`*_eegnet_final_*` and `*_shallow_final_*` are EEGNet / ShallowConvNet trained
with the MSCA-Net recipe (the `-R` rows in the paper). The plain `*_eegnet_*`
and `*_shallow_*` files use the default protocol (0.5-3.5 s window, 120 epochs,
no crops).

**Metric note.** 2-class CSP+LDA within-session scores are accuracy. MOABB's
own default for 2-class paradigms is ROC-AUC; `common.AccuracyMotorImagery`
overrides it. An earlier version of
`bnci2014_004_csp_lda_within_session.csv` held AUC (79.2% mean) rather than
accuracy (74.0%).

After new runs:

```bash
python scripts/analyze_results.py --target MSCANet-final-full
```

writes `summary_per_subject.csv` and `summary_stats.md`, split by dataset
and protocol so 4-class and 2-class numbers are never mixed.

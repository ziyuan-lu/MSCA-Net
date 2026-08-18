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

After new runs:

```bash
python scripts/analyze_results.py --target MSCANet-final-full
```

writes `summary_per_subject.csv` and `summary_stats.md`, split by dataset
and protocol so 4-class and 2-class numbers are never mixed.

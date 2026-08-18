# BCI datasets (do not commit large binaries)

Local copies live under `data/mne_data/` (gitignored).

## BCI Competition IV — Dataset 2a

- MOABB name: `BNCI2014_001`
- 9 subjects, 2 sessions (train `T` / eval `E`)
- 22 EEG channels (+ 3 EOG), 250 Hz
- 4 classes: left hand, right hand, feet, tongue

```bash
python scripts/download_bnci2014_001.py
python scripts/download_bnci2014_001.py --subjects 1 2 3   # subset
```

## BCI Competition IV — Dataset 2b

- MOABB name: `BNCI2014_004`
- 9 subjects, 5 sessions (3 train + 2 eval)
- 3 bipolar EEG channels (C3, Cz, C4), 250 Hz
- 2 classes: left hand, right hand

```bash
python scripts/download_bnci2014_004.py
```

## Notes

On Windows, MOABB breaks absolute paths that contain `:` (drive letters).
This project therefore stores data under the relative folder `data/mne_data`
and scripts always `chdir` to the repo root before loading.

To run the full Tier-1 experimental suite (after downloading):

```bash
python scripts/run_tier1.py --dry-run    # preview commands
python scripts/run_tier1.py              # run everything (hours)
```

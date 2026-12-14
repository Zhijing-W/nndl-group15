# Graded leaderboard submissions

Frozen copies of exactly what was uploaded, team `Group 15`. Regenerating with the current code
can differ (priors and options changed between attempts), so cite these files.

| File | Model name on the leaderboard | Super overall / seen / unseen | Sub overall / seen / unseen | Decoded novel rates |
| --- | --- | --- | --- | --- |
| `attempt1.csv` | M3-WordNet-meanmatch | 88.10 / 92.84 / 76.08 | 86.55 / 59.07 / 93.97 | 26.5% / 82.2% |
| `attempt2.csv` | M3-WordNet-ratematch | 87.60 / 91.25 / 78.35 | 85.57 / 64.70 / 91.21 | 28.28% / 78.74% |
| `attempt3.csv` | M2-H14-vocab-ratematch | 99.60 / 99.60 / 99.59 | 88.86 / 70.34 / 93.85 | 28.27% / 80.00% |
| `attempt4.csv` | M2-H14-vocab-cnxknn-crowd | 99.60 / 99.60 / 99.59 | 91.25 / 75.98 / 95.38 | 28.27% / 80.01% |

`test_pred_m3_mean_match.csv` is the original copy of attempt 1. It was built with the priors in
force at the time, 0.28 / 0.79:

```bash
.venv/bin/python hierarchy.py --data Released_Data_NNDL_2025 --feats feats_c1 \
    --splits splits.json --out runs/submitted --models m1 m2 m3 --sup-prior 0.28 --sub-prior 0.79
```

Attempts 2–4 are reproduced by the commands in the top-level README. Attempt 5 was not used.

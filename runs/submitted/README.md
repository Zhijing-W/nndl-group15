# Leaderboard attempt 1 (2026-12-11)

Team `Group 15`, model `M3-WordNet-meanmatch`. Graded result:

| | Overall | Seen | Unseen |
| --- | ---: | ---: | ---: |
| Superclass | 88.10% | 92.84% | 76.08% |
| Subclass | 86.55% | 59.07% | 93.97% |

The file sent was `test_pred_m3_mean_match.csv` in this directory.

**Rebuild it with the priors that were in force at the time**, 0.28 / 0.79, not the
0.2828 / 0.7874 that this very submission went on to measure:

```bash
.venv/bin/python hierarchy.py --data Released_Data_NNDL_2025 --feats feats_c1 \
    --splits splits.json --out runs/submitted --models m1 m2 m3 \
    --sup-prior 0.28 --sub-prior 0.79
```

`mean_match` aligns the mean novel probability with `TEST_PRIOR` at export time, so running
the current defaults gives a slightly different file (26.8% rather than 26.5% predicted novel
superclasses). `runs/hierarchy/` now holds that newer version. This directory is frozen so the
graded numbers above stay attached to the exact predictions that earned them.

Four graded attempts remain. Submissions close December 18; the report is due December 14, so
anything that appears in the report has to be submitted by the 14th.

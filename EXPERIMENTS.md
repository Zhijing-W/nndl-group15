# Experiments

Group 15 · COMS 4776 · *Where to Say "Novel" in a Label Hierarchy*

## Read this first

This file is chronological: each section was written when its experiment ran, and later sections
sometimes overturn earlier ones. This page is the map. [WORKLOG.md](WORKLOG.md) has the reasoning
behind every change and who did what; [README.md](README.md) has the commands.

### Final results (leaderboard, accuracy %)

| | Super overall | Super seen | Super unseen | Sub overall | Sub seen | Sub unseen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Course CLIP baseline | 80.42 | 99.14 | 32.91 | 13.10 | 60.75 | 0.24 |
| Attempt 1 — B/32, M3 tree, fitted novel logits | 88.10 | 92.84 | 76.08 | 86.55 | 59.07 | 93.97 |
| Attempt 2 — same model, rate set to the prior | 87.60 | 91.25 | 78.35 | 85.57 | 64.70 | 91.21 |
| Attempt 3 — ViT-H/14, vocabulary root, M2 + vocabulary blend | 99.60 | 99.60 | 99.59 | 88.86 | 70.34 | 93.85 |
| **Attempt 4 — + image evidence (kNN, crowd) on ConvNeXt-22k features, prompt-matched bank** | **99.60** | **99.60** | **99.59** | **91.25** | **75.98** | **95.38** |

Attempt 4 is final; the fifth attempt was left unused because the rate is already at its optimum
(section 18). Test novel shares, measured from the leaderboard: 28.28% (superclass), 78.74% (subclass).

### Final pipeline (attempt 4)

Everything is frozen; nothing is fine-tuned.

1. **Superclass** — open-vocabulary decoding with ViT-H/14 (DFN-5B) over the 398 ImageNet animal
   classes: the mass falling in the bird, dog or reptile+amphibian range gives that superclass, the
   rest is "novel" (sections 13–14).
2. **Subclass naming** — M2 tree of text-initialized cosine heads on H/14 features (section 11,
   equation 3 of the proposal).
3. **Subclass novelty** — the log-odds of (a) the tree's fitted novel logit and (b) the vocabulary's
   share of mass on ImageNet classes we lack, averaged (section 13), with (c) closeness to the
   nearest training images and (d) the image's crowd among unlabeled test images, both on
   ConvNeXt-Large ImageNet-22k features (sections 15, 17).
4. **Decision** — valid-pair decoding at decoded novel rates of 28.27% and 80.01% (sections 10c, 18).

### Findings for the report, with where to find them

*General* = would carry over to another open-set hierarchy; *benchmark* = relies on how this dataset
was built. Keep the two apart in the report.

| # | Finding | Sections, figures | Tag |
| --- | --- | --- | --- |
| 1 | A novelty threshold fitted with K known classes is too low with more: a novel image's best known score rises with K, a seen image's does not | 3–4, Fig. 1–3 | General |
| 2 | The novelty rule's form barely moves the ranking (MSP and the fitted logit rank identically at K=2; the fitted logit *is* the energy score); calibration is what differs | 5 | General |
| 3 | One graded submission inverts `overall = (1−p)·seen + p·unseen` to the true novel shares | 10b | Benchmark |
| 4 | Accuracy is maximised where the marginal image is 50/50 novel, not at the prior; an imperfect ranker moves the optimum toward the majority class — confirmed in both directions by attempts 1–2 | 10e, Fig. 6, 18 | General |
| 5 | Semantic grouping helps exactly where it is applied (reptile +0.112 AUROC, bird/dog ±0.0004 as controls), and only if it agrees with the feature space (WordNet for reptile, visual clusters for dog) | 10d, 10g, Fig. 5 | General |
| 6 | One held-out split is not enough to rank trees; choices made on it must be re-tested on others (M6 and an early B/16 claim failed this) | 12b | General |
| 7 | The 87 classes are ImageNet-1k classes; open-vocabulary decoding turns the open-set superclass problem into a closed-set one (88.1% → 99.6%), rejecting fish the trained root called reptile | 13–14, Fig. 7–8 | Partly benchmark |
| 8 | A frontier backbone matters most (+8.2 points offline), and once features are strong the grouping that helped weak features hurts (+1.28 → +0.93 → −1.04) | 14 | General |
| 9 | Two novelty scores that fail differently (tree, vocabulary) beat either alone (+4.1 to +10 points) | 13, 14 | General |
| 10 | Near-twin species are separated by image-to-image evidence, not by names or a 22k classifier head (kNN, crowd, ConvNeXt features help; WordNet names −3.1, 22k head −0.8 to −2.0) | 15–17, Fig. 9, 10, 12 | Mixed |
| 11 | Restoring the 64×64 JPEG inputs (de-compression, super-resolution) hurts, monotonically | 16, Fig. 11 | General |

### Superseded material

Kept for the record, but do not cite as current: the submission plans in 10.2, 10c ("Attempt 2"
is right, the later plans are not), 11 ("Test candidate") and 12b; M6 as best tree (10g, retired in
12b); "grouping becomes harmful" on B/16 (true only at H/14). [WORKLOG.md](WORKLOG.md) section 4
lists every correction.

---

Sections 1–10 record the phase-1 results, including the MSP control and mistake severity. Later
sections follow the experiments in the order they ran.

## 1. Setup

| Setting | Value |
| --- | --- |
| Backbone | Frozen CLIP ViT-B/32 (OpenAI weights), cached once in `feats_c1/` |
| Training | 6,288 images at 64×64, with 29 subclasses in each of three superclasses |
| Test | 11,180 images, `0.jpg`–`11179.jpg` |
| Splits | Four held-out subclasses per superclass, including a snake and a lizard. Three seeds sample 20% of the remaining images and provide leave-one-superclass-out (LOSO) folds. |
| Estimated test novelty | 28% superclass and 79% subclass, inferred from the published baseline accuracy breakdown |

The course baseline uses the same backbone. Its superclass CE of 1.36 and subclass CE of 4.44 are close to the values for uniform probabilities (ln 4 = 1.386, ln 88 = 4.478).

### Novelty rules

Phase 1 fits both rules on the same data with cross-entropy reweighted to the same image-level test prior.

| Rule | Decision | Parameters |
| --- | --- | --- |
| `bias` (proposal Eq. 1) | Append a fixed novel logit and softmax over all labels | Temperature τ and novel bias b |
| `msp` (Hendrycks and Gimpel, 2017) | Softmax over known labels and map the maximum probability m to a known-label probability with sigmoid(a·m + c) | τ, a, c |

The logistic mapping gives MSP full probability outputs for cross-entropy.

## 2. M1 reference results

Three-seed mean ± population standard deviation for the scikit-learn linear probe. Estimated metrics reweight offline seen and novel components to the expected test mix.

| Metric | Course baseline | Zero-shot + bias | Linear + bias | Linear + MSP |
| --- | --- | --- | --- | --- |
| Estimated superclass accuracy | 0.8042 | 0.9721 ± .0015 | 0.9558 ± .0044 | 0.8884 ± .0047 |
| Estimated superclass CE | 1.36 | 0.0888 ± .0055 | 0.0979 ± .0072 | 0.3685 ± .0138 |
| Estimated subclass accuracy | 0.1310 | 0.8043 ± .0021 | 0.8630 ± .0051 | 0.8483 ± .0043 |
| Estimated subclass CE | 4.44 | 0.6784 ± .0020 | 0.3652 ± .0075 | 0.4130 ± .0092 |
| Seen superclass accuracy | 0.9914 | 0.9851 | 0.9927 | 0.9247 |
| Novel superclass accuracy (LOSO) | 0.3291 | 0.9384 | 0.8608 | 0.7950 |
| Seen subclass accuracy | 0.6075 | 0.1471 | 0.5333 | 0.5030 |
| Subclass novelty AUROC | — | 0.7244 | 0.8858 | 0.8650 |

The reweighted subclass estimate uses held-out subclasses of known superclasses as its novel examples. On the actual test set, that category also includes novel superclasses. The assumed 79% novel share makes overall subclass accuracy especially sensitive to rejection.

Linear with bias gets 0.533 seen subclass accuracy and a 0.456 false-novel rate on the proxy split. The zero-shot head gets 0.147 seen accuracy with novelty enabled and 0.703 in closed-set forced choice. The difference measures the impact of the reject decision on seen predictions.

## 3. Transferring the fitted novel bias

### 3.1 Test prediction rates

| Rule | Test images predicted as novel superclass | Estimated test prior |
| --- | --- | --- |
| Linear + bias | 3.7% | 28% |
| Linear + MSP | 25.7% | 28% |
| Zero-shot + bias | 19.6% | 28% |
| Zero-shot + MSP | 29.9% | 28% |

The phase-1 linear bias had lower offline superclass CE (0.098 versus 0.369), while its test prediction rate was farther from the estimated prior. Section 5.1 compares rankings and Section 4 measures the effect of shifting the bias.

### 3.2 Effect of candidate count

LOSO leaves two known superclasses during calibration. The test head has three. For the bias rule, an image takes a known label when its highest known-class logit after temperature scaling exceeds b. The correct class often keeps the maximum stable for seen images. Novel images have more opportunities to score highly by chance when the candidate count K increases.

Zero-shot logits are per-class cosine similarities, so we can vary K while leaving the scores themselves fixed.

| K | 1 | 2 | 3 | 5 | 12 | 35 | 75 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Novel maximum score | 21.66 | 23.36 | 24.30 | 25.83 | 27.22 | 28.28 | 28.96 |
| Seen maximum score | 30.00 | 30.01 | 30.01 | 30.03 | 30.06 | 30.16 | 30.27 |
| Gap | 8.34 | 6.65 | 5.71 | 4.20 | 2.84 | 1.88 | 1.31 |

From K=2 to K=3 the novel maximum rises by 0.94. Across the sweep it rises by 7.30, while the seen maximum rises by 0.27.

![Candidate count and test rejection rates](figs/fig1_threshold.png)

**Figure 1.** Panel (a) shows the shrinking gap. Panel (b) compares the corresponding test rejection rates against the expected 28% novel-superclass share.

### 3.3 Prior sensitivity

Three observations point to a calibration shift. The zero-shot score gap narrows as K grows. Linear bias underpredicts test novelty relative to the estimated prior. In the prior sweep, fitting bias at p=0.8 yields its lowest estimated superclass CE (0.053), compared with about 0.094 near the expected p=0.28. The MSP minimum lies near p=0.2. A larger fitting prior raises the bias threshold and can compensate for the increase in K.

![Sensitivity to the fitting prior](figs/fig2_prior.png)

**Figure 2.** The horizontal axis gives the novel share assumed during fitting. A higher prior tends to raise seen CE and lower novel CE. The thick green curve weights these terms by the estimated test mix. Symbols mark the minima.

### 3.4 Relative confidence

MSP depends on separation among known-class scores. A confidently recognized dog may have 0.95 known-only softmax probability, while a fish may yield 0.38, 0.34, and 0.28. The comparatively flat distribution can signal novelty under different candidate counts. The empirical transfer behavior depends on the dataset and the known-class score distribution.

## 4. Transductive prior matching

### 4.1 Method

After fitting (τ, b), use bisection on an unlabeled batch to find a shift δ that matches the fraction of level-wise argmax predictions marked novel to the target prior.

```text
P(novel) = exp(b + δ) / (exp(b + δ) + Σ_k exp(z_k / τ))
```

A common shift changes calibration and decisions while preserving the binary novelty ranking at that level. This is a transductive calibration step that uses the test images and estimates of the label prior. Related approaches include prior-shift correction (Saerens et al., 2002) and black-box shift estimation (Lipton et al., 2018).

### 4.2 Controlled proxy experiment

Use the subclass level to simulate a transfer from K_fit to K_apply known classes on labeled course training images. Run `phase1_starter.py kshift`. Raw results are in `runs/m1/kshift.csv`.

| K_fit → K_apply | True novel share | Direct reject share | CE, direct → matched | CE change | Accuracy, direct → matched |
| --- | --- | --- | --- | --- | --- |
| 15 → 35 | 0.755 | 0.406 | 1.088 → 0.372 | −66% | 0.633 → 0.856 |
| 15 → 70 | 0.504 | 0.133 | 1.430 → 0.555 | −61% | 0.589 → 0.795 |
| 35 → 70 | 0.507 | 0.385 | 0.633 → 0.519 | −18% | 0.771 → 0.800 |
| 55 → 70 | 0.505 | 0.515 | 0.531 → 0.533 | <1% increase | 0.797 → 0.795 |
| 35 → 35 (control) | 0.749 | 0.714 | 0.420 → 0.396 | −6% | 0.839 → 0.848 |
| 70 → 70 (control) | 0.505 | 0.587 | 0.530 → 0.519 | −2% | 0.800 → 0.800 |

The larger gains came when applying calibration at a substantially higher K. In this proxy experiment, matching uses the true novel share, so its gains reflect the benefit when the prior is available.

![Controlled prior matching and test rejection rates](figs/fig3_transductive.png)

**Figure 3.** Panel (a) compares direct transfer with prior matching. The two rightmost groups preserve K. Panel (b) shows the shift from 3.7% to 27.1% novel-superclass predictions on the actual test inputs. The exported valid-pair decoder can differ from the per-level argmax used to match the prior.

### 4.3 Unlabeled test behavior

`phase1_starter.py baseline --transductive` writes an additional `*_tr` export.

| Method | Superclass shift | Superclass hard novel rate | Subclass shift | Subclass hard novel rate |
| --- | --- | --- | --- | --- |
| Linear + bias | +7.926 | 3.7% → 27.1% | −0.389 | 82.7% → 80.5% |
| Linear + MSP | +0.536 | 25.7% → 27.2% | −0.357 | 86.8% → 84.0% |
| Zero-shot + bias | +2.104 | 19.6% → 27.8% | −1.595 | 94.9% → 79.4% |
| Zero-shot + MSP | −0.315 | 29.9% → 27.0% | −0.813 | 95.8% → 82.6% |

Linear bias required the largest adjustment at the superclass level. The test labels are unavailable, so these are prediction rates rather than accuracies.

### 4.4 Limitations

Matching depends on the credibility of the inferred priors. Hard rate matching can change accuracy and CE through the operating point, while its novelty AUROC stays fixed. The offline gains can vary when the actual novel distribution differs from the proxy.

### 4.5 Other novelty scores

Subclass novelty AUROC on the same cached features, seed 0.

| Score | Zero-shot | Linear |
| --- | --- | --- |
| Maximum logit | 0.744 | 0.893 |
| Fitted bias / energy | 0.723 | 0.891 |
| MSP | 0.718 | 0.860 |
| 1-nearest-neighbor feature density | 0.755 | 0.755 |

Bias and energy induce the same ranking (Spearman 1.000000) for fixed temperature because the novel probability is monotone in negative logsumexp. The one-neighbor score performed worse than bias for the linear probe. This comparison covers the listed scores on one split.

## 5. MSP control

| Head | Test novelty rank correlation | Overlap among each rule's most-novel 28% |
| --- | --- | --- |
| Zero-shot | +0.69 | 73.5% |
| Linear | +0.98 | 94.0% |

### 5.1 Ranking versus calibration

| Level | Spearman correlation of novel probability | Novelty AUROC |
| --- | --- | --- |
| Superclass, LOSO (K=2) | 1.000000 | Both 0.9932 ± 0.0038 |
| Superclass, test (K=3) | 0.9966 | — |
| Subclass (K=75) | 0.8981 | Bias 0.891, MSP 0.860 |

The scikit-learn head's binary logits are symmetric, `[-d/2, +d/2]`. Both logsumexp and maximum softmax probability are monotone in |d|, so their induced novelty rankings agree. The probabilities still differ. On one example, bias and MSP give novelty probabilities 0.9767 and 0.9963.

### 5.2 Decision placement

![Flat, two-level, semantic, and shuffled hierarchies](figs/fig4_hierarchies.png)

**Figure 4.** M1 has independent superclass and subclass heads. M2 has a root reject option and a local subclass reject option inside each known superclass. M3 adds intermediate snake and lizard branches. The shuffled control preserves hierarchy structure and group sizes while changing membership. The controlled hierarchy run applies the fitted bias to every model.

## 6. Mistake severity

The phase-1 severity calculation forces a known subclass on seen examples and measures how far each wrong answer is from the true label on the shared two-level tree. The false-novel metric captures rejection of seen examples separately. Joint decoding can lock the subclass inside the selected superclass, so severity uses the marginal probabilities.

| Head | Closed-set accuracy | Severity | Cross-superclass mistakes | False-novel rate |
| --- | --- | --- | --- | --- |
| Zero-shot | 0.7032 | 1.0065 | 0.65% | 0.813 |
| Linear | 0.9391 | 1.0054 | 0.54% | 0.456 |

Both novelty rules produced the same closed-set severity for each flat head. Independent superclass/subclass argmax labels were inconsistent on about 0.0–0.2% of images. A shared three-level tree adds sensitivity to whether mistakes stay within the snake or lizard groups.

**Report `sub_hdist`, not `sub_severity`, when comparing models.** Severity averages over mistakes only, so a model that makes more of them can post a lower severity when its extra mistakes are near ones. On the three-level tree that inverts the ranking: the shuffled control reads best at 1.7415 against M3's 1.8215 while being worse on closed-set accuracy, AUROC and estimated CE. `sub_hdist` averages the same distance over every seen image and scores a correct answer as zero; it orders the models exactly as estimated CE does.

## 7. Data checks

- The 11,180 actual test files take precedence over the legacy example's 12,377 rows.
- Train and test files are 64×64 RGB JPEGs without EXIF and have similar file-size distributions and sampled visual style. The inspection suggests both sets are generated. It does not establish identical feature distributions.
- Reptile contains amphibians and triceratops in addition to reptiles. The linear bias probe predicted reptile on 39.5% of test images versus 24.2% for the zero-shot probe. Label availability limits attribution of this difference to false accepts.

## 8. Figures

Figures 1–6 are regenerated by `.venv/bin/python make_figs.py` (PNG and vector PDF). Figures 7–12
are image montages produced during the experiments and saved as PNG.

| File | Figure | Section | Contents |
| --- | --- | --- | --- |
| `fig1_threshold` | 1 | 3.2 | Score separation as K changes, and test rejection rates |
| `fig2_prior` | 2 | 3.3 | Prior sensitivity and estimated CE minima |
| `fig3_transductive` | 3 | 4.2 | Controlled K shift and the effect of shifting the bias |
| `fig4_hierarchies` | 4 | 5 | M1, M2, M3 and the shuffled control |
| `fig5_per_superclass` | 5 | 10d | Grouping effect localised to reptile, bird and dog as controls |
| `fig6_rate_sweep` | 6 | 10d | Accuracy against the forced novel-subclass rate |
| `fig7a_vocab_only_novel`, `fig7b_trained_only_novel` | 7 | 13 | Test images the vocabulary and trained roots disagree on |
| `fig8_h14_vs_attempt1` | 8 | 14 | Superclass labels changed by the H/14 vocabulary root |
| `fig9_attempt4_swaps` | 9 | 15 | Subclass labels changed by kNN and the prompt-matched bank |
| `fig10_crowd_swaps` | 10 | 15 | Subclass labels changed by the crowd signal |
| `fig11_sr_variants` | 11 | 16 | Bicubic against three super-resolution models |
| `fig12_convnext_swaps` | 12 | 17 | Subclass labels changed by ConvNeXt-22k image evidence |

## 9. Reproduction

Use the commands in [README.md](README.md). The B/32 cache and the splits are committed; the H/14,
B/16 and ConvNeXt caches are not (tens of MB each) and are regenerated by the extraction commands
there. The four graded submissions are frozen in `runs/submitted/attempt{1,2,3,4}.csv`, with their
scores and model names in `runs/submitted/README.md`.
The held-out sets used throughout are `splits.json` and `runs/combo/splits/h10{1,2,3}.json`.

## 10. Submission budget

> The plan below was written before any submission and was superseded by what the leaderboard
> showed; the actual attempts are in the table at the top of this file.

### 10.1 Phase-1 candidate

The phase-1 plan selected linear + bias + hard prior matching (`linear_tr`). In the controlled transfer, matching helped most when K increased sharply. On the unlabeled test inputs, the matched linear bias and MSP hard superclass labels agreed 98.2% of the time. Linear bias led MSP on subclass novelty AUROC and led zero-shot bias on estimated subclass CE (0.365 vs. 0.678) and closed-set accuracy (0.939 vs. 0.703).

### 10.2 Attempt allocation

| Attempt | Candidate | Purpose |
| --- | --- | --- |
| 1 | Phase-1 linear matched M1 | Establish an anchor and estimate novelty priors if the breakdown is shown |
| 2–4 | Model selected using the completed hierarchy runs | Evaluate the strongest candidates |
| 5 | Reserve | Address what the initial results reveal |

### 10.3 Recovering the novelty prior

If overall, seen, and novel accuracy use the same test partition, then

```text
overall = (1 - p) * seen + p * novel
p = (overall - seen) / (novel - seen)
```

Apply the equation separately at each label level. Rounded leaderboard numbers give an approximate prior. The estimate becomes unstable when seen and novel accuracy are close. Update the offline weighting and calibration targets using the separately inferred rates.

## 10b. Leaderboard attempt 1: the priors, measured

Submitted 2026-12-11, `test_pred_m3_mean_match.csv`, as `M3-WordNet-meanmatch`.

| | Overall | Seen | Unseen |
| --- | ---: | ---: | ---: |
| Superclass | 88.10% | 92.84% | 76.08% |
| Subclass | 86.55% | 59.07% | 93.97% |
| *Course CLIP baseline, superclass* | 80.42% | 99.14% | 32.91% |
| *Course CLIP baseline, subclass* | 13.10% | 60.75% | 0.24% |

### The novel shares are now measured, not assumed

`overall = (1 - p) * seen + p * unseen` holds for any submission, so the reported triple inverts it:

| | Measured from attempt 1 | Inferred from the baseline row | Feature-space mixture estimate |
| --- | ---: | ---: | ---: |
| Novel superclass share | **0.2828** | 0.2827 | ~0.49 |
| Novel subclass share | **0.7874** | 0.7875 | — |

The first two agree to three decimals. That settles two open questions at once: the reverse-engineered priors were right, and the baseline row was scored on this same 11,180-image test release, not the legacy 12,377-row one. The feature-space estimate of ~0.49 was wrong, biased upward because the held-out subclasses used as its reference are poor stand-ins for real novel classes. `TEST_PRIOR` now carries the measured values.

### Where the offline estimates were wrong, and in which direction

| | Offline estimate | Measured | |
| --- | ---: | ---: | --- |
| Superclass seen | 99.27% | 92.84% | over by 6.4 |
| Superclass unseen (LOSO proxy) | 86.08% | 76.08% | over by 10.0 |
| Subclass seen | 78.29% | 59.07% | **over by 19.2** |
| Subclass unseen | 82.11% | 93.97% | **under by 11.9** |

The two large errors point in opposite directions and have the same cause. Our simulated novel subclasses are 12 held-out breeds inside known superclasses, which are hard to reject: a beagle still looks like a dog. The real novel-subclass pool is easier, because 0.2828 / 0.7874 = 36% of it comes from novel superclasses, where a fish is obviously none of the 87. So the proxy understated novel-subclass accuracy. At the same time the calibration over-rejected — we predicted 82.2% novel subclasses against a true 78.7% — and seen accuracy paid for it.

Both errors are actionable at the same place: the predicted rates should be set to the measured 0.2828 and 0.7874. At the superclass level we under-rejected (26.5% predicted against 28.28% true), which costs unseen accuracy; at the subclass level we over-rejected, which costs seen accuracy.

### Against the baseline

Overall accuracy is 88.10% against 80.42% at the superclass level and 86.55% against 13.10% at the subclass level. The gain is concentrated exactly where the project aimed it: unseen superclass accuracy 76.08% against 32.91%, unseen subclass accuracy 93.97% against 0.24%. Seen accuracy is slightly below the baseline at both levels, 92.84% against 99.14% and 59.07% against 60.75%, which is the rejection trade-off the calibration makes deliberately.

### What this changes

The leaderboard scores accuracy only: six figures, overall / seen / unseen at each level. There is no cross-entropy and no channel for probabilities (the site's JS bundle contains no occurrence of `entropy`, `logloss`, `probability` or `.npy`). Model selection in sections 10 and 11 was argued on estimated CE, which is not scored. Those comparisons need redoing on accuracy, at a matched predicted novel rate so that the comparison is between models rather than between operating points. Four graded submissions remain.

## 10c. Setting the two knobs to the measured rates

The leaderboard scores accuracy, and accuracy is decided by hard labels, so the quantity to
align is the share of images `decode()` actually calls novel -- not the mean novel probability,
which is what a cross-entropy metric would want. The two are not the same: aligning the mean to
0.28 left only 26.77% of images decoded as novel. `match_rate` binary-searches the shift on
`decode()` itself, and `rate_match` is now a fourth scored calibration.

| | Novel superclass | Novel subclass |
| --- | ---: | ---: |
| **Measured truth** | **28.28%** | **78.74%** |
| Attempt 1, `m3_mean_match` | 26.77% (under-rejects) | 82.07% (over-rejects) |
| `m3_rate_match` | **28.28%** | **78.74%** |

Both knobs were off, in opposite directions, which matches the two large errors in the attempt-1
post-mortem: under-rejecting at the superclass level costs unseen accuracy (76.08%), and
over-rejecting at the subclass level costs seen accuracy (59.07%).

### M1's apparent accuracy win was an operating-point artifact

Section 11 selected on estimated CE, which is not scored. Re-ranking on accuracy under `prior`
appeared to put M1 first -- but under `prior` each model rejects at its own rate, and with 78.74%
of the weight on novel images the model that rejects most is flattered. M1 rejects hardest
(seen subclass accuracy 0.5570 against M3's 0.6782). Under `rate_match` every model is held at the
same decoded rate, so the comparison is between models:

| Estimated subclass accuracy | `prior` (rates differ) | `rate_match` (rates matched) |
| --- | ---: | ---: |
| Equal M2/M3 blend | 0.8670 | **0.8038 ± 0.0142** |
| M3 | 0.8572 | **0.8008 ± 0.0126** |
| M2 | 0.8600 | 0.7781 ± 0.0177 |
| M1 | **0.8675** | 0.7706 ± 0.0073 |
| M3 shuffled | 0.8449 | 0.7674 ± 0.0148 |

M1 falls from first to fourth once the rates are matched. The matched ranking agrees with the CE
ranking, and the paired per-seed differences carry the same verdicts as section 11:

| Difference in estimated subclass accuracy | seed 0 | seed 1 | seed 2 | Mean | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| M2 − M1 | +0.0078 | **−0.0066** | +0.0211 | +0.0075 | sign flips. **Not a result.** |
| M3 − M2 | +0.0201 | +0.0300 | +0.0181 | +0.0227 | consistent, above the spread |
| M3 − M3 shuffled | +0.0277 | +0.0373 | +0.0351 | +0.0334 | consistent and largest |
| Blend − M3 | +0.0027 | +0.0011 | +0.0052 | +0.0030 | consistent, far below the spread |

So the conclusion survives the change of metric and of operating point: **depth alone does not
reliably help, the semantics of the grouping do.**

### Attempt 2

`runs/hierarchy/test_pred_m3_rate_match.csv`. It is the same model as attempt 1 with only the
calibration changed, so the difference between the two graded results isolates the effect of
matching the decoded rate on real test data. Three attempts remain after it.

## 10d. Where the effect actually is, and where the optimum actually is

### The grouping only touches reptile, and so does the effect

M3 adds WordNet groups inside reptile and nowhere else: bird and dog keep 29 flat leaves in both
the semantic tree and the shuffled control. They are not filler, they are **controls**, and the
aggregate +0.0334 buries them.

![Per-superclass effect of the grouping](figs/fig5_per_superclass.png)

> **Figure 5** Novelty AUROC per superclass, three seeds, at the matched decoded rate.
> (a) M2, M3 and the shuffled control. (b) M3 minus shuffled.

| Novelty AUROC | bird | dog | reptile |
| --- | ---: | ---: | ---: |
| M2, no groups | 0.9695 | 0.8884 | 0.7677 |
| M3, WordNet groups | 0.9698 | 0.8895 | **0.8258** |
| M3 shuffled | 0.9701 | 0.8892 | **0.7140** |
| **M3 − shuffled** | **−0.0004** | **+0.0003** | **+0.1118** |

The two superclasses the manipulation does not reach move by 0.0004 and 0.0003. The one it does
reach moves by 0.1118, roughly 280 times as much. Closed-set accuracy behaves the same way:
0.9200 against 0.8755 in reptile, identical in bird and dog. This upgrades the claim from a
correlation observed in an average to a manipulation with two internal controls, and it is a far
stronger statement of the project's thesis than the aggregate number.

It also explains *why* reptile is where grouping pays. Reptile has by far the worst novelty AUROC
of the three (0.77 against 0.97 and 0.89), because the class mixes snakes, lizards, turtles,
crocodilians, amphibians and a triceratops. A heterogeneous parent makes "none of my children"
a vague question; splitting it into snakes and lizards makes it a sharp one.

### Forcing the rate end to end

Everything above rests on the claim that setting the decoded novel rate to the batch's true novel
share is near the accuracy optimum. `hierarchy.py --rate-sweep` measures it instead of asserting
it: the rate is forced from 0.05 to 0.95 and the cost recorded at each setting.

![Accuracy against the forced novel-subclass rate](figs/fig6_rate_sweep.png)

> **Figure 6** M3, three seeds. (a) Accuracy on validation's own composition. (b) The same runs
> reweighted to the measured test prior. Stars mark the optima; dotted lines mark the true shares.

**Where the test is clean, the claim holds.** On validation's own composition the overall accuracy
peaks at a forced rate of 0.50 against a true share of 0.4715 — one grid step away — and the curve
is flat there: 0.7971 at 0.45 against 0.8006 at the peak, a difference of 0.0035. Being a few
points wrong about the prior costs almost nothing.

**Reweighting is not the same as having that mix.** Reweighted to the test prior the optimum moves
to 0.70, below 0.7874, because the novel side saturates: between 0.70 and 0.80 novel accuracy rises
only 0.027 while seen accuracy falls 0.16. But this reweighting changes the *weights* of the two
groups without changing their *difficulty*, and validation's novel pool is entirely hidden breeds
inside known superclasses, while the real one is 36% novel superclasses. So panel (b) is not a
clean estimate of the test-time optimum, and we do not treat it as one.

The only clean measurement of the real operating curve is the leaderboard itself. Attempt 1 gives
one point, a forced rate of 82.07% with seen 59.07% and novel 93.97%. Attempt 2 at the measured
78.74% gives a second, which is a further reason to spend it on the same model with only the
calibration changed.

## 10e. Attempt 2: matching the prior is not the accuracy optimum

`m3_rate_match`, the same model as attempt 1 with only the decoded rate changed, from
26.77% / 82.07% to the measured 28.28% / 78.74%.

| | Overall | Seen | Unseen | Novel rate |
| --- | ---: | ---: | ---: | ---: |
| Attempt 1, superclass | 88.10% | 92.84% | 76.08% | 26.77% |
| Attempt 2, superclass | 87.60% | 91.25% | 78.35% | 28.28% |
| | **−0.50** | −1.59 | +2.27 | |
| Attempt 1, subclass | 86.55% | 59.07% | 93.97% | 82.07% |
| Attempt 2, subclass | 85.57% | 64.70% | 91.21% | 78.74% |
| | **−0.98** | **+5.63** | −2.76 | |

The trade-off moved exactly as intended at both levels — rejecting more at the root bought 2.27
points of unseen superclass accuracy, rejecting less at the leaves bought 5.63 points of seen
subclass accuracy — and **overall accuracy fell at both.** The priors invert to 0.2829 and
0.7873, confirming attempt 1 to four decimals.

### Why, and why this is the more interesting result

Matching the predicted rate to the true prior is **not** the accuracy-optimal rule. Accuracy is
maximised where the *marginal* image is equally likely to be novel or not: at a posterior of 0.5,
because including it gains one correct answer if it is novel and loses one if it is not. Those two
rules coincide only for a perfect ranker, where every novel image outranks every seen one and the
posterior falls from 1 to 0 exactly at the prior.

With an imperfect ranker the posterior is smeared, and the optimum moves **toward the majority
class**. Take the degenerate case of a random ranker: the marginal posterior equals the prior
everywhere, so the best policy is to call everything novel if p > 0.5 and nothing novel if
p < 0.5. A real ranker sits between the two extremes.

Our two levels straddle 0.5, so a single pair of submissions tests the rule in both directions:

| | True prior | Optimum should sit | Better attempt | Its rate |
| --- | ---: | --- | --- | --- |
| Superclass | 0.2828 (< 0.5) | **below** the prior | attempt 1 | 26.77%, below |
| Subclass | 0.7874 (> 0.5) | **above** the prior | attempt 1 | 82.07%, above |

Both confirmed. The claim in section 10c — that the rate should be set to the measured prior —
was wrong, and wrong in a way that is now predictable rather than mysterious.

The validation sweep in section 10d had already shown this and we misread it. Reweighting the
objective toward novel moved the optimum from 0.50 up to 0.70, which we compared against the test
prior 0.7874 and called "below the prior". The right comparison was against validation's own
share, 0.4715: the optimum moved **up** from it, exactly as the rule predicts when the objective
favours the novel class.

### What to do with it

The right target is the rate at which the posterior crosses 0.5, which is estimable offline:
`posterior(score) = 1 / (1 + ((1-p)/p) / LR(score))` with the likelihood ratio `LR` taken from
validation's seen and novel score distributions and `p` the measured test prior, so the threshold
is where `LR(score) = (1-p)/p`. Validation's novel pool is not the test's, so this is an estimate,
but we now have two measured points on the real curve to check it against: at the subclass level
overall accuracy rises as the rate rises through 78.74% to 82.07%, and at the superclass level it
rises as the rate falls through 28.28% to 26.77%.

Two graded attempts remain after this.

## 10f. The offline curve cannot pick the rate, so the leaderboard has to

Section 10e said the accuracy-optimal rate is where the posterior crosses 0.5, and suggested
estimating it from validation's score distributions. That estimate is available already -- it is
the reweighted curve of Figure 6(b) -- and checking it against the two graded results shows it
does not work.

| Going from a rate of ~0.79 to ~0.82 at the subclass level | |
| --- | ---: |
| What the validation curve predicts | **−0.0113** |
| What the leaderboard measured | **+0.0098** |

Opposite signs. The reason is the one section 10b already identified, now biting in a second
place: the two novel pools are not the same population.

| Novel-subclass pool | From a novel superclass (easy) | A novel breed inside a known superclass (hard) |
| --- | ---: | ---: |
| Test | 35.9% (= 0.2828 / 0.7874) | 64.1% |
| Validation | **0%** | **100%** |

Every pseudo-novel subclass we constructed is a hidden breed inside a known superclass. On the
real test set more than a third of the novel subclasses are fish and cats, which any threshold
rejects. Validation therefore overstates what extra rejection costs, so its curve turns down too
early. The held-out subclasses remain a good instrument for *comparing models*, which is what
sections 10d and 11 use them for, and a bad one for *choosing an operating point*.

So the operating point has to be read off the real curve, and each submission contributes one
point at each level.

### Attempt 3

| Level | Attempt 2 | Attempt 1 | Attempt 3 | Spacing |
| --- | ---: | ---: | ---: | ---: |
| Novel superclass rate | 28.28% | 26.77% | **25.27%** | 1.51 |
| Overall accuracy | 87.60% | 88.10% | ? | |
| Novel subclass rate | 78.74% | 82.07% | **85.39%** | 3.33 |
| Overall accuracy | 85.57% | 86.55% | ? | |

`runs/attempt3/test_pred_m3_rate_match.csv`, built with `--target-sup 0.2526 --target-sub 0.8540`.
Same model again, so the only thing that moves is the rate. The three rates are equally spaced at
each level by construction, which is the arrangement that estimates curvature best: two points
give a direction, three give a peak. If the quadratic through them has its maximum inside the
range, attempt 4 can go there; if accuracy is still climbing at attempt 3, the direction holds and
there is one attempt left to follow it.

## 10g. Grouping the other two superclasses: M4, M5, M6

The proposal grouped reptile only, so M3 leaves two thirds of the label space flat. Both of the
others have obvious structure -- dog's terrier group alone has 13 of 29 members, more than
reptile's lizards -- so three more trees were built, each with its own shuffled control.

| | Grouping |
| --- | --- |
| M4 | WordNet groups in all three superclasses (bird 6, dog 4, reptile 2) |
| M5 | k-means on the per-subclass image centroids, same group counts, centres fitted on the known subclasses only |
| M6 | per superclass, whichever of the two actually helped |

### Each superclass wants a different criterion

Novelty AUROC against M2, which has no groups at all:

| | bird | dog | reptile |
| --- | ---: | ---: | ---: |
| M3, WordNet in reptile only | +0.0003 | +0.0011 | **+0.0581** |
| M4, WordNet everywhere | −0.0029 | **−0.0757** | +0.0579 |
| M5, k-means everywhere | −0.0031 | **+0.0093** | **−0.0850** |
| **M6, the better of the two per superclass** | −0.0001 | **+0.0096** | **+0.0580** |

Reptile wants WordNet and is actively harmed by k-means; dog is the reverse; bird wants neither.

The reason is visible in what k-means produces for reptile: with two clusters it returns one group
of 9 and one of 20 — terrapin, mud turtle, alligator, hognose snake, Komodo dragon and triceratops
together in the first — and misses the snake-versus-lizard split entirely. That split is both
taxonomic and visual, which is why the WordNet name captures it. Dog is the opposite case: WordNet
groups by breeding history, so a Maltese is a toy dog and a silky terrier is a terrier while the
two are nearly identical at 64×64. Grouping dogs by their names costs 0.0757 of AUROC; grouping
them by how they look gains 0.0093.

So it is not that semantic grouping beats arbitrary grouping, which is what M3 against its shuffle
showed. It is that **the grouping has to agree with the feature space**, and whether a taxonomy
does is a property of the particular superclass, not of taxonomies in general.

### M6

M6 just takes the better criterion in each superclass, and the three effects add:

| Estimated subclass accuracy, matched rate | |
| --- | ---: |
| **M6** | **0.8074 ± 0.0088** |
| Equal M2/M3 blend | 0.8038 ± 0.0142 |
| M3 | 0.8008 ± 0.0126 |
| M4 | 0.7821 ± 0.0111 |
| M2 | 0.7781 ± 0.0177 |
| M5 | 0.7630 ± 0.0123 |

M6 beats M3 on every seed (+0.0078, +0.0111, +0.0008) and its own shuffled control by 0.0406.
It is the best model we have, ahead of the blend, and `runs/attempt3/test_pred_m6_rate_match.csv`
is built at the attempt-3 rates. M3 stays in the comparison because bird and dog are untouched
there, which is what makes them controls in Figure 5.

Selecting the criterion per superclass on validation is a choice made on the same data the models
are compared on, so M6's margin over M3 is optimistic. The per-superclass table above is the
honest evidence; M6 is the model that table implies.

> **Superseded by section 12b.** On the three alternate held-out sets M6 falls below M3
> (72.47% against 73.09% averaged over all four sets, B/32). The per-superclass choice was fitted
> to the shared split's held-out classes and does not transfer. M3 remains the tree to use.

## 11. Controlled hierarchy comparison

The four models use the same frozen features, text-initialized cosine heads, mild anchoring to the initial text prototypes, and fitted novel-logit rule. Every subclass validation image is scored using calibration fitted on the other half of the validation set. Halves are stratified by the original subclass and share the same underlying training split. For root novelty, held-superclass metrics fit calibration on the other LOSO folds and exclude overlapping validation image IDs. Root CE is shared by the matched models, although valid-pair decoding can change superclass accuracy. The class fraction of held-out subclasses is 12/87. Their image fraction on the shared validation split is 47.15%. The pooled LOSO calibration novelty share is 71.45%, reflecting how those folds are constructed.

### Shared three-seed comparison

Each row uses adjustment toward the inferred test priors. Reported accuracy and CE estimates reweight the offline seen and novel components. Subclass novelty metrics use held-out subclasses of known superclasses.

| Model | Estimated subclass CE ↓ | Closed-set accuracy ↑ | Novelty AUROC ↑ | Hierarchical distance ↓ |
| --- | ---: | ---: | ---: | ---: |
| M1, matched cosine head | 0.3709 ± 0.0112 | 0.9369 ± 0.0036 | 0.8757 ± 0.0076 | 0.1143 ± 0.0048 |
| M2 | 0.3569 ± 0.0246 | 0.9422 ± 0.0071 | 0.8930 ± 0.0139 | 0.1050 ± 0.0140 |
| M3 | 0.3409 ± 0.0158 | 0.9435 ± 0.0035 | 0.9082 ± 0.0094 | 0.1031 ± 0.0081 |
| M3 shuffled | 0.4072 ± 0.0221 | 0.9260 ± 0.0048 | 0.8769 ± 0.0131 | 0.1290 ± 0.0097 |
| Equal M2/M3 blend | 0.3357 ± 0.0180 | 0.9441 ± 0.0051 | 0.9057 ± 0.0111 | 0.1018 ± 0.0112 |

Spread is the population standard deviation over the three seeds. Raw-to-adjusted estimated subclass CE falls from 0.4560 to 0.3569 for M2 and from 0.4503 to 0.3409 for M3. The adjustment raises estimated accuracy by favoring accurate novel rejection, at the cost of some seen accuracy. At the superclass level, shared-split estimated CE moves from 0.0458 to 0.0538. The novelty shift works differently at the two levels.

#### Which of these gaps is a result

The seeds share a training split, so the models are paired on every seed and the honest read is the per-seed difference, not the gap between two averages. `hierarchy.py` prints this table.

| Difference in estimated subclass CE | seed 0 | seed 1 | seed 2 | Mean | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| M2 − M1 | −0.0171 | **+0.0088** | −0.0338 | −0.0140 | sign flips; the mean gap is smaller than M2's own spread (0.0246). **Not a result.** |
| M3 − M2 | −0.0077 | −0.0285 | −0.0118 | −0.0160 | same sign, but comparable to the spread |
| M3 − M3 shuffled | −0.0617 | −0.0753 | −0.0620 | −0.0663 | same sign and roughly three times the spread |
| Blend − M3 | −0.0089 | −0.0020 | −0.0047 | −0.0052 | same sign, far below the spread |

Three paired seeds agreeing is weak on its own: under a sign test that happens with probability 0.25. Only the M3 versus shuffled gap is also large relative to the spread, so it is the only comparison this evidence supports on its own terms.

**Adding depth alone does not reliably help; the semantics of the grouping do.** M2 over M1 changes sign across seeds, so the two-level tree cannot be claimed to beat the flat pair of heads here. M3 over its shuffled control holds on every seed at roughly three times the spread, and the shuffled tree is the worst model of the five, below even M1: the same shape, the same depth and the same group sizes, filled with the wrong members, actively hurts. The payoff comes from grouping subclasses that belong together, not from the extra level.

The caveat in the next subsection still applies: across four held-out sets M3 beats the shuffled control on three, so the effect depends on which subclasses are held out.

#### Calibration does not change the ranking

`mean_match` is the operating point the test export ships, so it is scored offline too, targeting the scored batch's own novel share rather than the test prior. Targeting 0.28 on a validation fold that is about 47% novel at the subclass level would measure the gap between two batches rather than the method, and does collapse estimated superclass accuracy to 0.65.

| Estimated subclass CE | empirical | prior | mean_match |
| --- | ---: | ---: | ---: |
| M1 | 0.4954 | 0.3709 | 0.4949 |
| M2 | 0.4560 | 0.3569 | 0.4769 |
| M3 | 0.4503 | 0.3409 | 0.4501 |
| M3 shuffled | 0.5324 | 0.4072 | 0.5207 |
| Equal M2/M3 blend | 0.4340 | 0.3357 | 0.4444 |

The ordering blend < M3 < M2 < M1 < shuffled holds under all three. Selecting a model on the `prior` numbers and submitting the `mean_match` export is therefore safe. The absolute values are not comparable across columns because each targets a different novel share.

### Alternate held-out subclasses and blend

Each alternate set leaves out different subclasses from the shared set, preserves four held-out subclasses per superclass, and keeps the snake/lizard/direct allocation fixed. Each set uses the same three image-split seeds across models. The shuffled control preserves the seen and held-out membership counts for every branch. It uses shuffle seed 15 on the shared split and 101–103 on the corresponding alternate sets.

| Holdout | M1 CE | M2 CE | M3 CE | Shuffled M3 CE | Equal M2/M3 blend CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 0.3709 | 0.3569 | 0.3409 | 0.4072 | 0.3357 |
| 101 | 0.5422 | 0.5166 | 0.4647 | 0.4504 | 0.4678 |
| 102 | 0.4542 | 0.4565 | 0.4519 | 0.4677 | 0.4427 |
| 103 | 0.5211 | 0.4609 | 0.4735 | 0.4878 | 0.4600 |
| Mean of the four sets | 0.4721 | 0.4477 | 0.4327 | 0.4533 | 0.4265 |

M3 has lower estimated subclass CE than the shuffled tree on three of four sets. On the shared split, M3 raises seen subclass accuracy by 6.56 points over the shuffle and lowers estimated subclass CE by 0.0663. The advantage varies with the identity of the held-out classes. The equal-weight blend gives the lowest mean estimated subclass CE and beats M3 on three of the four sets. These are follow-up checks on the same course training release, with overlapping examples across the alternate sets.

Regenerate alternate splits with `phase1_starter.py splits --data "$D" --out <split.json> --held <IDs>`. Run `hierarchy.py --data "$D" --splits <split.json> --shuffle-seed <seed> --validation-only --blend`.

| Alternate set and shuffle seed | Held-out subclass IDs |
| --- | --- |
| 101 | 82 24 60 19 36 37 21 23 44 39 3 72 |
| 102 | 11 51 42 26 18 45 79 7 81 48 72 55 |
| 103 | 16 20 40 6 32 62 22 53 76 66 55 61 |

### Test candidate

Use `m2_m3_mean_match` as the blended candidate for subclass CE. Note that the blend's margin over M3 alone is 0.0052, well below the 0.018 seed spread, so this evidence does not settle the choice between them; the blend is also an ensemble rather than an answer to where novelty should be declared, so the report should carry M1/M2/M3/shuffled as the main comparison and the blend as a follow-up check. It averages two coherent tree outputs, keeps the shared root probabilities, and uses unlabeled test-batch matching to make the average novel probabilities 28% and 79%. The alternative odds correction `m2_m3_prior` predicts approximately 16% novel superclasses on the test inputs, suggesting remaining class-count shift. The offline comparison supports the blend under the odds correction. The mean-matched export is a deployment choice whose labeled test performance still needs measurement.

For a superclass-accuracy experiment, focus on the root head. M2, M3, and their blend share that head. A reasonable next test is to compare a finer-patch frozen ViT-B/16 with ViT-B/32 using the same known-class calibration setup and held-out sets. Preserve the ViT-B/32 comparison for the report.

## 12. Frozen backbone comparison

We tested whether the finer-patch OpenAI CLIP ViT-B/16 features improve M3 over ViT-B/32. The experiment holds the M3 tree, prompts, full-image preprocessing, splits, and fitting and decoding protocol fixed. We independently refit the heads and calibrators on each feature cache. A follow-up keeps B/32 throughout the superclass head and uses B/16 for all subclass decisions, including the semantic branches.

The subclass comparison uses the same decoded novel-rate target on each scored half of the main validation split. It reweights seen and held-out subclass accuracy to the measured test mix of 21.26% and 78.74%. The superclass comparison separately uses root-only LOSO predictions at the same decoded novel-rate target per held-superclass fold. The estimate of overall LOSO accuracy reweights the two strata to 71.72% seen and 28.28% novel. The largest realized differences in reject rates between backbones were 0.034 points at the root and 0.101 points for subclasses. Class-count transfer and the composition of the actual unseen test pool still limit the proxy.

### Shared split, three paired seeds

| M3 features, root / subclass | LOSO seen superclass | LOSO novel superclass | Test-weighted LOSO superclass | Estimated subclass | Seen subclass | Novel subclass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B/32 / B/32 | 97.33% | 98.98% | 97.80% | 80.08% | 79.57% | 80.22% |
| B/16 / B/16 | 94.69% | 97.88% | 95.60% | 81.02% | 80.38% | 81.20% |
| B/32 / B/16 | 97.33% | 98.98% | 97.80% | 81.52% | 80.91% | 81.69% |

Full B/16 lowered both superclass accuracies on all three shared seeds. The mixed tree keeps the B/32 root and preserves every measured superclass result on the four holdout sets. Its shared-split closed-set subclass accuracy is 94.35%, equal to the B/32 reference when rounded. Its gains show up when the model is allowed to reject.

### Robustness to the held-out subclasses

| Held-out class set | B/32 estimated subclass accuracy | B/16 estimated subclass accuracy | Mixed estimated subclass accuracy | Mixed gain |
| --- | ---: | ---: | ---: | ---: |
| Shared | 80.08% | 81.02% | 81.52% | +1.44 pp |
| 101 | 69.63% | 72.22% | 73.30% | +3.66 pp |
| 102 | 71.22% | 70.57% | 71.39% | +0.17 pp |
| 103 | 71.43% | 72.56% | 73.89% | +2.46 pp |

The mixed model gains 1.93 percentage points on average and wins 10 of 12 paired comparisons. Shared-split differences are +2.24, +2.22 and −0.12 points, and the set-102 mean is close. These are repeated holdouts of the same course release. The mixed model was motivated by inspecting the first comparison. [Per-seed results](runs/backbone/paired_results.csv)

### Reproduction and candidate

The extraction uses `open_clip_torch==4.3.0` and the OpenAI B/16 checkpoint. Use the plain `ViT-B-16` architecture name to match the GELU configuration used by the committed B/32 cache. Re-extracting 33 B/32 training images and the 87 subclass text embeddings with the corresponding GELU model gave minimum cosine agreement 0.9999999 with the existing cache. The `openai` B/16 tag gave the same minimum agreement as the verified OpenAI weight file on an image and text subset. [OpenAI CLIP checkpoints](https://github.com/openai/CLIP/blob/main/clip/clip.py)

```bash
D=Released_Data_NNDL_2025
P=.venv/bin/python
"$P" phase1_starter.py extract --data "$D" --train_dir "$D/train_images" \
  --out feats_b16 --arch ViT-B-16 --pretrained openai --bs 64 --device mps
"$P" hierarchy.py --data "$D" --models m3 --validation-only \
  --out runs/backbone/local/b32
"$P" hierarchy.py --data "$D" --feats feats_b16 --models m3 --validation-only \
  --out runs/backbone/local/b16
"$P" hierarchy.py --data "$D" --feats feats_b16 --root-feats feats_c1 --models m3 \
  --validation-only --out runs/backbone/local/mixed
```

Use `--device cuda` or `--device cpu` on a compatible machine. For the alternate sets, pass `--splits` with the three holdouts reproduced using the subclass IDs in Section 11. The `rate_match` rows are the ones reported here.

To prepare the test candidate with the same hard novelty-rate targets measured directly from the archived first-submission CSV:

```bash
"$P" phase1_starter.py extract --data "$D" --test_dir "$D/test_images" \
  --out feats_b16 --arch ViT-B-16 --pretrained openai --bs 64 --device mps
"$P" hierarchy.py --data "$D" --feats feats_b16 --root-feats feats_c1 --models m3 \
  --target-sup 0.2646690518783542 --target-sub 0.8224508050089445 \
  --no-mean-match --out runs/backbone/local/mixed_test
```

The [validated CSV](runs/backbone/test_pred_m3_b32root_b16sub.csv) has 11,180 rows and 2,960 novel superclass and 9,195 novel subclass labels. The archive has 2,959 and 9,195. The mixed candidate has identical superclass labels to the pure B/32 control exported with the same targets. Compared with the archived first submission, it changes one superclass label and 1,199 subclass labels. Any test improvement still needs a graded submission.

## 12b. Tree by backbone, on all four held-out sets

Shun's comparison held the tree at M3. Crossing it with M2 and M6 tests whether the tree and the
backbone gains add up, and whether grouping still pays once the subclass features are better. The
mixed backbone is Shun's: B/32 for the superclass head, B/16 for every subclass decision. All rows
are at the matched decoded rate (`rate_match`), three seeds per held-out set.

### The shared split alone told two wrong stories

On the shared split the ranking under the mixed backbone was M2 81.98%, M3 81.52%, M6 80.42%:
ungrouped M2 best, as if better features made the grouping redundant. B/16 does lift M2's reptile
novelty AUROC from 0.7677 to 0.8421 on its own, more than WordNet grouping added on B/32, and on
B/16 the reptile grouping then costs 0.031. That looked like a headline. It does not survive the
other three held-out sets:

| Estimated subclass accuracy (%) | B/32 M2 | B/32 M3 | B/32 M6 | Mixed M2 | Mixed M3 | Mixed M6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 77.81 | 80.08 | 80.74 | **81.98** | 81.52 | 80.42 |
| 101 | 68.24 | 69.63 | 69.87 | 72.01 | **73.30** | 70.79 |
| 102 | 70.10 | 71.22 | 70.66 | 70.99 | 71.39 | **71.72** |
| 103 | 71.09 | 71.43 | 68.63 | 71.40 | **73.89** | 72.42 |
| **Mean** | 71.81 | **73.09** | 72.47 | 74.09 | **75.02** | 73.84 |

| Paired, 4 sets x 3 seeds = 12 | Mean | Wins |
| --- | ---: | ---: |
| Mixed: M3 − M2 | +0.93 pp | 10 / 12 |
| Mixed: M3 − M6 | +1.19 pp | 10 / 12 |
| B/32: M3 − M2 | +1.28 pp | 10 / 12 |
| Mixed M3 − B/32 M3 (backbone only) | +1.93 pp | 10 / 12 |

**M3 is the best tree on both backbones, and the backbone gain stacks on it.** The grouping gain
shrinks with the better features, +1.28 points on B/32 and +0.93 on the mixed backbone, but it
does not reverse. M6 was fitted to the shared split: its per-superclass choice of criterion was
made on that split's held-out classes, and on the other three it loses to M3 on both backbones.

Two methodological lessons, both cheap to state in the report: a single held-out set is not
enough to rank trees whose differences are around a point, and any choice made by looking at
per-superclass results on that set has to be re-tested on held-out sets it was not chosen on.

### Submission plan, revised

M6 drops out. Shun's mixed M3 candidate is the strongest model we have.

| Attempt | File | What changes against the reference |
| --- | --- | --- |
| 3 | `runs/attempt3/test_pred_m3_rate_match.csv` | rate only (M3, B/32, 25.27% / 85.39%), against attempts 1 and 2 |
| 4 | `runs/backbone/test_pred_m3_b32root_b16sub.csv` | backbone only (mixed M3 at attempt 1's rates), against attempt 1 |
| 5 | mixed M3 at the best rate read off attempts 1–3 | final |

Reproduce with `runs/combo/splits/h10{1,2,3}.json` (regenerated from the IDs in section 11) and

```bash
D=Released_Data_NNDL_2025
.venv/bin/python hierarchy.py --data $D --feats feats_b16 --root-feats feats_c1 \
    --splits runs/combo/splits/h101.json --models m2 m3 m6 --validation-only --out runs/combo/mixed_h101
```

## 13. The dataset is ImageNet: open-vocabulary decoding

All 87 subclass names are ImageNet-1k class names, verbatim, and the three superclasses are
contiguous ImageNet ranges (bird 7–146, dog 151–268, reptile including the amphibians and
triceratops 25–68). The dataset is ImageNet classes re-rendered by a generator, so the unseen test
classes are almost certainly other ImageNet classes. That turns the open-set problem into a
closed-set one over a larger vocabulary: classify into all 1000 ImageNet classes zero-shot, and an
image whose mass falls outside the three ranges is a novel superclass. No threshold is learned,
and since nothing is fitted every labelled image is a clean evaluation image.

This changes the nature of the task and the report should say so plainly: it is an open-set
problem only for a model that does not know what else exists. We treat it as an analysis point,
not a trick to hide.

### Pure 1000-way decoding (`imagenet_vocab.py`)

| Zero-shot, all 6,288 labelled images | Seen superclass | Novel superclass (LOSO) | Seen subclass | Novel subclass |
| --- | ---: | ---: | ---: | ---: |
| B/32, 80 OpenAI templates | 98.0% | 99.9% | 54.5% | 78.6% |
| B/32, generator template | 97.7% | 99.9% | 57.6% | 77.0% |
| B/16, generator template | 97.5% | 99.9% | 55.5% | 83.8% |

The superclass problem nearly disappears. The subclass problem gets worse: 20–25% of seen images
are claimed by an ImageNet neighbour we do not have (another terrier, another finch). So the
vocabulary should decide the superclass and the trained tree the subclass.

### Vocabulary root (`hierarchy.py --vocab-root`)

The superclass probability becomes the softmax mass over the 1000 classes that falls in each range,
and the rest is novel. LOSO cannot judge it: the trained root also scores ~99% under LOSO and
then reached only 76–78% unseen superclass accuracy on the real test set, because hiding a whole
superclass is nothing like meeting a fish. So the two roots were compared where it matters, on the
test images they disagree about, both held at the same decoded rate of 28.28%:

| Test images | Count |
| --- | ---: |
| Both call novel superclass | 2,522 |
| Only the vocabulary root | 640 |
| Only the trained root | 640 |

![Only the vocabulary root says novel](figs/fig7a_vocab_only_novel.png)

![Only the trained root says novel](figs/fig7b_trained_only_novel.png)

> **Figure 7** Sixteen random images from each side of the disagreement, labelled with the
> top ImageNet class. (a) Almost all fish — tench, pufferfish, gar, sturgeon, goldfish, electric
> ray — which the trained root had been sending to reptile. (b) Real dogs of breeds we do not have
> (Malinois, Great Dane, husky, Irish setter), and even three of our own known classes (king
> penguin, leatherback turtle, ring-necked snake) that the trained root rejected at the
> superclass level.

By eye the vocabulary root is right on roughly 80% or more of the 1,280 disputed images, which
would be worth on the order of seven points of superclass accuracy. That is with B/32 text; a
frontier backbone (ViT-H/14 DFN-5B, ~83% ImageNet zero-shot against ~63% for B/32) is being
extracted next. Its residual errors are visible too: a magpie and a horned viper were rejected
because summed mass outside the ranges can outweigh a correct but diffuse in-range answer.

### Vocabulary novelty inside a superclass (`--vocab-sub`)

Inside superclass s the 1000-way softmax splits s's ImageNet range into our subclasses and the
neighbours we lack; the neighbours' share is a novel-subclass probability. Unlike the superclass
case this is testable offline, because the held-out subclasses are exactly novel breeds inside
known superclasses and count as neighbours during validation.

On its own it ranks worse than the tree (B/16 subclass features, M3, matched rate): AUROC 0.871
against 0.904. At ~68% ImageNet zero-shot, B/16 text cannot tell two terriers apart at 64×64.
But the two scores fail differently, so their log-odds were averaged
(`--vocab-sub-weight 0.5`):

| M3, B/16 subclass features, matched rate | Estimated subclass accuracy | AUROC | Seen | Novel |
| --- | ---: | ---: | ---: | ---: |
| Tree only | 81.52% | 0.904 | 80.9% | 81.7% |
| **Tree + vocabulary, equal log-odds** | **85.32%** | **0.937** | **83.7%** | **85.8%** |
| Vocabulary only | 79.22% | 0.871 | 77.7% | 79.6% |

Seen and novel accuracy both rise, so this is a better ranking, not a different operating point.
The weight was picked on the shared split, so it was re-tested on the three alternate held-out sets:

| Held-out set | Tree | Tree + vocabulary | Gain |
| --- | ---: | ---: | ---: |
| Shared | 81.52% | 85.32% | +3.80 |
| 101 | 73.30% | 78.26% | +4.96 |
| 102 | 71.39% | 75.36% | +3.97 |
| 103 | 73.89% | 77.67% | +3.78 |

**+4.13 points on average, 12 of 12 paired runs, the worst +2.22.** Unlike M6, it transfers.

An interim candidate combining the vocabulary root (B/32 text), the B/16 subclass tree and the
blended subclass novelty is in `runs/candidate_b16vocab/test_pred_m3_rate_match.csv`, at decoded
rates of 28% and 82%. The ViT-H/14 version follows.

## 14. A frontier backbone: ViT-H/14 (DFN-5B)

Extracted with `phase1_starter.py extract --arch ViT-H-14-quickgelu --pretrained dfn5b --device mps`
(1024-d), and its 1000-class text bank with `imagenet_vocab.py --save-bank --feats feats_h14`.
The checkpoint reports `logit_scale` 14.28, which is CLIP's initial 1/0.07 rather than a trained
value; every step that sums softmax mass therefore runs at 100 (`--feats-scale/--root-scale 100`),
the OpenAI models' value, which was also better offline (88.30% against 87.63%).

### Zero-shot, before any training

| 1000-way, all labelled images | Seen superclass | Novel superclass (LOSO) | Seen subclass | Novel subclass |
| --- | ---: | ---: | ---: | ---: |
| B/32 | 97.7% | 99.9% | 57.6% | 77.0% |
| B/16 | 97.5% | 99.9% | 55.5% | 83.8% |
| **H/14** | **99.9%** | **100%** | **76.8%** | **92.8%** |

### Decode over animals only

Without any calibration the H/14 argmax put 32.03% of test images outside the three ranges against
a true 28.28%. The excess was 219 "whistle", 54 "lighter" and 24 "cliff" — cardinals and puffins,
birds that ImageNet-1k lacks, landing on objects. Every image comes from "nature photograph of a
{animal}", so decoding is restricted to the 398 animal classes (`N_ANIMAL`). The uncalibrated
rate becomes **28.90%**. The root assigned to "novel superclass" is overwhelmingly fish: rock
beauty, tiger shark, coho, tench, sturgeon, gar, lionfish, puffer, stingray, clownfish.

### Subclass side, four held-out sets, matched rate

| Estimated subclass accuracy | Mean of four sets | Paired |
| --- | ---: | --- |
| B/16 M3 + vocabulary blend | 79.15% | |
| H/14 M3 + vocabulary blend | 87.32% | +8.17 over B/16, 12 / 12 |
| **H/14 M2 + vocabulary blend** | **88.36%** | +1.04 over H/14 M3, 12 / 12 |

| H/14 M2, vocabulary weight | 0 | 0.25 | **0.5** | 0.75 |
| --- | ---: | ---: | ---: | ---: |
| Mean of four sets | 78.18% | 86.90% | **88.36%** | 87.30% |

0.5 is best on every one of the four sets, and the vocabulary is worth about ten points on H/14.

**Grouping becomes harmful once the features are strong enough.** The grouping gain over M2,
measured on all four sets at the matched rate, falls from +1.28 points on B/32 to +0.93 on the
mixed B/32/B/16 backbone and to **−1.04** on H/14 (M2 ahead in 12 of 12). The semantic tree was
compensating for features that could not separate a snake from a lizard; H/14 can, and the extra
level then only adds routing and calibration error. Section 12b had suspected this from the shared
split alone and the alternate sets refuted it for B/16; at H/14 it holds on all four.

### Attempt 3 candidate

`runs/attempt3_h14/test_pred_m2_rate_match.csv`: H/14 vocabulary root over animals, H/14 M2 tree
with the vocabulary blend, decoded rates 28.27% / 80.00%. The superclass rate needs no forcing —
the uncalibrated root already gives 28.40%. The subclass rate is set slightly above the prior,
as section 10e predicts for p > 0.5 with an imperfect ranker.

Against attempt 1 it changes 1,322 superclass labels. Sampled from each side:

![H/14 candidate against attempt 1](figs/fig8_h14_vs_attempt1.png)

> **Figure 8** Top: H/14 says novel, attempt 1 said reptile — twelve of twelve are fish. Middle:
> H/14 says bird or dog, attempt 1 said novel — German shepherds, terriers, collies, penguins, a
> grouse. Bottom: the only eight images where both call a known superclass but disagree on which —
> pterosaurs, reptile to H/14 and bird to attempt 1.

## 15. Attempt 3, graded, and closing the subclass gap

Submitted `runs/attempt3_h14/test_pred_m2_rate_match.csv` as `M2-H14-vocab-ratematch`.

| | Overall | Seen | Unseen |
| --- | ---: | ---: | ---: |
| Superclass, attempt 1 | 88.10% | 92.84% | 76.08% |
| **Superclass, attempt 3** | **99.60%** | **99.60%** | **99.59%** |
| Subclass, attempt 1 | 86.55% | 59.07% | 93.97% |
| **Subclass, attempt 3** | **88.86%** | **70.34%** | 93.85% |

The superclass problem is solved. The subclass inverts to p = 0.7877 again. Its remaining error is
almost entirely false rejection: of the 8,944 images decoded as a novel subclass about 8,262 are
truly novel, so ~682 of the ~2,377 seen-subclass images (28.7%) were rejected, while wrong-breed
naming among the accepted ones is under 1%. The detector, not the namer, is what is left.

The rejected images that sit closest to the training set are mostly near-twins of our classes —
box turtles beside our terrapins, what look like Yorkshire and Irish terriers beside our silky and
Lakeland terriers — which ImageNet has and we do not. The novel-subclass pool on the test set is
full of fine-grained neighbours, which is why validation, whose novel pool is twelve hidden
breeds, overstates seen accuracy at the same rate.

### Two additions, both re-tested on all four held-out sets (H/14 M2, matched rate)

| | Estimated subclass accuracy | Paired against the row above |
| --- | ---: | --- |
| Tree + vocabulary blend (attempt 3) | 88.36% | |
| + image-to-image kNN evidence, `--knn-weight 2` | 89.09% | +0.73, 10 / 12 |
| + text bank in the exact generation-prompt format | **89.79%** | +0.69, 11 / 12 |

*kNN.* Test images of a known subclass were generated from the same prompt as its training images,
so the standardized mean similarity to the five nearest training images of the same superclass is
subtracted from the novel log-odds. On B/32 this signal had AUROC 0.755; on H/14 it reaches 0.893,
comparable to the tree. The gain plateaus at β = 2–3, with consistency falling beyond.

*Exact prompts.* The bank had used "nature photograph of a {name}, ...". Every image was generated
from "nature photograph of a {superclass}, specifically a {full synonym string}, ...", so the bank
now uses that frame (`imagenet_vocab.py --save-bank --exact`). Zero-shot, it cuts false novel
subclasses from 13.9% to 9.9% and lifts seen subclass accuracy from 76.8% to 80.5% — exactly the
error attempt 3 paid for. The root keeps the attempt-3 bank, which already scores 99.6%.

### Attempt 4 candidate

`runs/attempt4_h14/test_pred_m2_rate_match.csv`, at the same rates as attempt 3 (28.28% / 80.01%),
so the only change is the subclass ranking. It moves 289 subclass labels: 144 accepted that attempt
3 rejected, 145 rejected that it accepted, and one superclass label.

![Swaps between attempts 3 and 4](figs/fig9_attempt4_swaps.png)

> **Figure 9** Top: now accepted — four West Highland white terriers, a wheaten terrier, a
> crocodile, a mud turtle, geckos and a frog, all among our classes. Bottom: now rejected — two
> gulls attempt 3 had called albatross, a horned lizard and a pterosaur it had called frilled
> lizard, a golden pheasant it had called cock, a leopard gecko it had called banded gecko; three
> are unclear.

### Tried and dropped: extending the vocabulary beyond ImageNet

Some unseen test species are absent from ImageNet-1k — the attempt-4 swaps included gulls named
albatross and a golden pheasant named cock — so their mass lands on one of our classes and they are
accepted. `imagenet_vocab.py --save-bank --extend` adds 591 WordNet species (389 birds, 178 reptiles
and amphibians, 24 dog breeds): leaf synsets, filed under a genus for birds and reptiles, with
anything already in ImageNet, any of our own classes, and anything above or below them removed.

| Check | Result |
| --- | --- |
| Offline, four held-out sets, matched rate | **−3.09 points**, 0 of 12; AUROC 0.968 → 0.944 |
| Known training images whose top-1 becomes a new species | 25.6% (bird 25.7%, dog 0.5%, reptile **47.7%**) |
| Test images we accept as known whose top-1 is a new species | 32.7% |

The second and third rows are what decide it. If the new rows were catching genuinely novel test
species, the third would far exceed the second; it barely does. By eye, the test images the new rows
claim are mostly our own classes taken by near-identical WordNet species — an iguana by "siren",
roosters by "cock of the rock", an anole by "fringe-toed lizard" — and the rest are pairs no one
can separate at 64×64 (emperor and king penguin, purple and house finch). WordNet lists species by
taxonomy; without training images of them, many are only names to the model, and names cannot
separate twins. Not used.

### Transductive crowd evidence (`--crowd-weight`)

Every class here was generated in bulk from one prompt, so a novel breed forms its own tight crowd
among the unlabeled test images, with no training image inside it, while a known image's crowd is
about as close as its training images. The novel log-odds gain the standardized difference between
an image's closeness to its five nearest *other* pool images and to its five nearest training
images of the same superclass.

| H/14 M2 + blend + kNN + exact bank, four held-out sets | Estimated subclass accuracy | Paired |
| --- | ---: | --- |
| crowd weight 0 | 89.79% | |
| 1 | 90.69% | +0.91, 12 / 12 |
| 2 | 91.29% | +1.50, 12 / 12 |
| **3** | **91.75%** | +1.97, 12 / 12 |
| 5 | 92.39% | +2.60, 12 / 12 |

The offline gain is inflated: validation holds a median 13 images per known class but 100 per
held-out one, so held-out images find crowds more easily. On the test set the signal separates at
least as well — median crowd-minus-training gap +0.002 for images accepted as known against +0.102
for those rejected (validation: −0.012 against +0.053) — but at weight 3 it changes only 62
acceptances and 62 rejections against the attempt-4 candidate. Weight 3 rather than 5 is chosen
deliberately because of the inflation.

![Swaps from the crowd signal](figs/fig10_crowd_swaps.png)

> **Figure 10** Bottom: newly rejected — mostly bearded dragons and leopard geckos, species
> ImageNet lacks that had been named frilled lizard and banded gecko; one rooster wrongly
> rejected. Top: newly accepted — turtles, crocodilians and anoles among our classes, and one gull
> wrongly accepted as albatross. What the WordNet extension tried to do with names, the crowd does
> with images.

Candidate for the next submission: `runs/attempt4_crowd_h14/test_pred_m2_rate_match.csv` (kNN,
generation-prompt bank and crowd on top of attempt 3, same decoded rates 28.27% / 80.01%).

## 16. Input-side study: removing compression and super-resolving

The images are 64×64 JPEG at quality ~75 (median 1.75 KB, compression ~6.8:1; 8×8 = 64 JPEG
blocks per image), upscaled 3.5× by bicubic interpolation for CLIP. Detail lost at 64 px cannot be
recovered, but the *domain gap* could matter: CLIP was not trained on blocky, blurred inputs. Two
questions were separated with one Swin2SR real-world ×4 model (`runs/sr/sr_pilot.py`, B/16, all
6,288 training images):

- **(ii) remove compression only**: super-resolve, then shrink back to 64×64 so invented detail is
  averaged away, then the usual bicubic resize;
- **(iii) remove compression and invent detail**: keep the 256×256 output.

![Super-resolution variants](figs/fig11_sr_variants.png)

> **Figure 11** Bicubic, and three Swin2SR variants. The JPEG-artifact model erases fur texture and
> turns a frog into a lizard beside a bird-shaped blob; the classical model sharpens the block
> artifacts with the signal; the real-world model, used for the pilot, is cleanest.

| B/16, four held-out sets | Zero-shot seen subclass | Zero-shot novel subclass | Pipeline estimated subclass accuracy | Paired against (i) |
| --- | ---: | ---: | ---: | --- |
| **(i) original, bicubic** | **56.1%** | **85.1%** | **79.15%** | |
| (ii) compression removed | 53.0% | 77.7% | 77.66% | −1.49, 2 / 12 |
| (iii) removed + detail invented | 47.8% | 67.4% | 77.27% | −1.88, 3 / 12 |

Both hurt, monotonically: the more the input is restored, the worse every metric gets, closed-set
accuracy included (93.78% → 92.81% → 92.45%). The restoration models are trained on real photographs
with synthetic degradations; on these generated images they smooth away exactly the fine texture —
fur, scales, plumage — that separates neighbouring classes, and the detail they add is not the
detail that was lost. CLIP, trained on web images full of compressed thumbnails, copes with JPEG
blocks better than with restoration artefacts. Not pursued on H/14. *General* result: for
recognition, faithful-but-blurry beats restored.

### Deciding by the group: label propagation over the batch (`--smooth`) — weak, not used

A step beyond the crowd term: each image's novel log-odds move toward the mean of its k nearest
neighbours within the batch being scored, twice, so a hesitant member of a tight group follows the
group. On top of the crowd configuration, four held-out sets:

| | Mean gain | Paired wins | Worst |
| --- | ---: | ---: | ---: |
| λ = 0.3, k = 10 | +0.49 | 9 / 12 | −0.60 |
| λ = 0.5, k = 5 | +0.50 | 9 / 12 | −0.73 |
| λ = 0.5, k = 10 | −0.01 | 7 / 12 | −1.37 |

Half a point on average, but losing a quarter of the paired runs. The crowd term already uses most
of what the batch structure offers. (Validation also understates it somewhat: a half-split holds
only about six images per known class, so a known image's neighbours often belong to another
class.) Recorded, not used.

## 17. ImageNet-22k supervision: images help, the classifier head does not

The pattern so far — names fail at separating near-twins (WordNet extension −3.09), image-to-image
evidence succeeds (kNN +0.73, crowd +1.97) — but the image-to-image terms used CLIP features, which
are trained to match images to text, not to tell two images apart. An ImageNet-22k supervised
ConvNeXt-Large (`extract_in22k.py`, `convnext_large.fb_in22k`) supplies two things from one pass:
pooled features, and a 21,841-way classifier with image-trained boundaries for thousands of species
we lack.

**A grouping pitfall, caught.** ImageNet-22k classes overlap hierarchically — "dog", "terrier" and
"bird of prey" are classes too. Counting mass on an ancestor of one of our subclasses as a
neighbour turned every confident terrier into evidence of novelty (mass on our 87 classes had a
median of only 0.153). Corrected: ancestors of our classes (81) are set aside, descendants (44)
count as ours, and only the remaining 760 bird, 151 dog and 295 reptile/amphibian classes are
neighbours. Median mass on ours rose to 0.253.

| H/14 M2 + blend + exact bank + kNN + crowd, four held-out sets | Estimated subclass accuracy | Paired |
| --- | ---: | --- |
| kNN and crowd on H/14 features | 91.75% | |
| **kNN and crowd on ConvNeXt-22k features** | **92.64%** | **+0.88, 12 / 12, worst +0.09** |
| + 22k classifier novelty, weight 0.5 | 91.80% | −0.83, 0 / 12 |
| + 22k classifier novelty, weight 1 | 90.64% | −2.00, 0 / 12 |

The features help on every run; the classifier head hurts on every run. Its novelty score alone
ranks at AUROC 0.880, no better than the CLIP vocabulary, because at 64×64 it spreads mass across
the many 22k species that are themselves near-twins — boundaries learned on sharp photographs do not
hold on small generated images. Same lesson as the WordNet extension, in milder form.

### Attempt 4 candidate

`runs/attempt4_final/test_pred_m2_rate_match.csv`: H/14 vocabulary root; H/14 M2 tree with the
tree/vocabulary blend and the generation-prompt bank; kNN (2) and crowd (3) on ConvNeXt-22k
features; decoded rates 28.27% / 80.01%. Against attempt 3 it moves 240 + 241 subclass labels and no
superclass label.

![ConvNeXt against H/14 image evidence](figs/fig12_convnext_swaps.png)

> **Figure 12** Labels that change when kNN and crowd use ConvNeXt-22k instead of H/14 features.
> Bottom, newly rejected: bearded dragons, leopard geckos and emperor penguins previously named
> as our classes, one rooster wrongly. Top, newly accepted: Airedale, Lakeland, wheaten terriers and
> a miniature schnauzer correctly; a gull, a tortoise and two toads wrongly. Roughly 60–65% right on
> each side.

## 18. Attempt 4, graded, and where the rate stands

Submitted `runs/attempt4_final/test_pred_m2_rate_match.csv`.

| | Overall | Seen | Unseen |
| --- | ---: | ---: | ---: |
| Superclass, attempt 4 | 99.60% | 99.60% | 99.59% |
| Subclass, attempt 3 | 88.86% | 70.34% | 93.85% |
| **Subclass, attempt 4** | **91.25%** | **75.98%** | **95.38%** |

Same decoded rate as attempt 3 (80.0%), and seen and unseen accuracy both rose, so the gain is a
better ranking rather than a different operating point: false rejections of known breeds fell
from 682 to 549 and accepted novel images from 541 to 407. Under an equal-variance binormal model
the subclass detector moved from d′ = 2.10 (AUROC ≈ 0.932) to d′ = 2.42 (≈ 0.956). The subclass
novel share inverts to 0.7871 again.

**The rate is already at its optimum.** The same model reproduces attempt 4 at 80% (91.27 predicted,
91.25 measured) and puts the accuracy-optimal rate at about 81%, worth +0.03 points — the top of the
curve is flat (91.14 at 79%, 91.25 at 82%). Further gains have to come from the ranking.

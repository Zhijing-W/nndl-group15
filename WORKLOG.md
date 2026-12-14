# Work log and contributions

Group 15, COMS 4776. Raw material for the report's contribution statement and its analysis
narrative. Numbers, tables and figures live in [EXPERIMENTS.md](EXPERIMENTS.md); this file records
**who did what** and **why each change was made**: what we saw, what was wrong, what we tried, and
what happened.

Last updated 2026-12-13. **Final state**: attempt 4 is the final submission; the fifth was left
unused (section 6). Section 7 is the hand-off for writing the report.

---

## 0. The story in one table

| When | Leaderboard (super / sub, overall) | What changed | Tag |
| --- | --- | --- | --- |
| Baseline | 80.42 / 13.10 | course CLIP ViT-B/32 | |
| Attempt 1 | 88.10 / 86.55 | B/32, M3 WordNet tree, fitted novel logits, mean-matched calibration | General |
| Attempt 2 | 87.60 / 85.57 | same model, decoded novel rate set to the measured prior | General (control) |
| Attempt 3 | **99.60** / 88.86 | ViT-H/14, open-vocabulary root over ImageNet animal classes, M2 tree, tree+vocabulary novelty | Mostly general, two benchmark-specific parts |
| Attempt 4 | 99.60 / **91.25** | + kNN and crowd evidence on ConvNeXt-22k features, + generation-prompt text bank | Mixed |

**Tags.** *General*: would carry over to another open-set, label-hierarchy problem. *Benchmark-
specific*: works because of how this dataset was built (classes taken from ImageNet, every image
generated in bulk from one fixed prompt template, a leaderboard that reports seen and unseen
accuracy). The report should present the two kinds separately.

---

## 1. Contributions

### Zhijing Wu (zw3155)

**Shared infrastructure** (Dec 9). Environment; frozen feature caches; `splits.json` (12 held-out
subclasses, 20% seen validation, leave-one-superclass-out, three seeds); the scorer every model is
graded by (`report`, `estimate_lb`, `decode`); the M1 reference probe; data checks (11,180 test
images, train and test from the same generator, JPEG quality ~75); the report figures.

**Novelty rules and evaluation** (Dec 9–10). The MSP control; mistake severity and the
unconditional hierarchical distance; transductive prior matching and the `kshift` controlled
experiment.

**Review of the hierarchy merge** (Dec 10). Three evaluation defects found and fixed (section 3).

**Leaderboard analysis and calibration** (Dec 11–12). Measuring the novel shares from graded
submissions; finding that the leaderboard scores accuracy only; `match_rate`; the matched-rate
re-ranking; the theory of where the accuracy-optimal rate sits, confirmed in both directions by
attempts 1 and 2.

**Grouping and backbone studies** (Dec 12). M4/M5/M6 (grouping all three superclasses, by WordNet
and by visual clustering); the tree × backbone cross on four held-out sets, which retired M6.

**Open-vocabulary pipeline** (Dec 12–13). The ImageNet mapping; ViT-H/14 extraction; vocabulary
root over animal classes; tree+vocabulary novelty blending; kNN and crowd evidence; the
generation-prompt text bank; the WordNet vocabulary extension (negative); the super-resolution
pilot.

### Shun Yan (sy3208)

**The core hierarchy comparison** (`hierarchy.py`, Dec 10). M1, M2, M3 and the shuffled control
with text-initialized cosine heads (the proposal's equation 3); path-factorized composition with
per-node novel logits; the reptile WordNet groups; `shuffle_groups` preserving group sizes and
held-out counts; two-fold cross-fitted calibration; `prior` and `mean_match` calibrations;
robustness over three further held-out sets; the M2/M3 blend; English documentation.

**Backbone comparison** (Dec 12). Frozen ViT-B/16 against B/32 with the M3 tree on four held-out
sets; found that B/16 hurts the superclass decision and helps the subclass one, and built the mixed
backbone (B/32 root, B/16 subclass), +1.93 points over twelve paired runs. The `--root-feats` and
`--device` options, separate train/test extraction, and cache-overwrite protection.

### Joint

Submission strategy and the report.

---

## 2. How each change was reasoned

Each step: **saw → diagnosis → tried → result**, with its tag.

### 2.1 A threshold that does not transfer — *General*

**Saw.** Phase-1 probes beat the baseline on our own validation, but on the real test set the
linear probe called only 3.7% of images a novel superclass, where the baseline row implied ~28%.

**Diagnosis.** The superclass novelty rule is fitted under leave-one-superclass-out with two known
superclasses and applied with three. A novel image's top known score is the maximum over K wrong
guesses and rises with K; a seen image's does not. A threshold fitted at small K sits too low at
large K (margin 8.34 at K=1, 1.31 at K=75).

**Tried.** Transductive prior matching: shift the novel score so the predicted rate matches the
prior; validated in the `kshift` experiment, where labels exist.

**Result.** CE −18% to −66% where K shifts, ~0 in the controls where it does not.

### 2.2 The novelty rule's form barely matters — *General*

**Saw.** The MSP control and the fitted novel logit rank identically at the superclass level
(Spearman 1.0) and the fitted logit equals the energy score.

**Diagnosis.** With two symmetric logits both scores are monotone in the same gap. What separates
rules is calibration, not ranking.

**Result.** The thesis sharpened: *where the cut is placed matters more than what score is cut*.

### 2.3 Evaluation defects in the hierarchy comparison — *General*

**Saw.** In the merged hierarchy results the shuffled control had the best mistake severity; the
calibration we shipped had never been scored; M2's lead over M1 was a bare mean.

**Tried / Result.** Unconditional hierarchical distance (severity alone rewards making more, nearer
mistakes); score `mean_match` offline against the batch's own share; paired per-seed differences.
M2 over M1 flips sign — not a result. Depth alone does not help; grouping semantics do.

### 2.4 Attempt 1: measure the priors instead of guessing — *Benchmark-specific (uses the leaderboard)*

**Saw.** The leaderboard reports overall, seen and unseen accuracy.

**Tried.** `overall = (1−p)·seen + p·unseen` holds for any submission, so one graded result
inverts to the true novel shares.

**Result.** p_sup = 0.2828, p_sub = 0.7874, matching the baseline row to three decimals. Also
found: the leaderboard scores **accuracy only**, so every earlier selection made on estimated
cross-entropy had to be redone on accuracy at a matched rate (which moved M1 from first to fourth).

### 2.5 Attempt 2: matching the prior is not optimal — *General*

**Saw.** Setting the decoded rates to the measured priors made overall accuracy *fall* at both
levels, although the intended trade-off moved as planned (unseen super +2.27, seen sub +5.63).

**Diagnosis.** Accuracy is maximised where the marginal image is 50/50 novel, which coincides with
the prior only for a perfect ranker. An imperfect ranker pushes the optimum toward the majority
class: below p when p < 0.5 (superclass), above p when p > 0.5 (subclass). Both observed.

**Result.** A rule we can state and test, and the reason later attempts use 80% for the subclass
rather than 78.74%.

### 2.6 Grouping the other superclasses (M4/M5/M6) — *General, with a selection lesson*

**Saw.** The proposal grouped only reptile; bird and dog have obvious structure.

**Tried.** WordNet groups everywhere (M4), k-means groups everywhere (M5), the better per
superclass (M6).

**Result.** Reptile wants WordNet, dog wants visual clusters, bird wants neither: *a grouping must
agree with the feature space*. M6 looked best on the shared split but lost to M3 on the other three
held-out sets — its per-superclass choice had been fitted to one split. Retired.

### 2.7 Is the dataset a known vocabulary? — *Partly benchmark-specific*

**Saw.** The subclass names are WordNet synset strings ("Scotch terrier, Scottish terrier,
Scottie"), and reptile oddly contains frogs, salamanders and a triceratops.

**Tried.** Checked them against ImageNet-1k: 87 of 87 are ImageNet classes, and the three
superclasses are contiguous ImageNet ranges. So an image can be classified into all 1000 ImageNet
classes zero-shot, and "novel superclass" becomes "its mass falls outside the three ranges".

**Result.** In the 1,280 test images where this root and the trained root disagreed, the
vocabulary root's rejections were almost all fish that the trained root had sent to reptile, and
its acceptances were real dogs and birds the trained root had rejected.

*Why tagged partly benchmark-specific:* open-vocabulary decoding against a large label set is a
general technique, but its exactness here relies on the classes being ImageNet synsets.

### 2.8 A frontier backbone — *General*

**Saw.** Zero-shot naming with B/32 text got only ~57% of seen subclasses right.

**Tried.** Frozen ViT-H/14 (DFN-5B, ~83% ImageNet zero-shot against ~63% for B/32).

**Result.** Zero-shot seen subclass 57.6% → 76.8%; with our pipeline +8.17 points over B/16 on four
held-out sets (12/12). Its checkpoint reports the untrained CLIP temperature, so summed-mass steps
run at 100.

### 2.9 Decode over animals only — *Benchmark-specific*

**Saw.** With H/14, 32.03% of test images were rejected as a novel superclass against a true
28.28%; the excess were "whistle", "lighter", "cliff".

**Diagnosis.** They were cardinals and puffins — birds ImageNet-1k lacks — landing on objects.

**Tried.** Restrict decoding to the 398 ImageNet animal classes, because every image here was
generated as "nature photograph of a {animal}".

**Result.** Uncalibrated rejection rate 28.90%, and attempt 3's superclass accuracy 99.60%.

### 2.10 Vocabulary inside each superclass, blended with the tree — *General*

**Saw.** Subclass novelty from the tree alone ranked at AUROC ~0.90.

**Tried.** Inside each superclass, the vocabulary's share of mass on ImageNet neighbours we lack is
a second novelty score. Alone it ranked *worse* than the tree (0.871 vs 0.904 on B/16), but the two
fail differently, so their log-odds were averaged.

**Result.** +4.13 points (B/16), +10 points (H/14), 12/12 on four held-out sets.

### 2.11 Features strong enough make grouping harmful — *General*

**Saw.** The grouping gain shrank as features improved: +1.28 (B/32), +0.93 (B/16 mixed).

**Result.** On H/14 it reverses, −1.04, M2 ahead 12/12. The tree was compensating for features that
could not separate snakes from lizards. Attempt 3 therefore uses M2. (An earlier claim of this on
B/16 rested on one split and was withdrawn.)

### 2.12 Attempt 3: the subclass errors are false rejections — *diagnosis*

**Saw.** Superclass 99.60%, but seen subclass only 70.34%.

**Diagnosis.** About 682 of ~2,377 known-breed test images were rejected as novel, while
wrong-breed naming was under 1%. The images involved are near-twins: box turtle beside our
terrapin, Yorkshire terrier beside our silky terrier. The real novel pool is full of them, while
our validation novel pool (twelve hidden breeds) is not.

### 2.13 kNN to the training images — *General idea, benchmark-amplified*

**Tried.** Lower the novel log-odds for images close to the training images of their superclass.

**Result.** +0.73 (10/12). On B/32 the same signal had AUROC 0.755; on H/14, 0.893. Its strength
here is amplified because known test images were generated from the same prompt as their training
images.

### 2.14 Text bank in the generation-prompt format — *Benchmark-specific*

**Tried.** Phrase the vocabulary exactly as the generator's prompts: "nature photograph of a dog,
specifically a Maltese dog, Maltese terrier, Maltese, centered composition, ...".

**Result.** Zero-shot false-novel subclasses 13.9% → 9.9%; +0.69 (11/12). This directly matches
the dataset's construction and has no counterpart in real data.

### 2.15 Extending the vocabulary with WordNet species — *tried, dropped*

**Saw.** Some novel test species are not in ImageNet (gulls, golden pheasants) and get named as
ours.

**Tried.** 591 WordNet species added to the bank.

**Result.** −3.09 offline (0/12). 25.6% of known training images (47.7% of reptiles) get a new
species as top-1, against 32.7% of accepted test images: the rows mostly steal our own classes.
Names alone cannot separate near-twins; what separates them is images.

### 2.16 Transductive crowd evidence — *General idea, benchmark-amplified*

**Tried.** Add "how much closer is this image to other unlabeled test images than to the training
images". A novel breed forms its own crowd in the test set with no training image in it.

**Result.** +1.97 at weight 3 (12/12). Offline is inflated (validation has 13 images per known class
but 100 per held-out one); on test the signal separates at least as well (median gap 0.100 vs
0.065), but the decision changes only 62 + 62 images, mostly bearded dragons and leopard geckos —
species ImageNet lacks — now rejected. The general idea is category discovery on an unlabeled
batch; its strength here relies on bulk generation from one prompt.

### 2.16b Group-level decisions (label propagation) — *benchmark-amplified, weak*

**Tried.** Move each image's novel log-odds toward its batch neighbours' (a soft version of
deciding per cluster). **Result.** +0.5 on average but 9/12 with worst −0.6 to −0.7; the crowd term
already captures most of the batch structure. Not used.

### 2.16c Image features built for telling images apart — *General*

**Saw.** Names fail at near-twins, image-to-image evidence succeeds, but our image-to-image terms
used CLIP features, trained to match images with text.

**Tried.** An ImageNet-22k supervised ConvNeXt-Large: its features for kNN and crowd, and its
21,841-way classifier as an image-based extended vocabulary. First attempt counted ancestor classes
("terrier", "dog") as neighbours; caught by the low mass on our classes and fixed.

**Result.** Features: +0.88, 12/12. Classifier head: −0.83 and −2.00, 0/12 — at 64×64 it spreads
mass across 22k near-twins. Keep the features, drop the head.

### 2.17 Super-resolution / compression — *General, negative*

**Saw.** The images are 64×64 JPEG at quality ~75, upscaled 3.5× for CLIP.

**Reasoning.** Lost detail cannot be recovered; what can change is the domain gap (CLIP never saw
blocky, blurred inputs). Visual check: a JPEG-artifact model erased fur texture and even turned a
frog into a lizard; a plain SR model sharpened the block artifacts; a real-world model was cleanest.
A pilot separates "remove compression only" from "remove compression and invent detail" on B/16.

**Result.** Both hurt, monotonically: −1.49 (2/12) and −1.88 (3/12), with closed-set accuracy
falling too. Restoration smooths away the fine texture that separates neighbouring classes;
faithful-but-blurry beats restored. Not pursued on H/14.

---

## 3. What the review of the hierarchy merge found

**Mistake severity inverted the ranking**: it averages over mistakes only, so the shuffled control
read best while worse on every other metric; `sub_hdist` fixes it. **The shipped calibration had
never been scored**: `mean_match` must target the scored batch's own share offline. **A reported
gap was noise**: M2 over M1 flips sign across seeds; M3 over the shuffled control holds on every
seed.

---

## 4. Corrections we made along the way

| Claim | Correction |
| --- | --- |
| MSP looks better than the fitted bias | Never a better ranker, only better calibrated by accident |
| Our simulated novelty is too easy | True for superclasses, false for subclasses: hidden breeds are harder than the real pool, 36% of which are novel superclasses |
| The novel share can be estimated from test features (~0.49) | Wrong; the measured value is 0.2828 |
| First severity implementation | Degenerate; rewritten as closed-set forced choice |
| First offline scoring of `mean_match` | Targeted the wrong share; must use the batch's own |
| Setting the decoded rate to the prior is optimal | Only for a perfect ranker; attempt 2 refuted it in both directions |
| M6 is the best tree | Only on the shared split |
| Grouping becomes harmful with B/16 features | Only on the shared split; true at H/14 on all four sets |
| All novel test classes are ImageNet-1k classes | No: cardinals, puffins, gulls, pheasants, bearded dragons are not |
| A WordNet-extended vocabulary will catch them | No: names cannot separate near-twins (−3.09) |
| The regenerated attempt-1 file is identical | It was not; the exact file is frozen under `runs/submitted/` |

---

## 5. Proposal checklist

| Proposal item | Status |
| --- | --- |
| Equations 1–3, per-node novel logits, two-stage fitting | Done (`hierarchy.py`) |
| M1, M2, M3, shuffled control | Done; extended with M4–M6 |
| Held-out protocol, LOSO, three seeds, AUROC, severity | Done, plus three alternate held-out sets |
| Fitted rule vs MSP | Done |
| Two-stage max-cosine logistic calibrator | Partial (logistic form on max-softmax, per level) |
| Prior-shift sensitivity | Done, plus the accuracy-optimal-rate analysis |
| Adaptation: train prototypes only | Done (the whole study) |
| CLIP-Adapter | Not done |
| LoRA | Cut |
| Multi-crop | Not done; replaced by the input-side study (super-resolution and compression removal, both negative) |
| Not in the proposal | Transductive matching, `kshift`, leaderboard prior inversion, open-vocabulary pipeline, ViT-H/14, kNN and crowd evidence |

---

## 6. Submissions

| # | File | Super (o/s/u) | Sub (o/s/u) |
| --- | --- | --- | --- |
| 1 | `runs/submitted/attempt1.csv` | 88.10 / 92.84 / 76.08 | 86.55 / 59.07 / 93.97 |
| 2 | `runs/submitted/attempt2.csv` | 87.60 / 91.25 / 78.35 | 85.57 / 64.70 / 91.21 |
| 3 | `runs/submitted/attempt3.csv` | 99.60 / 99.60 / 99.59 | 88.86 / 70.34 / 93.85 |
| **4 (final)** | `runs/submitted/attempt4.csv` | **99.60 / 99.60 / 99.59** | **91.25 / 75.98 / 95.38** |

All four are frozen copies of what was uploaded; `runs/submitted/README.md` has the leaderboard model
names. Team name `Group 15`; the leaderboard closes December 18.

**Why the fifth attempt was not used.** Fitting a binormal model to attempt 4 reproduces it (91.27
predicted, 91.25 measured) and puts the accuracy-optimal subclass rate at ~81%, worth +0.03 points:
the top of the curve is flat. Any remaining gain would need a better ranking, and the candidates left
had no validated margin large enough to justify spending the last attempt.

---

## 7. Hand-off for writing the report

**Where to read.** The top page of [EXPERIMENTS.md](EXPERIMENTS.md) ("Read this first") has the final
results, the final pipeline, eleven findings with their sections and figures, and the list of
superseded claims. This file explains why each step was taken. [README.md](README.md) has the
reproduction commands.

**A suggested arc.** The proposal's question was where in a label hierarchy to declare novelty.
The answer the experiments support is layered:

1. *Where the cut sits matters more than what score is cut* — the threshold-transfer failure
   (finding 1), the rule-form result (2), and the accuracy-optimal rate (4).
2. *Hierarchy helps only where it matches the features* — the per-superclass localisation and
   the shuffled control (5), the selection lesson (6), and the reversal at strong features (8).
3. *What finally moved the leaderboard was knowing what else exists* — open-vocabulary decoding
   against ImageNet (7) with a frontier backbone (8) and blended detectors (9); then, for the
   near-twins that remain, evidence from images rather than names (10).
4. *Negative results* worth reporting: the WordNet and 22k-head vocabularies, label propagation,
   input restoration (10, 11), and the M6 / B/16 claims that did not survive more held-out sets.

**Be explicit about benchmark-specific parts.** The leaderboard prior inversion, decoding over
animals only, the generation-prompt text bank, and the strength of the kNN and crowd terms all
depend on how this dataset was built (ImageNet classes, one prompt template, bulk generation). They
should be named as such, separately from the general results; section 2 tags every step.

**Methodology to state once.** Every comparison after the merge review uses matched decoded rates,
paired per-seed differences, and — from section 12b on — four held-out sets (12 paired runs).
Offline estimates overstate seen accuracy and understate novel-subclass accuracy, for the reason in
section 2.4; the crowd term's offline gain is inflated by validation's class-count imbalance.

**Equations and a conjecture for the quality criterion.** The proposal's equations 1–3 are
implemented as written (section 5). The threshold-transfer result can be stated formally: for a
fixed novel logit, the top known-class score of a novel image is non-decreasing in the number of
known classes while a seen image's is held by its true class, so a threshold fitted with fewer known
classes under-rejects with more (Figure 1 is the evidence).

**Contribution statement.** Section 1 lists who did what, dated and by file.

**Known limitations to state.** No fine-tuning (CLIP-Adapter undone, LoRA cut); seen-subclass
accuracy (75.98%) is the weak point and comes from near-twin species ImageNet has and we lack
images of; the offline proxy does not reproduce the test novel pool (36% of its novel subclasses are
novel superclasses).

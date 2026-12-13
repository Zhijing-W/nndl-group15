# Work log and contributions

Group 15, COMS 4776. Raw material for the report's contribution statement and its analysis
narrative. Results live in [EXPERIMENTS.md](EXPERIMENTS.md); this file records **who did what**
and **why the plan changed when it changed**.

Last updated 2026-12-12, after the frozen-backbone comparison.

---

## 1. Contributions

### Zhijing Wu (zw3155)

**Shared infrastructure** (`phase1_starter.py`, `make_figs.py`, Dec 9)
- Environment, frozen CLIP ViT-B/32 feature cache for 6,288 train + 11,180 test images, and the
  87 subclass / 3 superclass text prototypes. Committed so no one re-extracts.
- `splits.json`: 12 fixed held-out subclasses (4 per superclass, including one snake and one
  lizard as the proposal specified), 20% seen validation, leave-one-superclass-out, three seeds.
- The scikit-learn M1 reference probe, and `report()` / `estimate_lb()` / `decode()`, the scorer
  every model in the project is graded by.
- Data checks: the test release has 11,180 images, not the 12,377 of the legacy example file;
  train and test are statistically and visually the same generated distribution, so there is no
  synthetic-to-real shift.
- The four report figures.

**Novelty rules and their evaluation** (Dec 9–10)
- The MSP control (`fit_msp` / `apply_msp`), fitted on the same data with the same prior
  weighting as the novel-bias rule so only the decision form differs.
- Mistake severity, and later the unconditional hierarchical distance that replaced it as the
  comparison metric.
- Transductive prior matching (`match_prior`, `--transductive`) and the `kshift` subcommand that
  measures, under controlled conditions, both the failure it fixes and the size of the fix.

**Review of the hierarchy merge** (Dec 10)
- Three evaluation defects found and fixed; see section 3.

**Leaderboard and calibration** (Dec 12)
- Inverted the reported accuracies to measure the novel shares.
- Established that the leaderboard scores accuracy only, which invalidated the selection
  criterion both of us had been using.
- `match_rate` / the `rate_match` calibration, and the matched-operating-point re-ranking.

### Shun Yan (sy3208)

**The core comparison** (`hierarchy.py`, 398 lines, Dec 10)
- M1, M2, M3 and the shuffled M3 control on the shared feature cache, with text-initialized
  unit-norm prototypes trained by LBFGS with a mild anchor to the initial text embedding —
  the proposal's equation 3.
- Path-factorized composition with a per-node novel logit: `compose()` marginalizes the full
  paths so a root rejection forces a novel subclass, which is also what the TAs require.
- `REPTILE_GROUPS`: 4 snakes, 11 lizards, 14 subclasses attached directly. Verified against
  `subclass_mapping.csv`; it matches the proposal exactly.
- `shuffle_groups`, which permutes members while preserving both the group sizes and the
  seen / held-out counts in every branch — the control that separates semantics from depth.
- Two-fold cross-fitted calibration inside the validation split, so every scored image is
  calibrated on the other half.
- Two calibrations: a logit-odds `prior` shift and `mean_match`, which matches the mean novel
  probability on an unlabeled batch.
- Robustness across three further held-out sets, reported honestly: M3 beats the shuffled
  control on three of the four sets, not all four.
- The equal-weight M2/M3 blend.
- Restructured the project documents into English, and added the `group=` and `priors=` hooks to
  the shared scorer.

### Joint

Submission strategy, and the report.

---

## 2. How the plan changed, and why

The proposal planned a controlled study of where novelty should be declared in a label
hierarchy. That study is intact. Everything below is what the data forced us to add or drop.

### 2.1 The first number that did not fit

The phase-1 probes beat the published baseline comfortably on our own validation, which should
have been the end of phase 1. One number did not fit: on the real test set the linear probe
called only **3.7%** of images a novel superclass, where the baseline row implied about 28%.

The cause was a mismatch we had built in ourselves. A novel superclass cannot be simulated
without hiding one, so the rule is calibrated under leave-one-superclass-out, where only **two**
superclasses are known, and then applied at test time, where **three** are. A novel image's top
known-class score is the maximum over K wrong guesses and grows with K; a seen image's is held up
by its true class and does not. The margin the threshold has to sit in shrinks from 8.34 at K=1
to 1.31 at K=75, so a bar calibrated at small K sits too low at large K.

Three independent measurements agreed: the K curve itself, the test rejection rate, and the prior
sweep, where the bias rule needs a fitting prior of 0.8 to reach its best estimated CE while MSP's
optimum sits at 0.2, next to the true prior. The bias rule was compensating for a known bias.

**Added, not in the plan:** transductive prior matching, and the `kshift` experiment that
validates it where labels exist. Cross-entropy falls 18–66% where the shift is large and 0–6% in
the controls where K does not change, which is the signature of a fix for that specific defect
rather than a free parameter being tuned.

### 2.2 The MSP control turned out to prove more than intended

MSP was added as the obvious control: if a one-line threshold matches the fitted novel logit, the
machinery earns nothing. At the superclass level the two rank **identically** — Spearman exactly
1.0 under LOSO. That is not a coincidence. With two known classes the binary logits are symmetric,
so both `logsumexp` and `max softmax` are strictly monotone in their gap. They diverge only at
the subclass level, where the fitted bias wins on AUROC, 0.891 against 0.860.

The fitted bias also turned out to **be** the energy score: `P(novel)` is monotone in
`logsumexp(z/tau)`, so Spearman against it is exactly 1.0. We had implemented one of the
proposal's cited baselines without noticing.

This sharpened the thesis: *the functional form of the novelty rule barely moves the ranking;
what it moves is the calibration.* A separate probe closed the question — k-NN feature density
ranks clearly worse (0.755 against 0.893), so the detector is at its ceiling and only the cut
point was left to move.

### 2.3 Severity had no room at two levels, which raised the stakes on M3

Under forced closed-set choice, only **0.5–0.7%** of mistakes cross a superclass, even for
zero-shot, which gets 30% of subclasses wrong. CLIP features already respect the superclass
boundary, so on a two-level tree severity sits at its floor and the hierarchy has nothing to win
there. Any benefit from M2 or M3 therefore has to come from the novelty decision — and the only
place severity can still discriminate is *inside* a superclass, which is exactly what M3's
WordNet grouping provides. The `group=` hook was left in the scorer for that.

### 2.4 Dropped, and why

LoRA was cut early as outside the core question. Multi-crop was demoted to an optional check:
the images are 64x64 upscaled 3.5x, so cropping removes information. CLIP-Adapter and the
two-stage max-cosine calibrator remain promised but undone; the leverage arithmetic is in
section 4.

---

## 3. What the review of the hierarchy merge found

Three defects, all on the evaluation side, none in the modelling.

**Mistake severity inverted the ranking.** Severity averages over mistakes only, so a model that
makes more of them can post a lower severity when its extra mistakes are near ones. The shuffled
control read best at 1.7415 against M3's 1.8215 while being worse on closed-set accuracy, AUROC
and estimated CE. `sub_hdist` averages the same distance over every seen image, scoring a correct
answer as zero, and orders the models the way every other metric does.

**The shipped calibration had never been scored.** The table ranked models under `prior` while the
export shipped `mean_match`. Scoring `mean_match` offline needed care: it must target the scored
batch's own novel share, because forcing a validation fold that is 47% novel to average 0.79
measures the gap between two batches rather than the method, and collapses estimated superclass
accuracy to 0.65. Scored correctly, the ranking is stable across calibrations.

**A reported gap was noise.** The table carried bare means over three seeds. The seeds share a
training split, so the models are paired and the per-seed difference is the honest read. M2 over
M1 changes sign across seeds and its mean gap is smaller than M2's own spread. M3 over the
shuffled control holds on every seed at roughly three times the spread. `hierarchy.py` now prints
the paired differences with a sign-flip warning.

The conclusion we can defend is therefore narrower and more interesting than the one the means
suggested: **depth alone does not reliably help; the semantics of the grouping do.** The shuffled
tree, with the same shape, depth and group sizes but the wrong members, is the worst of the five
models — below even the flat M1.

---

## 4. What attempt 1 taught us

Submitted `m3_mean_match` on Dec 11. Superclass 88.10 / 92.84 / 76.08, subclass
86.55 / 59.07 / 93.97 (overall / seen / unseen).

**The priors are now measured, not assumed.** `overall = (1-p)*seen + p*unseen` holds for any
submission, so the reported triple inverts to p_sup = **0.2828** and p_sub = **0.7874**. The
baseline row gives 0.2827 and 0.7875 by the same identity — two unrelated models agreeing to
three decimals, which is what the algebra predicts and which also shows the baseline was scored
on this same 11,180-image release.

**Our offline estimates were wrong in an informative pattern.** Superclass accuracy was
overestimated by 10.6 points; subclass accuracy was *under*estimated by 5.2. The components
explain it: subclass seen was over by 19.2 while subclass novel was under by 11.9, and with 78.74%
of the weight on novel the underestimate wins. The reason the novel side was underestimated
reverses an assumption we had carried for days — our simulated novel subclasses are 12 hidden
breeds inside known superclasses and are *harder* to reject than the real pool, 36% of which comes
from novel superclasses where a fish is obviously none of the 87.

**Both knobs were off, in opposite directions**, by 2–3.5 points: under-rejecting at the
superclass level costs unseen accuracy, over-rejecting at the subclass level costs seen accuracy.

**The leaderboard scores accuracy only** — six figures, no cross-entropy, no channel for
probabilities. Model selection up to this point had been argued on estimated CE, which is not
scored. Redoing it on accuracy exposed one more operating-point trap: under `prior` M1 appeared to
rank first, but there each model rejects at its own rate and the hardest rejecter is flattered by
the 78.74% weight on novel images. Held at the same decoded rate by `rate_match`, M1 falls to
fourth and the order matches the CE ranking. The paired verdicts are unchanged under the new
metric, which is the strongest evidence we have that they are real.

This also settles the leverage question for the remaining time. Overall subclass accuracy is
`0.21 x seen + 0.79 x novel`. Driving closed-set accuracy from 0.9435 to a perfect 1.0 would be
worth about 0.9 points; moving the novel side by 5 points is worth about 3.4. Calibration
dominates fine-grained accuracy by roughly four to one on this metric, which is why the
adapter work has stayed last in the queue.

---

## 5. Corrections we made along the way

Kept deliberately, because the report is graded in part on honesty about weaknesses.

| Claim | Correction |
| --- | --- |
| MSP looks better than the fitted bias | It was never a better ranker, only better calibrated by accident. At the superclass level the two rank identically. |
| Our simulated novelty is too easy | True at the superclass level, false at the subclass level: hidden breeds are harder to reject than real novel subclasses, 36% of which come from novel superclasses. |
| The novel share can be estimated from test features (~0.49) | Wrong, biased up because held-out subclasses are poor stand-ins for the reference distribution. The measured value is 0.2828. |
| First severity implementation | Degenerate: joint decoding pins the subclass inside the predicted superclass, so severity was a constant 1.0 with 2–5% coverage. Rewritten as closed-set forced choice. |
| First offline scoring of `mean_match` | Targeted the test prior on a validation fold with a different novel share, which collapsed estimated superclass accuracy to 0.65. It must target the batch's own share. |
| M6 (WordNet for reptile, k-means for dog) is the best tree | Only on the shared split. Its per-superclass choice was made on that split's held-out classes; on the other three sets M6 loses to M3 on both backbones (section 12b). |
| With B/16 features grouping becomes harmful | Only on the shared split. Over four held-out sets M3 still beats ungrouped M2 under the mixed backbone, 10 of 12 paired runs; the grouping gain shrinks from +1.28 to +0.93 points but does not reverse. |
| The regenerated attempt-1 file is identical | It was not: `TEST_PRIOR` had been updated in between, so the rebuild predicted 26.8% novel superclasses against the submitted 26.5%. The exact file is frozen under `runs/submitted/`. |

---

## 6. Proposal checklist

Every commitment in `Group15_Proposal.pdf`, checked against the code on 2026-12-12.

### Method — done

| Proposal | Where | Note |
| --- | --- | --- |
| Eq. 1, per-node novel child with its own `(b_v, tau_v)` | `hierarchy.py` `Scores.fit`, `compose` | Fitted per node via `fit_novelty` |
| Eq. 2, path-factorized leaf and novel-subclass probabilities | `hierarchy.py` `compose` | A root rejection forces a novel subclass |
| Eq. 3, stage one trained without the novel child | `hierarchy.py` `cosine_scores` | Text-initialized unit-norm prototypes, LBFGS, cross-entropy over known children only, plus a 0.05 anchor to the initial text embedding |
| Stage two, `(b_v, tau_v)` fitted on held-out classes | `hierarchy.py`, two-fold cross-fitted inside validation | |
| Adaptation level (i): train only `w_u` on frozen `f(x)` | `cosine_scores` | This is the setting the whole study runs in |
| M1 flat, M2 super→sub, M3 + WordNet groups | `hierarchy.py` `MODELS` | `REPTILE_GROUPS`: 4 snakes, 11 lizards, 14 direct — verified against `subclass_mapping.csv` |
| Shuffled-group control, same sizes | `shuffle_groups` | Also preserves seen / held-out counts per branch |
| Decode `argmax` over valid `(s, c)` pairs | `phase1_starter.py` `decode` | |
| Vary `b_v` for prior-shift sensitivity | `--sweep`, Figure 2 | |

### Validation and reporting — done

| Proposal | Status |
| --- | --- |
| 4 held-out subclasses per superclass, including one snake and one lizard | Done: thunder snake (35) and alligator lizard (57) among the 12 |
| 20% of seen images | Done |
| Each superclass held out in turn | Done, LOSO |
| 3 seeds | Done |
| Leaderboard metrics | Done, `report()` |
| Novelty AUROC | Done, `sub_novel_auroc` |
| Mistake severity | Done, plus `sub_hdist`, which is the one that orders models correctly |

### Novelty rules — one of two controls done

| Proposal | Status |
| --- | --- |
| Fitting `(b_v, tau_v)` | Done. It also turns out to be the energy score of reference [5]: `P(novel)` is monotone in `logsumexp(z/tau)`, Spearman exactly 1.0 |
| (i) MSP thresholding | Done, `fit_msp` / `--rules msp`, wrapped in a logistic map so it yields probabilities |
| (ii) Two-stage logistic calibrator on **max cosine similarity**, estimating `a` and `b_s` | **Partial.** The functional form `P(known) = sigmoid(a*m + c)` exists in `fit_msp`, but on the max *softmax probability* rather than max cosine, and applied per level rather than composed along the path as `Psup(s) = a*q_s`, `Psub(c) = a*q_s*b_s*q_{c|s}` |

### Adaptation — not done

| Proposal | Status | Why it has stayed last |
| --- | --- | --- |
| (ii) CLIP-Adapter, shared bottleneck or decoupled coarse/fine | **Not done** | Overall subclass accuracy is `0.21*seen + 0.79*novel`. Taking closed-set accuracy from 0.9435 to a perfect 1.0 is worth about 0.9 points; moving the novel side 5 points is worth about 3.4. Calibration outweighs fine-grained accuracy roughly four to one on this metric. It also has a falsifiable prediction worth testing: adapting on seen classes should raise closed-set accuracy and lower novelty AUROC, which with 78.74% of the weight on novel would be a net loss |
| (iii) LoRA in the last two ViT blocks | **Cut**, by an explicit decision before phase 1 | Outside the core question; future work |
| Multi-crop inference over the full image plus four corner crops | **Not done.** `--crops 5` exists in `extract`; only `crops: 1` was ever built | The images are 64x64 upscaled 3.5x, so corner crops remove information rather than adding views |

### Added, not in the proposal

Transductive prior matching and the `kshift` experiment (section 2.1); `rate_match` (section 4);
`sub_hdist`; the paired per-seed reporting; measuring the novel shares from a graded submission.

### Roles versus the proposal

The proposal assigned Zhijing the adapters, LoRA and multi-crop, and Shun the trees, controls,
calibrators and prior-shift analysis. In practice Zhijing took the shared infrastructure,
scorer, novelty rules and calibration, and Shun took the trees and controls. Prior-shift analysis
moved to Zhijing; the adapter work Zhijing was assigned is the main thing undone. The report's
contribution statement should describe what happened, not what was planned.

## 7. State after attempt 1

Used 1 of 5 graded submissions. Leaderboard closes Dec 18; the report is due Dec 14, so anything
that appears in the report must be submitted before then.

- **Attempt 2**: `runs/hierarchy/test_pred_m3_rate_match.csv`. Same model as attempt 1 with only
  the calibration changed, so the difference between the two graded results isolates the effect of
  matching the decoded rate on real test data.
- **Open**: the course CNN demo has never been run, which leaves the report with no non-CLIP point
  of comparison. CLIP-Adapter and the two-stage max-cosine calibrator are promised in the proposal
  and undone.

## 8. Shun's model-side comparison

- Compared frozen CLIP ViT-B/16 and ViT-B/32 with the same M3 tree, three paired seeds per holdout, and matched hard novelty rates. Kept the cached B/32 features for the control after reproducing a subset against the published weights.
- Full B/16 hurt the superclass detector on every shared seed. It improved the shared subclass accuracy estimate from 80.08% to 81.02%, with mixed seed-level effects.
- Tried B/32 at the root and B/16 below it. The mixed tree preserved the B/32 superclass metrics and improved estimated subclass accuracy on all four holdout means. The gain averaged 1.93 points over twelve paired comparisons, with ten positive differences. See [Experiment 12](EXPERIMENTS.md#12-frozen-backbone-comparison).
- Generated and validated the mixed test export at the hard novelty rates from the archived first submission. This is an ungraded backbone comparison candidate. Submission timing and calibration choices remain a team decision.

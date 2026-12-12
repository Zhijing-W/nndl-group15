# COMS 4776 Group 15 project notes

Zhijing Wu (zw3155) and Shun Yan (sy3208). Teaching assistant mentor: Vaishnavi. The 4–6 page NeurIPS-style report and reproducible code are due December 14 at 2 p.m. on Gradescope. List each team member's contributions.

## Task and evaluation

- Predict a superclass and subclass for each 64×64 image. An unseen rattlesnake is `(reptile, novel)`. A cat is `(novel, novel)`.
- Published CLIP ViT-B/32 baseline: superclass accuracy 80.42% (99.14% seen, 32.91% novel), CE 1.36. Subclass accuracy 13.10% (60.75% seen, 0.24% novel), CE 4.44.
- Each level has overall, seen, and novel accuracy. Cross-entropy is calculated across all images. Project grading emphasizes methods and analysis.
- The course data includes image folders, class mappings, `train_data.csv`, a CNN demo, and an example hard-label CSV. The current test release contains 11,180 images. The example contains 12,377 rows.

## Agreed design

- Use frozen CLIP ViT-B/32 and the committed full-image feature cache. Compare M1, M2, M3, and shuffled M3 on the same splits with the same fitted novel-logit rule.
- Use LOSO to calibrate novel superclasses. Held-out subclasses still belong to known superclasses.
- The 12 held-out subclasses are reptile 35/57/15/63, dog 10/85/46/65, and bird 4/41/59/28. The three seeds use these same subclasses and resample seen validation images.
- Use image-level novelty priors. **Measured on 2026-12-11 from leaderboard attempt 1: p_sup = 0.2828, p_sub = 0.7874.** Inverted from overall/seen/unseen accuracy, which the leaderboard reports; the identity holds for any submission. These confirm the earlier estimates from the baseline row (0.2827 / 0.7875) to three decimals.
- **The leaderboard scores accuracy only — six figures (overall/seen/unseen x super/sub). There is no cross-entropy and no way to upload probabilities.** Confirmed by reading the site's JS bundle: `entropy`, `logloss`, `probability` and `.npy` appear zero times. Select models on accuracy, and match the predicted novel RATE rather than the mean probability. 5 graded submissions per team, stated on the page; 1 is used.
- Keep probability outputs normalized per level. Decode valid pairs for hard labels. The superclass and subclass novel IDs are 3 and 87.
- Write the shared results and figures alongside experiments. LoRA is outside the core scope. A five-crop check, a larger backbone, and adapters are optional after the core comparison.

## Shared interfaces

- `feats_c1/` contains `train_feats.npy` (N, 1, 512, ordered by `train_data.csv`), `test_feats.npy`, `text_sub.npy`, `text_sup.npy`, `meta.json`, and `test_names.txt`.
- `splits.json` contains row numbers for the main and LOSO splits.
- Models emit `P_sup` (N, 4) and `P_sub` (N, 88), in mapping order. Use `report()` and `estimate_lb()` from `phase1_starter.py`.

## Phase 1 and report responsibilities

- Zhijing completed feature extraction, shared splits, the scikit-learn M1 reference, bias and MSP calibrators, mistake severity, and the simulation of transferring a novelty rule between different known-class counts. See the README for setup and regeneration. On Mac, use `--workers 0` for extraction.
- Shun's core comparison uses text-initialized cosine heads for M1, M2, M3, and shuffled M3. M3 adds snake and lizard groups within reptile. All models are evaluated against the same semantic severity tree.
- Zhijing owns the combined results and prior sensitivity analysis. The two-stage max-cosine calibrator and CLIP-Adapter were proposed as additional experiments. A ViT-B/16 run could test finer patch resolution on the 64×64 images if the same backbone is used for all compared architectures.
- The original submission plan reserved attempt 1 for `runs/m1/test_pred_linear_tr.csv`, attempts 2–4 for models chosen on offline evidence, and attempt 5 as a reserve. Separate overall, seen, and novel accuracy may allow the team to estimate the test novelty shares. See [EXPERIMENTS.md](EXPERIMENTS.md#10-submission-budget).

## Interpretation

- Phase-1 validation used two known superclasses per LOSO fit, while test has three. The linear bias model originally predicted only 3.7% novel superclasses on test, compared with 25.7% for MSP. Bias had lower proxy superclass CE (0.098 vs. 0.369). A hard-prior shift moved the bias model to 27.1%.
- For the phase-1 symmetric binary superclass logits, bias and MSP induce the same novelty ranking during LOSO. Their calibration differs. At subclass level, bias/energy scored 0.891 AUROC, MSP 0.860, and 1-NN feature density 0.755 in the seed-0 probe.
- Reweighted offline estimates use held-out subclasses from known superclasses for subclass novelty. LOSO supplies a separate superclass novelty proxy. Neither measures test performance directly.
- Reptile includes amphibians and triceratops. Phase-1 linear predictions assigned more test images to reptile than the zero-shot model. The hierarchy comparison examines whether a more specific partition improves that part of the label space.
- In the phase-1 closed-set subclass probes, about 0.5–0.7% of mistakes crossed a superclass. A shared three-level severity metric distinguishes errors inside the same snake or lizard group from other within-superclass errors.
- The project handout weights quality at 40%, originality at 25%, clarity at 30%, and significance at 5%. Use model equations and the class-count shift experiment to support the analysis.

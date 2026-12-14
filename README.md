# Group 15 — Where to Say "Novel" in a Label Hierarchy

COMS 4776 course project by Zhijing Wu (zw3155) and Shun Yan (sy3208).

Each 64×64 image needs two labels: a superclass (bird, dog, reptile, or novel) and a subclass (one of 87 known labels or novel). We compare a flat model (M1), a superclass-to-subclass tree (M2), and a tree with semantic reptile groups (M3). A shuffled M3 control preserves the structure and group sizes while changing membership.

See [EXPERIMENTS.md](EXPERIMENTS.md) for results, figures, and interpretation (start with its
"Read this first" page), and [WORKLOG.md](WORKLOG.md) for why each change was made and who made it.

## Final pipeline (leaderboard attempt 4: superclass 99.60%, subclass 91.25%)

All models are frozen. The large feature caches are not committed; the first block regenerates them
(roughly an hour for ViT-H/14 and 35 minutes for ConvNeXt on an Apple-silicon GPU; use
`--device cuda` or `cpu` elsewhere).

```bash
uv pip install --python .venv/bin/python open_clip_torch torch torchvision timm nltk \
    numpy pandas scipy scikit-learn matplotlib
D=Released_Data_NNDL_2025
P=.venv/bin/python
$P -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"

# 1. features and text banks
$P phase1_starter.py extract --data $D --train_dir $D/train_images --test_dir $D/test_images \
    --out feats_h14 --arch ViT-H-14-quickgelu --pretrained dfn5b --bs 32 --device mps
$P imagenet_vocab.py --save-bank --feats feats_h14 --device mps           # ImageNet class names
$P imagenet_vocab.py --save-bank --exact --feats feats_h14 --device mps   # generation-prompt format
$P extract_in22k.py --out feats_cnx22k                                     # ConvNeXt-L ImageNet-22k

# 2. attempt 4 -> runs/attempt4_final/test_pred_m2_rate_match.csv
$P hierarchy.py --data $D --feats feats_h14 --feats-scale 100 \
    --root-feats feats_h14 --root-scale 100 --vocab-root --root-bank imagenet_text.npy \
    --bank imagenet_text_exact.npy --vocab-sub --vocab-sub-weight 0.5 \
    --knn-weight 2 --crowd-weight 3 --aux-feats feats_cnx22k --img-from-aux \
    --models m2 --target-sup 0.2828 --target-sub 0.80 --no-mean-match --out runs/attempt4_final
```

Attempt 3 is the same command with `--bank imagenet_text.npy` and without `--knn-weight`,
`--crowd-weight`, `--aux-feats` and `--img-from-aux`. For offline evaluation add `--validation-only`
and `--splits` with `splits.json` or one of `runs/combo/splits/h10{1,2,3}.json`; `hierarchy.py`
prints paired per-seed differences. The uploaded files are frozen in `runs/submitted/`.

Options that were tried and are off by default: `--w22` (22k classifier novelty), `--smooth`
(label propagation), an extended WordNet bank (`imagenet_vocab.py --extend`), and the
super-resolution pilot in `runs/sr/`; EXPERIMENTS.md sections 15–17 explain why.

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python numpy pandas scipy scikit-learn torch matplotlib
```

The repository includes the full-image CLIP cache and shared splits. Download the course data from CourseWorks and extract it into `Released_Data_NNDL_2025/`, or pass its location with `--data`.

## Run the hierarchy comparison

```bash
D=Released_Data_NNDL_2025
.venv/bin/python hierarchy.py --data "$D" --out runs/hierarchy --mean-match --blend
```

The command trains all four models on frozen CLIP features for the three shared seeds. It writes per-seed and average validation metrics, grouping and prior settings, and test exports. Use `--models m2 m3 m3_shuffled` to select model variants or `--validation-only` to skip test export. `--blend` adds an equal-weight average of the M2 and M3 subclass probabilities with their shared superclass output.

- `empirical` fits the proposal's novel logit and temperature at each decision using the image-level calibration mix. The subclass calibrators are cross-fitted inside the shared validation split. The root calibrator uses held-out superclasses.
- `prior` shifts novelty odds toward 28% novel superclasses and 79% novel subclasses by default. For trees the subclass shift targets the novel rate within known superclasses. Override the two priors with `--sup-prior` and `--sub-prior`.
- `mean_match` is an optional test-only variant. It matches mean novel probability on the unlabeled test batch to each target prior. The hard novel prediction rate can differ because the CSV uses valid-pair decoding.

The hierarchy models use the same text-initialized cosine head, fitted bias rule, and shared scorer. The historical scikit-learn M1 in `phase1_starter.py` is an additional reference. The semantic tree groups four snake and eleven lizard subclasses and attaches the other reptile subclasses directly. The shuffle also preserves how many held-out subclasses enter each branch.

### Test files

Each variant exports `test_pred_<variant>.csv`, `test_Psup_<variant>.npy`, and `test_Psub_<variant>.npy` in the same image order. The CSV has the three columns shown in the released example: `image`, `superclass_index`, and `subclass_index`. It contains one row per actual test image, for 11,180 rows. The arrays preserve normalized probabilities in mapping order for cross-entropy. Check the live submission form for how it accepts probabilities.

### Regenerate phase 1 and the figures

Install `open_clip_torch` and `torchvision` only if you need to regenerate the features.

```bash
D=Released_Data_NNDL_2025
.venv/bin/python phase1_starter.py extract --data "$D" --train_dir "$D/train_images" --test_dir "$D/test_images" --out feats_c1
.venv/bin/python phase1_starter.py splits --data "$D" --out splits.json
.venv/bin/python phase1_starter.py baseline --data "$D" --feats feats_c1 --splits splits.json --out runs/m1 --sweep --transductive
.venv/bin/python phase1_starter.py kshift --data "$D" --feats feats_c1 --splits splits.json --out runs/m1
.venv/bin/python make_figs.py
```

Skip `extract` and `splits` to use the committed files. The default `--workers 0` is the safest extraction setting on macOS. The original full CPU extraction took about 15 minutes, the baseline about a minute, and the separate `kshift` experiment about three minutes. Figures are written to `figs/` as PNG files and vector PDFs for the report.

## Shared inputs and outputs

| File | Shape or contents |
| --- | --- |
| `feats_c1/train_feats.npy` | (6,288, 1, 512), L2-normalized float16, ordered as `train_data.csv` |
| `feats_c1/test_feats.npy` | (11,180, 1, 512), L2-normalized float16, ordered as `test_names.txt` |
| `feats_c1/text_sub.npy` | (87, 512) subclass text prototypes |
| `feats_c1/text_sup.npy` | (3, 512) superclass text prototypes |
| `feats_c1/test_names.txt` | Sorted test filenames, one per line |
| `feats_c1/meta.json` | Backbone, pretrained weights, view count, and CLIP logit scale |
| `splits.json` | Row numbers in `train_data.csv`. Each seed has a main split and one leave-one-superclass-out fold per superclass. |

All models return `P_sup` (N, 4) and `P_sub` (N, 88) in mapping-file order. The novel IDs are 3 and 87. `report()` scores accuracy and cross-entropy. `estimate_lb()` reweights the offline seen and novel components to the expected test mix.

## Phase 1 novelty rules

`baseline --rules` selects the novelty rule. Both rules use the same image-level weighted cross-entropy objective.

- `bias` adds a fixed novel logit to the known logits and fits temperature and bias.
- `msp` applies a logistic map to the maximum known-class softmax probability to produce a probabilistic known-versus-novel decision.

The bias exports have no rule suffix. The other exports have a suffix such as `_msp`. The optional `--transductive` adds a `_tr` variant that matches the hard novel rate before valid-pair decoding. See the controlled `kshift` experiment for how a change in the number of known classes affects transfer.

| Metric | Meaning |
| --- | --- |
| `sub_acc_closed` | Subclass accuracy when forcing a known-class prediction on seen examples |
| `sub_severity` | Distance to the lowest common ancestor among closed-set subclass mistakes |
| `sub_sev_cross_super` | Share of subclass mistakes that cross a superclass boundary |
| `sub_false_novel` | Rate at which the subclass probability argmax rejects seen subclasses |

The hierarchy comparison uses the same semantic reference tree for severity across all models. Distance 1 is within a semantic group, 2 is elsewhere in the same superclass, and 3 crosses superclasses.

## Data notes

- Training and test IDs are contiguous. The released example CSV has 1,197 extra IDs from an earlier version. Use the actual test filenames.
- The train and test files share resolution, encoding, and broadly similar sampled image style. Their class composition differs.
- The estimated test novelty shares come from the published baseline's overall, seen, and novel accuracy. The competition handout describes separate accuracy and cross-entropy metrics for the two levels.

## Contributions

- Zhijing Wu built the feature cache, splits, scoring, and phase-1 flat reference, and investigated prior and class-count shifts.
- Shun Yan implemented the controlled cosine-head comparison and calibrated M2, M3, and the shuffled tree using the shared infrastructure.

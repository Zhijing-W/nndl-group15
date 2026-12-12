#!/usr/bin/env python3
"""Phase-1 tools for the COMS 4776 transfer-learning project (Group 15).

Sub-commands
  extract   cache frozen CLIP image features (train/test) and text prototypes   [GPU or CPU]
  kshift    controlled measurement of the K shift (a novelty rule fitted with few known
            classes and applied with more) and of the transductive fix     [cheap, CPU]
  splits    write splits.json: fixed held-out subclasses + per-seed main / LOSO splits
            (row numbers of train_data.csv). Every model in the project uses this file.
  baseline  zero-shot CLIP and a flat linear probe (M1, sklearn reference) on the cached
            features; fit novel bias b and temperature tau per level (Eq. 1, flat case);
            print validation metrics and an *estimated leaderboard score*; write a test
            submission. With --sweep, also run the prior-shift sweep. --rules picks the
            novelty rule: 'bias' (Eq. 1) and/or 'msp' (max-softmax control, Hendrycks &
            Gimpel 2017). Metrics include mistake severity (Bertinetto et al. 2020).

Interface for other models (M2/M3, adapters): return P_sup (N, 4) and P_sub (N, 88),
columns ordered as superclass_mapping.csv / subclass_mapping.csv, novel = 3 / 87.
Then report() and estimate_lb() below score them exactly like the leaderboard.

Examples
  pip install open_clip_torch torch torchvision pandas scikit-learn scipy
  python phase1_starter.py extract  --data . --train_dir train_images --test_dir test_images --out feats_c1
  python phase1_starter.py splits   --data . --out splits.json
  python phase1_starter.py baseline --data . --feats feats_c1 --splits splits.json --out runs/m1 --sweep
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

N_SUPER, NOVEL_SUPER = 3, 3
N_SUB, NOVEL_SUB = 87, 87
SUPER_NAMES = ["bird", "dog", "reptile"]
# Novel share of TEST images. MEASURED, not assumed: the leaderboard reports overall / seen /
# unseen accuracy, and overall = (1-p)*seen + p*unseen holds for any submission, so one graded
# submission inverts it. Our 2026-12-11 entry (88.10 / 92.84 / 76.08 and 86.55 / 59.07 / 93.97)
# gives p_sup = 0.2828 and p_sub = 0.7874. The competition doc's CLIP baseline row gives 0.2827
# and 0.7875 by the same identity, so the two agree and the baseline was scored on this same
# 11,180-image test set. A feature-space mixture estimate had said ~0.49 for p_sup; it was wrong,
# biased up because our held-out subclasses are poor stand-ins for real novel classes.
TEST_PRIOR = {"sup": 0.2828, "sub": 0.7874}
# Fixed pseudo-novel subclasses, 4 per superclass, spread over semantic groups.
DEFAULT_HELD = [35, 57, 15, 63,   # reptile: thunder snake, alligator lizard, mud turtle, bullfrog
                10, 85, 46, 65,   # dog: Lakeland terrier, miniature schnauzer, papillon, beagle
                4, 41, 59, 28]    # bird: great grey owl, redshank, house finch, black grouse
# Same wording as the 'description' column of train_data.csv (looks like the image-generation prompt).
DESC_TMPL = ("nature photograph of a {sup}, specifically a {sub}, centered composition, "
             "photorealistic, 8k, the animal is fully visible within frame and not cut off")


# ----------------------------------------------------------------------------- data
def read_csv(path):
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip()
    return df


def load_meta(data_dir):
    train = read_csv(os.path.join(data_dir, "train_data.csv"))
    subs = read_csv(os.path.join(data_dir, "subclass_mapping.csv")).sort_values("index")
    sub_names = subs["class"].tolist()[:N_SUB]
    parent = train.groupby("subclass_index")["superclass_index"].first().reindex(range(N_SUB)).to_numpy()
    assert not np.isnan(parent.astype(float)).any(), "some subclass has no training image"
    return train, sub_names, parent.astype(int)


def index_images(root):
    out = {}
    for d, _, files in os.walk(root):
        if "__MACOSX" in d:
            continue
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("._"):
                out[f] = os.path.join(d, f)
    return out


def _sort_key(name):
    stem = os.path.splitext(name)[0]
    return (0, int(stem), "") if stem.isdigit() else (1, 0, stem)


class ImageDS:
    """Map-style dataset (no torch base class needed). Returns (n_crops, 3, H, W)."""

    def __init__(self, paths, preprocess, n_crops):
        self.paths, self.preprocess, self.n_crops = paths, preprocess, n_crops

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        img = Image.open(self.paths[i]).convert("RGB")
        views = [img]
        if self.n_crops == 5:  # full image + four 75% corner crops
            w, h = img.size
            cw, ch = int(w * 0.75), int(h * 0.75)
            views += [img.crop((x, y, x + cw, y + ch)) for x in (0, w - cw) for y in (0, h - ch)]
        return torch.stack([self.preprocess(v) for v in views])


# ----------------------------------------------------------------------------- extract
def cmd_extract(a):
    import torch
    import open_clip

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(a.arch, pretrained=a.pretrained, device=dev)
    model.eval()
    tok = open_clip.get_tokenizer(a.arch)
    train, sub_names, parent = load_meta(a.data)
    os.makedirs(a.out, exist_ok=True)

    @torch.no_grad()
    def encode(paths):
        dl = torch.utils.data.DataLoader(ImageDS(paths, preprocess, a.crops),
                                         batch_size=a.bs, num_workers=a.workers)
        out = []
        for i, x in enumerate(dl):  # x: (B, C, 3, H, W)
            B, C = x.shape[:2]
            f = model.encode_image(x.flatten(0, 1).to(dev)).float()
            f = f / f.norm(dim=-1, keepdim=True)
            out.append(f.view(B, C, -1).cpu().numpy())
            if i % 10 == 0:
                print(f"  batch {i}/{len(dl)}", flush=True)
        return np.concatenate(out).astype(np.float16)

    @torch.no_grad()
    def encode_text(prompts):
        t = model.encode_text(tok(prompts).to(dev)).float()
        return (t / t.norm(dim=-1, keepdim=True)).cpu().numpy()

    meta = dict(arch=a.arch, pretrained=a.pretrained, crops=a.crops,
                logit_scale=float(model.logit_scale.exp().item()))
    meta_path = os.path.join(a.out, "meta.json")
    if (a.train_dir is None or a.test_dir is None) and os.path.isfile(meta_path):
        with open(meta_path) as f:
            previous = json.load(f)
        if meta != previous:
            raise ValueError("This directory contains a different feature cache. Choose a new --out.")

    if a.train_dir is not None:
        tr_idx = index_images(a.train_dir)
        missing = [n for n in train["image"] if n not in tr_idx]
        assert not missing, f"{len(missing)} train images not found, e.g. {missing[:3]}"
        print("train images:", len(train), flush=True)
        np.save(os.path.join(a.out, "train_feats.npy"), encode([tr_idx[n] for n in train["image"]]))

    if a.test_dir is not None:
        te_idx = index_images(a.test_dir)
        test_names = sorted(te_idx, key=_sort_key)
        if not test_names:
            raise ValueError(f"No test images found in {a.test_dir}")
        print("test images:", len(test_names), flush=True)
        np.save(os.path.join(a.out, "test_feats.npy"), encode([te_idx[n] for n in test_names]))
        with open(os.path.join(a.out, "test_names.txt"), "w") as f:
            f.write("\n".join(test_names))

    sub_prompts = [DESC_TMPL.format(sup=SUPER_NAMES[parent[i]], sub=sub_names[i]) for i in range(N_SUB)]
    sup_prompts = [f"nature photograph of a {s}, photorealistic, 8k" for s in SUPER_NAMES]
    np.save(os.path.join(a.out, "text_sub.npy"), encode_text(sub_prompts))
    np.save(os.path.join(a.out, "text_sup.npy"), encode_text(sup_prompts))
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    print("saved to", a.out, meta)


# ----------------------------------------------------------------------------- splits
def build_splits(y_sup, y_sub, parent, held, seeds, val_frac=0.2):
    """Main split: held-out subclasses + val_frac of seen images = val; the rest = train.
    LOSO split (per superclass s): s is the pseudo-novel superclass; val = all of s plus
    val_frac of the other two superclasses; train = the rest of the other two."""
    held = [int(h) for h in held]
    for s in range(N_SUPER):
        assert sum(parent[h] == s for h in held) >= 1, f"no held-out subclass in superclass {s}"
    is_held = np.isin(y_sub, held)
    seen = np.where(~is_held)[0]
    out = {"note": "indices are 0-based row numbers of train_data.csv",
           "held_out_subclasses": held, "test_novel_prior": TEST_PRIOR, "val_frac": val_frac, "seeds": {}}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        val_seen = rng.choice(seen, int(val_frac * len(seen)), replace=False)
        main = {"train": np.setdiff1d(seen, val_seen),
                "val": np.sort(np.concatenate([val_seen, np.where(is_held)[0]]))}
        loso = {}
        for s in range(N_SUPER):
            kn = np.where(y_sup != s)[0]
            va_kn = rng.choice(kn, int(val_frac * len(kn)), replace=False)
            loso[s] = {"train": np.setdiff1d(kn, va_kn),
                       "val": np.sort(np.concatenate([va_kn, np.where(y_sup == s)[0]]))}
        out["seeds"][seed] = {"main": main, "loso": loso}
    return out


def save_splits(sp, path):
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, np.ndarray):
            return o.astype(int).tolist()
        return o
    with open(path, "w") as f:
        json.dump(conv(sp), f)


def load_splits(path):
    sp = json.load(open(path))
    seeds = {}
    for seed, d in sp["seeds"].items():
        seeds[int(seed)] = {
            "main": {k: np.asarray(v, int) for k, v in d["main"].items()},
            "loso": {int(s): {k: np.asarray(v, int) for k, v in f.items()} for s, f in d["loso"].items()}}
    sp["seeds"] = seeds
    return sp


def cmd_splits(a):
    train, _, parent = load_meta(a.data)
    sp = build_splits(train["superclass_index"].to_numpy(), train["subclass_index"].to_numpy(),
                      parent, a.held, a.seeds, a.val_frac)
    save_splits(sp, a.out)
    m = sp["seeds"][a.seeds[0]]["main"]
    print(f"wrote {a.out}: held-out {sp['held_out_subclasses']}; seed {a.seeds[0]}: "
          f"train {len(m['train'])}, val {len(m['val'])}")


# ----------------------------------------------------------------------------- model pieces
def softmax_with_novel(z, tau, b):
    """Flat case of Eq. (1): z (N, K) known-class logits -> (N, K+1), last column = novel."""
    z = np.concatenate([z / tau, np.full((len(z), 1), b)], 1)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_tau_b(z, target, novel_prior):
    """Fit (tau, b) by weighted CE. target in [0, K]; K means novel.
    Novel and seen samples are reweighted at the IMAGE level so the novel share equals
    novel_prior (the expected test mix), because CE is averaged over test images.
    With a = 1/tau the logits [a*z, b] are linear in (a, b), so the loss is convex:
    one L-BFGS run finds the optimum."""
    from scipy.optimize import minimize
    N, K = z.shape
    nov = target == K
    frac = nov.mean()
    assert 0 < frac < 1, "need both seen and novel samples to fit b"
    w = np.where(nov, novel_prior / frac, (1 - novel_prior) / (1 - frac))
    rows = np.arange(N)
    z_t = np.where(nov, 0.0, z[rows, np.minimum(target, K - 1)])

    def f(theta):
        a, b = theta
        l = np.concatenate([a * z, np.full((N, 1), b)], 1)
        m = l.max(1, keepdims=True)
        e = np.exp(l - m)
        s = e.sum(1, keepdims=True)
        p = e / s
        logp = l[rows, target] - (m[:, 0] + np.log(s[:, 0]))
        ga = (p[:, :K] * z).sum(1) - z_t
        gb = p[:, K] - nov
        return -(w * logp).mean(), np.array([(w * ga).mean(), (w * gb).mean()])

    b0 = float(np.median(z.max(1)))
    r = minimize(f, x0=[1.0, b0], jac=True, method="L-BFGS-B", bounds=[(1e-6, 1e3), (-1e4, 1e4)])
    a, b = r.x
    return 1.0 / a, b


def _softplus(x):
    return np.logaddexp(0.0, x)


def fit_msp(z, target, novel_prior, inits=((8.0, -4.0), (4.0, -1.0), (16.0, -8.0))):
    """MSP rule (Hendrycks & Gimpel, ICLR 2017), made probabilistic so CE can score it.
    q = softmax(z / tau) over the KNOWN classes only; the novelty score is the maximum softmax
    probability m = max_k q_k, and a logistic map turns it into a known-class probability
    p = sigmoid(a * m + c), so P(k) = p * q_k and P(novel) = 1 - p.
    Fitted on the same data with the same image-level prior weighting as fit_tau_b, so the two
    rules differ ONLY in the form of the novelty decision. Returns (tau, a, c).
    Unlike fit_tau_b this loss is not convex, hence the restarts."""
    from scipy.optimize import minimize
    N, K = z.shape
    nov = target == K
    frac = nov.mean()
    assert 0 < frac < 1, "need both seen and novel samples to fit the MSP map"
    w = np.where(nov, novel_prior / frac, (1 - novel_prior) / (1 - frac))
    rows = np.arange(N)
    tgt = np.minimum(target, K - 1)

    def f(theta):
        alpha, a, c = theta
        l = alpha * z
        l = l - l.max(1, keepdims=True)
        e = np.exp(l)
        q = e / e.sum(1, keepdims=True)
        x = a * q.max(1) + c  # logit of "this image belongs to a known class"
        logp = np.where(nov, -_softplus(x),
                        -_softplus(-x) + np.log(np.clip(q[rows, tgt], 1e-12, None)))
        return -(w * logp).mean()

    best = None
    for a0, c0 in inits:
        r = minimize(f, x0=[1.0, a0, c0], method="L-BFGS-B",
                     bounds=[(1e-6, 1e3), (-1e3, 1e3), (-1e3, 1e3)])
        if best is None or r.fun < best.fun:
            best = r
    alpha, a, c = best.x
    return 1.0 / alpha, a, c


def apply_msp(z, tau, a, c):
    """(N, K) known-class logits -> (N, K+1), last column = novel."""
    l = z / tau
    l = l - l.max(1, keepdims=True)
    e = np.exp(l)
    q = e / e.sum(1, keepdims=True)
    p = 1.0 / (1.0 + np.exp(-(a * q.max(1) + c)))
    return np.concatenate([p[:, None] * q, (1 - p)[:, None]], 1)


RULES = ("bias", "msp")


def fit_novelty(rule, z, target, novel_prior):
    """Fit the chosen novelty rule; returns a parameter tuple for apply_novelty."""
    return fit_tau_b(z, target, novel_prior) if rule == "bias" else fit_msp(z, target, novel_prior)


def apply_novelty(rule, z, params):
    return softmax_with_novel(z, *params) if rule == "bias" else apply_msp(z, *params)


def shift_params(rule, params, delta):
    """Move ONLY the novel option's score by +delta, leaving every known-class score alone.
    For 'bias' that is b + delta; for 'msp' the known-class probability is sigmoid(a*m + c),
    so lowering c by delta raises P(novel) by the same amount. The predicted novel rate is
    monotone non-decreasing in delta under both rules, which is what match_prior relies on."""
    if rule == "bias":
        tau, b = params
        return (tau, b + delta)
    tau, a, c = params
    return (tau, a, c - delta)


def match_prior(rule, params, z, target_rate, bound=1e3, iters=100):
    """Transductive calibration: pick the single scalar delta that makes the predicted novel
    rate on an UNLABELLED set equal target_rate. Only the count of novel predictions is used,
    never a label, so the test images themselves can be used (they are given to us).

    This fixes a calibration error, not a discrimination one: the shift is the same for every
    image, so the novelty ranking -- and therefore AUROC -- is untouched. It is worth doing
    because the rule is fitted with K_fit known classes and applied with K_apply > K_fit (two
    known superclasses under LOSO vs three at test time; 75 known subclasses vs 87), and a
    novel image's top known-class score grows with K while a seen image's does not, so an
    absolute bar calibrated at K_fit sits too low at K_apply. See cmd_kshift for the
    controlled measurement of both the failure and this fix."""
    K = z.shape[1]

    def rate(d):
        return float((apply_novelty(rule, z, shift_params(rule, params, d)).argmax(1) == K).mean())

    lo, hi = -bound, bound
    if rate(hi) < target_rate or rate(lo) > target_rate:
        return hi if rate(hi) < target_rate else lo  # unreachable rate: go as far as we can
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if rate(mid) > target_rate else (mid, hi)
    return (lo + hi) / 2


def head_scores(method, Xtr, ytr, X, classes, text, scale, C):
    """Logits (N, len(classes)) for the given known classes."""
    if method == "zeroshot":
        return scale * X @ text[classes].T
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=C, max_iter=3000)
    lr.fit(Xtr, ytr)
    assert list(lr.classes_) == list(classes)
    d = lr.decision_function(X)
    return np.stack([-d / 2, d / 2], 1) if d.ndim == 1 else d


def expand(P_known, classes, n_total):
    """(N, K+1) probs over known classes + novel -> (N, n_total+1) full columns."""
    out = np.zeros((len(P_known), n_total + 1))
    out[:, classes] = P_known[:, :-1]
    out[:, n_total] = P_known[:, -1]
    return out


def decode(P_sup, P_sub, parent):
    """Hard labels: argmax over valid (super, sub) pairs of P_sup[s] + P_sub[c] (proposal, Sec. 3).
    Only the labels use this; the submitted probabilities stay calibrated per level."""
    N = len(P_sup)
    rows = np.arange(N)
    best = P_sup[:, NOVEL_SUPER] + P_sub[:, NOVEL_SUB]
    bs, bc = np.full(N, NOVEL_SUPER), np.full(N, NOVEL_SUB)
    for s in range(N_SUPER):
        cols = np.append(np.where(parent == s)[0], NOVEL_SUB)
        c = cols[P_sub[:, cols].argmax(1)]
        sc = P_sup[:, s] + P_sub[rows, c]
        up = sc > best
        best[up], bs[up], bc[up] = sc[up], s, c[up]
    return bs, bc


# ----------------------------------------------------------------------------- scoring
def _ce(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean()) if len(y) else float("nan")


def severity(P_sub, y_sub, parent, group=None):
    """Mistake severity (Bertinetto et al., CVPR 2020): how FAR a wrong subclass is from the
    truth, not merely how often we are wrong. Distance = height of the lowest common ancestor
    of the predicted and the true leaf; averaged over mistakes, so lower is better.

    Measured CLOSED-SET: the novel column is dropped and the model must name one of the 87
    subclasses. That is deliberate. 'novel' has no position in the tree, and keeping it in
    would make severity move with the rejection threshold instead of with where the errors
    land -- and joint decode() pins the subclass inside the predicted superclass, which drives
    severity to a constant. Forced choice isolates the part of the behaviour the hierarchy is
    supposed to change. The rejection side is reported separately as sub_false_novel.

    One FIXED yardstick scores every model, flat or tree; scoring a deeper model on its own
    deeper tree would not be comparable. Without `group` the tree is root -> superclass ->
    subclass, so severity is 1 (right superclass) or 2 (wrong superclass). Pass `group`
    (one WordNet group id per subclass) once M3's grouping exists and it becomes
    1 (same group) / 2 (same superclass) / 3 (different superclass).
    """
    seen = y_sub != NOVEL_SUB
    out = {"sub_false_novel": float((P_sub[seen].argmax(1) == NOVEL_SUB).mean()) if seen.any()
           else float("nan")}
    pred = P_sub[:, :N_SUB].argmax(1)  # forced choice among the 87 known subclasses
    out["sub_acc_closed"] = float((pred[seen] == y_sub[seen]).mean()) if seen.any() else float("nan")
    wrong = seen & (pred != y_sub)
    if wrong.any():
        pw, yw = pred[wrong], y_sub[wrong]
        same_sup = parent[pw] == parent[yw]
        if group is None:
            lca = np.where(same_sup, 1.0, 2.0)
        else:
            group = np.asarray(group)
            lca = np.where(group[pw] == group[yw], 1.0, np.where(same_sup, 2.0, 3.0))
        out["sub_severity"] = float(lca.mean())
        out["sub_sev_cross_super"] = float((~same_sup).mean())
        # Severity alone is conditioned on being wrong, so a model that makes MORE mistakes can
        # post a LOWER severity simply because its extra mistakes are near ones -- on this data
        # that inverts the ranking and flatters the shuffled control. Report the unconditional
        # average distance (correct answers contribute 0) next to it; it is the quantity that
        # actually orders the models, and it is what Bertinetto et al. pair severity with.
        out["sub_hdist"] = float(lca.sum() / seen.sum())
    return out


def report(P_sup, P_sub, y_sup, y_sub, parent, group=None):
    """Leaderboard-style metrics on one labelled set. Like the leaderboard: accuracy overall /
    seen / novel per level, CE per level over ALL images (plus seen / novel parts)."""
    from sklearn.metrics import roc_auc_score
    ps, pc = decode(P_sup, P_sub, parent)
    r = {}
    for lvl, P, y, pred, nov_id in [("sup", P_sup, y_sup, ps, NOVEL_SUPER), ("sub", P_sub, y_sub, pc, NOVEL_SUB)]:
        r[f"{lvl}_acc_all"] = float((pred == y).mean())
        r[f"{lvl}_ce_all"] = _ce(P, y)
        for grp, m in [("seen", y != nov_id), ("novel", y == nov_id)]:
            r[f"{lvl}_acc_{grp}"] = float((pred[m] == y[m]).mean()) if m.any() else float("nan")
            r[f"{lvl}_ce_{grp}"] = _ce(P[m], y[m])
    nov = y_sub == NOVEL_SUB
    if nov.any() and (~nov).any():
        r["sub_novel_auroc"] = float(roc_auc_score(nov, P_sub[:, NOVEL_SUB]))
    r.update(severity(P_sub, y_sub, parent, group=group))
    return r


def estimate_lb(r, priors=TEST_PRIOR):
    """Estimated leaderboard numbers: re-weight seen / novel parts to the TEST mix.
    Superclass novel part comes from the cross-validated LOSO folds.
    Caveat: subclass 'novel' here covers held-out subclasses of KNOWN superclasses only."""
    ps, pu = priors["sup"], priors["sub"]
    return {
        "est_sup_acc": (1 - ps) * r["sup_acc_seen"] + ps * r["sup_acc_novel_loso"],
        "est_sup_ce": (1 - ps) * r["sup_ce_seen"] + ps * r["sup_ce_novel_loso"],
        "est_sub_acc": (1 - pu) * r["sub_acc_seen"] + pu * r["sub_acc_novel"],
        "est_sub_ce": (1 - pu) * r["sub_ce_seen"] + pu * r["sub_ce_novel"],
    }


# ----------------------------------------------------------------------------- baseline
def load_feats(d, *, load_test=True):
    def pool(f):  # average over crops, renormalise
        f = f.astype(np.float32).mean(1)
        return f / np.linalg.norm(f, axis=1, keepdims=True)
    tr = pool(np.load(os.path.join(d, "train_feats.npy")))
    te, names = None, None
    if load_test:
        te = pool(np.load(os.path.join(d, "test_feats.npy")))
        with open(os.path.join(d, "test_names.txt")) as f:
            names = f.read().split()
    t_sub = np.load(os.path.join(d, "text_sub.npy")).astype(np.float32)
    t_sup = np.load(os.path.join(d, "text_sup.npy")).astype(np.float32)
    meta = json.load(open(os.path.join(d, "meta.json")))
    return tr, te, t_sub, t_sup, meta, names


def compute_scores(method, a, X, y_sup, y_sub, Xte, t_sub, t_sup, scale, sp):
    """Logits do not depend on the prior, so compute them once and reuse them in the sweep."""
    held = sp["held_out_subclasses"]
    known_sub = sorted(set(range(N_SUB)) - set(held))
    per_seed = []
    for seed, d in sp["seeds"].items():
        loso_Z, loso_T = [], []
        for s in range(N_SUPER):
            known = [k for k in range(N_SUPER) if k != s]
            tr, va = d["loso"][s]["train"], d["loso"][s]["val"]
            loso_Z.append(head_scores(method, X[tr], y_sup[tr], X[va], known, t_sup, scale, a.C))
            loso_T.append(np.where(y_sup[va] == s, len(known), np.searchsorted(known, y_sup[va])))
        tr, va = d["main"]["train"], d["main"]["val"]
        is_h = np.isin(y_sub[va], held)
        per_seed.append(dict(
            seed=seed, loso_Z=loso_Z, loso_T=loso_T, va=va,
            z_sup=head_scores(method, X[tr], y_sup[tr], X[va], list(range(N_SUPER)), t_sup, scale, a.C),
            z_sub=head_scores(method, X[tr], y_sub[tr], X[va], known_sub, t_sub, scale, a.C),
            tgt_sub=np.where(is_h, len(known_sub), np.searchsorted(known_sub, y_sub[va])),
            y_sub_val=np.where(is_h, NOVEL_SUB, y_sub[va])))
    test = dict(z_sup=head_scores(method, X, y_sup, Xte, list(range(N_SUPER)), t_sup, scale, a.C),
                z_sub=head_scores(method, X, y_sub, Xte, list(range(N_SUB)), t_sub, scale, a.C))
    return per_seed, test, known_sub


def fit_root(loso_Z, loso_T, prior, rule="bias"):
    """Root novel option from leave-one-superclass-out folds (held-out SUBclasses cannot fit it:
    their superclass is still known). Returns (tau, b) fit on all folds, plus novel-superclass
    metrics cross-validated over folds (fit on two, test on the third).
    Caveat: fitted with 2 known superclasses, applied with 3."""
    ce_sum, hit, n = 0.0, 0, 0
    for k in range(N_SUPER):
        o = [j for j in range(N_SUPER) if j != k]
        par = fit_novelty(rule, np.concatenate([loso_Z[j] for j in o]),
                          np.concatenate([loso_T[j] for j in o]), prior)
        P = apply_novelty(rule, loso_Z[k], par)
        m = loso_T[k] == P.shape[1] - 1
        ce_sum += -np.log(np.clip(P[m, -1], 1e-12, None)).sum()
        hit += int((P[m].argmax(1) == P.shape[1] - 1).sum())
        n += int(m.sum())
    par = fit_novelty(rule, np.concatenate(loso_Z), np.concatenate(loso_T), prior)
    return par, {"sup_acc_novel_loso": hit / n, "sup_ce_novel_loso": ce_sum / n}


def evaluate(per_seed, test, known_sub, y_sup, parent, sup_prior, sub_prior, rule="bias"):
    metrics, fits = [], []
    for d in per_seed:
        par_r, loso_m = fit_root(d["loso_Z"], d["loso_T"], sup_prior, rule)
        par_s = fit_novelty(rule, d["z_sub"], d["tgt_sub"], sub_prior)
        P_sup = apply_novelty(rule, d["z_sup"], par_r)
        P_sub = expand(apply_novelty(rule, d["z_sub"], par_s), known_sub, N_SUB)
        r = report(P_sup, P_sub, y_sup[d["va"]], d["y_sub_val"], parent)
        r.update(loso_m)
        r.update(estimate_lb(r))
        r.update(seed=d["seed"], rule=rule,
                 fit_sup=np.round(par_r, 4).tolist(), fit_sub=np.round(par_s, 4).tolist())
        metrics.append(r)
        fits.append((par_r, par_s))
    # Test: heads retrained on all training data; novelty params from the first seed.
    # Caveat: the subclass rule was fitted with fewer known subclasses (87 - 12) than at test time (87).
    par_r, par_s = fits[0]
    return (metrics, apply_novelty(rule, test["z_sup"], par_r),
            apply_novelty(rule, test["z_sub"], par_s), (par_r, par_s))


SHOW = ["est_sup_acc", "est_sup_ce", "est_sub_acc", "est_sub_ce",
        "sup_acc_seen", "sup_acc_novel_loso", "sup_ce_seen", "sup_ce_novel_loso",
        "sub_acc_seen", "sub_acc_novel", "sub_ce_seen", "sub_ce_novel", "sub_novel_auroc",
        "sub_acc_closed", "sub_severity", "sub_hdist", "sub_sev_cross_super", "sub_false_novel"]


def cmd_baseline(a):
    train, sub_names, parent = load_meta(a.data)
    X, Xte, t_sub, t_sup, meta, names = load_feats(a.feats)
    y_sup = train["superclass_index"].to_numpy()
    y_sub = train["subclass_index"].to_numpy()
    sp = load_splits(a.splits) if a.splits else build_splits(y_sup, y_sub, parent, DEFAULT_HELD, [0, 1, 2])
    scale = meta["logit_scale"]
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    print("CLIP baseline from the competition doc: sup acc 80.42 (seen 99.14 / novel 32.91), CE 1.36; "
          "sub acc 13.10 (seen 60.75 / novel 0.24), CE 4.44")
    for method in a.methods:
        per_seed, test, known_sub = compute_scores(method, a, X, y_sup, y_sub, Xte, t_sub, t_sup, scale, sp)
        for rule in a.rules:
            # 'bias' keeps the plain file names so earlier paths stay valid.
            tag = method if rule == "bias" else f"{method}_{rule}"
            metrics, P_sup, P_sub, fit0 = evaluate(per_seed, test, known_sub, y_sup, parent,
                                                   a.sup_prior, a.sub_prior, rule)
            df = pd.DataFrame(metrics)
            summary[tag] = {k: (float(df[k].mean()), float(df[k].std(ddof=0))) for k in SHOW if k in df}
            print(f"\n== {method} / novelty rule: {rule}  (fit priors sup={a.sup_prior}, "
                  f"sub={a.sub_prior}; mean ± std over seeds {list(sp['seeds'])})")
            print("  est_* = validation parts re-weighted to the test mix -> compare with the doc's baseline")
            for k in SHOW:
                if k in df:
                    print(f"  {k:20s} {df[k].mean():.4f} ± {df[k].std(ddof=0):.4f}")
            def dump(P_sup, P_sub, tag):
                ps, pc = decode(P_sup, P_sub, parent)
                pd.DataFrame({"image": names, "superclass_index": ps, "subclass_index": pc}).to_csv(
                    os.path.join(a.out, f"test_pred_{tag}.csv"), index=False)
                np.save(os.path.join(a.out, f"test_Psup_{tag}.npy"), P_sup)  # (N, 4) for the CE metric
                np.save(os.path.join(a.out, f"test_Psub_{tag}.npy"), P_sub)  # (N, 88)
                print(f"  {tag}: predicted novel super {np.mean(ps == NOVEL_SUPER):.1%} "
                      f"(expected ~{TEST_PRIOR['sup']:.0%}), novel sub {np.mean(pc == NOVEL_SUB):.1%} "
                      f"(expected ~{TEST_PRIOR['sub']:.0%})")

            dump(P_sup, P_sub, tag)
            if a.transductive:
                # One scalar per level, chosen on the UNLABELLED test logits so that the
                # predicted novel rate matches the prior. Written as a second submission:
                # which one wins is a leaderboard question, so keep both.
                par_r, par_s = fit0
                d_r = match_prior(rule, par_r, test["z_sup"], TEST_PRIOR["sup"])
                d_s = match_prior(rule, par_s, test["z_sub"], TEST_PRIOR["sub"])
                print(f"  transductive shift: superclass {d_r:+.3f}, subclass {d_s:+.3f} "
                      f"(novel score raised; ranking and AUROC unchanged)")
                dump(apply_novelty(rule, test["z_sup"], shift_params(rule, par_r, d_r)),
                     apply_novelty(rule, test["z_sub"], shift_params(rule, par_s, d_s)),
                     f"{tag}_tr")
            if a.sweep:
                rows = []
                for p in np.round(np.arange(0.1, 0.91, 0.1), 2):
                    m, *_ = evaluate(per_seed, test, known_sub, y_sup, parent, p, p, rule)
                    d = pd.DataFrame(m)
                    rows.append({"fit_prior": p, **{k: float(d[k].mean()) for k in SHOW if k in d}})
                sw = pd.DataFrame(rows)
                sw.to_csv(os.path.join(a.out, f"prior_sweep_{tag}.csv"), index=False)
                print(f"  prior sweep (both levels fit with the same prior p):")
                print(sw[["fit_prior", "sup_ce_seen", "sup_ce_novel_loso", "est_sup_ce",
                          "sub_ce_seen", "sub_ce_novel", "est_sub_ce"]].round(3).to_string(index=False))
    json.dump(summary, open(os.path.join(a.out, "val_metrics.json"), "w"), indent=1)


# ----------------------------------------------------------------------------- kshift
def cmd_kshift(a):
    """Controlled measurement of the K shift and of the transductive fix.

    The superclass rule is fitted under LOSO, where only K=2 superclasses are known, and
    applied at test time where K=3 are; the subclass rule is fitted with 75 known subclasses
    and applied with 87. We cannot label the test set, so we reproduce the same shift at the
    subclass level, where K_fit and K_apply can be set freely and the truth is known: train a
    head on K_fit known subclasses, fit (tau, b) there, then apply it to a validation set
    scored against K_apply > K_fit known subclasses. Everything outside the selected classes
    counts as novel. 'direct' transfers (tau, b) as is; 'transductive' keeps tau and moves
    only the novel score so the predicted novel rate matches the true one.

    The 12 fixed held-out subclasses have no training images at all, so the candidate pool is
    the other 75; they still appear in validation and count as novel there.
    """
    train, _, _ = load_meta(a.data)
    X, _, t_sub, _, meta, _ = load_feats(a.feats)
    y_sub = train["subclass_index"].to_numpy()
    sp = load_splits(a.splits)
    d0 = sp["seeds"][list(sp["seeds"])[0]]
    tr, va = d0["main"]["train"], d0["main"]["val"]
    pool = np.array(sorted(set(range(N_SUB)) - set(sp["held_out_subclasses"])))
    rng = np.random.default_rng(0)
    rows = []
    for K_fit, K_apply in [(15, 35), (15, 70), (35, 70), (55, 70), (35, 35), (70, 70)]:
        acc = []
        for _ in range(a.reps):
            perm = rng.permutation(pool)
            kf, ka = np.sort(perm[:K_fit]), np.sort(perm[:K_apply])

            def prep(known, idx):
                m = np.isin(y_sub[idx], known)
                sel = np.isin(y_sub[tr], known)
                z = head_scores("linear", X[tr][sel], y_sub[tr][sel], X[idx], list(known),
                                t_sub, meta["logit_scale"], a.C)
                return z, np.where(m, np.searchsorted(known, y_sub[idx]), len(known)), ~m

            z_f, t_f, _ = prep(kf, tr)
            z_a, t_a, nov_a = prep(ka, va)
            par = fit_tau_b(z_f, t_f, a.fit_prior)
            true_rate = float(nov_a.mean())
            P_d = softmax_with_novel(z_a, *par)
            P_t = softmax_with_novel(z_a, *shift_params("bias", par,
                                                        match_prior("bias", par, z_a, true_rate)))
            acc.append([true_rate, (P_d.argmax(1) == K_apply).mean(), _ce(P_d, t_a), _ce(P_t, t_a),
                        (P_d.argmax(1) == t_a).mean(), (P_t.argmax(1) == t_a).mean()])
        m = np.mean(acc, 0)
        rows.append({"K_fit": K_fit, "K_apply": K_apply, "true_novel_rate": m[0],
                     "direct_novel_rate": m[1], "ce_direct": m[2], "ce_transductive": m[3],
                     "acc_direct": m[4], "acc_transductive": m[5],
                     "ce_gain": (m[2] - m[3]) / m[2]})
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "kshift.csv"), index=False)
    print("Fitted with K_fit known classes, applied with K_apply. The last two rows are the "
          "controls where K does not change.")
    print(df.round(3).to_string(index=False))
    print(f"\nwrote {os.path.join(a.out, 'kshift.csv')}")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    k = sp.add_parser("kshift")
    k.add_argument("--data", required=True)
    k.add_argument("--feats", default="feats_c1")
    k.add_argument("--splits", default="splits.json")
    k.add_argument("--out", default="runs/m1")
    k.add_argument("--C", type=float, default=10.0)
    k.add_argument("--reps", type=int, default=5, help="random class subsets per (K_fit, K_apply)")
    k.add_argument("--fit_prior", type=float, default=0.5)
    e = sp.add_parser("extract")
    e.add_argument("--data", required=True, help="folder with train_data.csv and *_mapping.csv")
    e.add_argument("--train_dir", help="extract train images in CSV row order")
    e.add_argument("--test_dir", help="extract test images in filename order")
    e.add_argument("--device", choices=("cpu", "cuda", "mps"), help="default: CUDA if available, else CPU")
    e.add_argument("--out", default="feats_c1")
    e.add_argument("--arch", default="ViT-B-32")
    e.add_argument("--pretrained", default="openai")
    e.add_argument("--crops", type=int, default=1, choices=[1, 5])
    e.add_argument("--bs", type=int, default=128)
    e.add_argument("--workers", type=int, default=0, help="0 is safest on macOS")
    s = sp.add_parser("splits")
    s.add_argument("--data", required=True)
    s.add_argument("--out", default="splits.json")
    s.add_argument("--held", nargs="+", type=int, default=DEFAULT_HELD)
    s.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    s.add_argument("--val_frac", type=float, default=0.2)
    b = sp.add_parser("baseline")
    b.add_argument("--data", required=True)
    b.add_argument("--feats", default="feats_c1")
    b.add_argument("--splits", help="splits.json from the 'splits' command (recommended)")
    b.add_argument("--out", default="runs/m1")
    b.add_argument("--methods", nargs="+", default=["zeroshot", "linear"])
    b.add_argument("--rules", nargs="+", default=list(RULES), choices=list(RULES),
                   help="novelty rule: 'bias' = fitted novel logit (Eq. 1), 'msp' = max-softmax control")
    b.add_argument("--C", type=float, default=10.0, help="inverse L2 strength of the linear probe")
    b.add_argument("--sub_prior", type=float, default=TEST_PRIOR["sub"], help="novel share used to fit b_sub")
    b.add_argument("--sup_prior", type=float, default=TEST_PRIOR["sup"], help="novel share used to fit b_sup")
    b.add_argument("--sweep", action="store_true", help="also run the prior-shift sweep p = 0.1 ... 0.9")
    b.add_argument("--transductive", action="store_true",
                   help="also write a '*_tr' submission whose novel score is shifted so the "
                        "predicted novel rate on the test images matches TEST_PRIOR")
    a = p.parse_args()
    if a.cmd == "extract" and a.train_dir is None and a.test_dir is None:
        e.error("Specify --train_dir, --test_dir, or both.")
    {"extract": cmd_extract, "splits": cmd_splits, "baseline": cmd_baseline,
     "kshift": cmd_kshift}[a.cmd](a)


if __name__ == "__main__":
    main()

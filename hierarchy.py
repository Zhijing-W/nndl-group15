#!/usr/bin/env python3
"""Train M1, M2, M3, and the shuffled M3 control on the shared frozen CLIP cache."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import logit, softmax
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from phase1_starter import (
    N_SUB, N_SUPER, NOVEL_SUB, NOVEL_SUPER, SUPER_NAMES, TEST_PRIOR,
    apply_novelty, decode, estimate_lb, fit_novelty, load_feats, load_meta, load_splits,
    report,
)

MODELS = ("m1", "m2", "m3", "m3_shuffled", "m4", "m4_shuffled", "m5", "m5_shuffled",
          "m6", "m6_shuffled")
# Scored offline in this order. 'mean_match' is the one the test export ships, so it has to be
# in the table too: picking a model under one operating point and submitting another is not a
# comparison. See EXPERIMENTS.md section 11.
CALIBRATIONS = ("empirical", "prior", "mean_match", "rate_match")
# WordNet mid-level groups, by superclass. IDs follow subclass_mapping.csv.
#
# The proposal grouped reptile only, and M3 keeps exactly that: bird and dog stay flat in both
# the semantic tree and its shuffled control, which is what makes them controls in Figure 5.
# The same structure is plainly present in the other two superclasses though -- dog's terrier
# group alone has 13 members, more than reptile's lizards -- so M4 groups all three.
GROUPS_BY_SUPER = {
    0: {  # bird. Two leaves stay direct: bustard (5) and ostrich (51).
        "passerine": (14, 19, 27, 56, 59, 60, 75, 78, 83, 84),
        "shorebird": (40, 41, 42, 73, 82),
        "gallinaceous": (6, 8, 16, 28),
        "bird of prey": (4, 24, 30),
        "seabird": (11, 20, 26),
        "rail": (80, 86),
    },
    1: {  # dog. Every leaf is grouped.
        "terrier": (0, 10, 12, 17, 23, 25, 38, 45, 53, 54, 70, 77, 79),
        "schnauzer": (2, 32, 85),
        "hound": (36, 49, 62, 64, 65),
        "toy dog": (7, 9, 18, 21, 22, 31, 37, 46),
    },
    2: {  # reptile, the proposal's set. 14 leaves stay direct.
        "snake": (35, 44, 76, 81),
        "lizard": (1, 13, 33, 39, 47, 48, 57, 66, 67, 71, 74),
    },
}


def _numbered(by_super):
    """Give every group a node id above the leaves, superclass by superclass."""
    out, nxt = {}, N_SUB + 1
    for sup in sorted(by_super):
        for leaves in by_super[sup].values():
            out[nxt] = tuple(leaves)
            nxt += 1
    return out


REPTILE_GROUPS = _numbered({2: GROUPS_BY_SUPER[2]})
ALL_GROUPS = _numbered(GROUPS_BY_SUPER)
MAX_GROUPS = len(ALL_GROUPS)


@dataclass
class RootFeatures:
    train: np.ndarray
    text: np.ndarray
    scale: float
    test: np.ndarray | None = None
    vocab: np.ndarray | None = None  # (1000, d) ImageNet text bank; replaces the trained root


def vocab_root_prob(F, bank, scale):
    """Superclass probabilities from open-vocabulary decoding over all 1000 ImageNet classes.

    Every subclass in this dataset is an ImageNet-1k class and each superclass is a contiguous
    ImageNet range, so an image's superclass is the range its probability mass falls in, and a
    fish or a cat puts its mass outside all three. Zero-shot: nothing here is fitted."""
    from imagenet_vocab import SUPER_OF, N_ANIMAL
    z = scale * F @ bank[:N_ANIMAL].T
    z -= z.max(1, keepdims=True)
    q = np.exp(z)
    q /= q.sum(1, keepdims=True)
    out = np.zeros((len(F), N_SUPER + 1))
    for k in range(N_SUPER + 1):
        out[:, k] = q[:, SUPER_OF[:N_ANIMAL] == k].sum(1)
    return out


def vocab_loso_metrics(F, y_sup, loso, bank, scale):
    """LOSO for the vocabulary root: hide each superclass in turn; its images should land outside
    the other two ranges. No refit is needed per fold because nothing is fitted."""
    pred = vocab_root_prob(F, bank, scale).argmax(1)
    novel_hits, seen_hits = [], []
    for held, fold in sorted(loso.items()):
        va = np.asarray(fold["val"])
        nov = y_sup[va] == held
        others = [k for k in range(N_SUPER) if k != held]
        novel_hits.extend(~np.isin(pred[va][nov], others))
        seen_hits.extend(pred[va][~nov] == y_sup[va][~nov])
    return {"sup_acc_novel_loso": float(np.mean(novel_hits)),
            "sup_acc_seen_loso": float(np.mean(seen_hits))}


@dataclass
class Scores:
    children: np.ndarray
    logits: np.ndarray
    target: np.ndarray | None = None

    def fit(self, ids):
        targets = self.target[ids]
        local = targets >= 0
        targets = targets[local]
        if not len(targets) or np.all(targets == len(self.children)):
            raise ValueError("Calibration needs a known child at each active node.")
        if not np.any(targets == len(self.children)):
            return None
        return fit_novelty("bias", self.logits[ids][local], targets, (targets == len(self.children)).mean())

    def predict(self, ids, params):
        logits = self.logits[ids]
        if params is None:
            # A split with no novelty examples at this node gives no fitted reject option.
            return np.column_stack((softmax(logits, axis=1), np.zeros(len(ids))))
        return apply_novelty("bias", logits, params)


def cluster_groups(X, y_sub, parent, held, seed=0):
    """Groups from visual similarity instead of taxonomy.

    WordNet splits dogs by breeding history, which is not how they look: a Maltese sits under
    toy dog and a silky terrier under terrier, and they are nearly indistinguishable at 64x64.
    M4 shows that grouping costs accuracy exactly there. Here k-means runs on the per-subclass
    image centroids, with the same number of groups per superclass as the WordNet split, so the
    only thing that changes is what decides membership. Centres are fitted on the known
    subclasses only; the held-out ones are then routed to the nearest centre, the same
    information the WordNet version gets from a class name."""
    from sklearn.cluster import KMeans
    centroid = np.stack([X[y_sub == c].mean(0) for c in range(N_SUB)])
    centroid /= np.linalg.norm(centroid, axis=1, keepdims=True)
    out, nxt = {}, N_SUB + 1
    for sup in sorted(GROUPS_BY_SUPER):
        members = np.flatnonzero(parent == sup)
        known = np.array([c for c in members if c not in set(held)])
        km = KMeans(len(GROUPS_BY_SUPER[sup]), n_init=10, random_state=seed).fit(centroid[known])
        label = km.predict(centroid[members])
        for j in range(km.n_clusters):
            leaves = members[label == j]
            if len(leaves) > 1:  # a singleton is just a direct leaf
                out[nxt] = tuple(int(i) for i in leaves)
                nxt += 1
    return out


def shuffle_groups(parent, held, seed, groups=None):
    """Permute membership inside each grouped superclass, keeping every group's size and its
    seen / held-out counts. Shuffling held and unheld leaves separately is what preserves the
    second property, without which the control would differ in how much novelty it can fit."""
    groups = REPTILE_GROUPS if groups is None else groups
    rng = np.random.default_rng(seed)
    permutation = np.arange(N_SUB)
    for sup in sorted({int(parent[leaves[0]]) for leaves in groups.values()}):
        members = np.flatnonzero(parent == sup)
        for is_held in (False, True):
            pool = members[np.isin(members, held) == is_held]
            permutation[pool] = rng.permutation(pool)
    return {group: tuple(sorted(permutation[list(leaves)])) for group, leaves in groups.items()}


def cosine_scores(X, labels, train, eval_X, text, scale):
    """Fit one local path loss from Eq. 3. Anchor the normalized weights to CLIP text."""
    classes, targets = np.unique(labels[train], return_inverse=True)
    Xtr = torch.from_numpy(X[train])
    target = torch.from_numpy(targets)
    init = F.normalize(torch.from_numpy(text[classes]), dim=1)
    weights = init.clone().requires_grad_()
    optimizer = torch.optim.LBFGS([weights], max_iter=35, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        normalized = F.normalize(weights, dim=1)
        logits = scale * Xtr @ normalized.T
        anchor = 0.05 * (1 - (normalized * init).sum(1)).mean()
        loss = F.cross_entropy(logits, target) + anchor
        loss.backward()
        return loss

    if len(classes) > 1:
        optimizer.step(closure)
    with torch.no_grad():
        prototypes = F.normalize(weights, dim=1).numpy()
    return Scores(classes, np.asarray(scale * eval_X @ prototypes.T, dtype=np.float64))


def local_scores(X, y, train, eval_X, eval_labels, text, scale, routes, leaves):
    train = train[np.isin(y[train], leaves)]
    scores = cosine_scores(X, routes[y], train, eval_X, text, scale)
    if eval_labels is not None:
        targets = np.full(len(eval_labels), -1)
        inside = np.isin(eval_labels, leaves)
        child = routes[eval_labels[inside]]
        found = np.isin(child, scores.children)
        targets[inside] = np.where(found, np.searchsorted(scores.children, child), len(scores.children))
        scores.target = targets
    return scores


def subclass_heads(model, X, y, train, eval_X, eval_labels, text, scale, parent, groups):
    """Build active edges using only training labels and CLIP text for known children."""
    routes = np.arange(N_SUB)
    if model == "m1":
        return {None: local_scores(X, y, train, eval_X, eval_labels, text, scale, routes, routes)}

    prototypes = np.zeros((N_SUB + 2 * MAX_GROUPS + 1, text.shape[1]), dtype=text.dtype)
    prototypes[:N_SUB] = text
    known = np.unique(y[train])
    heads = {}
    for group, leaves in groups.items():
        leaves = np.array(leaves)
        routes[leaves] = group
        active = np.intersect1d(leaves, known)
        if len(active):
            prototypes[group] = text[active].mean(0)
            heads[group] = local_scores(
                X, y, train, eval_X, eval_labels, text, scale, np.arange(N_SUB), leaves,
            )
    for sup in range(N_SUPER):
        leaves = np.flatnonzero(parent == sup)
        heads[sup] = local_scores(X, y, train, eval_X, eval_labels, prototypes, scale, routes, leaves)
    return heads


def subclass_probabilities(heads, ids, params):
    """Return known-leaf probabilities conditional on the corresponding superclass."""
    n = len(ids)
    leaves = np.zeros((n, N_SUB))
    if None in heads:
        flat = heads[None]
        leaves[:, flat.children] = flat.predict(ids, params[None])[:, :-1]
        return leaves

    for sup in range(N_SUPER):
        head = heads[sup]
        probs = head.predict(ids, params[sup])
        for col, child in enumerate(head.children):
            if child < N_SUB:
                leaves[:, child] = probs[:, col]
            else:
                group = heads[child]
                leaves[:, group.children] = probs[:, [col]] * group.predict(ids, params[child])[:, :-1]
    return leaves


@dataclass
class SubVocab:
    bank: np.ndarray       # (1000, d) ImageNet text bank in the SUBCLASS feature space
    sub2inet: np.ndarray   # (87,) ImageNet index of each subclass
    scale: float
    weight: float = 1.0    # 1 = vocabulary alone; 0.5 = average the two log-odds
    knn: float = 0.0       # weight on image-to-image evidence from the training set (0 = off)
    super_of: np.ndarray | None = None  # superclass of each bank row, when the bank goes beyond ImageNet
    crowd: float = 0.0     # weight on transductive evidence from the unlabeled pool (0 = off)
    smooth: float = 0.0    # label propagation of novel log-odds over the batch's kNN graph (0 = off)
    smooth_k: int = 10
    smooth_iter: int = 2
    w22: float = 0.0       # weight on the ImageNet-22k classifier's novel-subclass log-odds
    aux_train: np.ndarray | None = None  # (n_train, 92) 22k mass summaries, see extract_in22k.py
    aux_test: np.ndarray | None = None
    img_train: np.ndarray | None = None  # image-to-image features for kNN / crowd, if not the CLIP ones
    img_test: np.ndarray | None = None


def knn_closeness(F, ref, ref_sup, sup, k=5):
    """Mean cosine similarity to the k nearest training images of superclass `sup`.

    Test images of a known subclass were generated from the same prompt as its training images, so
    they sit close to the training set; a novel breed came from a different prompt. This is image-to-
    image evidence, independent of the two image-to-text scores it is blended with."""
    S = F @ ref[ref_sup == sup].T
    return np.sort(S, 1)[:, -k:].mean(1)


def side_inputs(sv, train, val, score):
    """Rows of the auxiliary arrays that line up with a validation call of vocab_leaves."""
    out = {}
    if sv.aux_train is not None:
        out["aux"] = sv.aux_train[val][score]
    if sv.img_train is not None:
        out["img"] = (sv.img_train[val][score], sv.img_train[train], sv.img_train[val])
    return out


def crowd_closeness(F, pool, k=5, chunk=2048):
    """Mean similarity to the k nearest OTHER images of the unlabeled pool being scored.

    Transductive and benchmark-specific in its strength: every class here was generated in bulk
    from one prompt, so a novel breed forms its own tight crowd in the test set with no training
    image inside it, while a known image's crowd is as close as its training images are."""
    out = np.empty(len(F))
    for i in range(0, len(F), chunk):
        S = F[i:i + chunk] @ pool.T
        S[S > 0.99999] = -1.0  # the image itself
        out[i:i + chunk] = np.partition(S, -k, axis=1)[:, -k:].mean(1)
    return out


def batch_neighbours(F, k, chunk=2048):
    """Indices of each image's k nearest OTHER images within the same batch."""
    out = np.empty((len(F), k), dtype=np.int64)
    for i in range(0, len(F), chunk):
        S = F[i:i + chunk] @ F.T
        S[np.arange(len(S)), np.arange(i, i + len(S))] = -1.0
        out[i:i + chunk] = np.argpartition(S, -k, axis=1)[:, -k:]
    return out


def vocab_leaves(leaves, F, sv, known, parent, ref=None, ref_sup=None, pool=None, aux=None, img=None):
    """Replace each superclass node's novel mass with the vocabulary's.

    Inside superclass s the 1000-way softmax splits s's ImageNet range into the subclasses we know
    and the neighbours we do not have; the neighbours' share is P(novel subclass | s). A German
    shepherd puts its mass on "German shepherd", an ImageNet dog we lack, instead of having to
    fall below a threshold against our 29 dogs. The trained heads still name the known subclass,
    which they do better than zero-shot, so only the split between known and novel changes.
    Held-out subclasses count as neighbours during validation, which is what makes this testable
    offline: they are exactly the novel breeds inside known superclasses."""
    from imagenet_vocab import SUPER_OF, N_ANIMAL
    bank, sup_of = (sv.bank, sv.super_of) if sv.super_of is not None else \
        (sv.bank[:N_ANIMAL], SUPER_OF[:N_ANIMAL])
    z = sv.scale * F @ bank.T
    z -= z.max(1, keepdims=True)
    q = np.exp(z)
    q /= q.sum(1, keepdims=True)
    ours = np.zeros(len(bank), dtype=bool)
    ours[sv.sub2inet[np.asarray(known)]] = True
    out = leaves.copy()
    crowd = None
    nbrs = None
    for sup in range(N_SUPER):
        rng = sup_of == sup
        own, nb = q[:, rng & ours].sum(1), q[:, rng & ~ours].sum(1)
        v = nb / np.clip(own + nb, 1e-12, None)
        mask = parent == sup
        k = out[:, mask]
        if sv.weight < 1:
            # The tree and the vocabulary make different mistakes, so blend their log-odds of novel.
            t = np.clip(1 - k.sum(1), 1e-6, 1 - 1e-6)
            vv = np.clip(v, 1e-6, 1 - 1e-6)
            lo = sv.weight * np.log(vv / (1 - vv)) + (1 - sv.weight) * np.log(t / (1 - t))
            if sv.w22 and aux is not None:
                # An ImageNet-22k classifier has image-trained boundaries for thousands of species we
                # lack, so its share of superclass mass on them is a novelty score built from images,
                # where the WordNet name extension had only names.
                in_s = (parent == sup)
                kn = np.zeros(N_SUB, dtype=bool)
                kn[np.asarray(known)] = True
                own22 = aux[:, :N_SUB][:, in_s & kn].sum(1)
                nb22 = aux[:, N_SUB + sup] + aux[:, :N_SUB][:, in_s & ~kn].sum(1)
                v22 = np.clip(nb22 / np.clip(own22 + nb22, 1e-12, None), 1e-6, 1 - 1e-6)
                lo = lo + sv.w22 * np.log(v22 / (1 - v22))
            if (sv.knn or sv.crowd) and ref is not None:
                Fi, refi, pooli = img if img is not None else (F, ref, pool)
                c = knn_closeness(Fi, refi, ref_sup, sup)
                if sv.knn:
                    lo = lo - sv.knn * (c - c.mean()) / (c.std() + 1e-9)   # closer to training = less novel
                if sv.crowd and pool is not None:
                    if crowd is None:
                        crowd = crowd_closeness(Fi, pooli)
                    e = crowd - c   # how much tighter my crowd is than my link to the training set
                    lo = lo + sv.crowd * (e - e.mean()) / (e.std() + 1e-9)
            if sv.smooth:
                # Decide by the group, not the image alone: each image's novel log-odds move toward
                # those of its nearest neighbours in the batch being scored. Images of one class
                # were generated from one prompt and sit together, so a hesitant Yorkshire terrier
                # is pulled toward its eighty fellows rather than toward our silky terriers.
                if nbrs is None:
                    nbrs = batch_neighbours(F, sv.smooth_k)
                for _ in range(sv.smooth_iter):
                    lo = (1 - sv.smooth) * lo + sv.smooth * lo[nbrs].mean(1)
            v = 1 / (1 + np.exp(-lo))
        out[:, mask] = (1 - v)[:, None] * k / np.clip(k.sum(1, keepdims=True), 1e-12, None)
    return out


def shift_known(known, delta):
    """Multiply the odds of the implicit novel column by exp(delta)."""
    mass = known.sum(1, keepdims=True).clip(0, 1)
    return known / (mass + (1 - mass) * np.exp(delta))


def complete(known):
    return np.column_stack((known, (1 - known.sum(1)).clip(0, 1)))


def compose(root, leaves, parent, flat, root_delta=0.0, sub_delta=0.0):
    """Marginalize the full paths. Root rejects always imply a novel subclass."""
    sup = complete(shift_known(root[:, :N_SUPER], root_delta))
    if flat:
        return sup, complete(shift_known(leaves, sub_delta))
    sub = np.zeros_like(leaves)
    for s in range(N_SUPER):
        mask = parent == s
        sub[:, mask] = sup[:, [s]] * shift_known(leaves[:, mask], sub_delta)
    return sup, complete(sub)


def root_scores(X, y, splits, text, scale):
    folds = []
    for held, fold in sorted(splits.items()):
        train, val = fold["train"], fold["val"]
        scores = cosine_scores(X, y, train, X[val], text, scale)
        scores.target = np.where(y[val] == held, len(scores.children), np.searchsorted(scores.children, y[val]))
        folds.append((val, scores))
    return folds


def fit_root(folds, exclude=None):
    # Fit on two LOSO heads when scoring the third and exclude any duplicate image IDs.
    selected = [(ids, s) for i, (ids, s) in enumerate(folds) if i != exclude]
    masks = [~np.isin(ids, folds[exclude][0]) if exclude is not None else np.ones(len(ids), dtype=bool)
             for ids, _ in selected]
    z = np.concatenate([s.logits[mask] for mask, (_, s) in zip(masks, selected)])
    t = np.concatenate([s.target[mask] for mask, (_, s) in zip(masks, selected)])
    prior = float((t == z.shape[1]).mean())
    return fit_novelty("bias", z, t, prior), prior


def loso_novel_metrics(folds, target_prior, mode):
    """Novel-superclass metrics at the operating point each calibration would ship.

    'mean_match' mirrors the export: the shift is found by matching the MEAN novel probability
    over the whole fold, using only the fold's aggregate novel share -- the same single number
    the test-time procedure assumes it knows (there, 0.28). No per-image label is read."""
    log_probability, novel_hits, seen_hits, rejects, aucs = [], [], [], [], []
    for held, (_, scores) in enumerate(folds):
        params, source_prior = fit_root(folds, exclude=held)
        novel_id = len(scores.children)
        novel = scores.target == novel_id
        whole = scores.predict(np.arange(len(scores.target)), params)
        if mode == "prior":
            delta = logit(target_prior) - logit(source_prior)
        elif mode == "mean_match":
            # Match to THIS batch's own novel rate, not the test prior. The procedure assumes it
            # knows the novel share of the batch it is scoring; offline that share is the fold's,
            # not the test set's. Targeting 0.28 on a fold that is ~71% novel would measure the
            # mismatch between the two batches, not the method.
            delta = match_mean(float(novel.mean()),
                               lambda d: complete(shift_known(whole[:, :-1], d)))
        elif mode == "rate_match":
            delta = match_rate(float(novel.mean()), lambda d: (complete(
                shift_known(whole[:, :-1], d)).argmax(1) == novel_id).mean())
        else:
            delta = 0.0
        p = complete(shift_known(whole[:, :-1], delta))
        pred = p.argmax(1)
        log_probability.extend(-np.log(p[novel, novel_id].clip(1e-12)))
        novel_hits.extend(pred[novel] == novel_id)
        seen_hits.extend(pred[~novel] == scores.target[~novel])
        rejects.extend(pred == novel_id)
        # Each LOSO fold has its own classifier and calibration.
        aucs.append(roc_auc_score(novel, whole[:, novel_id]))
    seen_acc, novel_acc = np.mean(seen_hits), np.mean(novel_hits)
    return {
        "sup_acc_novel_loso": novel_acc,
        "sup_ce_novel_loso": np.mean(log_probability),
        "sup_acc_seen_loso": seen_acc,
        "sup_acc_all_loso": np.mean(seen_hits + novel_hits),
        "sup_est_acc_loso": (1 - target_prior) * seen_acc + target_prior * novel_acc,
        "sup_pred_novel_loso": np.mean(rejects),
        "sup_novel_auroc_loso": np.mean(aucs),
    }


def sub_target_prior(flat, priors):
    if flat:
        return priors["sub"]
    return (priors["sub"] - priors["sup"]) / (1 - priors["sup"])


def blend_m2_m3(m2, m3):
    """Keep the shared root and average the two trees' subclass marginals."""
    return {mode: (sup, 0.5 * (sub + m3[mode][1])) for mode, (sup, sub) in m2.items()}


def validate_seed(seed, split, models, X, y_sup, y_sub, text, scale, parent, group_maps, priors, blend,
                  root_features=None, sub_vocab=None):
    train, val = (split["main"][k] for k in ("train", "val"))
    features = root_features or RootFeatures(X, text[0], scale)
    root = cosine_scores(features.train, y_sup, train, features.train[val], features.text, features.scale)
    loso = root_scores(features.train, y_sup, split["loso"], features.text, features.scale)
    root_params, source_super = fit_root(loso)
    root_prob = root.predict(np.arange(len(val)), root_params)
    root_metrics = {mode: loso_novel_metrics(loso, priors["sup"], mode) for mode in CALIBRATIONS}
    if features.vocab is not None:
        root_prob = vocab_root_prob(features.train[val], features.vocab, features.scale)
        vm = vocab_loso_metrics(features.train, y_sup, split["loso"], features.vocab, features.scale)
        for mode in root_metrics:
            root_metrics[mode].update(vm)
    targets = np.where(np.isin(y_sub[val], y_sub[train]), y_sub[val], NOVEL_SUB)
    source_sub = float((targets == NOVEL_SUB).mean())
    # Both halves contribute held-out calibration scores. Every image is scored
    # with parameters fit on the other half, stratified by original subclass.
    folds = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=seed).split(val, y_sub[val]))
    results, test_params, by_model = [], {}, {}
    severity_groups = np.arange(N_SUB)  # one fixed yardstick for every model
    for group, leaves in ALL_GROUPS.items():
        severity_groups[list(leaves)] = group

    for model in models:
        flat = model == "m1"
        heads = subclass_heads(model, X, y_sub, train, X[val], y_sub[val], text[1], scale, parent,
                               group_maps.get(model, {}))
        predictions = {k: (np.empty((len(val), N_SUPER + 1)), np.empty((len(val), N_SUB + 1)))
                       for k in root_metrics}
        for cal, score in folds:
            params = {node: head.fit(cal) for node, head in heads.items()}
            sub_prob = subclass_probabilities(heads, score, params)
            if sub_vocab is not None and not flat:
                sub_prob = vocab_leaves(sub_prob, X[val][score], sub_vocab, np.unique(y_sub[train]), parent,
                                        X[train], y_sup[train], X[val], **side_inputs(sub_vocab, train, val, score))
            fold_sub_prior = (targets[cal] == NOVEL_SUB).mean()
            for mode, (sup, sub) in predictions.items():
                if mode == "rate_match":
                    # Same idea, but matching the DECODED novel share instead of the mean.
                    # The main split holds no novel superclass, so only the subclass shift works.
                    r = root_prob[score]
                    delta_sup = 0.0
                    tgt = float((targets[score] == NOVEL_SUB).mean())
                    delta_sub = match_rate(tgt, lambda d: (decode(
                        *compose(r, sub_prob, parent, flat, 0.0, d), parent)[1] == NOVEL_SUB).mean())
                elif mode == "mean_match":
                    # Same search the export uses, but targeting the scored half's own novel
                    # share rather than the test prior -- see loso_novel_metrics. The main split
                    # holds no novel superclass at all, so the root is left unshifted here and
                    # its novelty is measured on the LOSO folds instead.
                    r = root_prob[score]
                    delta_sup = 0.0
                    delta_sub = match_mean(
                        float((targets[score] == NOVEL_SUB).mean()),
                        lambda d: compose(r, sub_prob, parent, flat, 0.0, d)[1])
                else:
                    delta_sup = logit(priors["sup"]) - logit(source_super) if mode == "prior" else 0.0
                    delta_sub = (logit(sub_target_prior(flat, priors)) - logit(fold_sub_prior)
                                 if mode == "prior" else 0.0)
                sup[score], sub[score] = compose(root_prob[score], sub_prob, parent, flat, delta_sup, delta_sub)

        by_model[model] = predictions
        test_params[model] = ({node: head.fit(np.arange(len(val))) for node, head in heads.items()},
                              source_sub)
    if blend and "m2" in by_model and "m3" in by_model:
        by_model["m2_m3"] = blend_m2_m3(by_model["m2"], by_model["m3"])

    for model, predictions in by_model.items():
        for mode, (sup, sub) in predictions.items():
            metrics = report(sup, sub, y_sup[val], targets, parent, group=severity_groups)
            _, predicted_sub = decode(sup, sub, parent)
            metrics["sub_pred_novel"] = float((predicted_sub == NOVEL_SUB).mean())
            metrics.update(root_metrics[mode])
            metrics.update(estimate_lb(metrics, priors))
            for s, name in enumerate(SUPER_NAMES):
                local = y_sup[val] == s
                result = report(sup[local], sub[local], y_sup[val][local], targets[local], parent)
                for field in ("sub_acc_seen", "sub_acc_novel", "sub_ce_seen", "sub_ce_novel",
                              "sub_acc_closed", "sub_novel_auroc"):
                    metrics[f"{name}_{field}"] = result[field]
            results.append(dict(model=model, calibration=mode, seed=seed, **metrics,
                                cal_sup_novel=source_super, cal_sub_novel=source_sub))
    return results, (root_params, source_super, test_params)


def rate_sweep(seed, split, model, X, y_sup, y_sub, text, scale, parent, group_maps, priors,
               targets=np.round(np.arange(0.05, 0.96, 0.05), 2), root_features=None, sub_vocab=None):
    """Force the decoded novel-subclass rate to each target and record what it costs.

    One knob, swept end to end. The claim the project rests on is that setting the decoded rate
    to the batch's true novel share is near the accuracy optimum; this measures that instead of
    asserting it, and shows how sharp the optimum is, which is what decides whether an error in
    the prior matters. Calibration is still cross-fitted across the two halves, so no image is
    scored with a shift chosen on itself."""
    train, val = (split["main"][k] for k in ("train", "val"))
    features = root_features or RootFeatures(X, text[0], scale)
    root = cosine_scores(features.train, y_sup, train, features.train[val], features.text, features.scale)
    root_params, _ = fit_root(root_scores(features.train, y_sup, split["loso"], features.text, features.scale))
    root_prob = root.predict(np.arange(len(val)), root_params)
    if features.vocab is not None:
        root_prob = vocab_root_prob(features.train[val], features.vocab, features.scale)
    truth = np.where(np.isin(y_sub[val], y_sub[train]), y_sub[val], NOVEL_SUB)
    folds = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=seed).split(val, y_sub[val]))
    flat = model == "m1"
    heads = subclass_heads(model, X, y_sub, train, X[val], y_sub[val], text[1], scale, parent,
                           group_maps.get(model, {}))
    seen = truth != NOVEL_SUB
    rows = []
    for t in targets:
        sup = np.empty((len(val), N_SUPER + 1))
        sub = np.empty((len(val), N_SUB + 1))
        for cal, score in folds:
            params = {node: head.fit(cal) for node, head in heads.items()}
            sub_prob = subclass_probabilities(heads, score, params)
            if sub_vocab is not None and not flat:
                sub_prob = vocab_leaves(sub_prob, X[val][score], sub_vocab, np.unique(y_sub[train]), parent,
                                        X[train], y_sup[train], X[val], **side_inputs(sub_vocab, train, val, score))
            r = root_prob[score]
            d = match_rate(t, lambda x: (decode(*compose(r, sub_prob, parent, flat, 0.0, x),
                                                parent)[1] == NOVEL_SUB).mean())
            sup[score], sub[score] = compose(r, sub_prob, parent, flat, 0.0, d)
        pc = decode(sup, sub, parent)[1]
        a_seen = float((pc[seen] == truth[seen]).mean())
        a_novel = float((pc[~seen] == NOVEL_SUB).mean())
        rows.append(dict(seed=seed, model=model, target=float(t),
                         decoded=float((pc == NOVEL_SUB).mean()),
                         acc_seen=a_seen, acc_novel=a_novel,
                         acc_on_val=float((pc == truth).mean()),
                         acc_at_test_prior=(1 - priors["sub"]) * a_seen + priors["sub"] * a_novel))
    return rows, float((~seen).mean())


def match_rate(target, decoded_rate_at_shift, bound=40.0, iters=60):
    """Shift the novel score so the DECODED novel rate equals target.

    match_mean aligns the average novel probability, which is the calibration a cross-entropy
    metric wants. This leaderboard scores accuracy only, and accuracy is decided by the hard
    labels, so the quantity to align is the share of images decode() actually calls novel.
    The two differ: aligning the mean to 0.28 left only 26.5% of images decoded as novel.

    Searched on decode() rather than on a per-level argmax because decode() is what writes the
    CSV. Raising the root shift raises both rates, since a novel superclass forces a novel
    subclass; raising the subclass shift moves only the subclass rate. So the root is matched
    first and the subclass second, and one pass is enough."""
    lo, hi = -bound, bound
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if decoded_rate_at_shift(mid) > target else (mid, hi)
    return (lo + hi) / 2


def match_mean(prior, probabilities_at_shift):
    """Find an odds shift that matches mean novel probability on unlabeled images."""
    lo, hi = -30.0, 30.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if probabilities_at_shift(mid)[:, -1].mean() < prior:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def export(out, tag, names, parent, psup, psub):
    for p, width in [(psup, N_SUPER + 1), (psub, N_SUB + 1)]:
        if p.shape != (len(names), width) or not np.isfinite(p).all():
            raise ValueError(f"Invalid probability array for {tag}")
        if p.min() < 0 or not np.allclose(p.sum(1), 1.0):
            raise ValueError(f"Probability rows must sum to one for {tag}")
    sup, sub = decode(psup, psub, parent)
    pd.DataFrame({"image": names, "superclass_index": sup, "subclass_index": sub}).to_csv(
        out / f"test_pred_{tag}.csv", index=False,
    )
    np.save(out / f"test_Psup_{tag}.npy", psup.astype(np.float32))
    np.save(out / f"test_Psub_{tag}.npy", psub.astype(np.float32))
    return dict(model=tag, hard_super_novel=float((sup == NOVEL_SUPER).mean()),
                hard_sub_novel=float((sub == NOVEL_SUB).mean()),
                mean_super_novel=float(psup[:, NOVEL_SUPER].mean()),
                mean_sub_novel=float(psub[:, NOVEL_SUB].mean()))


def predict_test(out, models, X, Xte, y_sup, y_sub, text, scale, names, parent, group_maps, fits,
                 priors, mean_match, blend, targets=(None, None), root_features=None, sub_vocab=None):
    train, ids = np.arange(len(X)), np.arange(len(Xte))
    features = root_features or RootFeatures(X, text[0], scale, Xte)
    root = cosine_scores(features.train, y_sup, train, features.test, features.text, features.scale)
    diagnostics, by_model = [], {}
    for model in models:
        flat = model == "m1"
        heads = subclass_heads(model, X, y_sub, train, Xte, None, text[1], scale, parent,
                               group_maps.get(model, {}))
        vocab_root = (vocab_root_prob(features.test, features.vocab, features.scale)
                      if features.vocab is not None else None)
        def leaves_of(sp_params):
            lv = subclass_probabilities(heads, ids, sp_params)
            if sub_vocab is not None and not flat:
                lv = vocab_leaves(lv, Xte, sub_vocab, np.arange(N_SUB), parent, X, y_sup, Xte,
                                  aux=sub_vocab.aux_test,
                                  img=None if sub_vocab.img_train is None else
                                  (sub_vocab.img_test, sub_vocab.img_train, sub_vocab.img_test))
            return lv
        components = [(root.predict(ids, rp) if vocab_root is None else vocab_root,
                       leaves_of(sp[model][0]),
                       source_super, sp[model][1]) for rp, source_super, sp in fits]
        predictions = {}
        for mode in ("empirical", "prior"):
            preds = []
            for sup, sub, source_super, source_sub in components:
                delta_sup = logit(priors["sup"]) - logit(source_super) if mode == "prior" else 0.0
                delta_sub = logit(sub_target_prior(flat, priors)) - logit(source_sub) if mode == "prior" else 0.0
                preds.append(compose(sup, sub, parent, flat, delta_sup, delta_sub))
            predictions[mode] = tuple(np.mean(level, axis=0) for level in zip(*preds))
        if "rate_match" in CALIBRATIONS:
            mean_root = np.mean([c[0] for c in components], axis=0)
            mean_sub = np.mean([c[1] for c in components], axis=0)
            comp = lambda ds, db: compose(mean_root, mean_sub, parent, flat, ds, db)
            t_sup = priors["sup"] if targets[0] is None else targets[0]
            t_sub = priors["sub"] if targets[1] is None else targets[1]
            d_sup = match_rate(t_sup,
                               lambda d: (decode(*comp(d, 0.0), parent)[0] == NOVEL_SUPER).mean())
            d_sub = match_rate(t_sub,
                               lambda d: (decode(*comp(d_sup, d), parent)[1] == NOVEL_SUB).mean())
            predictions["rate_match"] = comp(d_sup, d_sub)
        if mean_match:
            # Start with empirical local probabilities, match soft mass, and keep
            # P(novel subclass) >= P(novel superclass) on every image in a tree.
            mean_root = np.mean([c[0] for c in components], axis=0)
            mean_sub = np.mean([c[1] for c in components], axis=0)
            d_sup = match_mean(priors["sup"], lambda d: complete(shift_known(mean_root[:, :N_SUPER], d)))
            d_sub = match_mean(priors["sub"], lambda d: compose(mean_root, mean_sub, parent, flat, d_sup, d)[1])
            predictions["mean_match"] = compose(mean_root, mean_sub, parent, flat, d_sup, d_sub)
        by_model[model] = predictions
    if blend and "m2" in by_model and "m3" in by_model:
        by_model["m2_m3"] = blend_m2_m3(by_model["m2"], by_model["m3"])
    for model, predictions in by_model.items():
        for mode, (sup, sub) in predictions.items():
            diagnostics.append(export(out, f"{model}_{mode}", names, parent, sup, sub))
    pd.DataFrame(diagnostics).to_csv(out / "test_novelty.csv", index=False)


PAIRS = (("m2", "m1"), ("m3", "m2"), ("m3", "m3_shuffled"),
         ("m4", "m3"), ("m4", "m4_shuffled"),
         ("m5", "m3"), ("m5", "m4"), ("m5", "m5_shuffled"),
         ("m6", "m3"), ("m6", "m6_shuffled"), ("m2_m3", "m3"))


def paired_report(df, metric="est_sub_acc", calibration="rate_match", higher_is_better=True):
    """A mean gap is not a result if its sign flips across seeds.

    The seeds share a training split, so the models are paired on every seed and the honest
    read is the per-seed difference, not the gap between two averages. A gap smaller than the
    seed-to-seed spread, or one that changes sign, is noise and must not be reported as a
    finding."""
    d = df[df.calibration == calibration].pivot_table(index="model", columns="seed", values=metric)
    seeds = list(d.columns)
    print(f"\nPaired per-seed differences in {metric} ({calibration} calibration, "
          f"{'positive' if higher_is_better else 'negative'} favours the first model):", flush=True)
    for a, b in PAIRS:
        if a not in d.index or b not in d.index:
            continue
        gap = d.loc[a, seeds].to_numpy() - d.loc[b, seeds].to_numpy()
        agree = bool((gap < 0).all() or (gap > 0).all())
        print(f"  {a:11s} - {b:11s} {np.array2string(gap, precision=4, floatmode='fixed'):>28s}"
              f"  mean {gap.mean():+.4f}  "
              f"{'consistent' if agree else 'SIGN FLIPS -- not a result'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Directory with the course CSVs")
    parser.add_argument("--feats", default="feats_c1")
    parser.add_argument("--root-feats", help="Optional separate CLIP cache for the superclass head")
    # The DFN-5B ViT-H/14 checkpoint reports logit_scale 14.28, which is CLIP's initial 1/0.07 rather
    # than a trained value; the OpenAI models report 100. Argmax does not care, but every step here
    # that sums softmax mass over many classes does, so allow the temperature to be set explicitly.
    parser.add_argument("--feats-scale", type=float, help="override logit_scale of --feats")
    parser.add_argument("--root-scale", type=float, help="override logit_scale of --root-feats")
    parser.add_argument("--vocab-sub-weight", type=float, default=1.0,
                        help="with --vocab-sub: weight on the vocabulary's log-odds of novel (rest on the tree)")
    parser.add_argument("--bank", default="imagenet_text.npy",
                        help="text-bank file inside the feature caches (imagenet_text_exact.npy for the generation prompt)")
    parser.add_argument("--root-bank", help="text-bank file for --vocab-root (default: --bank)")
    parser.add_argument("--aux-feats", help="cache from extract_in22k.py (22k mass summaries and features)")
    parser.add_argument("--w22", type=float, default=0.0, help="weight on the 22k novel-subclass log-odds")
    parser.add_argument("--img-from-aux", action="store_true",
                        help="use the --aux-feats image features for kNN and crowd instead of CLIP's")
    parser.add_argument("--smooth", type=float, default=0.0,
                        help="with --vocab-sub: propagate novel log-odds over the batch kNN graph")
    parser.add_argument("--smooth-k", type=int, default=10)
    parser.add_argument("--crowd-weight", type=float, default=0.0,
                        help="with --vocab-sub: add transductive crowd-minus-training closeness")
    parser.add_argument("--knn-weight", type=float, default=0.0,
                        help="with --vocab-sub: add standardized closeness to the training images")
    parser.add_argument("--vocab-sub", action="store_true",
                        help="take each superclass node's novel-subclass mass from open-vocabulary decoding "
                             "(needs imagenet_text.npy and imagenet_sub_index.npy in --feats)")
    parser.add_argument("--vocab-root", action="store_true",
                        help="decide the superclass by open-vocabulary decoding over the 1000 ImageNet "
                             "classes (needs imagenet_text.npy in the root cache; see imagenet_vocab.py)")
    parser.add_argument("--splits", default="splits.json")
    parser.add_argument("--out", type=Path, default=Path("runs/hierarchy"))
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--sup-prior", type=float, default=TEST_PRIOR["sup"])
    parser.add_argument("--sub-prior", type=float, default=TEST_PRIOR["sub"])
    # The accuracy-optimal decoded rate is NOT the prior -- see EXPERIMENTS.md section 10e --
    # so the rate_match export can be aimed somewhere else while the priors stay what they are.
    parser.add_argument("--target-sup", type=float, default=None,
                        help="decoded novel-superclass rate for the rate_match export")
    parser.add_argument("--target-sub", type=float, default=None,
                        help="decoded novel-subclass rate for the rate_match export")
    parser.add_argument("--shuffle-seed", type=int, default=15)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--rate-sweep", nargs="*", default=None, metavar="MODEL",
                        help="also sweep the forced novel-subclass rate for these models "
                             "(default m3) and write rate_sweep.csv")
    parser.add_argument("--mean-match", action=argparse.BooleanOptionalAction, default=True,
                        help="Export the soft test-prior matched candidate (always scored offline)")
    parser.add_argument("--blend", action="store_true", help="Also score and export the equal-weight M2/M3 blend")
    args = parser.parse_args()
    if args.blend and not {"m2", "m3"}.issubset(args.models):
        parser.error("--blend requires m2 and m3.")
    if not 0 < args.sup_prior < args.sub_prior < 1:
        parser.error("Expected 0 < --sup-prior < --sub-prior < 1.")
    torch.set_num_threads(args.threads)
    train, _, parent = load_meta(args.data)
    X, Xte, t_sub, t_sup, meta, names = load_feats(args.feats, load_test=not args.validation_only)
    if args.feats_scale is not None:
        meta = {**meta, "logit_scale": args.feats_scale}
    if len(X) != len(train):
        raise ValueError("Training feature cache and train_data.csv disagree about image rows.")
    if not args.validation_only and (len(Xte) != len(names) or len(set(names)) != len(names)):
        raise ValueError("Test feature cache and test_names.txt disagree about image rows.")
    root_features = None
    root_meta = meta
    if args.vocab_root and args.root_feats is None:
        args.root_feats = args.feats
    if args.root_feats is not None:
        root_X, root_Xte, _, root_text, root_meta, root_names = load_feats(
            args.root_feats, load_test=not args.validation_only,
        )
        if len(root_X) != len(X):
            raise ValueError("Superclass and subclass caches disagree about training rows.")
        if not args.validation_only and (root_names != names or len(root_Xte) != len(Xte)):
            raise ValueError("Superclass and subclass caches must have identical test rows and filenames.")
        if args.root_scale is not None:
            root_meta = {**root_meta, "logit_scale": args.root_scale}
        root_features = RootFeatures(root_X, root_text, root_meta["logit_scale"], root_Xte)
        if args.vocab_root:
            root_features.vocab = np.load(Path(args.root_feats) / (args.root_bank or args.bank))
    if any(parent[leaf] != 2 for leaves in REPTILE_GROUPS.values() for leaf in leaves):
        raise ValueError("Released subclass IDs do not match the reptile grouping.")
    split = load_splits(args.splits)
    sub_vocab = None
    if args.vocab_sub:
        bank_path = Path(args.feats) / args.bank
        side = bank_path.with_name(bank_path.stem + "_super.npy")
        bank = np.load(bank_path)
        super_of = None
        if side.exists():  # extended bank: drop the object rows, keep every animal row
            super_of = np.load(side)
            keep = super_of >= 0
            bank, super_of = bank[keep], super_of[keep]
        sub_vocab = SubVocab(bank,
                             np.load(Path(args.feats) / "imagenet_sub_index.npy"), meta["logit_scale"],
                             args.vocab_sub_weight, args.knn_weight, super_of, args.crowd_weight,
                             args.smooth, args.smooth_k)
        if args.aux_feats:
            A = Path(args.aux_feats)
            sub_vocab.w22 = args.w22
            sub_vocab.aux_train = np.load(A / "train_in22k.npy")
            if (A / "test_in22k.npy").exists():
                sub_vocab.aux_test = np.load(A / "test_in22k.npy")
            if args.img_from_aux:
                def unit(f):
                    f = f.astype(np.float32).mean(1)
                    return f / np.linalg.norm(f, axis=1, keepdims=True)
                sub_vocab.img_train = unit(np.load(A / "train_feats.npy"))
                if (A / "test_feats.npy").exists():
                    sub_vocab.img_test = unit(np.load(A / "test_feats.npy"))
    y_sup, y_sub = (train[k].to_numpy() for k in ("superclass_index", "subclass_index"))
    text, scale = (t_sup, t_sub), meta["logit_scale"]
    priors = {"sup": args.sup_prior, "sub": args.sub_prior}
    held = split["held_out_subclasses"]
    group_maps = {
        "m3": REPTILE_GROUPS,
        "m3_shuffled": shuffle_groups(parent, held, args.shuffle_seed, REPTILE_GROUPS),
        "m4": ALL_GROUPS,
        "m4_shuffled": shuffle_groups(parent, held, args.shuffle_seed + 1, ALL_GROUPS),
    }
    visual = cluster_groups(X, y_sub, parent, held)
    group_maps["m5"] = visual
    group_maps["m5_shuffled"] = shuffle_groups(parent, held, args.shuffle_seed + 2, visual)
    # M6 takes, per superclass, whichever criterion actually helped: WordNet for reptile, where
    # snake-versus-lizard is a visual split as well as a taxonomic one and k-means misses it
    # entirely; k-means for dog, where WordNet groups by breeding history and a Maltese and a
    # silky terrier land in different groups while looking the same; nothing for bird, which
    # gains from neither. Group ids are renumbered so the two sources cannot collide.
    mixed, nxt = {}, N_SUB + 1
    for src, sup in ((ALL_GROUPS, 2), (visual, 1)):
        for leaves in src.values():
            if parent[leaves[0]] == sup:
                mixed[nxt] = leaves
                nxt += 1
    group_maps["m6"] = mixed
    group_maps["m6_shuffled"] = shuffle_groups(parent, held, args.shuffle_seed + 3, mixed)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "config.json").open("w") as f:
        json.dump(dict(priors=priors, models=args.models, blend=args.blend, mean_match=args.mean_match,
                       backbone=meta, root_backbone=root_meta, shuffle_seed=args.shuffle_seed,
                       groups={m: {int(g): [int(leaf) for leaf in leaves] for g, leaves in groups.items()}
                               for m, groups in group_maps.items()}), f, indent=2)
    rows, fits = [], []
    for seed, parts in sorted(split["seeds"].items()):
        print(f"Training and calibrating seed {seed}...", flush=True)
        metrics, fit = validate_seed(seed, parts, args.models, X, y_sup, y_sub, text, scale,
                                     parent, group_maps, priors, args.blend, root_features=root_features,
                                     sub_vocab=sub_vocab)
        rows.extend(metrics)
        fits.append(fit)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "val_per_seed.csv", index=False)
    grouped = df.drop(columns="seed").groupby(["model", "calibration"], sort=False)
    summary = grouped.mean(numeric_only=True)
    spread = grouped.std(numeric_only=True, ddof=0)
    summary.join(spread.add_suffix("_std")).to_csv(args.out / "val_summary.csv")
    # Accuracy first: the leaderboard scores six accuracies and no cross-entropy.
    columns = ["est_sup_acc", "est_sub_acc", "sub_acc_seen", "sub_acc_novel",
               "sub_acc_closed", "sub_novel_auroc", "est_sub_ce"]
    table = pd.DataFrame({c: summary[c].round(4).astype(str) + " ± " + spread[c].round(4).astype(str)
                          for c in columns}, index=summary.index)
    print(table.to_string(), flush=True)
    # Compare at rate_match: every model is forced to the same decoded novel rate there, so the
    # difference is between models rather than between operating points. Under 'prior' the models
    # reject at different rates and M1 appears to win on accuracy purely because it rejects most.
    paired_report(df, metric="est_sub_acc", calibration="rate_match", higher_is_better=True)
    if args.rate_sweep is not None:
        sweep, shares = [], []
        for m in (args.rate_sweep or ["m3"]):
            for seed, parts in sorted(split["seeds"].items()):
                rows, share = rate_sweep(seed, parts, m, X, y_sup, y_sub, text, scale, parent,
                                         group_maps, priors, root_features=root_features,
                                         sub_vocab=sub_vocab)
                sweep.extend(rows)
                shares.append(share)
        sw = pd.DataFrame(sweep)
        sw.to_csv(args.out / "rate_sweep.csv", index=False)
        mean = sw.groupby(["model", "target"]).mean(numeric_only=True).reset_index()
        print(f"\nRate sweep written to {args.out / 'rate_sweep.csv'}. "
              f"Validation's own novel-subclass share: {np.mean(shares):.4f}")
        for m, g in mean.groupby("model"):
            b_val = g.loc[g.acc_on_val.idxmax()]
            b_tst = g.loc[g.acc_at_test_prior.idxmax()]
            print(f"  {m}: best plain validation accuracy at forced rate {b_val.target:.2f} "
                  f"({b_val.acc_on_val:.4f}); best when reweighted to the test prior "
                  f"{priors['sub']:.4f} at {b_tst.target:.2f} ({b_tst.acc_at_test_prior:.4f})")

    if not args.validation_only:
        print("Refitting heads on all training images and exporting test predictions...", flush=True)
        predict_test(args.out, args.models, X, Xte, y_sup, y_sub, text, scale, names, parent, group_maps, fits,
                     priors, args.mean_match, args.blend, (args.target_sup, args.target_sub),
                     root_features=root_features, sub_vocab=sub_vocab)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

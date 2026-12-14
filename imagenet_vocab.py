#!/usr/bin/env python3
"""Open-vocabulary decoding over all 1000 ImageNet classes.

All 87 subclass names are ImageNet-1k class names, and the three superclasses are contiguous
ImageNet ranges, so the dataset is ImageNet classes re-rendered by a generator and the unseen
test classes are almost certainly other ImageNet classes. That turns the open-set problem into a
closed-set one over a larger vocabulary: classify into 1000 classes zero-shot, then

    predicted class is one of the 87          -> (its superclass, that subclass)
    another class in a known superclass range -> (that superclass, novel)
    anything else                             -> (novel, novel)

No threshold and no calibration. Zero-shot means no training, so every labelled image is a clean
evaluation image.
"""
import argparse
import numpy as np
import pandas as pd
import torch
import open_clip
from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES
from torchvision.models import ResNet50_Weights

import phase1_starter as ps

# ImageNet-1k index ranges. Reptile includes the amphibians (25-32) and triceratops (51), exactly as
# this dataset's reptile superclass does.
RANGES = {0: [(7, 24), (80, 100), (127, 146)],   # bird
          1: [(151, 268)],                         # domestic dog breeds
          2: [(25, 68)]}                           # reptiles and amphibians
SUPER_OF = np.full(1000, ps.NOVEL_SUPER)
for s, rs in RANGES.items():
    for a, b in rs:
        SUPER_OF[a:b + 1] = s
# Every image is generated from "nature photograph of a {animal}", so an object class can only be a
# misreading. Birds that ImageNet-1k lacks (cardinal, puffin) otherwise land on "whistle", "lighter"
# or "cliff" and get rejected as a novel superclass. Decoding over the 398 animal classes (0-397)
# sends them back to the nearest bird.
N_ANIMAL = 398
GEN_TMPL = ("nature photograph of a {}, centered composition, photorealistic, 8k, "
            "the animal is fully visible within frame and not cut off")


def imagenet_index_of_subclasses(data):
    cats = [c.lower() for c in ResNet50_Weights.IMAGENET1K_V1.meta["categories"]]
    m = ps.read_csv(f"{data}/subclass_mapping.csv").sort_values("index")
    idx = []
    for name in m["class"].tolist()[:ps.N_SUB]:
        idx.append(cats.index(name.split(",")[0].strip().lower()))
    return np.array(idx)


@torch.no_grad()
def text_bank(arch, pretrained, templates, device):
    model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=device)
    tok = open_clip.get_tokenizer(arch)
    out = []
    for name in IMAGENET_CLASSNAMES:
        prompts = [tp(name) if callable(tp) else tp.format(name) for tp in templates]
        t = model.encode_text(tok(prompts).to(device)).float()
        t = t / t.norm(dim=-1, keepdim=True)
        t = t.mean(0)
        out.append((t / t.norm()).cpu().numpy())
    return np.stack(out)


def decode_vocab(pred, known_in):
    """pred: ImageNet index per image; known_in: ImageNet indices treated as the known subclasses,
    mapped to their subclass id."""
    sup = SUPER_OF[pred].copy()
    sub = np.full(len(pred), ps.NOVEL_SUB)
    for inet, c in known_in.items():
        sub[pred == inet] = c
    return sup, sub


def offline(pred, y_sup, y_sub, sub2inet, held):
    r = {}
    known_all = {int(sub2inet[c]): c for c in range(ps.N_SUB)}
    sup, sub = decode_vocab(pred, known_all)
    r["seen_sup"] = (sup == y_sup).mean()                  # every image is a seen class here
    r["seen_sub"] = (sub == y_sub).mean()
    # held-out subclasses removed from the vocabulary of "ours": should come out (sup, novel)
    known_75 = {int(sub2inet[c]): c for c in range(ps.N_SUB) if c not in set(held)}
    sup, sub = decode_vocab(pred, known_75)
    h = np.isin(y_sub, held)
    r["novel_sub"] = ((sub[h] == ps.NOVEL_SUB) & (sup[h] == y_sup[h])).mean()
    r["false_novel_sub"] = (sub[~h] == ps.NOVEL_SUB).mean()
    # each superclass hidden in turn: its images should come out (novel, novel)
    hits = []
    for s in range(3):
        m = y_sup == s
        hits.append((~np.isin(SUPER_OF[pred[m]], [k for k in range(3) if k != s])).mean())
    r["novel_sup_loso"] = float(np.mean(hits))
    return r


def exact_prompts(data):
    """Prompts in the exact form the images were generated from, as train_data.csv shows:
    "nature photograph of a dog, specifically a Maltese dog, Maltese terrier, Maltese, centered ...".
    Our 87 classes get their full synonym strings from subclass_mapping.csv; other ImageNet classes
    get their name inside the same frame, with the superclass word of the range they fall in."""
    m = ps.read_csv(f"{data}/subclass_mapping.csv").sort_values("index")
    full = dict(zip(imagenet_index_of_subclasses(data), m["class"].tolist()[:ps.N_SUB]))
    word = {0: "bird", 1: "dog", 2: "reptile", ps.NOVEL_SUPER: "animal"}
    out = []
    for i, name in enumerate(IMAGENET_CLASSNAMES):
        out.append(ps.DESC_TMPL.format(sup=word[int(SUPER_OF[i])], sub=full.get(i, name)))
    return out


@torch.no_grad()
def exact_bank(arch, pretrained, data, device):
    model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=device)
    tok = open_clip.get_tokenizer(arch)
    P = exact_prompts(data)
    out = []
    for i in range(0, len(P), 100):
        t = model.encode_text(tok(P[i:i + 100]).to(device)).float()
        out.append((t / t.norm(dim=-1, keepdim=True)).cpu().numpy())
    return np.concatenate(out)


# Generic dog words that are leaves under dog.n.01 in WordNet but are not breeds.
_NOT_BREEDS = {"puppy", "pooch", "doggie", "doggy", "cur", "mongrel", "mutt", "lapdog",
               "feist", "pariah dog", "pye-dog", "pie-dog", "toy", "hound", "barker", "bow-wow"}


def extended_species(data):
    """Animal names beyond ImageNet-1k, in our three superclasses.

    Some unseen test classes are species ImageNet-1k lacks -- gulls, pheasants, puffins,
    cardinals, leopard geckos. With no row of their own in the bank, their mass lands on the
    nearest class, which is often one of ours, so they are accepted as known. WordNet supplies
    the missing names. Kept: leaf synsets (species, breeds), and for birds and reptiles only those
    filed under a genus, which drops words like "nestling". Dropped: anything whose name already
    is an ImageNet animal class or one of our subclasses, and anything that sits above or below
    one of our 87 classes, since a row for "terrier" would drain every terrier we know."""
    from nltk.corpus import wordnet as wn
    roots = {0: ["bird.n.01"], 1: ["dog.n.01"], 2: ["reptile.n.01", "amphibian.n.03"]}
    norm = lambda x: x.replace("_", " ").lower().strip()
    taken = {norm(n) for n in IMAGENET_CLASSNAMES[:N_ANIMAL]}
    taken |= {norm(n) for n in ResNet50_Weights.IMAGENET1K_V1.meta["categories"][:N_ANIMAL]}
    m = ps.read_csv(f"{data}/subclass_mapping.csv")
    ours_names = {norm(x) for full in m["class"].tolist()[:ps.N_SUB] for x in full.split(",")}
    taken |= ours_names
    ours_syn = set()
    for sup, rs in roots.items():
        for r in rs:
            for syn in wn.synset(r).closure(lambda x: x.hyponyms()):
                if any(norm(l.name()) in ours_names for l in syn.lemmas()):
                    ours_syn.add(syn)
    out, seen = [], set()
    for sup, rs in roots.items():
        for r in rs:
            for syn in wn.synset(r).closure(lambda x: x.hyponyms()):
                if syn.hyponyms() or syn in seen:
                    continue
                names = [norm(l.name()) for l in syn.lemmas()]
                if any(n in taken for n in names):
                    continue
                if sup != 1 and not syn.member_holonyms():
                    continue
                if sup == 1 and names[0] in _NOT_BREEDS:
                    continue
                up = set(syn.closure(lambda x: x.hypernyms()))
                if up & ours_syn:
                    continue
                seen.add(syn)
                out.append((", ".join(l.name().replace("_", " ") for l in syn.lemmas()), sup))
    return out


@torch.no_grad()
def extended_bank(arch, pretrained, data, device):
    """1000 exact-prompt ImageNet rows, then one row per extra species. Returns the bank and a
    superclass label per row: -1 for the ImageNet object classes (never decoded), 3 for animals
    outside our three ranges, 0-2 otherwise."""
    base = exact_bank(arch, pretrained, data, device)
    extra = extended_species(data)
    model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=device)
    tok = open_clip.get_tokenizer(arch)
    word = {0: "bird", 1: "dog", 2: "reptile"}
    P = [ps.DESC_TMPL.format(sup=word[s], sub=n) for n, s in extra]
    rows = []
    for i in range(0, len(P), 100):
        t = model.encode_text(tok(P[i:i + 100]).to(device)).float()
        rows.append((t / t.norm(dim=-1, keepdim=True)).cpu().numpy())
    sup = SUPER_OF.copy()
    sup[N_ANIMAL:] = -1
    return (np.concatenate([base] + rows),
            np.concatenate([sup, np.array([s for _, s in extra])]),
            [n for n, _ in extra])


def save_bank(a):
    """Cache the 1000-class text bank next to the image features it belongs to."""
    import json, os
    meta = json.load(open(os.path.join(a.feats, "meta.json")))
    if a.extend:
        T, sup, names = extended_bank(meta["arch"], meta["pretrained"], a.data, a.device)
        name = "imagenet_text_exact_ext.npy"
        np.save(os.path.join(a.feats, "imagenet_text_exact_ext_super.npy"), sup)
        with open(os.path.join(a.feats, "imagenet_text_exact_ext_names.txt"), "w") as f:
            f.write("\n".join(names))
        print("extra species by superclass:", {k: int((sup[1000:] == k).sum()) for k in range(3)})
    elif a.exact:
        T = exact_bank(meta["arch"], meta["pretrained"], a.data, a.device)
        name = "imagenet_text_exact.npy"
    else:
        T = text_bank(meta["arch"], meta["pretrained"], [GEN_TMPL], a.device)
        name = "imagenet_text.npy"
    np.save(os.path.join(a.feats, name), T.astype(np.float32))
    np.save(os.path.join(a.feats, "imagenet_sub_index.npy"), imagenet_index_of_subclasses(a.data))
    print("saved", os.path.join(a.feats, name), T.shape, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--save-bank", action="store_true", help="only cache the text bank for --feats")
    p.add_argument("--exact", action="store_true", help="with --save-bank: use the generation prompt format")
    p.add_argument("--extend", action="store_true", help="with --save-bank: exact prompts plus WordNet species")
    p.add_argument("--data", default="Released_Data_NNDL_2025")
    p.add_argument("--feats", default="feats_c1")
    p.add_argument("--arch", default="ViT-B-32")
    p.add_argument("--pretrained", default="openai")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.save_bank:
        return save_bank(a)
    train, _, _ = ps.load_meta(a.data)
    X, _, _, _, meta, _ = ps.load_feats(a.feats, load_test=False)
    y_sup, y_sub = train["superclass_index"].to_numpy(), train["subclass_index"].to_numpy()
    sub2inet = imagenet_index_of_subclasses(a.data)
    held = ps.load_splits("splits.json")["held_out_subclasses"]
    for tname, tmpl in [("openai-80", OPENAI_IMAGENET_TEMPLATES), ("generator", [GEN_TMPL])]:
        T = text_bank(a.arch, a.pretrained, tmpl, a.device)
        pred = (X @ T.T).argmax(1)
        r = offline(pred, y_sup, y_sub, sub2inet, held)
        print(f"{a.arch:10s} {tname:10s} " + "  ".join(f"{k} {v:.4f}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main()

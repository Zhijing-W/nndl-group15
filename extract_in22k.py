#!/usr/bin/env python3
"""Features and a compact 21,841-class summary from an ImageNet-22k supervised model.

The WordNet vocabulary extension failed because new species were only names, and names cannot
separate near-twins. An ImageNet-22k classifier has image-trained boundaries for gulls, pheasants,
Yorkshire terriers, bearded dragons and thousands more, so it extends the vocabulary with images.
Saved per image: the pooled pre-logit feature (for image-to-image evidence) and, from the 21,841-way
softmax, the mass on each of our 87 subclasses, on the other classes of each of our superclasses,
on other animals, and on everything else."""
import argparse, json, os
import numpy as np, pandas as pd, torch, timm
from PIL import Image
from timm.data import ImageNetInfo, resolve_data_config, create_transform
import phase1_starter as ps


def group_of_22k(ours_22k):
    """Assign each of the 21,841 classes to one bucket for our purposes.

    ImageNet-22k classes overlap hierarchically: "dog", "terrier" and "bird of prey" are classes
    too. Mass on an ANCESTOR of one of our subclasses is not evidence of a different species, so it
    is set aside (bucket 5) rather than counted as a neighbour. Mass on a DESCENDANT of one of our
    subclasses belongs to that subclass. Returns (bucket per class, our-subclass index per class or -1).
    Buckets: 0 bird, 1 dog, 2 reptile+amphibian (neighbours), 3 other animal, 4 rest, 5 ancestor."""
    from nltk.corpus import wordnet as wn
    roots = {0: [wn.synset("bird.n.01")], 1: [wn.synset("dog.n.01")],
             2: [wn.synset("reptile.n.01"), wn.synset("amphibian.n.03")]}
    animal = wn.synset("animal.n.01")
    info = ImageNetInfo("imagenet-22k")
    up_of = lambda syn: set(syn.closure(lambda x: x.hypernyms() + x.instance_hypernyms()))
    syn_of = {}
    for i in range(info.num_classes()):
        try:
            syn_of[i] = wn.synset_from_pos_and_offset("n", int(info.index_to_label_name(i)[1:]))
        except Exception:
            pass
    ours_syn = {syn_of[j]: c for c, j in enumerate(ours_22k)}
    ancestors = set().union(*[up_of(s) for s in ours_syn])
    bucket = np.full(info.num_classes(), 4)
    owner = np.full(info.num_classes(), -1)
    for i, syn in syn_of.items():
        up = up_of(syn) | {syn}
        hit = [ours_syn[s] for s in up if s in ours_syn]
        if hit:
            owner[i] = hit[0]          # one of ours, or below one of ours
            continue
        if syn in ancestors:
            bucket[i] = 5
            continue
        for k, rs in roots.items():
            if any(r in up for r in rs):
                bucket[i] = k
                break
        else:
            if animal in up:
                bucket[i] = 3
    return bucket, owner


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Released_Data_NNDL_2025")
    p.add_argument("--model", default="convnext_large.fb_in22k")
    p.add_argument("--out", default="feats_cnx22k")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from imagenet_vocab import imagenet_index_of_subclasses
    in1k = ImageNetInfo("imagenet-1k")
    in22k = ImageNetInfo("imagenet-22k")
    pos22 = {in22k.index_to_label_name(i): i for i in range(in22k.num_classes())}
    ours = np.array([pos22[in1k.index_to_label_name(int(k))] for k in imagenet_index_of_subclasses(a.data)])
    bucket, owner = group_of_22k(ours)
    bucket[owner >= 0] = -1
    print("22k classes: ours or below", int((owner >= 0).sum()),
          "| bird, dog, reptile+amph, other animal, rest, ancestor:",
          [int((bucket == k).sum()) for k in range(6)], flush=True)
    model = timm.create_model(a.model, pretrained=True).to(a.device).eval()
    tf = create_transform(**resolve_data_config({}, model=model))
    train = ps.read_csv(f"{a.data}/train_data.csv")
    test_names = open("feats_c1/test_names.txt").read().split()
    jobs = [("train", [f"{a.data}/train_images/{n}" for n in train["image"]]),
            ("test", [f"{a.data}/test_images/{n}" for n in test_names])]
    G = torch.tensor(bucket, device=a.device)
    OW = torch.zeros(len(owner), 87, device=a.device)   # class -> our subclass, summing descendants
    OW[torch.tensor(np.flatnonzero(owner >= 0)), torch.tensor(owner[owner >= 0])] = 1.0
    for split, paths in jobs:
        feats, stats = [], []
        with torch.no_grad():
            for b in range(0, len(paths), a.bs):
                x = torch.stack([tf(Image.open(f).convert("RGB")) for f in paths[b:b + a.bs]]).to(a.device)
                h = model.forward_head(model.forward_features(x), pre_logits=True)
                q = model.get_classifier()(h).float().softmax(-1)
                f = h.float()
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
                st = torch.cat([q @ OW] + [q[:, G == k].sum(1, keepdim=True) for k in range(6)], 1)
                stats.append(st.cpu().numpy())
                if b % (a.bs * 40) == 0:
                    print(f"  {split} {b}/{len(paths)}", flush=True)
        np.save(f"{a.out}/{split}_feats.npy", np.concatenate(feats)[:, None, :].astype(np.float16))
        np.save(f"{a.out}/{split}_in22k.npy", np.concatenate(stats).astype(np.float32))
    with open(f"{a.out}/test_names.txt", "w") as fh:
        fh.write("\n".join(test_names))
    for fn in ("text_sub.npy", "text_sup.npy"):  # placeholders so load_feats works; unused
        np.save(f"{a.out}/{fn}", np.load(f"feats_c1/{fn}"))
    json.dump(dict(arch=a.model, pretrained="in22k", crops=1, logit_scale=100.0,
                   stats="87 ours (incl. descendants) | bird | dog | reptile+amph | other animal | rest | ancestors"),
              open(f"{a.out}/meta.json", "w"), indent=1)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()

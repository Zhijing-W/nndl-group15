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


def group_of_22k():
    from nltk.corpus import wordnet as wn
    roots = {0: [wn.synset("bird.n.01")], 1: [wn.synset("dog.n.01")],
             2: [wn.synset("reptile.n.01"), wn.synset("amphibian.n.03")]}
    animal = wn.synset("animal.n.01")
    info = ImageNetInfo("imagenet-22k")
    g = np.full(info.num_classes(), 4)  # 4 = not an animal
    for i in range(info.num_classes()):
        wnid = info.index_to_label_name(i)
        try:
            syn = wn.synset_from_pos_and_offset("n", int(wnid[1:]))
        except Exception:
            continue
        up = set(syn.closure(lambda x: x.hypernyms() + x.instance_hypernyms())) | {syn}
        for s, rs in roots.items():
            if any(r in up for r in rs):
                g[i] = s
                break
        else:
            if animal in up:
                g[i] = 3  # another animal
    return g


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
    grp = group_of_22k()
    grp_ex = grp.copy()
    grp_ex[ours] = -1  # our classes are counted separately
    print("22k classes per group (bird, dog, reptile+amph, other animal, rest):",
          [int((grp_ex == k).sum()) for k in range(5)], flush=True)
    model = timm.create_model(a.model, pretrained=True).to(a.device).eval()
    tf = create_transform(**resolve_data_config({}, model=model))
    train = ps.read_csv(f"{a.data}/train_data.csv")
    test_names = open("feats_c1/test_names.txt").read().split()
    jobs = [("train", [f"{a.data}/train_images/{n}" for n in train["image"]]),
            ("test", [f"{a.data}/test_images/{n}" for n in test_names])]
    G = torch.tensor(grp_ex, device=a.device)
    O = torch.tensor(ours, device=a.device)
    for split, paths in jobs:
        feats, stats = [], []
        with torch.no_grad():
            for b in range(0, len(paths), a.bs):
                x = torch.stack([tf(Image.open(f).convert("RGB")) for f in paths[b:b + a.bs]]).to(a.device)
                h = model.forward_head(model.forward_features(x), pre_logits=True)
                q = model.get_classifier()(h).float().softmax(-1)
                f = h.float()
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
                st = torch.cat([q[:, O]] + [q[:, G == k].sum(1, keepdim=True) for k in range(5)], 1)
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
                   stats="87 ours | bird | dog | reptile+amph | other animal | rest"),
              open(f"{a.out}/meta.json", "w"), indent=1)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()

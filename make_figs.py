#!/usr/bin/env python3
"""Figures for the report. Run after `baseline`, from the project root:

    .venv/bin/python make_figs.py --data Released_Data_NNDL_2025 --feats feats_c1 \
        --splits splits.json --runs runs/m1 --out figs

fig1_threshold   why a fitted novel logit b does not transfer: the known-class score of a
                 NOVEL image grows with the number of known classes K, while a seen image's
                 does not, so a bar calibrated at small K sits too low at large K.
fig2_hierarchies M1 / M2 / M3 / shuffled control, drawn to scale of the real class counts.
fig3_prior       prior-shift sensitivity from prior_sweep_*.csv.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

import phase1_starter as ps

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})
C_SEEN, C_NOVEL, C_ACC = "#2b6cb0", "#c05621", "#2f855a"


# --------------------------------------------------------------------- fig 1
def fig_threshold(a):
    """Zero-shot CLIP logits are per-class cosine similarities, so the score of a class does
    not depend on which other classes are in the candidate set. That lets us vary K honestly:
    we just take the max over a random subset of K known classes."""
    train, _, parent = ps.load_meta(a.data)
    X, _, t_sub, t_sup, meta, _ = ps.load_feats(a.feats)
    sp = ps.load_splits(a.splits)
    y_sup = train["superclass_index"].to_numpy()
    y_sub = train["subclass_index"].to_numpy()
    held = sp["held_out_subclasses"]
    known = np.array(sorted(set(range(ps.N_SUB)) - set(held)))
    va = sp["seeds"][list(sp["seeds"])[0]]["main"]["val"]
    Z = meta["logit_scale"] * X[va] @ t_sub.T          # (n_val, 87) cosine logits
    is_nov = np.isin(y_sub[va], held)

    rng = np.random.default_rng(0)
    Ks = [1, 2, 3, 5, 8, 12, 20, 35, 50, 75]
    nov_m, seen_m = [], []
    Zn, Zs, ys = Z[is_nov], Z[~is_nov], y_sub[va][~is_nov]
    for K in Ks:
        # novel image: best of K wrong guesses
        v = [Zn[:, rng.choice(known, K, replace=False)].max(1) for _ in range(20)]
        nov_m.append(np.mean(v))
        # seen image: its true class plus K-1 distractors
        w = []
        for _ in range(20):
            pick = rng.choice(known, K - 1, replace=False) if K > 1 else np.array([], int)
            cand = Zs[:, pick].max(1) if K > 1 else np.full(len(Zs), -np.inf)
            w.append(np.maximum(cand, Zs[np.arange(len(Zs)), ys]).mean())
        seen_m.append(np.mean(w))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1.35, 1]})
    ax.plot(Ks, seen_m, "o-", color=C_SEEN, ms=3.5, label="seen image (true class present)")
    ax.plot(Ks, nov_m, "o-", color=C_NOVEL, ms=3.5, label="novel image (best of K wrong guesses)")
    ax.fill_between(Ks, nov_m, seen_m, color="0.88", zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(Ks)
    ax.set_xticklabels(Ks)
    ax.minorticks_off()
    ax.set_xlabel("number of known classes $K$")
    ax.set_ylabel("max known-class logit")
    ax.set_title("(a) the margin a novel bias must sit in\nshrinks as $K$ grows", fontsize=8)
    ax.annotate("", xy=(75, nov_m[-1]), xytext=(75, seen_m[-1]),
                arrowprops=dict(arrowstyle="<->", color="0.4", lw=0.8))
    ax.text(52, (nov_m[-1] + seen_m[-1]) / 2, "margin", color="0.35", fontsize=7, ha="right")
    ax.legend(frameon=False, fontsize=7, loc="lower right")

    # (b) consequence on the real test set
    rate = {}
    for tag in ["linear", "linear_msp"]:
        d = pd.read_csv(os.path.join(a.runs, f"test_pred_{tag}.csv"))
        rate[tag] = (d["superclass_index"] == ps.NOVEL_SUPER).mean()
    bars = ["fitted bias $b$\n(absolute bar)", "MSP\n(relative)"]
    vals = [rate["linear"], rate["linear_msp"]]
    ax2.bar(bars, vals, color=[C_NOVEL, C_SEEN], width=0.55)
    ax2.axhline(ps.TEST_PRIOR["sup"], ls="--", lw=1, color="0.3")
    ax2.text(-0.42, ps.TEST_PRIOR["sup"] + 0.015, f"expected {ps.TEST_PRIOR['sup']:.0%}",
             fontsize=7, color="0.3", ha="left")
    for i, v in enumerate(vals):  # inside the bar when it is tall enough to hold the label
        inside = v > 0.08
        ax2.text(i, v - 0.025 if inside else v + 0.012, f"{v:.1%}", ha="center", fontsize=7.5,
                 va="top" if inside else "bottom", color="white" if inside else "0.15")
    ax2.set_ylim(0, 0.37)
    ax2.set_ylabel("test images called novel superclass")
    ax2.set_title("(b) fitted at $K{=}2$, applied at $K{=}3$\n", fontsize=8)
    fig.subplots_adjust(wspace=0.42)
    fig.savefig(os.path.join(a.out, "fig1_threshold.pdf"))
    fig.savefig(os.path.join(a.out, "fig1_threshold.png"))
    plt.close(fig)
    print("fig1_threshold: K =", Ks, "\n  novel", np.round(nov_m, 2), "\n  seen ", np.round(seen_m, 2))


# --------------------------------------------------------------------- fig 2
def _box(ax, x, y, w, h, text, fc, fs=6.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012",
                                fc=fc, ec="0.35", lw=0.7))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def _edge(ax, x1, y1, x2, y2, dashed=False):
    ax.plot([x1, x2], [y1, y2], color="0.45", lw=0.7, ls="--" if dashed else "-", zorder=0)


def fig_hierarchies(a):
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5))
    N = "novel"
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # M1 -- two independent heads
    ax = axes[0]
    ax.set_title("M1  flat", fontsize=8)
    _box(ax, 0.5, 0.80, 0.86, 0.17, "image", "#edf2f7")
    _box(ax, 0.27, 0.48, 0.44, 0.19, "3 super\n+ $\\nu$", "#bee3f8")
    _box(ax, 0.73, 0.48, 0.44, 0.19, "87 sub\n+ $\\nu$", "#bee3f8")
    _edge(ax, 0.5, 0.72, 0.27, 0.58); _edge(ax, 0.5, 0.72, 0.73, 0.58)
    ax.text(0.5, 0.17, "one $\\nu$ lumps\n'a fish' with\n'an unseen beagle'",
            ha="center", fontsize=6.3, color="#9c4221")

    # M2 -- superclass -> subclass
    ax = axes[1]
    ax.set_title("M2  super $\\to$ sub", fontsize=8)
    _box(ax, 0.5, 0.86, 0.30, 0.15, "root", "#edf2f7")
    for i, (lab, x) in enumerate(zip(["bird", "dog", "rept"], [0.17, 0.42, 0.67])):
        _box(ax, x, 0.57, 0.22, 0.14, lab, "#bee3f8")
        _edge(ax, 0.5, 0.78, x, 0.64)
        _box(ax, x, 0.28, 0.22, 0.15, "29\n+ $\\nu$", "#e6fffa", 6)
        _edge(ax, x, 0.50, x, 0.36)
    _box(ax, 0.90, 0.57, 0.17, 0.14, "$\\nu$", "#fed7d7")
    _edge(ax, 0.5, 0.78, 0.90, 0.64)
    ax.text(0.5, 0.06, "$\\nu$ at the root $\\neq$ $\\nu$ inside a superclass",
            ha="center", fontsize=6.3, color="#9c4221")

    # M3 -- WordNet groups
    ax = axes[2]
    ax.set_title("M3  + WordNet groups", fontsize=8)
    _box(ax, 0.5, 0.88, 0.26, 0.13, "root", "#edf2f7")
    _box(ax, 0.5, 0.64, 0.26, 0.13, "reptile", "#bee3f8")
    _edge(ax, 0.5, 0.815, 0.5, 0.705)
    for lab, x in [("snake\n4", 0.18), ("lizard\n11", 0.5), ("other\n14", 0.82)]:
        _box(ax, x, 0.36, 0.26, 0.17, lab, "#c6f6d5", 6)
        _edge(ax, 0.5, 0.575, x, 0.445)
    ax.text(0.5, 0.12, "an unseen rattlesnake is judged\nagainst 4 snakes, not 29 reptiles",
            ha="center", fontsize=6.3, color="#276749")

    # shuffled control
    ax = axes[3]
    ax.set_title("shuffled control", fontsize=8)
    _box(ax, 0.5, 0.88, 0.26, 0.13, "root", "#edf2f7")
    _box(ax, 0.5, 0.64, 0.26, 0.13, "reptile", "#bee3f8")
    _edge(ax, 0.5, 0.815, 0.5, 0.705)
    for lab, x in [("group A\n4", 0.18), ("group B\n11", 0.5), ("group C\n14", 0.82)]:
        _box(ax, x, 0.36, 0.26, 0.17, lab, "#e2e8f0", 6)
        _edge(ax, 0.5, 0.575, x, 0.445, dashed=True)
    ax.text(0.5, 0.12, "same shape and sizes,\nmembers permuted at random",
            ha="center", fontsize=6.3, color="0.35")
    fig.savefig(os.path.join(a.out, "fig2_hierarchies.pdf"))
    fig.savefig(os.path.join(a.out, "fig2_hierarchies.png"))
    plt.close(fig)
    print("fig2_hierarchies: ok")


# --------------------------------------------------------------------- fig 3
def fig_prior(a):
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.3), sharex=True)
    for ax, lvl, ttl in [(axes[0], "sup", "superclass"), (axes[1], "sub", "subclass")]:
        for tag, ls in [("linear", "-"), ("linear_msp", "--")]:
            f = os.path.join(a.runs, f"prior_sweep_{tag}.csv")
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f)
            nov = "sup_ce_novel_loso" if lvl == "sup" else "sub_ce_novel"
            lbl = "bias" if tag == "linear" else "MSP"
            ax.plot(d.fit_prior, d[f"{lvl}_ce_seen"], ls, color=C_SEEN, lw=1.2,
                    label=f"{lbl}: seen CE")
            ax.plot(d.fit_prior, d[nov], ls, color=C_NOVEL, lw=1.2, label=f"{lbl}: novel CE")
            ax.plot(d.fit_prior, d[f"est_{lvl}_ce"], ls, color=C_ACC, lw=1.6,
                    label=f"{lbl}: estimated CE")
        for tag, mk in [("linear", "*"), ("linear_msp", "P")]:
            f = os.path.join(a.runs, f"prior_sweep_{tag}.csv")
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f)
            i = d[f"est_{lvl}_ce"].idxmin()
            ax.plot(d.fit_prior[i], d[f"est_{lvl}_ce"][i], mk, color=C_ACC, ms=9,
                    mec="white", mew=0.6, zorder=5)
        ax.axvline(ps.TEST_PRIOR[lvl], color="0.3", ls=":", lw=1)
        ax.text(ps.TEST_PRIOR[lvl] - 0.02, ax.get_ylim()[1] * 0.97,
                f"true test prior {ps.TEST_PRIOR[lvl]:.2f}", fontsize=6.5, color="0.3",
                ha="right", va="top", rotation=90)
        ax.set_xlabel("novel share $p$ used to FIT the rule")
        ax.set_title(ttl, fontsize=8)
    axes[0].set_ylabel("cross-entropy")
    h, l = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.26)
    fig.legend(h, l, frameon=False, fontsize=6.5, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, -0.20, "$\\star$ / $+$ marks where the estimated CE bottoms out "
             "(bias needs $p \\gg$ the true prior to compensate; MSP does not)",
             ha="center", fontsize=6.3, color="0.3")
    fig.savefig(os.path.join(a.out, "fig3_prior.pdf"))
    fig.savefig(os.path.join(a.out, "fig3_prior.png"))
    plt.close(fig)
    print("fig3_prior: ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Released_Data_NNDL_2025")
    p.add_argument("--feats", default="feats_c1")
    p.add_argument("--splits", default="splits.json")
    p.add_argument("--runs", default="runs/m1")
    p.add_argument("--out", default="figs")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_threshold(a)
    fig_hierarchies(a)
    fig_prior(a)

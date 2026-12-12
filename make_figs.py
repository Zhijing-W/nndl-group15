#!/usr/bin/env python3
"""Figures for the report. Run after `baseline`, from the project root:

    .venv/bin/python make_figs.py --data Released_Data_NNDL_2025 --feats feats_c1 \
        --splits splits.json --runs runs/m1 --out figs

fig1_threshold   why a fitted novel logit b does not transfer: the known-class score of a
                 NOVEL image grows with the number of known classes K, while a seen image's
                 does not, so a bar calibrated at small K sits too low at large K.
fig2_prior       prior-shift sensitivity from prior_sweep_*.csv.
fig3_transductive  the controlled K-shift experiment (kshift.csv) and the effect of the
                 one-scalar transductive correction on the real test set.
fig4_hierarchies M1 / M2 / M3 / shuffled control, drawn to scale of the real class counts.
fig5_per_superclass  the grouping only touches reptile, and so does the effect; bird and dog
                 are untouched in both trees and serve as controls. Reads --hier.
fig6_rate_sweep  forcing the novel-subclass rate end to end: where the accuracy optimum sits
                 relative to the batch's true novel share. Reads --hier.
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
    fig.savefig(os.path.join(a.out, "fig4_hierarchies.pdf"))
    fig.savefig(os.path.join(a.out, "fig4_hierarchies.png"))
    plt.close(fig)
    print("fig4_hierarchies: ok")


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
    fig.savefig(os.path.join(a.out, "fig2_prior.pdf"))
    fig.savefig(os.path.join(a.out, "fig2_prior.png"))
    plt.close(fig)
    print("fig2_prior: ok")


# --------------------------------------------------------------------- fig 3
def fig_transductive(a):
    k = pd.read_csv(os.path.join(a.runs, "kshift.csv"))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1.25, 1]})

    lab = [f"{r.K_fit}$\\to${r.K_apply}" for r in k.itertuples()]
    x = np.arange(len(k))
    ax.bar(x - 0.19, k.ce_direct, 0.38, color=C_NOVEL, label="transfer the fitted bar")
    ax.bar(x + 0.19, k.ce_transductive, 0.38, color=C_SEEN, label="shift it to match the prior")
    for i, g in enumerate(k.ce_gain):
        if g > 0.04:
            ax.text(i, max(k.ce_direct[i], k.ce_transductive[i]) + 0.04, f"$-${g:.0%}",
                    ha="center", fontsize=6.5, color="0.25")
    n_ctrl = int((k.K_fit == k.K_apply).sum())
    ax.axvline(len(k) - n_ctrl - 0.5, color="0.6", lw=0.8, ls=":")
    ax.text(len(k) - n_ctrl / 2 - 0.5, 1.60, "controls ($K$ unchanged)",
            ha="center", fontsize=6.3, color="0.4")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7)
    ax.set_xlabel("known classes, fitted $\\to$ applied")
    ax.set_ylabel("cross-entropy")
    ax.set_title("(a) the fix recovers most of what the shift costs,\n"
                 "and little when there is no shift", fontsize=8)
    ax.set_ylim(0, 1.72)
    ax.legend(frameon=False, fontsize=6.8, loc="upper right", bbox_to_anchor=(1.0, 0.86))

    tags = [("linear", "bias"), ("linear_msp", "MSP")]
    before = [pd.read_csv(os.path.join(a.runs, f"test_pred_{t}.csv")).superclass_index.eq(
        ps.NOVEL_SUPER).mean() for t, _ in tags]
    after = [pd.read_csv(os.path.join(a.runs, f"test_pred_{t}_tr.csv")).superclass_index.eq(
        ps.NOVEL_SUPER).mean() for t, _ in tags]
    x = np.arange(len(tags))
    ax2.bar(x - 0.19, before, 0.38, color=C_NOVEL, label="as fitted")
    ax2.bar(x + 0.19, after, 0.38, color=C_SEEN, label="after the shift")
    ax2.axhline(ps.TEST_PRIOR["sup"], ls="--", lw=1, color="0.3")
    ax2.text(-0.45, ps.TEST_PRIOR["sup"] + 0.014, f"expected {ps.TEST_PRIOR['sup']:.0%}",
             fontsize=7, color="0.3", ha="left")
    for i, (b_, a_) in enumerate(zip(before, after)):  # label inside tall bars, above short ones
        for off, v in [(-0.19, b_), (0.19, a_)]:
            tall = v > 0.08
            ax2.text(i + off, v - 0.012 if tall else v + 0.008, f"{v:.1%}", ha="center",
                     fontsize=6.8, va="top" if tall else "bottom",
                     color="white" if tall else "0.15")
    ax2.set_xticks(x); ax2.set_xticklabels([n for _, n in tags])
    ax2.set_ylim(0, 0.40)
    ax2.set_ylabel("test images called novel superclass")
    ax2.set_title("(b) on the real test set\n", fontsize=8)
    ax2.legend(frameon=False, fontsize=6.8, loc="lower right")
    fig.subplots_adjust(wspace=0.38)
    fig.savefig(os.path.join(a.out, "fig3_transductive.pdf"))
    fig.savefig(os.path.join(a.out, "fig3_transductive.png"))
    plt.close(fig)
    print("fig3_transductive: ok")


# --------------------------------------------------------------------- fig 5
def fig_per_superclass(a):
    """M3 adds groups inside reptile only, so bird and dog are byte-identical to M2 in both the
    semantic and the shuffled tree. They are controls, and the aggregate number buries them."""
    d = pd.read_csv(os.path.join(a.hier, "val_per_seed.csv"))
    d = d[d.calibration == "rate_match"]
    sups = ["bird", "dog", "reptile"]
    models = [("m2", "M2 (no groups)"), ("m3", "M3 (WordNet)"), ("m3_shuffled", "shuffled")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})

    x = np.arange(len(sups))
    for i, (m, lab) in enumerate(models):
        g = d[d.model == m]
        mu = [g[f"{s_}_sub_novel_auroc"].mean() for s_ in sups]
        sd = [g[f"{s_}_sub_novel_auroc"].std(ddof=0) for s_ in sups]
        ax.bar(x + (i - 1) * 0.27, mu, 0.27, yerr=sd, capsize=2, label=lab,
               color=[C_SEEN, C_ACC, "#a0aec0"][i],
               error_kw=dict(lw=0.7, ecolor="0.35"))
    ax.set_xticks(x)
    ax.set_xticklabels(["bird", "dog", "reptile"], fontsize=8)
    for i, note in enumerate(["no groups", "no groups", "4 snakes,\n11 lizards"]):
        ax.annotate(note, (i, 0), xytext=(0, -26), textcoords="offset points",
                    ha="center", va="top", fontsize=6.3, color="0.4")
    ax.set_ylim(0.6, 1.06)
    ax.set_ylabel("novelty AUROC")
    ax.set_title("(a) the grouping only touches reptile,\nand so does the effect", fontsize=8)
    ax.legend(frameon=False, fontsize=6.6, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.2)

    g3 = d[d.model == "m3"].set_index("seed")
    gs = d[d.model == "m3_shuffled"].set_index("seed")
    gap = {s_: (g3[f"{s_}_sub_novel_auroc"] - gs[f"{s_}_sub_novel_auroc"]) for s_ in sups}
    ax2.bar(x, [gap[s_].mean() for s_ in sups], 0.5,
            yerr=[gap[s_].std(ddof=0) for s_ in sups], capsize=3,
            color=["#cbd5e0", "#cbd5e0", C_ACC], error_kw=dict(lw=0.8, ecolor="0.35"))
    ax2.axhline(0, color="0.4", lw=0.8)
    for i, s_ in enumerate(sups):
        v = gap[s_].mean()
        ax2.text(i, v + 0.006, f"{v:+.4f}", ha="center", fontsize=6.8)
    ax2.set_xticks(x); ax2.set_xticklabels(sups, fontsize=7.5)
    ax2.set_ylabel("AUROC, M3 $-$ shuffled")
    ax2.set_title("(b) two untouched superclasses\nact as controls", fontsize=8)
    fig.subplots_adjust(wspace=0.38)
    fig.savefig(os.path.join(a.out, "fig5_per_superclass.pdf"))
    fig.savefig(os.path.join(a.out, "fig5_per_superclass.png"))
    plt.close(fig)
    print("fig5_per_superclass:", {s_: round(gap[s_].mean(), 4) for s_ in sups})


# --------------------------------------------------------------------- fig 6
def fig_rate_sweep(a, val_share=0.4715):
    f = os.path.join(a.hier, "rate_sweep.csv")
    if not os.path.exists(f):
        print("fig6_rate_sweep: no rate_sweep.csv, skipped")
        return
    d = pd.read_csv(f)
    d = d[d.model == "m3"].groupby("target").mean(numeric_only=True).reset_index()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.6))

    ax.plot(d.target, d.acc_seen, "-", color=C_SEEN, lw=1.4, label="images with a seen subclass")
    ax.plot(d.target, d.acc_novel, "-", color=C_NOVEL, lw=1.4, label="images with a novel subclass")
    ax.plot(d.target, d.acc_on_val, "-", color=C_ACC, lw=1.8, label="all validation images")
    i = d.acc_on_val.idxmax()
    ax.plot(d.target[i], d.acc_on_val[i], "*", color=C_ACC, ms=11, mec="white", mew=0.6, zorder=5)
    ax.axvline(val_share, color="0.3", ls=":", lw=1)
    ax.text(val_share - 0.02, 1.02, f"true novel share {val_share:.3f}", rotation=90,
            fontsize=6.5, color="0.3", ha="right", va="top")
    ax.set_xlabel("novel-subclass rate we force")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("(a) the optimum sits at the true share", fontsize=8)
    ax.legend(frameon=False, fontsize=6.3, loc="lower left")

    ax2.plot(d.target, d.acc_at_test_prior, "-", color=C_ACC, lw=1.8)
    j = d.acc_at_test_prior.idxmax()
    ax2.plot(d.target[j], d.acc_at_test_prior[j], "*", color=C_ACC, ms=11, mec="white", mew=0.6,
             zorder=5)
    ax2.axvline(ps.TEST_PRIOR["sub"], color="0.3", ls=":", lw=1)
    ax2.text(ps.TEST_PRIOR["sub"] - 0.015, 0.58, f"test prior {ps.TEST_PRIOR['sub']:.4f}",
             rotation=90, fontsize=6.5, color="0.3", ha="right")
    ax2.set_xlabel("novel-subclass rate we force")
    ax2.set_ylabel("accuracy reweighted to the test prior")
    ax2.set_ylim(0.55, 0.92)
    ax2.set_title("(b) reweighting is not the same as\nhaving that mix", fontsize=8)
    fig.subplots_adjust(wspace=0.34)
    fig.savefig(os.path.join(a.out, "fig6_rate_sweep.pdf"))
    fig.savefig(os.path.join(a.out, "fig6_rate_sweep.png"))
    plt.close(fig)
    print(f"fig6_rate_sweep: plain optimum at {d.target[i]:.2f} (true {val_share:.4f}); "
          f"reweighted optimum at {d.target[j]:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Released_Data_NNDL_2025")
    p.add_argument("--feats", default="feats_c1")
    p.add_argument("--splits", default="splits.json")
    p.add_argument("--runs", default="runs/m1")
    p.add_argument("--hier", default="runs/hierarchy")
    p.add_argument("--out", default="figs")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_threshold(a)
    fig_prior(a)
    fig_transductive(a)
    fig_hierarchies(a)
    if os.path.isdir(a.hier):
        fig_per_superclass(a)
        fig_rate_sweep(a)
    else:
        print(f"{a.hier} missing, skipping the hierarchy figures")

# -*- coding: utf-8 -*-
"""Figure 4 - LOSO: which subjects the 8:1:1 split happened to pick, and how
one subject's margin collapses to chance.

(a) per-subject accuracy, ranked; the two subjects used as the 8:1:1 test set
    sit inside the top five.
(b) accuracy vs margin bucket for SC411 against everyone else, with the two
    margin distributions on top (SC411 shifts left: KS D=0.289, p<1e-4).
"""
import os
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, ks_2samp

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.linewidth": 0.8,
    "savefig.bbox": "tight",
})

RED = "#D55E00"
AMBER = "#E69F00"
BLUE = "#0173B2"
GREY = "#8A8A8A"

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "paper", "figs")

S = json.load(open(os.path.join(RES, "summary_loso.json"), encoding="utf-8"))
ps = sorted(S["per_subject"], key=lambda r: -r["acc"])
acc = np.array([r["acc"] for r in ps])
subs = [r["subj"] for r in ps]
idx = {s: i for i, s in enumerate(subs)}

d = np.load(os.path.join(RES, "paper_loso_margin.npz"), allow_pickle=True)
margin, y, pred, subj = d["margin"], d["y"], d["pred"], d["subj"]
hit = (pred == y)

fig = plt.figure(figsize=(7.7, 3.55))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.27,
                      left=0.065, right=0.985, top=0.885, bottom=0.155)

# ---------------- (a) -------------------------------------------------------
a = fig.add_subplot(gs[0, 0])
xs = np.arange(1, len(acc) + 1)
mu, sd = acc.mean(), acc.std(ddof=1)

a.axhspan(mu - sd, mu + sd, color="#BFBFBF", alpha=0.26, zorder=0, lw=0)
a.axhline(mu, ls=(0, (4, 3)), lw=1.0, color="#5A5A5A", zorder=1)
a.axhline(0.827, ls=(0, (1.5, 2)), lw=1.0, color=AMBER, zorder=1)

is_pick = np.array([s in ("SC406", "SC414") for s in subs])
a.scatter(xs[~is_pick], acc[~is_pick], s=44, c="#7C93A6", alpha=0.85,
          edgecolor="white", lw=0.7, zorder=3, label="other 18 subjects")
a.scatter(xs[is_pick], acc[is_pick], s=80, c=AMBER, edgecolor="#8A5A00",
          lw=0.9, zorder=4, label="used as 8:1:1 test set")
a.scatter([len(acc)], [acc[-1]], s=92, c=RED, edgecolor="#7A2E00", lw=0.9,
          zorder=5, label="SC411")

i414, i406 = idx["SC414"], idx["SC406"]
a.annotate("SC414  %.3f" % acc[i414], xy=(i414 + 1, acc[i414]),
           xytext=(i414 + 2.2, 0.897), fontsize=10.5, color="#8A5A00",
           va="center",
           arrowprops=dict(arrowstyle="-", lw=0.7, color="#8A5A00",
                           shrinkA=1, shrinkB=4))
a.annotate("SC406  %.3f" % acc[i406], xy=(i406 + 1, acc[i406]),
           xytext=(i406 + 2.0, 0.792), fontsize=10.5, color="#8A5A00",
           va="center",
           arrowprops=dict(arrowstyle="-", lw=0.7, color="#8A5A00",
                           shrinkA=1, shrinkB=4))
a.annotate("SC411  %.3f" % acc[-1], xy=(len(acc), acc[-1]),
           xytext=(18.4, 0.318), fontsize=10.5, color=RED, va="center",
           ha="right",
           arrowprops=dict(arrowstyle="-", lw=0.7, color=RED,
                           shrinkA=1, shrinkB=4))

a.text(21, 0.284, "chance 0.20", ha="right", va="top", fontsize=9.5,
       color="#B03A2E")
a.annotate("mean %.3f $\\pm$ %.3f" % (mu, sd), xy=(16.4, mu - sd),
           xytext=(20.8, 0.605), ha="right", va="top", fontsize=10.5,
           color="#4A4A4A",
           arrowprops=dict(arrowstyle="-", lw=0.7, color="#8A8A8A",
                           shrinkA=2, shrinkB=2))
a.text(21, 0.827 + 0.008, "selected level", ha="right", va="bottom",
       fontsize=9.5, color="#8A5A00")

a.set_xlim(0, 21.5)
a.set_ylim(0.26, 0.915)
a.set_xticks([1, 5, 10, 15, 20])
a.set_xlabel("subjects, ranked by accuracy", fontsize=12.5)
a.set_ylabel("LOSO accuracy", fontsize=12.5)
a.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
a.set_title("(a)  The split drew two of the top five", fontsize=12.5, pad=9,
            loc="left")
a.legend(loc="lower left", bbox_to_anchor=(0.0, 0.015), frameon=False,
         fontsize=10, handletextpad=0.4, borderaxespad=0.0,
         labelspacing=0.35)

# ---------------- (b) -------------------------------------------------------
sub_gs = gs[0, 1].subgridspec(2, 1, height_ratios=[1.0, 3.0], hspace=0.07)
b1 = fig.add_subplot(sub_gs[0])
b2 = fig.add_subplot(sub_gs[1], sharex=b1)

m411, moth = margin[subj == "SC411"], margin[subj != "SC411"]
ks = ks_2samp(m411, moth)

peak = 0.0
for v, col in ((moth, GREY), (m411, RED)):
    k = gaussian_kde(v, bw_method=0.28)
    xx = np.linspace(0, 1, 240)
    peak = max(peak, k(xx).max())
    b1.fill_between(xx, k(xx), color=col, alpha=0.26, lw=0)
    b1.plot(xx, k(xx), color=col, lw=1.2)

b1.set_ylim(0, peak * 1.42)
b1.set_yticks([])
b1.set_ylabel("density", fontsize=10.5, labelpad=2)
b1.tick_params(axis="x", labelbottom=False)
for sp in ("top", "right", "left"):
    b1.spines[sp].set_visible(False)
b1.set_xlim(0, 1)
b1.text(0.985, 0.96, "margin: KS D=%.2f, p<1e-4" % ks.statistic,
        transform=b1.transAxes, ha="right", va="top", fontsize=10,
        color="#3F3F3F")
b1.set_title("(b)  For one subject, margin means nothing", fontsize=12.5, pad=9,
             loc="left")

edges = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.01])
mids = 0.5 * (edges[:-1] + edges[1:])
labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]


def curve(mask):
    out = []
    for i in range(5):
        m = mask & (margin >= edges[i]) & (margin < edges[i + 1])
        out.append(hit[m].mean() if m.sum() >= 20 else np.nan)
    return np.array(out)


c_all = curve(np.ones(len(hit), bool))
c_411 = curve(subj == "SC411")

b2.axhline(0.2, ls=":", lw=1.0, color="#B03A2E", zorder=1)
b2.plot(mids, c_all, "-o", color=BLUE, lw=1.6, ms=6.5,
        label="other 19 subjects", zorder=3)
b2.plot(mids, c_411, "-o", color=RED, lw=1.8, ms=7,
        label="SC411", zorder=4)

b2.text(0.985, 0.700, "at chance in every\nbucket below 0.6", ha="right",
        va="top", fontsize=10.5, color=RED, linespacing=1.35)

b2.set_xlim(0, 1)
b2.set_ylim(0.08, 1.02)
b2.set_xticks(mids)
b2.set_xticklabels(labels, fontsize=10)
b2.set_xlabel("margin  ($p_{(1)}-p_{(2)}$), bucket", fontsize=12.5)
b2.set_ylabel("accuracy within bucket", fontsize=12.5)
b2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
b2.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
b2.legend(loc="upper left", frameon=False, fontsize=10.5, handletextpad=0.35,
          borderaxespad=0.35, labelspacing=0.3)

fig.savefig(os.path.join(OUT, "Fig4_loso.png"), dpi=400)
fig.savefig(os.path.join(OUT, "Fig4_loso.pdf"))
print("saved; KS D=%.3f" % ks.statistic)
print("all ", np.round(c_all, 3))
print("411 ", np.round(c_411, 3))

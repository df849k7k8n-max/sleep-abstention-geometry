# -*- coding: utf-8 -*-
"""Figure 2 - the tau identity (a) and per-pair FCE rates (b).

(a) single-seed (seed 0) pooled LOSO so that the identity is exact:
    FCE  <=>  tau < 0.5, checked per sample.
(b) 5-seed ensemble per-pair rates, the numbers quoted in the text.
"""
import os
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "savefig.bbox": "tight",
})

RED = "#D55E00"
BLUE = "#0173B2"
GREY = "#6E6E6E"
C_TGT = ["#D55E00", "#E69F00", "#009E73", "#0173B2", "#CC79A7"]  # W,N1,N2,N3,REM
NAMES = ["W", "N1", "N2", "N3", "REM"]

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "paper", "figs")

# ---------------- data ----------------
d = np.load(os.path.join(RES, "paper_tau_seed0.npz"), allow_pickle=True)
tau, dt, dp, L = d["tau"], d["dt"], d["dp"], d["L"]
err, fce = d["err"], d["fce"]
z = (dt - dp) / L

m = err & np.isfinite(tau)
t, zz, f = tau[m], z[m], fce[m]

S = json.load(open(os.path.join(RES, "summary_fce_rate_why.json"), encoding="utf-8"))
pairs = [r for r in S["pairs"] if r["n"] >= 40]
pairs.sort(key=lambda r: -r["fce_rate"])

fig = plt.figure(figsize=(7.6, 3.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.22], wspace=0.30,
                      left=0.085, right=0.985, top=0.905, bottom=0.245)

# ---------------- (a) identity ----------------
a = fig.add_subplot(gs[0, 0])
a.scatter(t[~f], zz[~f], s=7, c=BLUE, alpha=0.30, lw=0, rasterized=True,
          label="RCE  (n=%d)" % (~f).sum())
a.scatter(t[f], zz[f], s=9, c=RED, alpha=0.65, lw=0, rasterized=True,
          label="FCE  (n=%d)" % f.sum())
a.axvline(0.5, ls=(0, (4, 3)), lw=1.1, color="#333333", zorder=3)
a.axhline(0.0, ls="-", lw=0.9, color="#999999", zorder=2)
a.set_xlim(-0.02, 1.02)
a.set_ylim(-0.78, 1.02)
a.set_xlabel("Normalized projection position  $\\tau$", fontsize=12.5)
a.set_ylabel("$(d_{\\mathrm{true}}-d_{\\mathrm{pred}})\\,/\\,L$", fontsize=12.5)
a.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2,
         frameon=False, fontsize=11, handletextpad=0.3, columnspacing=1.2,
         markerscale=2.6, borderaxespad=0.0)
a.text(0.035, 0.975, "0 of 953 FCE  $\\tau>0.5$", transform=a.transAxes,
       ha="left", va="top", fontsize=10.5, color=RED)
a.text(0.035, 0.898, "0 of 3973 RCE  $\\tau<0.5$", transform=a.transAxes,
       ha="left", va="top", fontsize=10.5, color=BLUE)
a.set_title("(a)  The identity is exact, sample by sample", fontsize=12.5,
            pad=26, loc="left")

# ---------------- (b) per-pair rates ----------------
b = fig.add_subplot(gs[0, 1])
x = np.arange(len(pairs))
vals = [r["fce_rate"] for r in pairs]
cols = [C_TGT[r["tgt_i"]] for r in pairs] if "tgt_i" in pairs[0] else \
       [C_TGT[NAMES.index(r["tgt"])] for r in pairs]
b.bar(x, vals, color=cols, width=0.74, edgecolor="white", lw=0.4)
b.set_xticks(x)
b.set_xticklabels(["%s\u2192%s" % (r["src"], r["tgt"]) for r in pairs],
                  rotation=52, ha="right", fontsize=10.5)
b.set_ylabel("FCE rate within a confusion pair", fontsize=12.5)
b.set_ylim(0, 0.52)
b.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
b.set_yticklabels(["0", "10%", "20%", "30%", "40%", "50%"])
b.axhline(np.mean(vals), ls=(0, (3, 2.5)), lw=0.9, color="#555555", zorder=3)
b.text(len(pairs) - 0.4, np.mean(vals) + 0.012, "mean %.1f%%" % (100 * np.mean(vals)),
       ha="right", va="bottom", fontsize=10.5, color="#555555")
# 标最高与最低
for i in (0, len(pairs) - 1):
    b.text(x[i], vals[i] + 0.012, "%.1f%%" % (100 * vals[i]), ha="center",
           va="bottom", fontsize=10.5,
           color=cols[i], fontweight="bold")
b.set_title("(b)  ...but its rate is a property of the pair", fontsize=12.5,
            pad=26, loc="left")
b.legend(handles=[Line2D([], [], marker="s", ls="", ms=7, color=C_TGT[i],
                         label=NAMES[i]) for i in range(5)],
         loc="upper right", frameon=False, fontsize=10.5, ncol=2,
         title="target class", title_fontsize=10.5, handletextpad=0.3,
         columnspacing=0.8, borderaxespad=0.15)

fig.savefig(os.path.join(OUT, "Fig2_tau_identity.png"), dpi=400)
fig.savefig(os.path.join(OUT, "Fig2_tau_identity.pdf"))
print("saved; pairs", len(pairs), "max", max(vals), "min", min(vals))

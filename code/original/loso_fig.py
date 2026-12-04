"""fig14：LOSO 复验 —— 20 名被试各当过一次 test。"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RES = "results"
C_T, C_A, C_R, C_G, C_P = "#c0392b", "#2c6fbb", "#95a5a6", "#1e8449", "#8e44ad"

plt.rcParams.update({
    "font.size": 7, "axes.linewidth": 0.7, "axes.edgecolor": "0.3",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "axes.labelsize": 7.0, "axes.titlesize": 7.4,
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "DejaVu Sans", "axes.unicode_minus": False,
})


def cap(a, s):
    a.set_title(s, loc="left", fontsize=7.2, pad=4, color="0.12")


S = json.load(open(os.path.join(RES, "summary_loso.json"), encoding="utf-8"))
T = json.load(open(os.path.join(RES, "summary_temporal.json"), encoding="utf-8"))
per = S["per_subject"]
bs = S["bootstrap"]

fig = plt.figure(figsize=(7.4, 5.0))
gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.36,
                      left=0.075, right=0.985, top=0.925, bottom=0.12)

# ---------------- (a) 逐被试准确率
a = fig.add_subplot(gs[0, 0])
rows = sorted(per, key=lambda r: r["acc"])
acc = np.array([r["acc"] for r in rows])
xs = np.arange(len(rows))
a.bar(xs, acc, 0.72, color=C_A, alpha=0.85, lw=0)
bad = [i for i, r in enumerate(rows) if r["acc"] < 0.5]
for i in bad:
    a.bar([i], [acc[i]], 0.72, color=C_T, lw=0)
    pass
a.axhline(S["acc"], color="0.35", ls="--", lw=0.8)
a.text(0.4, S["acc"] + 0.02, "pooled %.3f" % S["acc"], fontsize=5.4, color="0.35")
a.set_ylim(0, 1.0)
a.text(0.985, 0.965, "red = SC411 (0.37)", transform=a.transAxes, ha="right",
       va="top", fontsize=5.4, color=C_T)
a.set_xticks([])
a.set_xlabel("20 subjects, ranked by accuracy", fontsize=6.6)
a.set_ylabel("accuracy (LOSO)", fontsize=6.6)
cap(a, "(a) One subject collapses to 0.37")

# ---------------- (b) 逐被试 A(margin) vs A(U)
a = fig.add_subplot(gs[0, 1])
am = np.array([r["a_margin"] for r in per])
au = np.array([r["a_u"] for r in per])
a.plot([0.45, 0.95], [0.45, 0.95], "--", color="0.45", lw=0.8)
a.scatter(am, au, s=13, color=C_P, alpha=0.85, lw=0)
n_u = int(sum(au > am))
a.text(0.635, 0.885, "U above margin: %d/%d" % (n_u, len(am)), fontsize=5.6, color=C_P)
a.set_xlim(0.6, 0.92)
a.set_ylim(0.5, 0.92)
a.set_xlabel("AUC(margin, error) per subject", fontsize=6.4)
a.set_ylabel("AUC(U, error) per subject", fontsize=6.4)
cap(a, "(b) U loses to margin in 19 of 20")

# ---------------- (c) 逐被试 A(margin) vs A(sw)
a = fig.add_subplot(gs[0, 2])
asw = np.array([r["a_sw"] for r in per])
a.plot([0.45, 0.95], [0.45, 0.95], "--", color="0.45", lw=0.8)
a.scatter(am, asw, s=13, color=C_G, alpha=0.85, lw=0)
n_s = int(sum(asw > am))
a.text(0.635, 0.905, "sw above margin: %d/%d" % (n_s, len(am)), fontsize=5.6, color=C_G)
a.set_xlim(0.6, 0.92)
a.set_ylim(0.4, 0.95)
a.set_xlabel("AUC(margin, error) per subject", fontsize=6.4)
a.set_ylabel("AUC(sw, error) per subject", fontsize=6.4)
cap(a, "(c) Temporal signal splits 9 vs 11")

# ---------------- (d) U 在 margin 五分位内
a = fig.add_subplot(gs[1, 0])
rw = S["u_strat_margin"]["rows"]
xs = np.arange(len(rw))
a.axhline(0.5, color="0.4", ls="--", lw=0.9)
a.plot(xs, [r["auroc"] for r in rw], "o-", color=C_P, ms=3.2, lw=1.0)
a.fill_between([-0.4, len(rw) - 0.6], 0.47, 0.53, color=C_P, alpha=0.08, lw=0)
a.set_xticks(xs)
a.set_xticklabels(["Q1\nlow m", "Q2", "Q3", "Q4", "Q5\nhigh m"], fontsize=5.8)
a.set_xlim(-0.5, len(rw) - 0.5)
a.set_ylim(0.44, 0.58)
a.set_ylabel("AUC(U, FCE | error) within bin", fontsize=6.4)
a.set_xlabel("margin quintile", fontsize=6.6)
cap(a, "(d) Stratified U is flat at chance")

# ---------------- (e) 五种打分的错误检测 AUC
a = fig.add_subplot(gs[1, 1])
labels = ["margin", "U", "sw", "m+U", "m+sw"]
pt = [bs["a_margin"]["mean"], bs["a_u"]["mean"], bs["a_sw"]["mean"],
      bs["a_margin"]["mean"] + bs["d_comb_u"]["mean"],
      bs["a_margin"]["mean"] + bs["d_comb_sw"]["mean"]]
lo = [bs["a_margin"]["lo"], bs["a_u"]["lo"], bs["a_sw"]["lo"],
      bs["a_margin"]["mean"] + bs["d_comb_u"]["lo"],
      bs["a_margin"]["mean"] + bs["d_comb_sw"]["lo"]]
hi = [bs["a_margin"]["hi"], bs["a_u"]["hi"], bs["a_sw"]["hi"],
      bs["a_margin"]["mean"] + bs["d_comb_u"]["hi"],
      bs["a_margin"]["mean"] + bs["d_comb_sw"]["hi"]]
cols = [C_A, C_P, C_G, C_P, C_G]
xs = np.arange(5)
a.errorbar(xs, pt, yerr=[np.array(pt) - np.array(lo), np.array(hi) - np.array(pt)],
           fmt="none", ecolor="0.45", elinewidth=0.7, capsize=2)
for i, (x, v, c) in enumerate(zip(xs, pt, cols)):
    a.plot([x], [v], "o", color=c, ms=4, mfc=c if i < 3 else "white", mew=1.0)
    a.text(x, hi[i] + 0.006, "%.3f" % v, ha="center", fontsize=5.2, color="0.25")
a.set_xticks(xs)
a.set_xticklabels(labels, fontsize=6.0)
a.set_ylim(0.62, 0.86)
a.set_ylabel("AUC (error detection)", fontsize=6.6)
cap(a, "(e) Only m+sw clears margin's CI")

# ---------------- (f) 增量的两个口径
a = fig.add_subplot(gs[1, 2])
old_dsw = (T["train"]["global"]["a_comb_err"] - T["train"]["global"]["a_margin_err"])
pts = [(bs["d_comb_u"]["mean"], bs["d_comb_u"]["lo"], bs["d_comb_u"]["hi"], C_P, "U"),
       (bs["d_comb_sw"]["mean"], bs["d_comb_sw"]["lo"], bs["d_comb_sw"]["hi"], C_G, "sw"),
       (old_dsw, np.nan, np.nan, C_R, "sw\n8:1:1")]
xs = np.array([0, 1, 2])
a.axhline(0, color="0.3", lw=0.9)
for i, (v, l, h, c, lab) in enumerate(pts):
    if np.isnan(l):
        a.plot([i], [v], "D", color=c, ms=4, mfc="white", mew=1.1)
    else:
        a.errorbar([i], [v], yerr=[[v - l], [h - v]], fmt="o", color=c, ms=4,
                   elinewidth=0.8, capsize=2.4)
        a.text(i + 0.12, v, "%.3f" % v, fontsize=5.2, color=c, va="center")
a.set_xticks(xs)
a.set_xticklabels(["m+U\n(LOSO)", "m+sw\n(LOSO)", "m+sw\nold split"], fontsize=5.9)
a.set_xlim(-0.5, 2.6)
a.set_ylim(-0.008, 0.076)
a.set_ylabel("Δ AUC over margin alone", fontsize=6.4)
a.text(0.03, 0.94, "bars = subject bootstrap CI (n=1000)", transform=a.transAxes,
       fontsize=5.1, color="0.4")
cap(a, "(f) LOSO halves the temporal gain")

fig.savefig(os.path.join(RES, "fig14_loso.png"), bbox_inches="tight")
print("[saved] results/fig14_loso.png")

"""fig16：每对混淆的 FCE 率差异从哪来。

(a) 5x5 FCE 率矩阵：行=真类，列=预测类 —— 同一对的两个方向差多少
(b) 每对误判在轴上的位置 tau（0=真类中心，1=预测类中心）；实点=10% 分位（开火点），
    空心=中位，横线=10-90% 区间；tau<0.5 即 FCE
(c) 扣掉目标类均值后，FCE 率对中心距 L 的残差 —— 第二个因子
(d) 观测 vs 双因子模型（目标类 + 1/L）
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

RES = "results"
NAMES = ["W", "N1", "N2", "N3", "REM"]
C = {"W": "#c0392b", "N1": "#2c6fbb", "N2": "#1e8449", "N3": "#8e44ad", "REM": "#d68910"}

plt.rcParams.update({
    "font.size": 7, "axes.linewidth": 0.7, "axes.edgecolor": "0.3",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "axes.labelsize": 7.0, "axes.titlesize": 7.4,
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "DejaVu Sans", "axes.unicode_minus": False,
})

S = json.load(open(os.path.join(RES, "summary_fce_rate_why.json"), encoding="utf-8"))
rows = S["pairs"]


def cap(a, s):
    a.set_title(s, loc="left", fontsize=7.2, pad=4, color="0.12")


fig = plt.figure(figsize=(7.4, 5.5))
gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.42,
                      left=0.075, right=0.975, top=0.928, bottom=0.155)

# ---------------- (a) FCE 率矩阵
a = fig.add_subplot(gs[0, 0])
M = np.full((5, 5), np.nan)
N = np.zeros((5, 5), int)
for r in rows:
    M[r["src_i"], r["tgt_i"]] = r["fce_rate"]
    N[r["src_i"], r["tgt_i"]] = r["n"]
masked = np.ma.masked_invalid(M)
cmap = plt.get_cmap("YlOrRd").copy()
cmap.set_bad("white")
im = a.imshow(masked, cmap=cmap, vmin=0, vmax=0.5)
for i in range(5):
    for j in range(5):
        if i == j:
            continue
        if N[i, j]:
            a.text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=5.4,
                   color="white" if M[i, j] > 0.30 else "0.15")
        else:
            a.text(j, i, "\u00b7", ha="center", va="center", fontsize=6, color="0.6")
a.set_xticks(range(5)); a.set_xticklabels(NAMES, fontsize=6.0)
a.set_yticks(range(5)); a.set_yticklabels(NAMES, fontsize=6.0)
a.set_xlabel("predicted", fontsize=6.4, labelpad=1)
a.set_ylabel("true", fontsize=6.4, labelpad=1)
cap(a, "(a) FCE rate is directional, not symmetric")
cb = fig.colorbar(im, ax=a, fraction=0.045, pad=0.03)
cb.ax.tick_params(labelsize=5.2, width=0.5)
cb.set_label("FCE / errors", fontsize=5.3)

# ---------------- (b) tau 位置
a = fig.add_subplot(gs[0, 1:])
r2 = sorted([r for r in rows if r["n"] >= 40], key=lambda d: d["fce_rate"])
for k, r in enumerate(r2):
    a.plot([r["tau_q10"], r["tau_q90"]], [k, k], color=C[r["tgt"]], lw=1.1, alpha=0.5,
           solid_capstyle="round", zorder=2)
    a.plot(r["tau_q10"], k, "o", ms=3.0, color=C[r["tgt"]], zorder=3)
    a.plot(r["tau_med"], k, "o", ms=3.0, mfc="white", mec=C[r["tgt"]], mew=0.9, zorder=4)
    a.text(1.60, k, "%d" % r["n"], ha="right", va="center", fontsize=5.1, color="0.45")
a.axvspan(0, 0.5, color="#f2d7d5", alpha=0.55, zorder=0)
a.axvline(0.5, color="0.25", lw=0.9, ls="--", zorder=1)
a.set_yticks(range(len(r2)))
a.set_yticklabels(["%s\u2192%s" % (r["src"], r["tgt"]) for r in r2], fontsize=5.9)
a.set_ylim(-0.75, len(r2) - 0.25)
a.set_xlim(0, 1.64)
a.set_xticks([0, 0.5, 1.0, 1.5])
a.set_xlabel("\u03c4  (0 = true centroid, 1 = predicted centroid)     n",
             fontsize=6.3, labelpad=1)
a.text(0.24, -0.55, "FCE zone", ha="center", va="center", fontsize=5.6, color="#922b21")
cap(a, "(b) Where the decision fires: dot = 10th pct, ring = median")

# ---------------- (c) 扣掉目标类效应后的残差
a = fig.add_subplot(gs[1, 0:2])
tm = S["target_class_model"]["means"]
res = np.array([r["fce_rate"] - tm[r["tgt"]] for r in rows])
Ls = np.array([r["L"] for r in rows])
a.axhline(0, color="0.72", lw=0.7, zorder=0)
coef = np.polyfit(Ls, res, 1)
xx = np.linspace(Ls.min(), Ls.max(), 20)
a.plot(xx, np.polyval(coef, xx), "-", color="#c0392b", lw=1.0, alpha=0.8, zorder=2)
for r, v in zip(rows, res):
    a.plot(r["L"], v, "o", ms=3.4, color=C[r["tgt"]], mec="white", mew=0.4, zorder=3)
for nm in ("N1->W", "N2->N1", "N3->W", "REM->N2"):
    r = next(x for x in rows if x["name"] == nm)
    a.annotate(nm.replace("->", "\u2192"), (r["L"], r["fce_rate"] - tm[r["tgt"]]),
               textcoords="offset points", xytext=(3.5, 3.5), fontsize=5.2, color="0.25")
rho = S["residual"]["spearman_resid_L"]
a.text(0.02, 0.94, "Spearman \u03c1 = %.2f" % rho, transform=a.transAxes,
       fontsize=6.0, va="top", color="0.25")
a.set_xlabel("centre distance L  (normalised, 1 = mean pair spacing)", fontsize=6.4, labelpad=1)
a.set_ylabel("FCE rate \u2212 target-class mean", fontsize=6.4, labelpad=1)
a.set_ylim(-0.24, 0.24)
cap(a, "(c) Target class removed, shorter axis still raises FCE")

# ---------------- (d) 观测 vs 模型
a = fig.add_subplot(gs[1, 2])
tf = S["two_factor_model"]
fit = tf["fit"]
a.plot([0, 0.5], [0, 0.5], "--", color="0.6", lw=0.8)
for r in rows:
    f = next(x for x in fit if x["name"] == r["name"])
    a.plot(f["obs"], f["fit"], "o", ms=3.2, color=C[r["tgt"]], mec="white", mew=0.35)
a.set_xlabel("observed FCE rate", fontsize=6.4, labelpad=1)
a.set_ylabel("fitted", fontsize=6.4, labelpad=1)
a.set_xlim(-0.02, 0.52); a.set_ylim(-0.02, 0.52)
a.text(0.05, 0.95, "target class\nR\u00b2 = %.2f\n+ 1/L\nR\u00b2 = %.2f"
       % (tf["r2_target_only"], tf["r2_target_plus_invL"]),
       transform=a.transAxes, fontsize=5.5, va="top", color="0.25", linespacing=1.3)
cap(a, "(d) Two factors explain most of it")

fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.6, color=C[t], label=t)
                   for t in NAMES],
           loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=5, fontsize=5.8,
           frameon=False, handletextpad=0.25, columnspacing=1.6,
           title="colour = predicted class (panels c, d)", title_fontsize=5.6)
fig.savefig(os.path.join(RES, "fig16_fce_rate.png"), bbox_inches="tight")
print("-> results/fig16_fce_rate.png")

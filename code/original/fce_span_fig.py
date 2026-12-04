"""fig15：FCE 的跨度分解 —— 它到底是从哪里跳到哪里。"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

RES = "results"
C_T, C_A, C_R, C_G, C_P = "#c0392b", "#2c6fbb", "#95a5a6", "#1e8449", "#8e44ad"
NAMES = ["W", "N1", "N2", "N3", "REM"]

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


S = json.load(open(os.path.join(RES, "summary_fce_span.json"), encoding="utf-8"))
DM = np.array(S["class_dist"]["matrix"])

fig = plt.figure(figsize=(7.4, 4.9))
gs = fig.add_gridspec(2, 3, hspace=0.60, wspace=0.40,
                      left=0.075, right=0.975, top=0.925, bottom=0.115)

# ---------------- (a) 类中心距离（归一化）
a = fig.add_subplot(gs[0, 0])
M = DM.copy()
np.fill_diagonal(M, np.nan)
im = a.imshow(M, cmap="YlOrRd_r", vmin=0.4, vmax=1.6)
for i in range(5):
    for j in range(5):
        if i == j:
            continue
        a.text(j, i, "%.2f" % DM[i, j], ha="center", va="center", fontsize=5.6,
               color="white" if DM[i, j] > 1.15 else "0.15")
# 框出 {W,N1,REM}
a.add_patch(Rectangle((-0.42, -0.42), 2.84, 2.84, fill=False, ec=C_A, lw=1.2, ls="--"))
a.set_xticks(range(5)); a.set_xticklabels(NAMES, fontsize=6.1)
a.set_yticks(range(5)); a.set_yticklabels(NAMES, fontsize=6.1)
a.set_xlim(-0.5, 4.5); a.set_ylim(4.5, -0.7)
cap(a, "(a) Three stages share one tight cluster")
cb = fig.colorbar(im, ax=a, fraction=0.045, pad=0.03)
cb.ax.tick_params(labelsize=5.4, width=0.5)
cb.set_label("distance / mean", fontsize=5.4)

# ---------------- (b) 富集：FCE 的真类与预测类
a = fig.add_subplot(gs[0, 1])
tr = [r["enrich"] for r in S["enrich_true_fce"]]
pr = [r["enrich"] for r in S["enrich_pred_fce"]]
x = np.arange(5)
a.barh(x + 0.19, tr, 0.34, color=C_T, alpha=0.88, label="true stage")
a.barh(x - 0.19, pr, 0.34, color=C_A, alpha=0.88, label="predicted stage")
a.axvline(1.0, color="0.25", ls="--", lw=0.9)
a.set_yticks(x); a.set_yticklabels(NAMES, fontsize=6.1)
a.invert_yaxis()
a.set_xlabel("FCE over-representation (×)", fontsize=6.6)
for xi, v in zip(x + 0.19, tr):
    if v > 1.05:
        a.text(v + 0.06, xi, "%.1f" % v, va="center", fontsize=5.2, color=C_T)
for xi, v in zip(x - 0.19, pr):
    if v > 1.05:
        a.text(v + 0.06, xi, "%.1f" % v, va="center", fontsize=5.2, color=C_A)
a.set_xlim(0, 4.9)
a.legend(fontsize=5.2, frameon=False, loc="lower right", handlelength=1.0)
cap(a, "(b) FCE lives on N1/REM → W")

# ---------------- (c) 混淆对：样本量 × FCE 率
a = fig.add_subplot(gs[0, 2])
colmap = {"short": C_A, "medium": C_P, "long": C_T}
for r in S["pair_fce_rate"]:
    a.scatter(r["n"], r["fce_rate"], s=6 + 40 * r["n"] / 900,
              color=colmap[r["span"]], alpha=0.72, edgecolor="white", lw=0.5, zorder=3)
lab = {"N1->W": (18, -0.005), "N2->N1": (20, 0.022),
       "REM->W": (18, -0.052), "N2->N3": (-14, 0.030), "REM->N1": (16, 0.012)}
for r in S["pair_fce_rate"]:
    if r["name"] in lab:
        dx, dy = lab[r["name"]]
        a.annotate(r["name"], xy=(r["n"] + dx, r["fce_rate"] + dy),
                   fontsize=5.1, color="0.25", ha="left" if dx > 0 else "right")
a.axhline(S["fce_share"], color="0.3", ls=":", lw=1.0)
a.text(880, S["fce_share"] + 0.016, "overall %.2f" % S["fce_share"], fontsize=5.1,
       color="0.35", ha="right")
a.set_xlabel("errors in this confusion pair", fontsize=6.6)
a.set_ylabel("share that are FCE", fontsize=6.6)
a.set_xlim(150, 950); a.set_ylim(0, 0.54)
for k, v in colmap.items():
    a.scatter([], [], s=22, color=v, label=k)
a.legend(fontsize=5.0, frameon=False, loc="upper right", handletextpad=0.3,
         labelspacing=0.2, borderpad=0.2, title="span", title_fontsize=5.0)
cap(a, "(c) 2.8%–44.3%: nowhere near 1:1")

# ---------------- (d) ratio 分布
a = fig.add_subplot(gs[1, 0])
bins = np.linspace(0, 3, 46)
a.hist([], bins=bins)
D = np.load(os.path.join(RES, "fce_span_ratio.npz"))
a.hist(D["rce"], bins=bins, color=C_A, alpha=0.55, label="RCE (n=%d)" % len(D["rce"]),
       density=True, lw=0)
a.hist(D["fce"], bins=bins, color=C_T, alpha=0.62, label="FCE (n=%d)" % len(D["fce"]),
       density=True, lw=0)
a.axvline(1.0, color="0.2", ls="--", lw=0.9)
a.set_xlabel("$d_{pred}/d_{true}$", fontsize=6.8)
a.set_ylabel("density", fontsize=6.6)
a.legend(fontsize=5.2, frameon=False, loc="center right", handletextpad=0.4)
a.text(0.97, 0.97, "FCE med %.2f / q10 %.2f" % (S["ratio"]["fce"]["med"], S["ratio"]["fce"]["q10"]),
       transform=a.transAxes, fontsize=5.0, color=C_T, va="top", ha="right")
a.text(0.03, 0.97, "RCE med %.2f" % S["ratio"]["rce"]["med"],
       transform=a.transAxes, fontsize=5.0, color=C_A, va="top")
a.set_xlim(0, 3)
cap(a, "(d) FCE grazes the boundary")

# ---------------- (e) precision-recall
a = fig.add_subplot(gs[1, 1])
for r in S["precision_recall"]:
    a.scatter(r["recall"], r["precision"], s=34, color=C_P if r["idx"] in (0, 1) else "0.45",
              edgecolor="white", lw=0.6, zorder=3)
    a.annotate(r["cls"], xy=(r["recall"], r["precision"]),
               xytext=(3, 4), textcoords="offset points", fontsize=5.6, color="0.2")
a.plot([0, 1], [0, 1], ls=":", lw=0.8, color="0.5")
a.set_xlabel("recall", fontsize=6.6); a.set_ylabel("precision", fontsize=6.6)
a.set_xlim(0.34, 1.0); a.set_ylim(0.15, 1.0)
a.text(0.55, 0.20, "N1 = attractor  (P 0.25, R 0.44)", fontsize=5.1, color=C_P)
a.text(0.42, 0.60, "W = over-expanded\nboundary (P 0.49)", fontsize=5.1, color=C_P)
cap(a, "(e) Two failure modes, not one")

# ---------------- (f) 逐被试 FCE 占比
a = fig.add_subplot(gs[1, 2])
per = sorted(S["per_subject"], key=lambda r: r["fce_rate"])
val = [r["fce_rate"] for r in per]
a.bar(np.arange(len(per)), val, 0.72, color=C_T, alpha=0.72)
a.axhline(S["fce_share"], color="0.25", ls="--", lw=0.9)
a.text(0.4, S["fce_share"] + 0.012, "pooled %.2f" % S["fce_share"], fontsize=5.2, color="0.3")
a.set_xticks([])
a.set_xlabel("20 subjects (sorted)", fontsize=6.6)
a.set_ylabel("FCE share of that subject's errors", fontsize=6.2)
a.set_ylim(0, 0.56)
a.text(0.03, 0.95, "mean %.2f  sd %.2f  range %.2f–%.2f"
       % (S["per_subject_summary"]["mean"], S["per_subject_summary"]["sd"],
          S["per_subject_summary"]["min"], S["per_subject_summary"]["max"]),
       transform=a.transAxes, fontsize=5.1, color="0.35", va="top")
cap(a, "(f) The ratio is subject-dependent")

fig.savefig(os.path.join(RES, "fig15_fce_span.png"), bbox_inches="tight")
print("-> results/fig15_fce_span.png")

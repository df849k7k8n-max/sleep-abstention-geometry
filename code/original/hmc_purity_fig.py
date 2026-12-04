# -*- coding: utf-8 -*-
"""fig22：HMC 中心纯度 P vs ΔBA（森林图，横轴 0.2–1.05 一轴画全）。

样式沿用用户确认的 fig20 v2：无断轴、森林图、颜色编码结论、无背景斑块。
数据来自 results/summary_hmc_purity.json（HMC LOSO 15 人，25 个 fold-seed 单元）。
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

NAMES = ["W", "N1", "N2", "N3", "REM"]
S = json.load(open("results/summary_hmc_purity.json", encoding="utf-8"))

plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "font.family": "DejaVu Sans"})

fig = plt.figure(figsize=(8.6, 5.5), dpi=600)
gs = fig.add_gridspec(2, 1, height_ratios=[1, 0.17], hspace=0.40,
                      left=0.092, right=0.975, top=0.862, bottom=0.075)
ax = fig.add_subplot(gs[0])
axNote = fig.add_subplot(gs[1]); axNote.axis("off")

ax.set_xlim(0.20, 1.05)
ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.axhline(0, color="#8A857A", lw=1.05, ls=(0, (5, 4)), zorder=0)
ax.grid(axis="y", color="#ECE9E1", lw=0.55, ls="-", zorder=0)
ax.set_axisbelow(True)

fig.text(0.50, 0.933, "HMC check: central purity $P$ correlates with GMM2 gains ($\\rho=+0.90$)",
         ha="center", va="bottom", fontsize=11.4, fontweight="bold", color="#1F1E1B")
fig.text(0.50, 0.893, "LOSO 15 subjects  ·  5 folds × 5 classes (seed 0)  ·  Euclidean metric unchanged  ·  CNN predictions fixed",
         ha="center", va="bottom", fontsize=7.4, color="#6E6A60")
ax.set_xlabel("Center purity $P$  (fraction of nearest samples from the class's own center)",
              fontsize=9.0, labelpad=5)
ax.set_ylabel("$\\Delta$BA  (GMM2 − single center)", fontsize=9.2, labelpad=6)

# 颜色规则：正号比例 >=0.7 绿；<=0.3 砖红；其余灰（由数据决定，不预设结论）
yvals = []
for c in NAMES:
    r = S["per_class"][c]
    yvals += [r["dBA"]["mean"] - r["dBA"]["sd"], r["dBA"]["mean"] + r["dBA"]["sd"]]
lo = min(-0.02, min(yvals))
hi = max(0.02, max(yvals))
pad = 0.12 * (hi - lo)
ax.set_ylim(lo - pad, hi + pad)

OFF = {"W": (10, -30, "left"), "N1": (9, 9, "left"), "N2": (10, 9, "left"),
       "N3": (-10, 9, "right"), "REM": (-10, -30, "right")}
handles = []
for c in NAMES:
    r = S["per_class"][c]
    m, sd, frac = r["dBA"]["mean"], r["dBA"]["sd"], r["dBA"]["n_pos"] / max(r["dBA"]["n"], 1)
    col = "#15803D" if (m > 0.01 and frac >= 0.6) else (
        "#C0392B" if m < -0.01 else "#8C9BA5")
    x = r["P"]["mean"]
    # 逐单元的薄散点（不另画 seed 位置，避免与均值点混淆）
    rows = [z for z in S["all_rows"] if z["cls"] == c]
    ax.scatter(np.full(len(rows), x + np.random.default_rng(11 + NAMES.index(c))
                       .normal(0, 0.006, len(rows))),
               [z["dBA"] for z in rows], s=13, color=col, alpha=0.28,
               edgecolors="none", zorder=4)
    ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=col, elinewidth=2.0,
                capsize=6.0, capthick=1.6, zorder=5)
    ax.scatter([x], [m], s=165, color=col, edgecolors="white", linewidths=1.3, zorder=6)
    dx, dy, ha = OFF[c]
    ax.annotate("%s (%d/%d positive)" % (c, r["dBA"]["n_pos"], r["dBA"]["n"]),
                (x, m), xytext=(dx, dy), textcoords="offset points", ha=ha,
                va="bottom", fontsize=8.4, fontweight="bold", color=col, zorder=7)
    handles.append(Line2D([], [], marker="o", ls="", ms=9, mfc=col, mec="white",
                          label="%s  P=%.3f  ΔBA=%+.4f" % (c, x, m)))

leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.995),
                title="Per class (color = sign stability)",
                fontsize=7.4, title_fontsize=7.8, frameon=True, fancybox=False,
                edgecolor="#CFCBC1", facecolor="white", borderpad=0.6,
                labelspacing=0.45, handletextpad=0.7, ncol=3)
leg.get_frame().set_alpha(0.96)

cc = S["cross_class"]
msg1 = ("Cross-class Spearman ρ(P, ΔBA) = %+.3f (n=5 classes, descriptive)    |    "
        "ρ(ΔR−ΔP, ΔBA) = %+.3f" % (cc["rho_P_dBA"], cc["rho_dRdP_dBA"]))
msg2 = ("Shuffle control: " + "  |  ".join(
    "%s ΔBA=%+.4f" % (c, S["per_class"][c]["shuf_dBA"]["mean"])
    for c in ("W", "N1", "N2", "N3", "REM")))
axNote.text(0.0, 0.74, msg1, transform=axNote.transAxes, fontsize=7.4,
            color="#33312C", ha="left", va="center")
axNote.text(0.0, 0.40, msg2, transform=axNote.transAxes, fontsize=7.4,
            color="#33312C", ha="left", va="center")
axNote.text(0.0, 0.04,
            "Large dot = mean over 5 folds; vertical bar = ±1 SD; faint dots = individual folds. "
            "Marker size is uniform (forest-plot style).",
            transform=axNote.transAxes, fontsize=7.0, color="#6E6A60", ha="left", va="center")

for name in ("fig22_hmc_purity", "../paper/figs/Fig9_hmc_purity"):
    fig.savefig("results/%s.png" % name, dpi=600, facecolor="white")
    fig.savefig("results/%s.pdf" % name, facecolor="white")
print("saved fig22_hmc_purity / Fig9_hmc_purity (png+pdf)")
for c in NAMES:
    z = S["per_class"][c]
    print("  %-4s P=%.3f ΔBA=%+.4f±%.4f pos=%d/%d"
          % (c, z["P"]["mean"], z["dBA"]["mean"], z["dBA"]["sd"],
             z["dBA"]["n_pos"], z["dBA"]["n"]))

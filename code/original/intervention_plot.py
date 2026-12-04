"""fig20：干预图（Intervention Plot）——中心纯度 P vs ΔBA，森林图布局。

按用户 v2 规格重做：
  * 横轴 0.2--1.05 一轴画全（N1 的 P=0.294 不再断轴，直接落在轴上）；
  * 森林图：y=0 灰色虚线基准线、大圆点、竖直误差棒 ±1 sd、
    误差棒旁边错开 X 的半透明 5-seed 小散点、无边框文本标注；
  * 配色编码结论：绿=稳定获益(N3)、砖红=亏损(W,N2)、灰=不稳定(N1)；
    去掉所有浅绿/浅红背景斑块。

数据来自 results/summary_gmm_represent.json（§14.11，8:1:1 五 seed）：
  ΔBA = BA(onlyX2) - BA(single-center)，逐 seed 计算后取均值 / ±1 sd。
  P 为 REPORT §14.11 表 12 的单中心纯度（5-seed 均值）。

图注（CAPTION）在文件末尾，可直接粘进论文。
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

CAPTION = (
    "Figure X: Central purity P, not bimodality, governs the intervention outcome. "
    "The scatter plot shows the change in balanced accuracy (ΔBA) after replacing the "
    "single centroid with two GMM centroids. N3 (P=1.000) is the only class with stable "
    "gain (5/5 seeds), while the most bimodal class W (Silhouette=0.458) shows no "
    "improvement (0/5). N1 (P=0.294) shows high variance across seeds (3/5 seeds). "
    "Error bars denote ±1 SD across 5 seeds."
)

S = json.load(open("results/summary_gmm_represent.json", encoding="utf-8"))["per_seed"]

# 类 -> (onlyX2 键, 中心纯度 P, 颜色, 结论标签)
# 颜色编码：绿=稳定获益、砖红=亏损、灰=不稳定
CLS = {
    "W":  ("onlyW2",  0.643, "#C0392B", "loss"),
    "N1": ("onlyN12", 0.294, "#8C9BA5", "unstable"),
    "N2": ("onlyN22", 0.839, "#C0392B", "loss"),
    "N3": ("onlyN32", 1.000, "#15803D", "gain"),
}
D = {}
for name, (k, P, col, outcome) in CLS.items():
    d = np.array([s["res"][k]["ba"] - s["base_ba"] for s in S])
    D[name] = dict(P=P, col=col, outcome=outcome, d=d, m=float(d.mean()),
                   sd=float(d.std(ddof=1)), pos=int((d > 0).sum()))

plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "font.family": "DejaVu Sans"})

fig = plt.figure(figsize=(8.6, 5.35), dpi=600)
gs = fig.add_gridspec(2, 1, height_ratios=[1, 0.155], hspace=0.40,
                      left=0.092, right=0.975, top=0.862, bottom=0.075)
ax = fig.add_subplot(gs[0])
axNote = fig.add_subplot(gs[1]); axNote.axis("off")

ax.set_xlim(0.20, 1.05)
ax.set_ylim(-0.15, 0.05)
ax.set_yticks(np.arange(-0.15, 0.051, 0.05))
ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

# 零基准线 + 极淡水平网格（无背景色斑）
ax.axhline(0, color="#8A857A", lw=1.05, ls=(0, (5, 4)), zorder=0)
ax.grid(axis="y", color="#ECE9E1", lw=0.55, ls="-", zorder=0)
ax.set_axisbelow(True)

fig.text(0.50, 0.933, "Central purity $P$, not bimodality, governs the intervention outcome",
         ha="center", va="bottom", fontsize=11.4, fontweight="bold", color="#1F1E1B")
fig.text(0.50, 0.893, "Single centroid → two GMM centroids  ·  Euclidean metric unchanged  ·  CNN predictions fixed",
         ha="center", va="bottom", fontsize=7.4, color="#6E6A60")
ax.set_xlabel("Center purity $P$  (fraction of nearest samples from the class's own center)",
              fontsize=9.0, labelpad=5)
ax.set_ylabel("$\\Delta$BA  (GMM2 − single center)", fontsize=9.2, labelpad=6)

# 主点 + 误差棒 + 错开的 5-seed 散点 + 无边框标注
OFF = {"W": (10, -34, "left"), "N1": (9, 9, "left"),
       "N2": (10, 9, "left"), "N3": (-10, 9, "right")}
for name in ("N1", "W", "N2", "N3"):
    z = D[name]
    x = z["P"]
    ax.errorbar(x, z["m"], yerr=z["sd"], fmt="none", ecolor=z["col"],
                elinewidth=2.0, capsize=6.0, capthick=1.6, zorder=4)
    ax.scatter([x], [z["m"]], s=165, color=z["col"], edgecolors="white",
               linewidths=1.3, zorder=6)
    ax.scatter(np.full(5, x + 0.021), z["d"], s=27, color=z["col"],
               alpha=0.50, edgecolors="none", zorder=5)
    dx, dy, ha = OFF[name]
    ax.annotate("%s (%d/5 seeds)" % (name, z["pos"]), (x, z["m"]),
                xytext=(dx, dy), textcoords="offset points", ha=ha, va="bottom",
                fontsize=9.2, fontweight="bold", color=z["col"], zorder=7)

# 图例：结论编码（放右下空白处，避开 N3 与 N2 误差棒）
handles = [
    Line2D([], [], marker="o", ls="", ms=9, mfc="#15803D", mec="white",
           label="Gain — stable (5/5)"),
    Line2D([], [], marker="o", ls="", ms=9, mfc="#C0392B", mec="white",
           label="Loss — intervention fails (0/5)"),
    Line2D([], [], marker="o", ls="", ms=9, mfc="#8C9BA5", mec="white",
           label="Unstable — high variance (3/5)"),
]
leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.495, 0.985),
                title="Intervention outcome",
                fontsize=7.6, title_fontsize=7.8, frameon=True, fancybox=False,
                edgecolor="#CFCBC1", facecolor="white", borderpad=0.6,
                labelspacing=0.55, handletextpad=0.7)
leg.get_frame().set_alpha(0.96)

# 底部：两行结论 + 一行方法说明（无边框）
msg1 = ("W: silhouette=0.458 (most bimodal), yet ΔBA=−0.008 (0/5)    |    "
        "N3: P=1.000, precision loss −0.002 → ΔBA=+0.018 (5/5)")
msg2 = ("N1: ΔR=+0.202 offset by ΔP=−0.053 (sd=0.018, 3/5)    |    "
        "N2: ΔR=+0.108 fully offset by ΔP=−0.109 → ΔBA=−0.076")
axNote.text(0.0, 0.74, msg1, transform=axNote.transAxes, fontsize=7.4,
            color="#33312C", ha="left", va="center")
axNote.text(0.0, 0.40, msg2, transform=axNote.transAxes, fontsize=7.4,
            color="#33312C", ha="left", va="center")
axNote.text(0.0, 0.04,
            "Large dot = 5-seed mean; vertical bar = ±1 SD; offset small dots = individual seeds. "
            "Marker size is uniform (forest-plot style).",
            transform=axNote.transAxes, fontsize=7.0, color="#6E6A60", ha="left", va="center")

for name in ("fig20_intervention", "../paper/figs/Fig7_intervention"):
    fig.savefig("results/%s.png" % name, dpi=600, facecolor="white")
    fig.savefig("results/%s.pdf" % name, facecolor="white")
print("saved fig20_intervention / Fig7_intervention (png+pdf)")
for nm in ("W", "N1", "N2", "N3"):
    z = D[nm]
    print("  %-2s P=%.3f  ΔBA=%+.4f±%.4f  pos=%d/5" % (nm, z["P"], z["m"], z["sd"], z["pos"]))
print("\nCAPTION:\n" + CAPTION)

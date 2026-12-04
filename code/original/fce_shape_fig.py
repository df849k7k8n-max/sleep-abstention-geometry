"""fig17：类内形状的三个证据（多模态性、两簇可分性、最近中心归属）。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = ["W", "N1", "N2", "N3", "REM"]
C = {"W": "#D99A2B", "N1": "#C4574D", "N2": "#4C7EA8", "N3": "#5E8C61", "REM": "#8C6BA8"}
S = json.load(open("results/summary_fce_class_shape.json", encoding="utf-8"))
ps = S["per_seed"]

plt.rcParams.update({"font.size": 7.2, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def cap(ax, t):
    ax.set_title(t, loc="left", fontsize=7.0, pad=3.5)


fig = plt.figure(figsize=(7.4, 2.55))
gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 0.86, 1.22],
                      wspace=0.42, left=0.055, right=0.985, top=0.845, bottom=0.20)

# ---------------- (a) inertia 相对下降曲线
a = fig.add_subplot(gs[0])
for c in NAMES:
    ys = [0.0] + [np.mean([r[c]["delta"][str(K)] for r in ps]) for K in range(2, 7)]
    lw = 1.9 if c == "W" else 1.05
    a.plot(range(1, 7), ys, marker="o", ms=3.0, lw=lw, color=C[c], label=c,
           zorder=4 if c == "W" else 2)
a.set_xlabel("K (number of centres)")
a.set_ylabel(r"inertia drop  $(I_1-I_K)/I_1$")
a.set_xticks(range(1, 7))
a.set_xlim(0.8, 6.2)
a.legend(fontsize=5.8, frameon=False, ncol=2, handletextpad=0.35,
         columnspacing=0.7, loc="lower right", borderaxespad=0.2)
cap(a, "(a) W is not the fastest to split")
a.annotate("N3 steepest\n(broad, not bimodal)", xy=(2, 0.385), xytext=(3.05, 0.30),
           fontsize=5.5, color="#5E8C61", ha="left", va="top",
           arrowprops=dict(arrowstyle="-", lw=0.5, color="#5E8C61",
                           shrinkA=1, shrinkB=2))

# ---------------- (b) silhouette K=2
b = fig.add_subplot(gs[1])
vals = [np.mean([r[c]["silhouette_k2"] for r in ps]) for c in NAMES]
errs = [np.std([r[c]["silhouette_k2"] for r in ps]) for c in NAMES]
xs = np.arange(5)
b.bar(xs, vals, yerr=errs, color=[C[c] for c in NAMES], width=0.66,
      error_kw=dict(lw=0.6, capsize=1.6), zorder=3)
b.set_xticks(xs); b.set_xticklabels(NAMES)
b.set_ylim(0, 0.62)
b.set_ylabel("silhouette (K = 2)")
for x, v in zip(xs, vals):
    b.text(x, v * 0.52, "%.2f" % v, ha="center", va="center", fontsize=6.1,
           color="white", fontweight="bold")
cap(b, "(b) W splits cleanest")
b.text(0.40, 0.605, "+43% over the\nnext highest (N3)", fontsize=5.3,
       color="#C4574D", ha="left", va="top", linespacing=1.35)

# ---------------- (c) 最近中心归属矩阵
c_ax = fig.add_subplot(gs[2])
M = np.zeros((5, 5))
for i, ci in enumerate(NAMES):
    tot = 0
    row = {}
    for r in ps:
        for k, v in r[ci]["off_to"].items():
            row[k] = row.get(k, 0) + v
        tot += r[ci]["n"] - sum(r[ci]["off_to"].values())
    M[i, i] = tot
    for k, v in row.items():
        M[i, NAMES.index(k)] = v
M = 100 * M / M.sum(1, keepdims=True)

im = c_ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
for i in range(5):
    for j in range(5):
        v = M[i, j]
        if v < 0.6:
            continue
        c_ax.text(j, i, "%.0f" % v, ha="center", va="center", fontsize=5.9,
                  color="white" if v > 55 else "0.15",
                  fontweight="bold" if i == j else "normal")
c_ax.set_xticks(range(5)); c_ax.set_xticklabels(NAMES, fontsize=6.4)
c_ax.set_yticks(range(5)); c_ax.set_yticklabels(NAMES, fontsize=6.4)
c_ax.set_xlabel("nearest class centre")
c_ax.set_ylabel("true class")
for s in c_ax.spines.values():
    s.set_linewidth(0.5)
c_ax.tick_params(length=1.6, pad=1.6)
# 框出 N1 / REM 行
for i in (1, 4):
    c_ax.add_patch(plt.Rectangle((-0.5, i - 0.5), 5, 1, fill=False,
                                 ec="#C4574D", lw=0.9, ls=(0, (2.4, 1.4))))
cap(c_ax, "(c) N1 and REM co-occupy one blob")

fig.savefig("results/fig17_class_shape.png", dpi=420, facecolor="white")
print("saved results/fig17_class_shape.png")
print("silhouette:", dict(zip(NAMES, np.round(vals, 3))))
print("diag(%):", np.round(np.diag(M), 1))

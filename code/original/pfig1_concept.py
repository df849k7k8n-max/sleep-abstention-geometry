# -*- coding: utf-8 -*-
"""Figure 1 - concept schematic: same axis, two opposite compromises.

Not data-driven; hand-laid so that the message ("the FCE rate is where the rule
fires, not how similar the two classes are") survives at thumbnail size.
Numerals are the LOSO values: N1->W q10 tau = 0.11 with FCE 44.3%,
N2->N1 q10 tau = 0.66 with FCE 2.8%.
"""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "savefig.bbox": "tight",
})

RED = "#D55E00"
RED_D = "#A03E00"
BLUE = "#0173B2"
BLUE_D = "#01608F"
GREY = "#7A7A7A"

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "paper", "figs")
os.makedirs(OUT, exist_ok=True)

fig = plt.figure(figsize=(7.6, 4.5))
ax = fig.add_axes([0.02, 0.03, 0.96, 0.94])
ax.set_xlim(-0.185, 1.185)
ax.set_ylim(0.0, 1.0)
ax.axis("off")

Y_AX = 0.50

# ---------- FCE / RCE background ----------
ax.add_patch(Rectangle((0.0, 0.175), 0.5, 0.625, facecolor=RED, alpha=0.06,
                       edgecolor="none", zorder=0))
ax.add_patch(Rectangle((0.5, 0.175), 0.5, 0.625, facecolor=BLUE, alpha=0.05,
                       edgecolor="none", zorder=0))

# ---------- axis ----------
ax.add_patch(FancyArrowPatch((0.0, Y_AX), (1.0, Y_AX), arrowstyle="<|-|>",
                             mutation_scale=13, lw=1.3, color="#2E2E2E",
                             zorder=5))
for x in (0.0, 1.0):
    ax.plot([x], [Y_AX], "o", ms=9, mfc="white", mec="#2E2E2E", mew=1.4, zorder=6)

ax.text(-0.030, Y_AX, "$C_{\\mathrm{True}}$\nsource centre", ha="right",
        va="center", fontsize=13, color="#1A1A1A", linespacing=1.45)
ax.text(1.030, Y_AX, "$C_{\\mathrm{Pred}}$\npredicted centre", ha="left",
        va="center", fontsize=13, color="#1A1A1A", linespacing=1.45)

# ---------- midpoint ----------
ax.plot([0.5, 0.5], [0.175, 0.800], ls=(0, (4, 3.2)), lw=1.0, color="#4D4D4D",
        zorder=2)
ax.text(0.5, 0.135, "$\\tau = 0.5$  (midpoint)", ha="center", va="top",
        fontsize=11.5, color="#4D4D4D")

# ---------- W: wide rule, fires early (above the axis) ----------
yW, h = 0.700, 0.075
ax.add_patch(Rectangle((0.11, yW), 0.89, h, facecolor=RED, alpha=0.26,
                       edgecolor=RED, lw=1.0, zorder=3))
ax.add_patch(Rectangle((0.11, yW), 0.39, h, facecolor=RED, alpha=0.42,
                       edgecolor="none", hatch="////", lw=0, zorder=3))
ax.add_patch(FancyArrowPatch((0.108, yW + h / 2), (0.018, yW + h / 2),
                             arrowstyle="-|>", mutation_scale=9, lw=1.1,
                             color=RED, zorder=4))
ax.text(0.545, yW + h / 2, "fires from $\\tau = 0.11$ onward", ha="left",
        va="center", fontsize=12, color=RED_D, zorder=5)
ax.text(0.115, yW + h + 0.020, "W as target class:  wide rule, fires early",
        ha="left", va="bottom", fontsize=12.5, color=RED_D, fontweight="bold")
ax.plot([0.11, 0.11], [yW - 0.014, yW + h + 0.008], lw=0.9, color=RED_D, zorder=4)
ax.text(0.305, yW + h / 2, "44.3% land here", ha="center", va="center",
        fontsize=11, color=RED_D, fontweight="bold", zorder=6,
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=2.0))

# ---------- N1: narrow rule, fires late (below the axis) ----------
yN = 0.395
ax.add_patch(Rectangle((0.66, yN), 0.34, h, facecolor=BLUE, alpha=0.26,
                       edgecolor=BLUE, lw=1.0, zorder=3))
ax.plot([0.66, 0.66], [yN - 0.012, yN + h + 0.012], lw=0.9, color=BLUE_D, zorder=4)
ax.text(0.99, yN + h / 2, "fires only here", ha="right", va="center",
        fontsize=12, color="white", fontweight="bold", zorder=5)
ax.text(0.115, yN - 0.038, "N1 as target class:  narrow rule, fires late",
        ha="left", va="top", fontsize=12.5, color=BLUE_D, fontweight="bold")

ax.text(0.50, yN - 0.098, "only 2.8% of N2$\\to$N1 errors land left of the midpoint",
        ha="center", va="top", fontsize=12, color=BLUE_D)

# ---------- caption line ----------
ax.text(0.5, 0.045,
        "red shading = FCE zone, blue shading = RCE zone;   "
        "$\\tau=(d_{\\mathrm{true}}^{2}+L^{2}-d_{\\mathrm{pred}}^{2})/2L^{2}$",
        ha="center", va="bottom", fontsize=11, color="#333333")

fig.savefig(os.path.join(OUT, "Fig1_concept.png"), dpi=400)
fig.savefig(os.path.join(OUT, "Fig1_concept.pdf"))
print("saved")

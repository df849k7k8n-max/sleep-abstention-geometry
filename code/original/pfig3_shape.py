# -*- coding: utf-8 -*-
"""Figure 3 - shape problem vs information problem.

(a) W: KMeans(K=2) in the full 128-d embedding space, then shown in the first
    two PCs.  Silhouette quoted is the 128-d value (0.458), not the 2-d one.
(b) N1 vs REM: two KDE contours in their own 2-d PCA plane.
"""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.stats import gaussian_kde

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.linewidth": 0.8,
    "savefig.bbox": "tight",
})

ORANGE = "#D55E00"
AMBER = "#E69F00"
YELLOW = "#F0C808"
PINK = "#CC79A7"
GREY = "#6E6E6E"

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "paper", "figs")

d = np.load(os.path.join(RES, "run_seed0.npz"), allow_pickle=True)
E, y = d["train_emb"], d["train_y"]
E = E.astype(np.float64)


def density_contour(ax, pts, color, levels=(0.35, 0.65), fill_alpha=0.18):
    """Light KDE contour for a 2-d point cloud."""
    if len(pts) < 60:
        return
    k = gaussian_kde(pts.T, bw_method=0.35)
    lo = np.percentile(pts, 1, axis=0)
    hi = np.percentile(pts, 99, axis=0)
    xs = np.linspace(lo[0], hi[0], 130)
    ys = np.linspace(lo[1], hi[1], 130)
    X, Y = np.meshgrid(xs, ys)
    Z = k(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    lv = np.quantile(Z, levels)
    ax.contourf(X, Y, Z, levels=np.r_[lv, Z.max() * 1.02], colors=[color],
                alpha=fill_alpha, zorder=1)
    ax.contour(X, Y, Z, levels=lv, colors=[color], linewidths=0.9,
               alpha=0.85, zorder=2)


fig = plt.figure(figsize=(7.6, 3.45))
gs = fig.add_gridspec(1, 2, wspace=0.26, left=0.055, right=0.985,
                      top=0.885, bottom=0.145)

# ---------------- (a) W: two sub-groups ----------------
a = fig.add_subplot(gs[0, 0])
Ew = E[y == 0]
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Ew)
lab = km.labels_
sil = silhouette_score(Ew, lab)
p2 = PCA(n_components=2, random_state=0).fit_transform(Ew)

for k, col in zip((0, 1), (ORANGE, AMBER)):
    m = lab == k
    a.scatter(p2[m, 0], p2[m, 1], s=8, c=col, alpha=0.42, lw=0,
              rasterized=True, zorder=3)
    density_contour(a, p2[m], col)

a.set_xlabel("PC 1  (%.0f%% var.)" % (
    100 * PCA(n_components=2).fit(Ew).explained_variance_ratio_[0]), fontsize=12)
a.set_ylabel("PC 2  (%.0f%% var.)" % (
    100 * PCA(n_components=2).fit(Ew).explained_variance_ratio_[1]), fontsize=12)
a.set_xticks([]); a.set_yticks([])
a.set_title("(a)  W: one centroid, two sub-groups", fontsize=12.5, pad=10,
            loc="left")
a.text(0.035, 0.955, "K=2 silhouette = 0.46 (5-seed mean)", transform=a.transAxes,
       ha="left", va="top", fontsize=11.5, color=ORANGE, fontweight="bold")
a.text(0.035, 0.878, "shape problem: fixable in-model", transform=a.transAxes,
       ha="left", va="top", fontsize=10.5, color=GREY)

# ---------------- (b) N1 vs REM: one cloud ----------------
b = fig.add_subplot(gs[0, 1])
m1, m5 = y == 1, y == 4
sub = np.vstack([E[m1], E[m5]])
p2b = PCA(n_components=2, random_state=0).fit_transform(sub)
n1 = p2b[:m1.sum()]
rem = p2b[m1.sum():]

b.scatter(n1[:, 0], n1[:, 1], s=7, c="#C89000", alpha=0.50, lw=0,
          rasterized=True, zorder=3)
b.scatter(rem[:, 0], rem[:, 1], s=6, c=PINK, alpha=0.38, lw=0,
          rasterized=True, zorder=3)
density_contour(b, n1, "#B8860B", fill_alpha=0.10)
density_contour(b, rem, PINK, fill_alpha=0.10)

_pca_b = PCA(n_components=2, random_state=0).fit(sub)
b.set_xlabel("PC 1  (%.0f%% var.)" % (100 * _pca_b.explained_variance_ratio_[0]),
             fontsize=12)
b.set_ylabel("PC 2  (%.0f%% var.)" % (100 * _pca_b.explained_variance_ratio_[1]),
             fontsize=12)
b.set_xticks([]); b.set_yticks([])
b.set_title("(b)  N1 and REM: one largely shared cloud", fontsize=12.5, pad=10,
            loc="left")
b.text(0.035, 0.955, "normalised centroid distance = 0.49", transform=b.transAxes,
       ha="left", va="top", fontsize=11.5, color="#8A6D00", fontweight="bold")
b.text(0.035, 0.878, "information problem: needs EOG/EMG",
       transform=b.transAxes, ha="left", va="top", fontsize=10.5, color=GREY)

b.legend(handles=[Line2D([], [], marker="o", ls="", ms=6, color="#C89000", label="N1"),
                  Line2D([], [], marker="o", ls="", ms=6, color=PINK, label="REM")],
         loc="lower right", frameon=False, fontsize=11, handletextpad=0.3,
         borderaxespad=0.3)

fig.savefig(os.path.join(OUT, "Fig3_shape_vs_info.png"), dpi=400)
fig.savefig(os.path.join(OUT, "Fig3_shape_vs_info.pdf"))
print("saved; W silhouette in 128-d = %.3f" % sil)

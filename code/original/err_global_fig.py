"""fig12：全局 FCE/RCE 定义下的错误靶向子空间。"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import spearman  # noqa: E402
from err_global import (cell_z, class_centers, global_groups,  # noqa: E402
                        split_half_stab)
from err_subspace import load_all, oof_probs  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RES = "results"
NAMES = ["W", "N1", "N2", "N3", "REM"]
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


S = json.load(open(os.path.join(RES, "summary_err_global.json"), encoding="utf-8"))
DG = S["diagnostics"]
KS = [int(v) for v in S["config"]["ks"].split(",")]
ROWS = {r["tag"]: r for r in S["rows"]}
RND = S["random"]
MATCH = {m["tag"]: m for m in S["matched"]}
PERM = DG["perm_summary"]

# ---------------- 重算分组（作图需要逐样本量）
F, y, subj, m_tr, m_va, m_te = load_all(RES, os.path.join(RES, "labram_feats.npz"))
sc = StandardScaler().fit(F[m_tr])
Xtr, Xte = sc.transform(F[m_tr]), sc.transform(F[m_te])
ytr, yte, str_, ste = y[m_tr], y[m_te], subj[m_tr], subj[m_te]
C200 = DG["c200"]
Pof = oof_probs(Xtr, ytr, C200, seed=0)
poof = Pof.argmax(1)
pr = np.load(os.path.join(RES, "labram_preds.npz"), allow_pickle=True)
pred = pr["pred"]
ctr, cte = class_centers(Xtr, ytr, poof), class_centers(Xte, yte, pred)
Gtr = global_groups(Xtr, ytr, poof, ctr)
Gte = global_groups(Xte, yte, pred, cte)
Ztr, _ = cell_z(Xtr, ytr, str_, Gtr["correct"])
Zte, _ = cell_z(Xte, yte, ste, Gte["correct"])
d_f, d_r = Ztr[Gtr["fce"]].mean(0), Ztr[Gtr["rce"]].mean(0)
ss, sm = split_half_stab(Ztr, Gtr["fce"], str_, seed=0)
stab = ss * sm
d_te_f, d_te_r = Zte[Gte["fce"]].mean(0), Zte[Gte["rce"]].mean(0)
PICK = np.array(DG["picks"]["fce"]["10"])

fig = plt.figure(figsize=(7.4, 5.0))
gs = fig.add_gridspec(2, 3, hspace=0.54, wspace=0.34,
                      left=0.085, right=0.985, top=0.93, bottom=0.10)

# ---------------- (a) 每个混淆对的 ratio 分布
a = fig.add_subplot(gs[0, 0])
pairs = [(r["true"], r["pred"], r["n"]) for r in DG["composition_test"] if r["n"] >= 2]
pairs.sort(key=lambda p: p[2])
for i, (tt, pp, n) in enumerate(pairs):
    m = Gte["err"] & (yte == NAMES.index(tt)) & (pred == NAMES.index(pp))
    r = Gte["ratio"][m]
    a.scatter(r, np.full(len(r), i) + np.random.RandomState(i).uniform(-0.15, 0.15, len(r)),
              s=3.2, c=[C_T if v > 1 else C_A for v in r], alpha=0.62, lw=0)
    a.plot([np.median(r)], [i], "|", ms=7, mew=1.3, color="0.1")
a.axvline(1.0, color="0.1", lw=1.0, ls="--")
a.set_yticks(range(len(pairs)))
a.set_yticklabels(["%s→%s %d" % (t, p, n) for t, p, n in pairs], fontsize=5.7)
a.set_xlabel("ratio = d(x,C$_{pred}$) / d(x,C$_{true}$)", fontsize=6.6)
a.set_xlim(0.35, 1.80)
a.text(0.98, 0.03, "red = FCE\nblue = RCE", transform=a.transAxes, ha="right",
       va="bottom", fontsize=5.8, color="0.35")
cap(a, "(a) The split is pair-specific (test)")

# ---------------- (b) FCE 占比沿 margin 五分位（混杂本体）
a = fig.add_subplot(gs[0, 1])
mg_tr = poof_max = Pof.max(1) - np.sort(Pof, 1)[:, -2]
qe = np.quantile(mg_tr[Gtr["err"]], np.linspace(0, 1, 6))
eb = np.clip(np.digitize(mg_tr, qe[1:-1]), 0, 4)
shares, ns = [], []
for b in range(5):
    m = Gtr["err"] & (eb == b)
    shares.append((m & Gtr["fce"]).sum() / max(m.sum(), 1))
    ns.append(int(m.sum()))
a.bar(range(5), shares, 0.72, color=C_T, alpha=0.85)
a.axhline(Gtr["fce"].sum() / Gtr["err"].sum(), color="0.2", ls="--", lw=0.9)
a.text(4.45, Gtr["fce"].sum() / Gtr["err"].sum() + 0.022, "overall %.2f"
       % (Gtr["fce"].sum() / Gtr["err"].sum()), fontsize=5.7, ha="right", color="0.3")
for i, (v, n) in enumerate(zip(shares, ns)):
    a.text(i, v + 0.02, "%.2f" % v, ha="center", fontsize=5.7, color="0.2")
a.set_xticks(range(5))
a.set_xticklabels(["%d\nn=%d" % (i + 1, n) for i, n in enumerate(ns)], fontsize=5.7)
a.set_xlabel("margin quintile (among errors, train)", fontsize=6.6)
a.set_ylabel("share that is FCE", fontsize=6.6)
a.set_ylim(0, 1.0)
a.text(0.97, 0.86, "AUROC(−margin, FCE | errors)\n= %.2f"
       % DG["margin_overlap"]["auroc_negmargin_fce"], transform=a.transAxes,
       fontsize=6.0, color="0.3", ha="right", va="top")
cap(a, "(b) FCE is largely a low-margin error")

# ---------------- (c) z_FCE vs z_RCE 逐维
a = fig.add_subplot(gs[0, 2])
mask = np.ones(len(d_f), bool)
mask[PICK] = False
a.scatter(d_r[mask], d_f[mask], s=3 + 24 * stab[mask], c="0.74", alpha=0.6, lw=0,
          label="other dims")
a.scatter(d_r[PICK], d_f[PICK], s=12 + 40 * stab[PICK], c=C_T, alpha=0.9,
          edgecolor="w", lw=0.4, label="FCE Top-10")
a.axhline(0, color="0.45", lw=0.6); a.axvline(0, color="0.45", lw=0.6)
a.plot([-0.6, 0.6], [-0.6, 0.6], ls="--", color="0.55", lw=0.7)
a.set_xlabel("mean $z$ of RCE", fontsize=6.6)
a.set_ylabel("mean $z$ of FCE", fontsize=6.6)
a.set_xlim(-0.6, 0.6); a.set_ylim(-0.6, 0.6)
r_ = spearman(d_f, d_r)
a.text(0.04, 0.96, "ρ(FCE, RCE) = %+.2f" % r_, transform=a.transAxes, fontsize=6.0,
       va="top", color="0.3")
a.set_ylim(-0.68, 0.68)
a.legend(fontsize=5.6, loc="lower center", ncol=2, handletextpad=0.25,
         columnspacing=0.6, bbox_to_anchor=(0.5, 0.01), framealpha=0.85,
         edgecolor="none", borderpad=0.25)
cap(a, "(c) FCE and RCE dims are nearly orthogonal")

# ---------------- (d) 跨集复现
a = fig.add_subplot(gs[1, 0])
for lab, u, v, col in (("FCE dims (ρ=%+.2f)" % spearman(d_f, d_te_f), d_f, d_te_f, C_T),
                       ("RCE dims (ρ=%+.2f)" % spearman(d_r, d_te_r), d_r, d_te_r, C_A)):
    a.scatter(u, v, s=5.5, c=col, alpha=0.55, lw=0, label=lab)
a.axhline(0, color="0.5", lw=0.6); a.axvline(0, color="0.5", lw=0.6)
lim = 0.55
a.plot([-lim, lim], [-lim, lim], ls="--", color="0.65", lw=0.7)
a.set_xlim(-lim, lim); a.set_ylim(-0.33, 0.33)
a.set_xlabel("mean $z$ on train (18 subjects)", fontsize=6.6)
a.set_ylabel("mean $z$ on test (2 subjects)", fontsize=6.6)
a.legend(fontsize=5.8, frameon=False, loc="upper left", handletextpad=0.3)
cap(a, "(d) Only the FCE direction replicates")

# ---------------- (e) A(U) 沿 K
a = fig.add_subplot(gs[1, 1])
for nm, col, mk, lab in (("fce", C_T, "o", "FCE-targeted"),
                         ("fce_mm", C_P, "v", "FCE, margin-matched"),
                         ("allerr", C_G, "^", "all errors (control)"),
                         ("fisher", "0.45", "d", "Fisher (multi-class)")):
    a.plot(KS, [ROWS["%s_K%d" % (nm, K)]["auroc_u"] for K in KS], "-" + mk,
           color=col, lw=1.4, ms=3.6, label=lab, mfc="w", mew=0.9)
mu = [np.mean([r["auroc_u"] for r in RND if r["K"] == K]) for K in KS]
sd = [np.std([r["auroc_u"] for r in RND if r["K"] == K]) for K in KS]
a.fill_between(KS, np.array(mu) - np.array(sd), np.array(mu) + np.array(sd),
               color="0.55", alpha=0.16, lw=0, label="random K (±1 SD)")
a.axhline(ROWS["full200"]["auroc_u"], color="0.2", lw=0.9, ls="--")
a.text(KS[-1], ROWS["full200"]["auroc_u"] + 0.008, "full 200d",
       fontsize=5.7, color="0.25", ha="right")
a.set_xscale("log"); a.set_xticks(KS); a.set_xticklabels([str(k) for k in KS])
a.xaxis.set_minor_locator(NullLocator()); a.xaxis.set_minor_formatter(NullFormatter())
a.set_xlabel("K (targeted dims)", fontsize=6.6)
a.set_ylabel("AUROC(U, any error)", fontsize=6.6)
a.set_ylim(0.40, 0.90)
a.legend(fontsize=5.2, frameon=False, loc="upper left", ncol=2, handletextpad=0.3,
         labelspacing=0.22, columnspacing=0.7)
cap(a, "(e) Every selection loses to full 200d")

# ---------------- (f) BA 匹配后的增量
a = fig.add_subplot(gs[1, 2])
for nm, col, mk, lab in (("fce", C_T, "o", "FCE-targeted"),
                         ("fce_mm", C_P, "v", "margin-matched"),
                         ("allerr", C_G, "^", "all errors")):
    a.plot(KS, [MATCH["%s_K%d" % (nm, K)]["gain"] for K in KS], "-" + mk,
           color=col, lw=1.4, ms=3.6, label=lab, mfc="w", mew=0.9)
a.axhline(0, color="0.15", lw=0.9)
ps = PERM["20"]["auroc_u_sd"]
a.axhspan(-ps, ps, color="0.6", alpha=0.15, lw=0)
a.text(KS[0], ps + 0.006, "label-permutation ±1 SD", fontsize=5.6, color="0.4")
a.set_xscale("log"); a.set_xticks(KS); a.set_xticklabels([str(k) for k in KS])
a.xaxis.set_minor_locator(NullLocator()); a.xaxis.set_minor_formatter(NullFormatter())
a.set_xlabel("K (targeted dims)", fontsize=6.6)
a.set_ylabel("$\\Delta$AUROC(U) vs BA-matched random", fontsize=6.4)
a.set_ylim(-0.10, 0.20)
a.legend(fontsize=5.5, frameon=False, loc="upper right", handletextpad=0.35)
cap(a, "(f) Gain vanishes once margin is held fixed")

fig.savefig(os.path.join(RES, "fig12_err_global.png"),
            bbox_inches="tight", facecolor="white")
print("[fig] results/fig12_err_global.png")
print("rho(fce,rce)=%+.3f  repro fce=%+.3f rce=%+.3f" % (r_, spearman(d_f, d_te_f),
                                                          spearman(d_r, d_te_r)))

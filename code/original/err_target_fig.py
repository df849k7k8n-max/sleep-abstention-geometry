"""fig11：错误靶向子空间（FCE/RCE 严格几何定义）。

六面板：
(a) 组定义：200 维上 d_pred/d_true 的分布，RCE/FCE 分界（W<->N1 对内）
(b) test 混淆矩阵，突出 N1<->W=42 与 N1<->N3=0
(c) 逐维效应 |d|：RCE vs FCE 散点，标出 Top-10（被试内中心化口径）
(d) 靶向维跨被试复现：train |d| vs test |d|，附 Spearman
(e) A(U) 与 A(maha) 沿 K：靶向三路径 vs 随机 30 次的均值带
(f) 桶内 AUROC：原始 vs 类内 z，全维与靶向 K=10 对照
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 160, "savefig.dpi": 160})

RES = "results"
S = json.load(open(os.path.join(RES, "summary_err_target.json"), encoding="utf-8"))
D = S["diagnostics"]
ROWS = {r["tag"]: r for r in S["rows"]}
RND = S["random"]
KS = sorted({r["K"] for r in RND})

C_T = "#1f4e79"      # 靶向
C_R = "#9aa7b4"      # 随机
C_F = "#c0504d"      # Fisher
C_G = "#4f8a5b"      # 绿

fig, axs = plt.subplots(2, 3, figsize=(11.4, 6.4))
fig.subplots_adjust(hspace=0.42, wspace=0.30, left=0.065, right=0.985,
                    top=0.90, bottom=0.10)


def cap(a, s):
    a.set_title(s, fontsize=8.2, loc="left", pad=4)


# ---------------- (a) 组定义：ratio 分布
a = axs[0, 0]
cnt = D["counts"]
rh = S["ratio_hist_test"]
bins = np.linspace(0.5, 1.6, 34)
a.hist(rh["rce"], bins=bins, color=C_R, alpha=0.80, label="RCE (n=%d)" % len(rh["rce"]),
       edgecolor="w", lw=0.4)
a.hist(rh["fce"], bins=bins, color=C_F, alpha=0.80, label="FCE (n=%d)" % len(rh["fce"]),
       edgecolor="w", lw=0.4)
a.axvline(1.0, color="0.15", lw=1.2)
a.text(1.01, a.get_ylim()[1] * 0.55, "d_pred\n= d_true", fontsize=6.4, color="0.2",
       va="top")
a.set_xlabel("ratio = d(x, C_pred) / d(x, C_true)", fontsize=7.2)
a.set_ylabel("frames (test)", fontsize=7.2)
a.legend(fontsize=6.6, frameon=False, loc="upper right")

cap(a, "(a) RCE / FCE split inside W<->N1")

# ---------------- (b) 混淆矩阵
a = axs[0, 1]
cm = np.array(S["confusion_test"])
im = a.imshow(np.log1p(cm), cmap="Blues")
names = ["W", "N1", "N2", "N3", "REM"]
a.set_xticks(range(5)); a.set_xticklabels(names, fontsize=7)
a.set_yticks(range(5)); a.set_yticklabels(names, fontsize=7)
a.set_xlabel("predicted", fontsize=7.4)
a.set_ylabel("true", fontsize=7.4)
for i in range(5):
    for j in range(5):
        if cm[i, j]:
            a.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6.4,
                   color="w" if cm[i, j] > cm.max() * 0.3 else "0.15")
a.add_patch(plt.Rectangle((0.5, -0.5), 1, 1, fill=False, ec=C_F, lw=1.6))
a.add_patch(plt.Rectangle((1.5, -0.5), 1, 1, fill=False, ec=C_F, lw=1.6))
cap(a, "(b) Confusion matrix (test)")
a.text(0.98, 0.02, "N1<->W = %d\nN1<->N3 = %d"
       % (cm[0, 1] + cm[1, 0], cm[1, 3] + cm[3, 1]), transform=a.transAxes,
       ha="right", va="bottom", fontsize=6.8, color=C_F,
       bbox=dict(fc="w", ec=C_F, lw=0.6, alpha=0.9, pad=2.5))

# ---------------- (c) 逐维效应
a = axs[0, 2]
T = D["top20"]
dr = np.array([t["d_rce_N1toW"] for t in T])
df = np.array([t["d_fce_N1toW"] for t in T])
a.axhline(0, color="0.6", lw=0.6); a.axvline(0, color="0.6", lw=0.6)
size = 26 + 60 * (np.array([t["stab"] for t in T]) - 0.55).clip(0, 1)
a.scatter(dr, df, s=size, c=C_T, alpha=0.75, edgecolor="w", lw=0.5, zorder=3)
for t in T[:5]:
    a.annotate("#%d" % t["dim"], (t["d_rce_N1toW"], t["d_fce_N1toW"]),
               fontsize=6, color="0.25", xytext=(2, 2), textcoords="offset points")
a.set_xlabel("Cohen's d  (RCE - Correct)", fontsize=7.4)
a.set_ylabel("Cohen's d  (FCE - Correct)", fontsize=7.4)
q = D["score_quantiles"]
a.text(0.03, 0.96, "Top-20 dims\nscore q50/90/99 = %.2f/%.2f/%.2f"
       % (q[0], q[1], q[3]), transform=a.transAxes, va="top", fontsize=7, color="0.3")
cap(a, "(c) Per-dim effect size (N1->W, within-subject)")

# ---------------- (d) 跨被试复现
a = axs[1, 0]
rp = D["repro"]
labels = ["N1->W\nRCE", "N1->W\nFCE", "W->N1\nRCE", "W->N1\nFCE"]
vals = [rp["N1toW"]["rho_rce"], rp["N1toW"]["rho_fce"],
        rp["WtoN1"]["rho_rce"], rp["WtoN1"]["rho_fce"]]
cols = [C_T if v > 0.5 else C_R for v in vals]
bars = a.bar(range(4), vals, color=cols, width=0.62, edgecolor="w", lw=0.6)
for i, v in enumerate(vals):
    a.text(i, v + 0.03 if v >= 0 else v - 0.06, "%+.2f" % v, ha="center", fontsize=7,
           color="0.2")
a.axhline(0, color="0.4", lw=0.7)
a.axhline(0.5, color=C_F, lw=0.8, ls="--")
a.text(3.45, 0.52, "0.5", fontsize=6.4, color=C_F, ha="right")
a.set_xticks(range(4)); a.set_xticklabels(labels, fontsize=6.6)
a.set_ylim(-0.1, 1.0)
a.set_ylabel("Spearman(d_train, d_test)", fontsize=7.4)
a.text(0.03, 0.05, "top-10 dims in test: |d|=%.2f vs all %.2f"
       % (rp["WtoN1"]["mean_abs_d_test_top10"], rp["WtoN1"]["mean_abs_d_test_all"]),
       transform=a.transAxes, fontsize=6.6, color="0.35")
cap(a, "(d) Cross-subject replication of targeted dims")

# ---------------- (e) A(U) / A(maha) 沿 K
a = axs[1, 1]
xi = np.arange(len(KS))
for key, col, lab, ls in (("auroc_u", C_T, "A(U) target", "-"),
                          ("auroc_maha", C_F, "A(maha) target", "--")):
    ys = [ROWS["cen_K%d" % K][key] for K in KS if "cen_K%d" % K in ROWS]
    xs = [K for K in KS if "cen_K%d" % K in ROWS]
    a.plot([KS.index(x) for x in xs], ys, ls, color=col, lw=1.5, marker="o", ms=3.6, label=lab)
for key, col in (("auroc_u", C_T), ("auroc_maha", C_F)):
    mu = [np.mean([r[key] for r in RND if r["K"] == K]) for K in KS]
    sd = [np.std([r[key] for r in RND if r["K"] == K]) for K in KS]
    a.fill_between(xi, np.array(mu) - np.array(sd), np.array(mu) + np.array(sd),
                   color=col, alpha=0.16, lw=0)
    a.plot(xi, mu, ":", color=col, lw=1.0, alpha=0.85)
b0 = S["baseline"]
a.axhline(b0["auroc_u"], color="0.45", lw=0.7, ls="-.")
a.text(xi[-1], b0["auroc_u"] + 0.008, "full200 A(U)=%.3f" % b0["auroc_u"],
       fontsize=6.4, color="0.4", ha="right")
a.set_xticks(xi); a.set_xticklabels([str(k) for k in KS], fontsize=7)
a.set_xlabel("K (targeted dims)", fontsize=7.4)
a.set_ylabel("AUROC", fontsize=7.4)
a.set_ylim(0.50, 0.85)
a.legend(fontsize=6.4, frameon=False, loc="lower right")
cap(e_pad := a, "(e) Targeted vs random (shade = ±1 SD, n=30)")

# ---------------- (f) 桶内 AUROC
a = axs[1, 2]
for tag, col, lab in (("full200", "0.30", "full 200d"), ("cen_K10", C_T, "target K=10")):
    b = [x for x in ROWS[tag]["bins"] if x["reliable"]]
    x = np.arange(len(b))
    a.plot(x, [x_["auroc_u"] for x_ in b], "-o", color=col, lw=1.4, ms=3.4, label=lab + " raw")
    a.plot(x, [x_["auroc_u_z"] for x_ in b], "--s", color=col, lw=1.1, ms=3.0,
           alpha=0.70, mfc="w", label=lab + " within-z")
a.axhline(0.5, color=C_F, lw=1.0)
a.text(0.02, 0.52, "0.5", transform=a.transAxes, fontsize=6.6, color=C_F)
a.set_xlabel("margin quintile (low → high confidence)", fontsize=7.2)
a.set_ylabel("in-bin AUROC(U)", fontsize=7.4)
a.set_ylim(0.2, 1.0)
a.legend(fontsize=5.8, frameon=False, loc="upper center", ncol=2, columnspacing=0.6,
         handlelength=1.3, bbox_to_anchor=(0.5, 1.02))
a.set_ylim(0.2, 1.12)
cap(a, "(f) In-bin AUROC: raw vs within-class z")

fig.savefig(os.path.join(RES, "fig11_err_target.png"), bbox_inches="tight")
print("saved fig11")

# -*- coding: utf-8 -*-
"""HMC 外部复现图：表 2 级别四面板。

(a) AUROC(margin) vs A(U) vs 联合（错误帧判别）柱状
(b) 联合增量 Δ 的被试簇自助分布 + 95% CI（对比主数据集 +0.004）
(c) margin 五分位桶内 AUROC(U, err)（全样本分桶，与表 2/14 同口径）+ u_std（range restriction 检查）
(d) 逐被试 A(U)−A(margin) 条形（红=margin 胜，绿=U 胜），标胜负计数

配色沿用论文图（砖红=亏损、翠绿=获益、灰=中性），600 dpi PNG + PDF。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RED, GREEN, GREY, BLUE = "#C4574D", "#2E8B6F", "#8C8880", "#3A6EA5"

SRC = "results/summary_hmc_table2.json"
SRC_ERR = "results/summary_within_bin_err.json"
OUT_PNG = "results/fig21_hmc_table2.png"
OUT_PDF = "paper/figs/Fig8_hmc.png"
OUT_PDF2 = "paper/figs/Fig8_hmc.pdf"


def main():
    D = json.load(open(SRC))
    T, S, P = D["tab2"], D["strat"], D["per_subject"]
    fig, axs = plt.subplots(2, 2, figsize=(10.2, 7.2))
    fig.patch.set_facecolor("white")

    # (a) AUROC 柱
    a = axs[0, 0]
    names = ["margin", "U", "margin+U"]
    vals = [T["a_margin_err"], T["a_u_err"], T["a_comb_err"] or np.nan]
    cols = [BLUE, GREY, GREEN]
    bb = a.bar(names, vals, color=cols, width=0.58)
    for b, v in zip(bb, vals):
        a.text(b.get_x() + b.get_width() / 2, v + 0.008, "%.3f" % v,
               ha="center", fontsize=9, fontweight="bold")
    a.axhline(0.5, color="#BBB", ls=":", lw=0.9)
    a.set_ylim(0.4, max(1.0, max(vals) + 0.08))
    a.set_ylabel("AUROC (error vs correct)", fontsize=9)
    a.set_title("(a) HMC external replication: uncertainty vs margin",
                fontsize=10, fontweight="bold", loc="left")
    a.grid(axis="y", alpha=0.25)

    # (b) 联合增量 CI
    b = axs[0, 1]
    if "boot_d_comb_u" in T:
        ci = T["boot_d_comb_u"]
        b.bar([0], [ci["mean"]], color=[GREEN if ci["lo"] > 0 else GREY], width=0.45)
        b.errorbar([0], [ci["mean"]], yerr=[[ci["mean"] - ci["lo"]],
                                            [ci["hi"] - ci["mean"]]],
                   fmt="none", ecolor="#333", capsize=5, lw=1.4)
        b.text(0, ci["hi"] + 0.004, "%+.4f  CI[%+.4f,%+.4f]" %
               (ci["mean"], ci["lo"], ci["hi"]), ha="center", fontsize=8.5)
    b.axhline(0, color="#555", ls="--", lw=1.0)
    b.axhline(0.004, color=RED, ls=":", lw=1.2)
    b.text(0.30, 0.0043, "Sleep-EDF LOSO +0.004", color=RED, fontsize=8, va="bottom")
    b.set_ylim(-0.004, 0.0058)
    b.set_xticks([0]); b.set_xticklabels(["margin + U"])
    b.set_ylabel("ΔAUROC vs margin", fontsize=9)
    b.set_title("(b) Joint increment with subject-cluster CI",
                fontsize=10, fontweight="bold", loc="left")
    b.grid(axis="y", alpha=0.25)

    # (c) 桶内 AUROC(U, err) + u_std：全样本分桶，与表 2/表 14 同口径
    c = axs[1, 0]
    WE = json.load(open(SRC_ERR))["hmc"]
    rows = WE["rows"]
    bins = [r["bin"] for r in rows]
    auc_v = [r["auroc"] if r["auroc"] is not None else np.nan for r in rows]
    c.plot(bins, auc_v, "o-", color=BLUE, lw=1.6, ms=6, label="AUROC(U, err)")
    c.axhline(0.5, color="#BBB", ls=":", lw=0.9)
    c.set_xticks(bins); c.set_xticklabels(["Q%d" % (i + 1) for i in bins])
    c.set_ylim(0.35, 0.75)
    c.set_ylabel("AUROC(U, err) within bin", fontsize=9)
    ax2 = c.twinx()
    usd = [r["u_std"] for r in rows]
    ax2.plot(bins, usd, "s--", color=GREY, lw=1.2, ms=4, label="u_std (range)")
    ax2.set_ylabel("u_std (range check)", fontsize=9, color=GREY)
    c.set_title("(c) Within-bin AUROC(U, err) & range check",
                fontsize=10, fontweight="bold", loc="left")

    # (d) 逐被试
    d = axs[1, 1]
    pr = P["du_per_subject"]
    subs = [x["subj"] for x in pr]
    du = np.array([x["delta"] for x in pr])
    order = np.argsort(du)
    ys = np.array(subs)[order]
    dv = du[order]
    d.barh(range(len(dv)), dv, color=[GREEN if v > 0 else RED for v in dv], height=0.7)
    d.set_yticks(range(len(dv))); d.set_yticklabels(ys, fontsize=7.5)
    d.axvline(0, color="#555", lw=1.0)
    d.set_xlabel("A(U) − A(margin)", fontsize=9)
    d.set_title("(d) Per-subject: U beats margin in %d/%d (p=%.3g)" %
                (P["n_u_gt_margin"], P["n"], P["p_sign"]),
                fontsize=10, fontweight="bold", loc="left")
    d.grid(axis="x", alpha=0.25)

    fig.suptitle("HMC (independent cohort) — Table-2-level replication of "
                 "‘U weaker than margin’", fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    os.makedirs("paper/figs", exist_ok=True)
    fig.savefig(OUT_PNG, dpi=600, facecolor="white")
    fig.savefig(OUT_PDF, dpi=600, facecolor="white")
    fig.savefig(OUT_PDF2, dpi=600, facecolor="white")
    print("[saved]", OUT_PNG, OUT_PDF, OUT_PDF2)


if __name__ == "__main__":
    main()

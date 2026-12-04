# -*- coding: utf-8 -*-
"""fig10：维度假说的检验——「降维会让代理活过来」这一预测被三条独立证据否掉。

面板设计逻辑（每一格对应一步推理，不是堆图）：
 (a) 方差谱与判别谱错位：PCA 保的是重建，不是判别
 (b) 有效秩 vs 代理质量（跨三个特征空间）：低有效秩并不带来好代理，方向相反
 (c) 距离集中度确实存在：rc 随 K 塌 30-70 倍 —— 「干扰」这一半是真的
 (d) 但 AUROC(U) 随 K 单调上升：干扰存在，却不是失效的原因
 (e) delta = AUROC(U) - AUROC(margin) 从未转正，三条降维路径都一样
 (f) 为什么定向加噪四组无差别：logit 位移只有类间间距的 1/4
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SPACES = [("cnn128", "CNN 128-d", "#534AB7"),
          ("labram_fpz", "LaBraM FPZ 200-d", "#D85A30"),
          ("labram_cz", "LaBraM CZ 200-d", "#0F6E56")]


def main():
    diag = json.load(open(os.path.join(RES, "summary_dim_diag.json"), encoding="utf-8"))
    abl = json.load(open(os.path.join(RES, "summary_dim_ablate.json"), encoding="utf-8"))
    san = json.load(open(os.path.join(RES, "summary_dim_sanity.json"), encoding="utf-8"))
    M1 = {r["tag"]: r for r in diag["m1"]}

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160})
    fig, ax = plt.subplots(2, 3, figsize=(15.8, 8.4))

    # ---------------- (a) 方差谱 vs 判别谱
    a = ax[0, 0]
    for key, nm, col in SPACES:
        r = M1[key]
        n = len(r["var_cum"])
        xs = np.linspace(1, r["dim"], n)
        a.plot(xs, 100 * np.array(r["var_cum"]), color=col, lw=1.7, label=nm)
        a.plot(xs, 100 * np.array(r["fisher_cum"]), color=col, lw=1.2, ls="--", alpha=0.9)
    a.axhline(50, color="0.75", lw=0.8)
    a.set_xscale("log")
    a.set_xlabel("number of retained dimensions (log)")
    a.set_ylabel("cumulative share of the spectrum (%)")
    a.set_ylim(0, 101)
    a.legend(fontsize=7, frameon=False, loc="lower right", title="solid = variance",
             title_fontsize=6.8, handlelength=1.4)
    a.text(0.03, 0.60, "dashed = Fisher", transform=a.transAxes, fontsize=6.8,
           color="0.35")
    r = M1["labram_fpz"]
    a.annotate("50%% of variance: 3 dims\n50%% of Fisher   : %d dims"
               % r["capture_fisher"]["f0.50"],
               xy=(3, 50), xytext=(1.15, 30), fontsize=7.0, color="0.2",
               bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5),
               arrowprops=dict(arrowstyle="->", color="0.45", lw=0.8))
    a.set_title("(a) Variance and discriminability are\nnearly orthogonal coordinates",
                fontsize=10)

    # ---------------- (b) 有效秩 vs 代理质量
    b = ax[0, 1]
    for key, nm, col in SPACES:
        pr = M1[key]["eff_rank"]["participation_ratio"]
        full = [x for x in diag["m2"] if x["tag"] == key and x["K"] == M1[key]["dim"]]
        if not full:
            continue
        y = full[0]["auroc_maha"]
        b.plot([pr], [y], "o", color=col, ms=9, zorder=3)
        b.annotate(nm.replace(" 200-d", "").replace(" 128-d", ""),
                   xy=(pr, y), xytext=(0, 9), textcoords="offset points",
                   fontsize=7.5, color=col, ha="center")
    b.set_xlabel("participation ratio of the feature spectrum")
    b.set_ylabel("AUROC of the Mahalanobis margin (full dim)")
    b.set_xlim(0, 13)
    b.set_ylim(0.62, 0.85)
    b.set_title("(b) Lower effective rank goes with\n*worse* distance proxies, not better",
                fontsize=10)

    # ---------------- (c) 距离集中确实存在
    c = ax[0, 2]
    for key, nm, col in SPACES:
        rows = [x for x in diag["m2"] if x["tag"] == key]
        c.plot([x["K"] for x in rows], [x["rc_maha_median"] for x in rows],
               "o-", color=col, ms=4, lw=1.5, label=nm)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlabel("PCA dimensions of the metric space (log)")
    c.set_ylabel("relative contrast of class distances (log)")
    c.legend(fontsize=7.2, frameon=False, loc="upper right")
    c.set_title("(c) Distance concentration is real:\nrc collapses 30-70x with dimension", fontsize=10)

    # ---------------- (d) A(U) vs K，三条路径
    d = ax[1, 0]
    key = "labram_fpz"
    for path, col, mk, nm in (("pca", "#534AB7", "o", "PCA"),
                              ("fisher", "#D85A30", "s", "Fisher top-K"),
                              ("random", "#0F6E56", "^", "random K")):
        if path == "random":
            ks = sorted({x["K"] for x in abl["m3"]
                        if x["tag"].startswith(key + "-rand")})
            xs, ys = [], []
            for k in ks:
                vals = [x["auroc_u"] for x in abl["m3"]
                        if x["tag"].startswith(key + "-rand") and x["K"] == k]
                xs.append(k)
                ys.append(float(np.mean(vals)))
        else:
            rows = sorted([x for x in abl["m3"]
                           if x["path"] == path and x["K"] is not None
                           and x["tag"].startswith(key + "-")],
                          key=lambda z: z["K"])
            xs = [x["K"] for x in rows]
            ys = [x["auroc_u"] for x in rows]
        d.plot(xs, ys, mk + "-", color=col, ms=5, lw=1.6, label=nm)
    full = [x for x in abl["m3"] if x["tag"] == key + "-full"][0]
    d.axhline(full["auroc_u"], color="0.35", ls=(0, (4, 2)), lw=1.2)
    d.axhline(full["auroc_margin"], color="#B33", ls=":", lw=1.5)
    d.text(2.2, full["auroc_u"] + 0.012, "U at full dim", fontsize=7, color="0.35")
    d.text(32, full["auroc_margin"] + 0.008, "margin (constant across K)", fontsize=7, color="#B33")
    d.set_xscale("log")
    d.set_xlabel("retained dimensions (log)")
    d.set_ylabel("AUROC of ensemble std for detecting errors")
    d.set_ylim(0.30, 0.88)
    d.legend(fontsize=7.2, frameon=False, loc="lower right")
    d.set_title("(d) The proxy does not wake up at low dim:\nit dies there, monotonically",
                fontsize=10)

    # ---------------- (e) delta 从未转正
    e = ax[1, 1]
    for key, nm, col in (("labram_fpz", "LaBraM FPZ", "#D85A30"),
                         ("labram_cz", "LaBraM CZ", "#0F6E56")):
        for path, ls, mk in (("pca", "-", "o"), ("fisher", "--", "s"), ("random", ":", "^")):
            if path == "random":
                ks = sorted({x["K"] for x in abl["m3"] if x["tag"].startswith(key + "-rand")})
                xs = ks
                ys = [float(np.mean([x["delta"] for x in abl["m3"]
                                     if x["tag"].startswith(key + "-rand") and x["K"] == k]))
                      for k in ks]
            else:
                rows = [x for x in abl["m3"] if x["tag"].startswith("%s-%s" % (key, path))]
                rows = sorted(rows, key=lambda z: z["K"])
                xs = [x["K"] for x in rows]
                ys = [x["delta"] for x in rows]
            e.plot(xs, ys, mk + ls, color=col, ms=4, lw=1.3,
                   label="%s %s" % (nm, path), alpha=0.9)
    e.axhline(0, color="0.15", lw=1.4)
    e.set_xscale("log")
    e.set_xlabel("retained dimensions (log)")
    e.set_ylabel("AUROC(U) - AUROC(margin)")
    e.legend(fontsize=6.4, frameon=False, loc="lower left", ncol=2, columnspacing=0.8,
             handlelength=1.5)
    e.set_title("(e) No dimension, no path, ever crosses zero:\nthe gap is structural",
                fontsize=10)

    # ---------------- (f) 为什么加噪无差别
    f = ax[1, 2]
    key = "labram_fpz"
    for g, col, mk, nm in (("full", "#534AB7", "o", "all 200 dims (energy-matched)"),
                           ("strong", "#D85A30", "s", "Fisher top-10"),
                           ("random", "#0F6E56", "^", "random 10"),
                           ("weak", "#8C8C86", "v", "Fisher bottom-10")):
        rows = [x for x in san[key]["logit_scale"] if x["group"] == g]
        f.plot([x["sigma"] for x in rows], [x["ratio"] for x in rows],
               mk + "-", color=col, ms=5, lw=1.5, label=nm)
    f.axhline(1.0, color="0.15", lw=1.2)
    f.text(0.55, 0.955, "noise must reach this line to start flipping argmax",
           fontsize=6.8, color="0.3", va="top")
    f.set_xlabel("noise sigma (in feature std units)")
    f.set_ylabel("std(d logit of top-1) / median logit gap")
    f.set_ylim(0, 1.25)
    f.legend(fontsize=6.8, frameon=False, loc="upper left")
    f.set_title("(f) Why targeted noise showed nothing:\nnoise never reached the decision gap",
                fontsize=10)

    fig.tight_layout()
    out = os.path.join(RES, "fig10_dim.png")
    fig.savefig(out, bbox_inches="tight")
    print("[saved]", out)


if __name__ == "__main__":
    main()

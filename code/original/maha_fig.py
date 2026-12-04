# -*- coding: utf-8 -*-
"""fig8：马氏距离——修 FCE 的度量，以及作为第四个代理的检验。"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import LABEL_NAMES  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
PAIRS = [("W-N1", (0, 1)), ("N1-N2", (1, 2)), ("W-N2", (0, 2)),
         ("N2-N3", (2, 3)), ("N2-REM", (2, 4))]


def main():
    d = json.load(open(os.path.join(RES, "summary_maha.json"), encoding="utf-8"))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160})
    fig, ax = plt.subplots(2, 3, figsize=(15.6, 8.2))

    # ---------------- (a) 类中心间距：尺度污染
    a = ax[0, 0]
    lab = [p for p, _ in PAIRS]
    xi = np.arange(len(lab))
    de = [d["center_dist"]["euclid"]["%d-%d" % k] for _, k in PAIRS]
    dm = [d["center_dist"]["maha"]["%d-%d" % k] for _, k in PAIRS]
    a.bar(xi - 0.2, de, 0.38, color="#8C8C86", label="Euclidean")
    a.bar(xi + 0.2, dm, 0.38, color="#D85A30", label="Mahalanobis")
    a.set_xticks(xi)
    a.set_xticklabels(lab, fontsize=8)
    a.set_ylabel("centre-to-centre distance")
    r = d["center_dist"]["ratio_WN1_over_N2N3"]
    a.set_title("(a) Euclidean distance is a scale artifact\n"
                "W-N1 / N2-N3: %.2f (Euclid) vs %.2f (Maha)" % (r["euclid"], r["maha"]),
                fontsize=10)
    a.legend(fontsize=7.5, frameon=False)

    # ---------------- (b) z 逐方向
    b = ax[0, 1]
    dirs = sorted(d["direction"].items(), key=lambda kv: kv[1]["z"])
    names = [k for k, _ in dirs]
    zv = [v["z"] for _, v in dirs]
    yb = np.arange(len(names))
    b.barh(yb, zv, color=["#A32D2D" if v > -0.8 else "#D85A30" for v in zv], height=0.62)
    for i, (k, v) in enumerate(dirs):
        for s, rec in v["z_by_subject"].items():
            b.plot([rec["z"]], [i], "o", ms=4.5, mfc="white", mec="0.15", mew=1.0, zorder=5)
    b.axvline(0, color="0.2", lw=1.0)
    b.set_yticks(yb)
    b.set_yticklabels(names, fontsize=8)
    b.set_xlim(-2.9, 0.35)
    b.set_xlabel("z of error position vs genuine members of predicted class")
    b.set_title("(b) Direction-specific position; hollow = single subject\n"
                "0 = indistinguishable from a real member of the predicted class", fontsize=10)

    # ---------------- (c) 绝对阈值 0.75 落在各类本体的不同分位
    c = ax[0, 2]
    for i, (k, v) in enumerate(dirs):
        lo, hi = v["ref_mean"] - 2 * v["ref_sd"], v["ref_mean"] + 2 * v["ref_sd"]
        c.plot([lo, hi], [i, i], "-", lw=5, color="#B9B7AC", solid_capstyle="round", zorder=2)
        c.plot([v["ref_mean"]], [i], "|", ms=11, mew=2, color="0.15", zorder=4)
        c.plot([v["med_pos"]], [i], "o", ms=6, color="#D85A30", zorder=5)
    c.axvline(0.75, color="#A32D2D", ls="--", lw=1.2)
    c.text(0.76, len(dirs) - 0.35, "cut 0.75", color="#A32D2D", fontsize=7.2)
    c.set_yticks(np.arange(len(dirs)))
    c.set_yticklabels(names, fontsize=8)
    c.set_xlabel("position along true→predicted axis (1 = at predicted centre)")
    c.set_xlim(-0.95, 2.0)
    c.set_title("(c) An absolute cut is not comparable across classes\n"
                "grey = genuine members (mean±2sd), orange = error median", fontsize=10)

    # ---------------- (d) 作为代理
    e = ax[1, 0]
    p = d["proxy"]
    vals = [p["auroc_margin"], p["auroc_maha"], p["auroc_union"]]
    e.bar([0, 1, 2], vals, color=["#534AB7", "#D85A30", "#8C8C86"], width=0.62)
    for i, v in enumerate(vals):
        e.text(i, v + 0.012, "%.3f" % v, ha="center", fontsize=8)
    e.axhline(0.5, color="0.75", lw=0.9)
    e.set_xticks([0, 1, 2])
    e.set_xticklabels(["margin", "Mahalanobis", "both"], fontsize=8.5)
    e.set_ylim(0.4, 0.95)
    e.set_ylabel("AUROC for detecting errors")
    e.set_title("(d) Passes the collinearity gate (rho=%+.2f)\n"
                "but adds nothing: %.3f vs %.3f" % (p["spearman_maha_margin"],
                                                    p["auroc_union"], p["auroc_margin"]),
                fontsize=10)

    f = ax[1, 1]
    sb = p["stratified"]
    xs = [b_["bin"] for b_ in sb]
    f.plot(xs, [b_["auroc_maha"] for b_ in sb], "-o", color="#D85A30", lw=1.3, ms=5,
           label="Mahalanobis")
    f.axhline(0.5, color="0.6", ls="--", lw=1.0)
    f.set_xticks(xs)
    f.set_xticklabels(["Q%d" % v for v in xs])
    f.set_xlabel("margin quintile (Q1 = narrowest)")
    f.set_ylabel("AUROC(Mahalanobis) within bin")
    f.set_ylim(0.3, 0.75)
    f.set_title("(e) Same reversal inside margin bins\nno variance collapse (sd 0.11→0.06)",
                fontsize=10)
    f.legend(fontsize=7.5, frameon=False, loc="upper right")

    # ---------------- (f) 类内 + 类条件失败
    g = ax[1, 2]
    cls = [k for k, v in d["per_class_pred"].items() if v.get("auroc_maha") is not None]
    xi = np.arange(len(cls))
    vm = [d["per_class_pred"][k]["auroc_margin"] for k in cls]
    va = [d["per_class_pred"][k]["auroc_maha"] for k in cls]
    vd = [d["per_class_pred"][k]["auroc_dp"] for k in cls]
    g.bar(xi - 0.26, vm, 0.25, color="#534AB7", label="margin")
    g.bar(xi, va, 0.25, color="#D85A30", label="Mahalanobis")
    g.bar(xi + 0.26, vd, 0.25, color="#4C9A6A", label="input sensitivity")
    g.axhline(0.5, color="0.75", lw=0.9)
    g.set_xticks(xi)
    g.set_xticklabels(["%s\n(n=%d)" % (k, d["per_class_pred"][k]["n"]) for k in cls], fontsize=8)
    g.set_ylim(0.0, 1.0)
    g.set_ylabel("AUROC within predicted class")
    g.set_title("(f) Only predicted-N1 improves (N3 omitted: <10 errors)\n"
                "+%.3f [%+.3f, %+.3f]"
                % (d["per_class_pred"]["N1"]["diff_maha_margin"],
                   d["per_class_pred"]["N1"]["diff_maha_ci"][0],
                   d["per_class_pred"]["N1"]["diff_maha_ci"][1]), fontsize=10)
    g.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=3,
             handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)

    fig.tight_layout()
    out = os.path.join(RES, "fig8_maha.png")
    fig.savefig(out, bbox_inches="tight")
    print("[fig]", out)


if __name__ == "__main__":
    main()

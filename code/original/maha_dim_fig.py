# -*- coding: utf-8 -*-
"""fig9：马氏度量的失效边界——维度、样本量、以及「桶内跨过 0.5」的真相。"""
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

SPACES = [("cnn128", "CNN 128-d", "#534AB7"),
          ("labram_fpz", "LaBraM FPZ 200-d", "#D85A30"),
          ("labram_cz", "LaBraM CZ 200-d", "#0F6E56")]


def main():
    d = json.load(open(os.path.join(RES, "summary_maha_dim.json"), encoding="utf-8"))
    R = {r["tag"]: r for r in d["rows"]}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160})
    fig, ax = plt.subplots(2, 3, figsize=(15.8, 8.4))

    # ---------------- (a) 样本量消融
    a = ax[0, 0]
    caps = [60, 150, 300, 600, 2000, None]
    for key, nm, col in SPACES:
        xs, ys = [], []
        for c in caps:
            tag = key if c is None else "%s-cap%d" % (key, c)
            if tag not in R:
                continue
            xs.append(R[tag]["ratio_n_over_d"])
            ys.append(R[tag]["auroc_maha"])
        if not xs:
            continue
        a.plot(xs, ys, "o-", color=col, ms=5, lw=1.6, label=nm)
        a.axhline(R[key]["auroc_margin"], color=col, ls=":", lw=1.0, alpha=0.75)
    a.set_xscale("log")
    a.set_xlabel("n / dim of the covariance fit (log)")
    a.set_ylabel("AUROC of the Mahalanobis margin")
    a.set_ylim(0.55, 0.90)
    a.legend(fontsize=7.5, frameon=False, loc="lower right")
    a.set_title("(a) Small n does not break it\ndotted = that space's margin", fontsize=10)
    a.annotate("LW shrinkage\n0.001 → 0.073", xy=(1.5, 0.757), xytext=(2.6, 0.63),
               fontsize=7, color="0.3",
               arrowprops=dict(arrowstyle="->", color="0.55", lw=0.8))

    # ---------------- (b) PCA 谱：为什么 200 维其实不「高维」
    b = ax[0, 1]
    for key, nm, col in SPACES:
        spec = d["spectrum"].get(key)
        if not spec:
            continue
        cum = np.array(spec)
        b.plot(np.arange(1, len(cum) + 1), 100 * cum, color=col, lw=1.7, label=nm)
        b.plot([50], [100 * cum[49]], "o", color=col, ms=4)
    b.axvline(50, color="0.6", ls="--", lw=1)
    b.set_xlabel("number of principal components")
    b.set_ylabel("cumulative variance explained (%)")
    b.set_ylim(30, 101)
    b.legend(fontsize=7.5, frameon=False, loc="lower right")
    b.set_title("(b) 50 PCs keep 99.7% / 94.0%\nthe nominal dimension is not the effective one",
                fontsize=10)

    # ---------------- (c) 端点：白化到底贡献了多少
    c = ax[0, 2]
    xi = np.arange(3)
    eu = [R[k]["endpoint_euclid"]["auroc"] for k, _, _ in SPACES]
    ma = [R[k]["auroc_maha"] for k, _, _ in SPACES]
    mg = [R[k]["auroc_margin"] for k, _, _ in SPACES]
    c.bar(xi - 0.22, eu, 0.40, color="#B4B2A9", label="Euclidean (raw space)")
    c.bar(xi + 0.22, ma, 0.40, color="#D85A30", label="Mahalanobis (whitened)")
    for i, v in enumerate(mg):
        c.hlines(v, i - 0.46, i + 0.46, color="0.15", lw=2.0, ls=(0, (3, 2)))
    c.plot([], [], color="0.15", ls=(0, (3, 2)), lw=2.0, label="softmax margin")
    c.set_xticks(xi)
    c.set_xticklabels([nm.replace(" 200-d", "\n200-d") for _, nm, _ in SPACES], fontsize=7.5)
    c.set_ylim(0.55, 0.98)
    c.set_ylabel("AUROC for detecting errors")
    c.legend(fontsize=7, frameon=False, loc="upper left", ncol=1,
             handlelength=1.6, borderaxespad=0.2)
    c.set_title("(c) Whitening pays only where the\nfeature scale is anisotropic", fontsize=10)

    # ---------------- (d)(e) 桶内：raw 跨过 0.5，类内标准化后不跨
    for panel, key, nm in ((ax[1, 0], "labram_cz", "LaBraM CZ"),
                           (ax[1, 1], "cnn128", "CNN 128-d")):
        r = R[key]
        rel = [i for i, b in enumerate(r["bins"]) if b["reliable"]]
        xi = np.arange(len(rel))
        raw = [r["bins"][i]["auroc_maha"] for i in rel]
        mz = [r["bins_std"][i]["auroc_maha"] for i in rel]
        gz = [r["bins_margin_std"][i]["auroc_maha"] for i in rel]
        panel.bar(xi - 0.26, raw, 0.24, color="#D85A30", label="Mahalanobis (raw)")
        panel.bar(xi, mz, 0.24, color="#F0997B", label="Mahalanobis, class-standardised")
        panel.bar(xi + 0.26, gz, 0.24, color="#8C8C86", label="margin, class-standardised")
        panel.axhline(0.5, color="0.35", lw=1.2)
        panel.set_xticks(xi)
        panel.set_xticklabels(["Q%d\n(n=%d, err=%d)" % (i + 1, r["bins"][i]["n"], r["bins"][i]["n_err"])
                               for i in rel], fontsize=7.5)
        panel.set_ylim(0.25, 0.75)
        panel.set_ylabel("AUROC within a margin quintile")
        panel.legend(fontsize=7, frameon=False, loc="upper left", ncol=1)
        over = sum(1 for v in raw if v > 0.5)
        panel.set_title("(%s) %s: %d/%d bins look >0.5 raw, %d/%d after\n"
                        "de-composition -> the crossing was class identity"
                        % ("d" if key == "labram_cz" else "e", nm, over, len(rel),
                           sum(1 for v in mz if v > 0.5), len(rel)), fontsize=9.5)

    # ---------------- (f) 类内：谁在哪一类赢
    f = ax[1, 2]
    classes = ["W", "N1", "N2", "REM"]
    xi = np.arange(len(classes))
    for j, (key, nm, col) in enumerate(SPACES):
        pc = R[key].get("per_class_pred", {})
        vm = [pc.get(k, {}).get("auroc_maha", np.nan) for k in classes]
        vg = [pc.get(k, {}).get("auroc_margin", np.nan) for k in classes]
        off = (j - 1) * 0.24
        f.plot(xi + off, vm, "o", color=col, ms=6.5, label=nm, zorder=3)
        f.plot(xi + off, vg, "x", color=col, ms=6.5, mew=1.8, zorder=3)
        for x0, a0, b0 in zip(xi + off, vm, vg):
            f.plot([x0, x0], [a0, b0], color=col, lw=0.7, alpha=0.45, zorder=1)
    f.axhline(0.5, color="0.65", lw=0.9)
    f.set_xticks(xi)
    f.set_xticklabels(classes)
    f.set_xlim(-0.55, 3.55)
    f.set_ylim(0.55, 0.92)
    f.set_ylabel("AUROC within predicted class")
    f.legend(fontsize=7.2, frameon=False, loc="lower right", handletextpad=0.2)
    f.set_title("(f) o = Mahalanobis, x = margin; "
                "the winner depends on the class, not the space", fontsize=10)

    fig.tight_layout()
    out = os.path.join(RES, "fig9_maha_dim.png")
    fig.savefig(out, bbox_inches="tight")
    print("[saved]", out)


if __name__ == "__main__":
    main()

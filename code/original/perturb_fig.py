# -*- coding: utf-8 -*-
"""fig7：输入扰动的四条判据。"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import LABEL_NAMES

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
PRETTY = {"noise_s05": "noise\n0.05", "noise_s10": "noise\n0.10", "noise_s20": "noise\n0.20",
          "jit_t1": "jitter\n1 frame", "jit_t2": "jitter\n2 frames", "jit_t3": "jitter\n3 frames"}


def main():
    d = json.load(open(os.path.join(RES, "summary_perturb.json"), encoding="utf-8"))
    kinds, pk = d["kinds"], d["per_kind"]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160})

    fig, ax = plt.subplots(1, 4, figsize=(16, 4.1))
    x = np.arange(len(kinds))

    # (a) 判据 1：与 margin 的秩相关（全部为负，画绝对值）
    a = ax[0]
    rho = [abs(pk[k]["spearman_dp_margin"]) for k in kinds]
    cols = ["#A32D2D" if v > 0.85 else "#888780" for v in rho]
    a.bar(x, rho, color=cols, width=0.62)
    a.axhline(0.85, color="0.3", ls="--", lw=1.0)
    a.text(0.02, 0.87, "gate 0.85", fontsize=7, color="0.3", transform=a.get_yaxis_transform())
    a.set_xticks(x)
    a.set_xticklabels([PRETTY[k] for k in kinds], fontsize=7.5)
    a.set_ylabel("|Spearman(sensitivity, margin)|")
    a.set_ylim(0, 1.05)
    a.set_title("(a) Collinearity with margin\nall negative; red fails the gate", fontsize=10)

    # (b) 全局 / 桶内 / 类内
    b = ax[1]
    glob = [pk[k]["auroc_dp_err"] for k in kinds]
    inner = []
    for k in kinds:
        v = [y["auroc_dp"] for y in pk[k]["bins"] if y.get("reliable")]
        inner.append(np.mean(v) if v else np.nan)
    b.plot(x, glob, "o-", color="#D85A30", label="global")
    b.plot(x, inner, "s--", color="#1D9E75", label="within margin bin")
    wc = d.get("within_class_auroc_weighted")
    if wc:
        b.axhline(wc, color="#378ADD", ls="-.", lw=1.4, label="within predicted class")
    b.axhline(pk[kinds[0]]["auroc_margin_err"], color="#534AB7", ls=":", lw=1.3, label="margin")
    b.axhline(0.5, color="0.65", lw=0.9)
    b.set_xticks(x)
    b.set_xticklabels([PRETTY[k] for k in kinds], fontsize=7.5)
    b.set_ylabel("AUROC for detecting errors")
    b.set_ylim(0.36, 0.92)
    b.set_title("(b) Conditioning grain decides the answer\nbinning collapses, class partly restores", fontsize=10)
    b.legend(fontsize=6.5, frameon=False, loc="lower left", ncol=2,
             handlelength=1.6, columnspacing=0.8)

    # (c) 两种条件化口径下的差值：符号会翻转
    c = ax[2]
    xi = np.arange(5)
    for off, key, col, mk, lab in [
            (-0.12, "per_class", "#D85A30", "o", "conditioned on predicted class"),
            (0.12, "per_class_true", "#378ADD", "s", "conditioned on true class")]:
        xs, ys, es = [], [], []
        for i, k in enumerate(LABEL_NAMES):
            v = d.get(key, {}).get(k)
            if v and v.get("auroc_dp"):
                dif = v["auroc_dp"] - v["auroc_margin"]
                xs.append(i + off); ys.append(dif)
                es.append([dif - v["diff_ci"][0], v["diff_ci"][1] - dif])
        c.errorbar(xs, ys, yerr=np.array(es).T, fmt=mk, color=col, capsize=3,
                   ms=5, lw=1.2, label=lab)
    c.axhline(0, color="0.3", lw=1.0)
    c.set_xticks(xi)
    c.set_xticklabels(LABEL_NAMES, fontsize=8)
    c.set_ylabel("AUROC(sensitivity) − AUROC(margin)")
    c.set_ylim(-0.66, 0.36)
    c.set_title("(c) The sign flips with conditioning\nonly N1 (predicted) favours sensitivity", fontsize=10)
    c.legend(fontsize=6.5, frameon=False, loc="upper right", handlelength=1.4)

    # (d) 转移矩阵
    e = ax[3]
    z = np.load(os.path.join(RES, "perturb_data.npz"))
    T = z["trans_noise_s20"].sum(0).astype(float)
    T = T / np.maximum(T.sum(1, keepdims=True), 1)
    im = e.imshow(T, cmap="Blues", vmin=0, vmax=1)
    e.set_xticks(range(5)); e.set_yticks(range(5))
    e.set_xticklabels(LABEL_NAMES, fontsize=8); e.set_yticklabels(LABEL_NAMES, fontsize=8)
    e.set_xlabel("predicted after noise (sigma=0.20)", fontsize=8)
    e.set_ylabel("predicted clean", fontsize=8)
    e.set_title("(d) N3 is the most fragile class\n74% of N3 drifts away under noise", fontsize=10)
    for i in range(5):
        for j in range(5):
            v = T[i, j]
            e.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=7.5,
                   color="white" if v > 0.55 else "0.15")
    plt.colorbar(im, ax=e, fraction=0.046, pad=0.03)

    fig.tight_layout()
    out = os.path.join(RES, "fig7_perturb.png")
    fig.savefig(out, dpi=160)
    print("[saved]", out)


if __name__ == "__main__":
    main()

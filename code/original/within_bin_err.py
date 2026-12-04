# -*- coding: utf-8 -*-
"""跨集统一口径：margin 五分位桶内 AUROC(U, err)，分母为全样本。

论文 §4.2/§5.2 与表 14 曾经把「桶内 AUROC」写成 FCE 作标签（错误样本内
FCE vs RCE），与 §5.1 的 err 口径混用。本脚本在两集上重算**同一口径**：
  1) 用全样本的 margin 分五分位；
  2) 每个桶内以 err（pred != y）为标签算 AUROC(U, err)；
  3) 加权平均权重 n1*n0，并同时报桶内 std(U) 做范围限制检查。
FCE 版本作为第二层诊断单独保存，不与表 2 级复现混同。

用法：
  PYTHONPATH= python src/within_bin_err.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso_analyze import auroc, load_loso, stratified_auroc  # noqa: E402

ROOTS = {
    "sleep_edf": "results/loso/main",
    "hmc": "results/hmc/main",
}


def analyze(root):
    D = load_loso(root)
    m, u, err = D["margin"], D["u"], D["err"]
    keep = ~np.isnan(m) & ~np.isnan(u)
    m, u, err = m[keep], u[keep], err[keep]
    q = np.quantile(m, np.linspace(0, 1, 6))
    q[0], q[-1] = -np.inf, np.inf
    rows, wsum, asum = [], 0.0, 0.0
    for i in range(5):
        b = (m >= q[i]) & (m < q[i + 1])
        n1, n0 = int((b & err).sum()), int((b & ~err).sum())
        a = float(auroc(u[b], err[b])) if n1 > 0 and n0 > 0 else None
        rows.append(dict(bin=i, n=int(b.sum()), n_err=n1, n_correct=n0,
                         auroc=a, u_std=float(np.std(u[b]))))
        if a is not None:
            w = n1 * n0
            asum += a * w
            wsum += w
    # 第二层诊断（错误样本内 FCE vs RCE），仅作对照，不进表 2/14
    fce_strat, fce_rows = stratified_auroc(
        D["u"][D["err"]], D["fce"][D["err"]], D["margin"][D["err"]], 5)
    return dict(
        n_frames=int(len(m)), n_err=int(err.sum()),
        auroc_err_weighted=float(asum / wsum) if wsum else None,
        rows=rows,
        fce_diagnostic=dict(auroc=float(fce_strat), rows=fce_rows),
        note="margin quintiles over ALL frames; target = err; u_std is the range-restriction check",
    )


def main():
    out = {}
    for tag, root in ROOTS.items():
        out[tag] = analyze(root)
        print("=== %s ===" % tag)
        for r in out[tag]["rows"]:
            print("  Q%d n=%5d err=%4d  AUROC(U,err)=%s  std(U)=%.4f"
                  % (r["bin"] + 1, r["n"], r["n_err"], r["auroc"], r["u_std"]))
        print("  weighted AUROC(U,err) = %.4f" % out[tag]["auroc_err_weighted"])
        print("  FCE diagnostic (separate layer) = %.4f" % out[tag]["fce_diagnostic"]["auroc"])
    p = "results/summary_within_bin_err.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("[saved]", p)


if __name__ == "__main__":
    main()

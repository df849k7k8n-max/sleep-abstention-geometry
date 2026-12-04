# -*- coding: utf-8 -*-
"""HMC 外部复现：表 2 级别精简分析。

只报论文表 2 的四项（不跑全套七条路径）：
  1. AUROC(margin, err) 与 AUROC(U, err)
  2. 联合增量 Δ=A(margin+U)−A(margin) 与被试簇自助 95% CI
  3. 错误样本内按 margin 五分位的桶内 AUROC(U, err 或 FCE)
  4. 逐被试 A(U) vs A(margin) 胜负与符号检验

复用 loso_analyze.py 的 load_loso / summarize / bootstrap_delta，
以保证与主数据集口径逐字一致。

用法：
  PYTHONPATH= python src/hmc_table2.py --root results/hmc/main --out results/summary_hmc_table2.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso_analyze import (auroc, load_loso, summarize, bootstrap_delta,  # noqa: E402
                          combined_auroc, stratified_auroc)


def sign_p(n_pos, n):
    """双侧符号检验（二项分布，正态近似）。"""
    from scipy.stats import binomtest
    return float(binomtest(n_pos, n, 0.5, alternative="two-sided").pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/hmc/main")
    ap.add_argument("--out", default="results/summary_hmc_table2.json")
    args = ap.parse_args()

    D = load_loso(args.root)
    S = summarize(D)
    B = bootstrap_delta(D)

    # --- 表 2 主表（复现主数据集的口径）---
    tab2 = {
        "n_frames": int(len(D["y"])),
        "n_subjects": int(len(np.unique(D["subj"]))),
        "n_errors": int(D["err"].sum()),
        "acc": S["acc"], "ba": S["ba"],
        "a_margin_err": S["a_margin_err"],
        "a_u_err": S["a_u_err"],
        "a_comb_err": S["a_comb_err"],
        "a_sw_err": S.get("a_sw_err"),
        "a_comb_sw_err": S.get("a_comb_sw_err"),
    }
    if B:
        for k in ("a_margin", "a_u", "d_comb_u"):
            tab2["boot_" + k] = B[k]

    # --- 桶内：错误样本内按 margin 五分位，AUROC(U, FCE) ---
    err = D["err"]
    strat_auc_all, strat_rows = stratified_auroc(
        D["u"][err], D["fce"][err], D["margin"][err], 5)
    # 桶内 u_std（range restriction 检查）
    u_std_by_bin = []
    q = np.quantile(D["margin"][err], np.linspace(0, 1, 6))
    q[0], q[-1] = -np.inf, np.inf
    for i in range(5):
        m = (D["margin"][err] >= q[i]) & (D["margin"][err] < q[i + 1])
        u_std_by_bin.append(float(np.std(D["u"][err][m])) if m.sum() > 5 else None)

    # --- 逐被试 ---
    per = S["per_subject"]
    du = np.array([r["a_u"] - r["a_margin"] for r in per])
    n_pos = int((du > 0).sum())
    per_subj_summary = dict(
        n=len(per),
        n_u_gt_margin=n_pos,
        p_sign=sign_p(n_pos, len(per)),
        median_du=float(np.median(du)),
        median_margin=float(np.median([r["a_margin"] for r in per])),
        du_per_subject=[dict(subj=r["subj"], a_margin=r["a_margin"], a_u=r["a_u"],
                             delta=float(r["a_u"] - r["a_margin"])) for r in per],
    )

    out = dict(tab2=tab2,
               strat=dict(auroc=None if np.isnan(strat_auc_all) else float(strat_auc_all),
                          rows=strat_rows, u_std_by_bin=u_std_by_bin),
               per_subject=per_subj_summary,
               note="HMC external replication, table-2 level; same SmallEEGNet, "
                    "LOSO 8 folds x 5 seeds; U=cross-seed std; CI=subject-cluster bootstrap")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1,
                  default=lambda o: float(o) if isinstance(o, np.floating) else int(o))

    print("=== HMC Table-2 level replication ===")
    print("n=%d frames, %d subjects, %d errors, acc=%.3f BA=%.3f" %
          (tab2["n_frames"], tab2["n_subjects"], tab2["n_errors"], tab2["acc"], tab2["ba"]))
    print("A(margin)=%.3f  A(U)=%.3f  A(comb)=%s" %
          (tab2["a_margin_err"], tab2["a_u_err"], tab2["a_comb_err"]))
    if B:
        print("Δ(margin+U)=%+.4f  CI[%+.4f,%+.4f]  p_pos=%.3f" %
              (B["d_comb_u"]["mean"], B["d_comb_u"]["lo"], B["d_comb_u"]["hi"],
               B["d_comb_u"]["p_pos"]))
    print("strat U|margin (err):", out["strat"]["auroc"],
          " u_std:", [round(v, 4) if v else None for v in u_std_by_bin])
    print("per-subj: U>margin %d/%d  median Δ=%+.3f  sign p=%.3g" %
          (n_pos, len(per), np.median(du), sign_p(n_pos, len(per))))
    print("[saved]", args.out)


if __name__ == "__main__":
    main()

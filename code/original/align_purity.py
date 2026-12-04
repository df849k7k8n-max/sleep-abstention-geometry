# -*- coding: utf-8 -*-
"""检验复合诊断量 P*A：纯度 × 单中心最近邻与 CNN 判决的一致率。

P1 请求：若"处方由纯度决定"在 HMC 上断裂，试引入 P 与单中心判决质量的
复合量，看它能否跨集稳定预测 ΔBA 的符号。本脚本只做检验，不预设成功。

用法：PYTHONPATH= python src/align_purity.py
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso_analyze import load_loso  # noqa: E402

NAMES = ["W", "N1", "N2", "N3", "REM"]


def agreement(root):
    """逐类：A_true = 真类 c 样本中最近中心判决==CNN 的比例。"""
    folds = sorted(d for d in os.listdir(root) if d.startswith("fold"))
    agree = np.zeros(5)
    n = np.zeros(5)
    all_agree, all_n = 0, 0
    for fd in folds:
        p = os.path.join(root, fd, "run_seed0.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        E, y = d["test_emb"].astype(float), d["test_y"].astype(int)
        mu = d["train_class_mean"].astype(float)
        pred = d["test_probs"].argmax(1)
        near = np.linalg.norm(E[:, None, :] - mu[None, :, :], axis=2).argmin(1)
        ok = near == pred
        for c in range(5):
            m = y == c
            agree[c] += int((ok & m).sum())
            n[c] += int(m.sum())
        all_agree += int(ok.sum())
        all_n += len(y)
    return dict(A_true=(agree / np.maximum(n, 1)).tolist(),
                A_global=all_agree / all_n, n=n.tolist())


def main():
    P = {
        "sleep_edf": dict(zip(NAMES, [0.643, 0.294, 0.839, 1.000, 0.758])),
        "hmc": dict(zip(NAMES, [0.810, 0.208, 0.586, 0.611, 0.596])),
    }
    DBA = {
        "sleep_edf": dict(zip(NAMES, [-0.0080, 0.0038, -0.0761, 0.0180, -0.0112])),
        "hmc": dict(zip(NAMES, [0.017489, -0.014247, 0.012976, 0.016567, 0.003196])),
    }
    R = {
        "sleep_edf": dict(zip(NAMES, [0.506, 0.426, 0.856, 0.597, 0.930])),
        "hmc": dict(zip(NAMES, [0.631, 0.402, 0.416, 0.572, 0.498])),
    }
    roots = {"sleep_edf": "results/loso/main", "hmc": "results/hmc/main"}
    out = {}
    for tag, root in roots.items():
        ag = agreement(root)
        A = dict(zip(NAMES, ag["A_true"]))
        rows = []
        for c in NAMES:
            p, a, r, d = P[tag][c], A[c], R[tag][c], DBA[tag][c]
            rows.append(dict(cls=c, P=p, A=a, R=r, dBA=d,
                             P_times_A=p * a, P_times_headroom=p * (1 - r),
                             P_plus_R_minus_1=p + r - 1))
        out[tag] = dict(A_global=ag["A_global"], rows=rows)
        print("=== %s (A_global=%.3f) ===" % (tag, ag["A_global"]))
        for r in rows:
            print("  %-4s P=%.3f A=%.3f R=%.3f dBA=%+.4f  P*A=%.3f" %
                  (r["cls"], r["P"], r["A"], r["R"], r["dBA"], r["P_times_A"]))
        for k in ("P", "A", "P_times_A", "P_times_headroom", "P_plus_R_minus_1"):
            x = [r[k] for r in rows]
            y = [r["dBA"] for r in rows]
            print("  rho(%s, dBA) = %+.3f (p=%.3f)" %
                  (k, spearmanr(x, y).statistic, spearmanr(x, y).pvalue))
    json.dump(out, open("results/summary_align_purity.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[saved] results/summary_align_purity.json")


if __name__ == "__main__":
    main()

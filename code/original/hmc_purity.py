# -*- coding: utf-8 -*-
"""HMC 第二数据集：中心纯度 P 诊断（单中心 -> GMM2，口径与主集 §14.11 一致）。

唯一变量仍是「每类代表集合」，距离口径保持原 128 维欧氏，未白化/未标准化/未降维：
    d_c(x) = min_k ||x - m_{c,k}||
固定 CNN 预测算 FCE；argmin_c d 只用于端到端 P/R/BA。

诊断量（与主集表 12 逐字同定义）：
    P = base 单中心最近邻判决中类 c 的 precision（"中心有多纯"）
    R = base 单中心最近邻判决中类 c 的 recall
    ΔP / ΔR / ΔBA = only{c}2 − base
零结构对照 shuf{c}2：同类训练样本纯随机均分两组取均值；与 GMM 的差额才是结构净贡献。

数据源 results/hmc/main_emb（15 人 LOSO，5 折 × 3 人 test，5 seed，20 epoch，
train_loso.py --save-train-emb 保存 train_emb）。主集 §14.11 是 8:1:1 单划分 5 seed；
这里是 LOSO 全被试覆盖，样本更大但训练折不同，不能直接把两组数值并列当作同一实验。

用法：
  PYTHONPATH= python src/hmc_purity.py --root results/hmc/main_emb \
      --out results/summary_hmc_purity.json
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr
from sklearn.mixture import GaussianMixture

NAMES = ["W", "N1", "N2", "N3", "REM"]


def min_dists(X, reps):
    out = np.empty((len(X), len(reps)), np.float64)
    for c, M in enumerate(reps):
        out[:, c] = np.linalg.norm(X[:, None, :] - M[None, :, :], axis=2).min(1)
    return out


def gmm_reps(Xc, seed):
    gm = GaussianMixture(n_components=2, covariance_type="diag", reg_covar=1e-4,
                         n_init=3, max_iter=300, random_state=seed).fit(Xc)
    return gm.means_.astype(np.float64)


def shuf_reps(Xc, rng):
    idx = rng.permutation(len(Xc))
    parts = np.array_split(idx, 2)
    return np.stack([Xc[p].mean(0) for p in parts]).astype(np.float64)


def prba(y, pred):
    """每类 precision / recall 与 acc / BA（缺失类跳过 BA）。"""
    acc = float((y == pred).mean())
    rs, ps = [], []
    pr = []
    for c in range(5):
        tp = int(((pred == c) & (y == c)).sum())
        npred = int((pred == c).sum())
        ntrue = int((y == c).sum())
        p = tp / npred if npred else np.nan
        r = tp / ntrue if ntrue else np.nan
        pr.append(dict(cls=NAMES[c], n=ntrue, n_pred=npred, precision=p, recall=r))
        if ntrue:
            rs.append(r)
        if npred:
            ps.append(p)
    ba = float(np.nanmean(rs)) if rs else np.nan
    return dict(acc=acc, ba=ba, pr=pr, mean_precision=float(np.nanmean(ps)))


def one_fold_seed(d, seed, r_shuf=10):
    Xtr = d["train_emb"].astype(np.float64)
    ytr = d["train_y"].astype(int)
    Xte = d["test_emb"].astype(np.float64)
    yte = d["test_y"].astype(int)
    subj = d["test_subj"]
    prb = d["test_probs"].astype(np.float64)
    prb = prb / prb.sum(1, keepdims=True)
    pred_cnn = prb.argmax(1)

    mu1 = np.stack([Xtr[ytr == c].mean(0) for c in range(5)])
    reps_base = [mu1[c][None, :] for c in range(5)]
    D0 = min_dists(Xte, reps_base)
    base_pred = D0.argmin(1)
    base = prba(yte, base_pred)
    base["fce_frac"] = float(((D0[np.arange(len(yte)), yte] <
                               D0[np.arange(len(yte)), pred_cnn]) & (pred_cnn != yte)).sum()
                             / max(int((pred_cnn != yte).sum()), 1))

    gmm_all = [gmm_reps(Xtr[ytr == c], seed) for c in range(5)]
    rows = []
    rng = np.random.default_rng(7000 + seed)
    for c in range(5):
        reps = [mu1[k][None, :] for k in range(5)]
        reps[c] = gmm_all[c]
        Dg = min_dists(Xte, reps)
        g = prba(yte, Dg.argmin(1))

        shuf_ba, shuf_dp, shuf_dr = [], [], []
        for _ in range(r_shuf):
            reps_s = [mu1[k][None, :] for k in range(5)]
            reps_s[c] = shuf_reps(Xtr[ytr == c], rng)
            s = prba(yte, min_dists(Xte, reps_s).argmin(1))
            shuf_ba.append(s["ba"])
            shuf_dp.append(s["pr"][c]["precision"] - base["pr"][c]["precision"])
            shuf_dr.append(s["pr"][c]["recall"] - base["pr"][c]["recall"])

        row = dict(
            cls=NAMES[c], n_true=base["pr"][c]["n"],
            P=base["pr"][c]["precision"], R=base["pr"][c]["recall"],
            dP=g["pr"][c]["precision"] - base["pr"][c]["precision"],
            dR=g["pr"][c]["recall"] - base["pr"][c]["recall"],
            dBA=g["ba"] - base["ba"],
            dAcc=g["acc"] - base["acc"],
            shuf_dBA=float(np.mean(shuf_ba) - base["ba"]),
            shuf_dP=float(np.mean(shuf_dp)), shuf_dR=float(np.mean(shuf_dr)),
        )
        rows.append(row)

    # 逐被试：只对当前 fold 的 test 被试单独算 P/ΔBA（中文报告用）
    per_subj = []
    for s in sorted(set(subj.tolist())):
        m = subj == s
        base_s = prba(yte[m], base_pred[m])
        for c in range(5):
            reps = [mu1[k][None, :] for k in range(5)]
            reps[c] = gmm_all[c]
            g_s = prba(yte[m], min_dists(Xte[m], reps).argmin(1))
            per_subj.append(dict(subj=str(s), cls=NAMES[c],
                                 P=base_s["pr"][c]["precision"],
                                 n_true=base_s["pr"][c]["n"],
                                 dBA=g_s["ba"] - base_s["ba"]))
    return dict(base=base, rows=rows, per_subj=per_subj)


def agg(rows, key):
    v = np.array([r[key] for r in rows if r[key] is not None and np.isfinite(r[key])])
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                n=int(len(v)), n_pos=int((v > 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/hmc/main_emb")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--r-shuf", type=int, default=10)
    ap.add_argument("--out", default="results/summary_hmc_purity.json")
    args = ap.parse_args()

    folds = sorted(f for f in os.listdir(args.root) if f.startswith("fold"))
    all_rows, all_subj, base_rows = [], [], []
    for fd in folds:
        rows_fd = []
        for sd in args.seeds:
            p = os.path.join(args.root, fd, "run_seed%d.npz" % sd)
            if not os.path.exists(p):
                continue
            d = np.load(p, allow_pickle=True)
            r = one_fold_seed(d, sd, r_shuf=args.r_shuf)
            for row in r["rows"]:
                row.update(fold=int(fd[4:]), seed=sd)
                rows_fd.append(row)
            all_subj += r["per_subj"]
            base_rows.append(dict(fold=int(fd[4:]), seed=sd, **{
                k: r["base"][k] for k in ("acc", "ba", "fce_frac")}))
        if rows_fd:
            m = np.mean([x["dBA"] for x in rows_fd])
            print("fold %s: %d rows, mean dBA(only2) = %+.4f" % (fd, len(rows_fd), m),
                  flush=True)
        all_rows += rows_fd

    per_class = {}
    for c in NAMES:
        rs = [r for r in all_rows if r["cls"] == c]
        per_class[c] = dict(
            P=agg(rs, "P"), R=agg(rs, "R"),
            dP=agg(rs, "dP"), dR=agg(rs, "dR"),
            dBA=agg(rs, "dBA"), dAcc=agg(rs, "dAcc"),
            shuf_dBA=agg(rs, "shuf_dBA"), shuf_dR=agg(rs, "shuf_dR"),
            net_dBA=float(agg(rs, "dBA")["mean"] - agg(rs, "shuf_dBA")["mean"]),
        )

    Pm = np.array([per_class[c]["P"]["mean"] for c in NAMES])
    dB = np.array([per_class[c]["dBA"]["mean"] for c in NAMES])
    dRm = np.array([per_class[c]["dR"]["mean"] for c in NAMES])
    dPm = np.array([per_class[c]["dP"]["mean"] for c in NAMES])
    rho_p = spearmanr(Pm, dB)
    rho_r = spearmanr(dRm - dPm, dB)

    # 逐被试聚合（每被试每类一个点）
    subj_agg = {}
    for c in NAMES:
        rs = [r for r in all_subj if r["cls"] == c]
        if not rs:
            continue
        subj_agg[c] = dict(P=agg(rs, "P"), dBA=agg(rs, "dBA"),
                           n_pos=agg(rs, "dBA")["n_pos"])
        # 仅保留 n_true>=15 的被试类单元，避免小样本噪声
        valid = [r for r in rs if r["n_true"] >= 15]
        if len(valid) >= 4:
            subj_agg[c]["valid_n"] = len(valid)

    out = dict(
        config=dict(root=args.root, seeds=args.seeds, folds=folds,
                    epochs=20, n_shuf=args.r_shuf,
                    distance="128-d Euclidean, unchanged; only reps change",
                    note="HMC LOSO 5 folds x 3 test subjects; main-set §14.11 "
                         "was 8:1:1 single split, not directly comparable"),
        base=dict(acc=float(np.mean([r["acc"] for r in base_rows])),
                  ba=float(np.mean([r["ba"] for r in base_rows])),
                  fce_frac=float(np.mean([r["fce_frac"] for r in base_rows]))),
        n_units=len(all_rows),
        per_class=per_class,
        all_rows=all_rows,
        cross_class=dict(rho_P_dBA=float(rho_p.statistic), p_P_dBA=float(rho_p.pvalue),
                         rho_dRdP_dBA=float(rho_r.statistic),
                         p_dRdP_dBA=float(rho_r.pvalue),
                         note="n=5 classes; rho across classes is descriptive only"),
        per_subject=dict(classes=subj_agg, n_units=len(all_subj)),
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1,
                  default=lambda o: float(o) if isinstance(o, np.floating) else int(o))

    print("\n=== HMC purity diagnostic (LOSO 15 subjects) ===")
    print("base acc=%.4f BA=%.4f FCE=%.3f  units=%d"
          % (out["base"]["acc"], out["base"]["ba"], out["base"]["fce_frac"], len(all_rows)))
    print("%-4s %8s %8s %9s %9s %9s %9s %8s"
          % ("cls", "P", "R", "dR", "dP", "dBA", "shufBA", "n+"))
    for c in NAMES:
        r = per_class[c]
        print("%-4s %8.3f %8.3f %+9.3f %+9.3f %+9.4f %+9.4f %2d/%d"
              % (c, r["P"]["mean"], r["R"]["mean"], r["dR"]["mean"],
                 r["dP"]["mean"], r["dBA"]["mean"], r["shuf_dBA"]["mean"],
                 r["dBA"]["n_pos"], r["dBA"]["n"]))
    print("Spearman rho(P,dBA)=%+.3f (p=%.3f); rho(dR-dP,dBA)=%+.3f"
          % (rho_p.statistic, rho_p.pvalue, rho_r.statistic))
    print("[saved]", args.out)


if __name__ == "__main__":
    main()

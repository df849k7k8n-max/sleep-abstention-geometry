# -*- coding: utf-8 -*-
"""U 定义稳健性：六种不确定性代理在同一套表 2 判据下并排。

动机
----
主表只报了一种 U（5 种子集成 std）。审稿人最直接的反驳是"结论只对你那个
U 定义成立"。本脚本在不重训的前提下，用折级 npz 里已有的量构造六种常用
代理，逐个跑同一套判据：

    1. ens_std        跨种子预测类概率的 sd（= 表 2 的 U，作为基准自检）
    2. mc_std         MC dropout（T=20）预测类概率的 sd
    3. entropy        MC 平均预测分布的熵
    4. bald           互信息 = H(mean) − mean(H)
    5. one_minus_maxp 1 − 最大预测概率
    6. mahalanobis    到最近类中心的共享协方差马氏距离

每个代理报四个量，与表 2 / 表 3 同口径：
    A(U, err)              全局错误判别力
    rho(U, margin)         Spearman 秩相关（是否只是 margin 的重述）
    A(margin+U) − A(margin)  5 折 CV logistic 的联合增量
    95% CI                 被试簇自助（1000 次，重采样 20 名被试）
    A_strat(U, err)        全样本 margin 五分位内加权 AUROC（n1*n0 权重）

注意：温度标定不列入。温度是 logits 的单调缩放，对任何单特征的 AUROC 无
影响，列进去只会制造"我们试过"的假象。

用法：
    PYTHONPATH= python src/u_definitions.py
    PYTHONPATH= python src/u_definitions.py --root results/loso/main --n-boot 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso_analyze import (  # noqa: E402
    auroc,
    combined_auroc,
    load_loso,
    stratified_auroc,
)

N_BIN = 5


def cluster_boot_delta(margin, u, err, subj, oof, n_boot=1000, seed=0):
    """Δ = A(联合 OOF) − A(margin) 的被试簇自助 CI。权重在 boot 外拟合。"""
    a_m = auroc(-margin, err)
    subs = np.unique(subj)
    idx_by = {s: np.where(subj == s)[0] for s in subs}
    rng = np.random.RandomState(seed)
    rec = []
    for _ in range(n_boot):
        pick = rng.choice(subs, len(subs), replace=True)
        idx = np.concatenate([idx_by[s] for s in pick])
        e = err[idx]
        if e.sum() < 10 or (~e).sum() < 10:
            continue
        rec.append(auroc(oof[idx], e) - auroc(-margin[idx], e))
    if not rec:
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(rec, [2.5, 97.5])
    return float(np.mean(np.asarray(rec) > 0)), float(lo), float(hi)


def spearman(a, b):
    from scipy.stats import spearmanr

    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 10:
        return np.nan
    return float(spearmanr(a[keep], b[keep]).correlation)


def load_extra(root, D):
    """按 load_loso 完全相同的遍历顺序，补 mc_probs / 类均值 / 协方差逆。

    顺序错就会把 A 被试的帧贴到 B 被试名下，因此这里返回自检量。
    """
    seeds = D["seeds"]
    sizes, subj_fold = D["sizes"], D["subj_fold"]
    subs = sorted(sizes)
    off = {s: int(v) for s, v in zip(subs, np.cumsum([0] + [sizes[s] for s in subs]))}
    n_all = int(sum(sizes.values()))

    mc = None
    emb_out = None
    mu_by_fold, cov_by_fold = {}, {}
    filled = np.zeros(n_all, bool)

    for fd in sorted(d for d in os.listdir(root) if d.startswith("fold")):
        k = int(fd[4:])
        ps = [os.path.join(root, fd, "run_seed%d.npz" % s) for s in seeds]
        if not all(os.path.exists(p) for p in ps):
            continue
        ds = [np.load(p, allow_pickle=True) for p in ps]
        s_arr = np.array([str(v) for v in ds[0]["test_subj"]])
        mc0 = ds[0]["test_mc_probs"]  # (T, n_test, C)
        if mc is None:
            mc = np.zeros((n_all, mc0.shape[0], mc0.shape[2]), np.float32)
            emb_out = np.zeros((n_all, ds[0]["test_emb"].shape[1]), np.float32)
        mu_by_fold[k] = ds[0]["train_class_mean"].astype(np.float32)
        cov_by_fold[k] = ds[0]["train_class_cov_inv"].astype(np.float32)
        for s in np.unique(s_arr):
            m = s_arr == s
            sl = slice(off[s], off[s] + int(m.sum()))
            mc[sl] = mc0[:, m, :].transpose(1, 0, 2)
            emb_out[sl] = ds[0]["test_emb"][m]
            filled[sl] = True

    keep = filled
    return mc[keep], emb_out[keep], mu_by_fold, cov_by_fold, int(keep.sum()), n_all


def build_scores(D, mc, mu_by_fold, cov_by_fold):
    """构造六种 U。返回 dict: name -> (score, 说明)。"""
    P, y, pred, emb, fold = D["P"], D["y"], D["pred"], D["emb"], D["fold"]
    n = len(y)
    idx = np.arange(n)

    pbar_mc = mc.mean(1)                       # MC 平均预测分布
    eps = 1e-12

    def entropy(p):
        """Last axis is the class axis; works for (n,C) and (n,T,C)."""
        q = np.clip(p, eps, 1.0)
        return -(q * np.log(q)).sum(-1)

    ens_std = D["u"].astype(np.float32)        # 基准，复用主表口径
    mc_std = mc[idx, :, pred].std(1)
    ent = entropy(pbar_mc)
    bald = ent - entropy(mc).mean(1)   # mean over the T axis
    one_minus_maxp = 1.0 - pbar_mc.max(1)

    # 马氏：共享协方差、到最近类中心的距离，逐折用该折训练集估的矩阵
    maha = np.full(n, np.nan, np.float32)
    for k in np.unique(fold):
        m = fold == k
        if k not in mu_by_fold:
            continue
        mu, S = mu_by_fold[k], cov_by_fold[k]
        Z = emb[m][:, None, :] - mu[None, :, :]          # (n, C, d)
        d2 = np.einsum("ncd,de,nce->nc", Z, S, Z, optimize=True)
        maha[m] = np.sqrt(np.maximum(d2.min(1), 0))

    return {
        "ens_std": (ens_std, "cross-seed sd of predicted-class probability"),
        "mc_std": (mc_std, "MC-dropout sd (T=20) of predicted-class probability"),
        "entropy": (ent, "entropy of MC-mean predictive distribution"),
        "bald": (bald, "mutual information, H(mean) - mean H"),
        "one_minus_maxp": (one_minus_maxp, "1 - max predictive probability"),
        "mahalanobis": (maha, "distance to nearest class centroid, shared covariance"),
    }


def evaluate(D, scores, n_boot):
    err, margin, subj = D["err"], D["margin"], D["subj"]
    rows = []
    for name, (u, desc) in scores.items():
        ok = np.isfinite(u)
        if ok.sum() < len(u):
            print(f"[warn] {name}: {len(u)-ok.sum()} frames non-finite, dropped")
        a_u = auroc(u[ok], err[ok])
        rho = spearman(u, margin)
        a_joint, _, oof = combined_auroc(margin, u, err)
        delta = np.nan if oof is None else a_joint - auroc(-margin, err)
        if oof is None:
            p_pos = lo = hi = np.nan
        else:
            p_pos, lo, hi = cluster_boot_delta(margin, u, err, subj, oof, n_boot=n_boot)
        a_strat, bins = stratified_auroc(u, err, margin, N_BIN)
        rows.append(
            dict(
                name=name,
                description=desc,
                auroc_err=None if np.isnan(a_u) else float(a_u),
                spearman_with_margin=None if np.isnan(rho) else float(rho),
                a_joint=None if a_joint is None or np.isnan(a_joint) else float(a_joint),
                delta=None if delta is None or np.isnan(delta) else float(delta),
                delta_ci=[None, None] if np.isnan(lo) else [float(lo), float(hi)],
                p_boot_positive=None if np.isnan(p_pos) else float(p_pos),
                auroc_err_within_margin_bins=None if np.isnan(a_strat) else float(a_strat),
                bins=bins,
            )
        )
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="six uncertainty proxies under one yardstick")
    ap.add_argument("--root", default="results/loso/main")
    ap.add_argument("--out", default="results/summary_u_definitions.json")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)

    D = load_loso(args.root)
    print(f"frames {len(D['y'])}, subjects {len(np.unique(D['subj']))}, errors {int(D['err'].sum())}")

    mc, emb_chk, mu_by_fold, cov_by_fold, n_keep, n_all = load_extra(args.root, D)
    if n_keep != n_all:
        print(f"[warn] alignment: kept {n_keep} of {n_all} frames")
    if len(mc) != len(D["y"]):
        raise SystemExit(
            f"alignment failed: mc has {len(mc)} frames, D has {len(D['y'])}"
        )

    # 自检 1：重算集成 std 必须与主表逐位一致
    recon = D["P"][np.arange(len(D["y"]))[:, None], np.arange(len(D["seeds"]))[None, :],
                   D["pred"][:, None]].std(1)
    print(f"self-check ens_std max|diff| = {np.abs(recon - D['u']).max():.3e}")

    # 自检 2：逐位比对 embedding。这是确定性检查——顺序一旦错位，
    # 4 位小数的浮点不会撒谎（MC 平均与 eval 前向本就不等，不能当判据）。
    emb_diff = float(np.abs(emb_chk - D["emb"]).max())
    print(f"self-check embedding max|diff| = {emb_diff:.3e}")
    if emb_diff > 1e-5:
        raise SystemExit("alignment failed: reconstructed embeddings disagree with load_loso")

    # 自检 3：MC 平均的 argmax 与集成预测的一致率（错位会塌到 ~20%）
    agree = float((mc.mean(1).argmax(1) == D["pred"]).mean())
    print(f"self-check mc-argmax agreement with ensemble pred = {agree:.3f}")
    if agree < 0.6:
        raise SystemExit("alignment suspect: MC argmax far from ensemble prediction")

    scores = build_scores(D, mc, mu_by_fold, cov_by_fold)
    rows = evaluate(D, scores, args.n_boot)

    out = dict(
        root=args.root,
        n_frames=int(len(D["y"])),
        n_subjects=int(len(np.unique(D["subj"]))),
        n_errors=int(D["err"].sum()),
        a_margin_err=float(auroc(-D["margin"], D["err"])),
        n_boot=int(args.n_boot),
        note="temperature scaling is monotone and cannot change any AUROC; it is not a separate proxy",
        proxies=rows,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    hdr = f"{'proxy':<16}{'A(U,err)':>10}{'rho(m)':>9}{'dJoint':>9}{'95% CI':>18}{'A_strat':>9}"
    print("\n" + hdr)
    print("-" * len(hdr))
    print(f"{'margin':<16}{out['a_margin_err']:>10.3f}{'—':>9}{'—':>9}{'—':>18}{'—':>9}")
    for r in rows:
        ci = "—" if r["delta_ci"][0] is None else f"[{r['delta_ci'][0]:+.3f},{r['delta_ci'][1]:+.3f}]"
        print(
            f"{r['name']:<16}{r['auroc_err']:>10.3f}{r['spearman_with_margin']:>9.3f}"
            f"{r['delta']:>+9.3f}{ci:>18}"
            f"{(r['auroc_err_within_margin_bins'] if r['auroc_err_within_margin_bins'] else float('nan')):>9.3f}"
        )
    print("\nsaved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

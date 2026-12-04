"""错误靶向子空间（全局版）——FCE/RCE 不再绑定单一混淆对。

定义（用户口径，与具体混淆对无关）
--------------------------------
对任意 (真类 y, 预测类 p̂)，y != p̂：

  FCE（强制误判）：d(x, C_y) < d(x, C_p̂)   —— 特征更近真类，却被判到远处的类
  RCE（合理误判）：d(x, C_p̂) < d(x, C_y)   —— 特征已偏向错类
  参照 Correct   ：y == p̂

三个集合都跨全部 15 个混淆对汇总，类中心 C_c 用「真类=预测类=c」的判对样本估计。

三个必须控的混杂（否则选出来的东西没意义）
------------------------------------------
1. **类构成**。FCE 与 RCE 的真类分布天然不同（test：FCE 里 N2/N3/REM 占 82%，
   RCE 里 W/N1 占 39%），直接跟全量 Correct 比均值差，选出来的是「哪类样本多」。
   对策：主口径用 (真类 × 被试) 单元内标准化——每个样本减去自己单元的判对均值、
   除以单元内判对 sd，再比 FCE / RCE / Correct 的位移。
2. **度量**。200 维欧氏比值的分母随类的离散度变化（N2 判对 717 帧，N3 只有 210），
   同一个 ratio 在两类里含义不同。对策：另算「类内尺度归一」距离
   d'_c(x)=d(x,C_c)/median_i∈correct(c) d(x_i,C_c)，看两种口径下 FCE/RCE 划分的一致率。
3. **被试**。跨被试的基线偏移会被当成「错误靶向」。单元内标准化已含被试，另做
   跨被试选维/评估。

为什么评估必须看 U 而不是马氏
------------------------------
FCE 的定义本身就是「离真类中心的距离」，而选维目标是「FCE 相对 Correct 在哪一维偏移」。
用马氏距离去评估这套子空间是**同义反复**，涨了也不能算证据。
真正干净的检验是 U（跨 bootstrap 头的预测 std）与 dp（输入扰动敏感度）——
它们不知道类中心在哪。所以本节把 A(maha) 只作对照，判据看 A(U)。

评估纪律
--------
选维一律在 train 的 5 折 OOF 预测上做，test 只评估；另跑 in-sample 版作选择偏差上界；
随机 K 维作零假设（BA 匹配后比较）；FCE/RCE 标签内置换作置换零分布。
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import auroc, spearman  # noqa: E402
from err_subspace import (bal_acc, center_by_subject, evaluate, fit_cov,  # noqa: E402
                          heads, load_all, maha_axis, oof_probs, pick_C,
                          strat_boot, whiten)

NAMES = ["W", "N1", "N2", "N3", "REM"]
C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


# ---------------------------------------------------------------- 全局分组
def class_centers(X, y, pred, min_n=20):
    """类中心只用判对样本（与 §7 一致，避免错误样本把中心拉偏）。"""
    out = {}
    for c in range(5):
        m = (y == c) & (pred == c)
        if m.sum() >= min_n:
            out[c] = X[m].mean(0)
    return out


def global_groups(X, y, pred, cents, scale=None):
    """全局 FCE / RCE / Correct。scale[c] 可给出类内尺度（长度归一化用）。"""
    cls = sorted(cents)
    col = {c: j for j, c in enumerate(cls)}
    C = np.stack([cents[c] for c in cls])
    D = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
    idx_t = np.array([col[c] for c in y])
    idx_p = np.array([col[c] for c in pred])
    d_true = D[np.arange(len(y)), idx_t]
    d_pred = D[np.arange(len(y)), idx_p]
    if scale is not None:
        s = np.array([scale.get(c, 1.0) for c in cls])
        d_true, d_pred = d_true / s[idx_t], d_pred / s[idx_p]
    err = pred != y
    return dict(
        correct=~err,
        err=err,
        fce=err & (d_true < d_pred),
        rce=err & (d_pred < d_true),
        d_true=d_true, d_pred=d_pred,
        ratio=d_pred / np.maximum(d_true, 1e-9),
        cls=cls)


def class_scale(X, y, pred, cents):
    """每个类的典型半径：correct 样本到本类中心距离的中位数。"""
    s = {}
    for c, mu in cents.items():
        m = (y == c) & (pred == c)
        s[c] = float(np.median(np.linalg.norm(X[m] - mu, axis=1))) + 1e-12
    return s


# ---------------------------------------------------------------- 单元内标准化
def cell_z(X, y, subj, ref, min_cell=40, floor=0.25):
    """(真类 × 被试) 单元内标准化：减本单元判对均值，除以本单元判对 sd。

    sd 下限取 floor × 全局判对 sd，防止个别近零方差维被放大成噪声。
    单元判对样本不足时退回到类级判对统计；类级也不足则该单元置零。
    """
    Z = np.zeros_like(X)
    pooled = X[ref].std(0) + 1e-12
    have = np.zeros(len(y), bool)
    for c in range(5):
        mc = (y == c)
        mr_c = mc & ref
        for s in np.unique(subj):
            m = mc & (subj == s)
            mr = m & ref
            if mr.sum() >= min_cell:
                mu, sd = X[mr].mean(0), np.maximum(X[mr].std(0), floor * pooled)
            elif mr_c.sum() >= min_cell:
                mu, sd = X[mr_c].mean(0), np.maximum(X[mr_c].std(0), floor * pooled)
            else:
                continue
            Z[m] = (X[m] - mu) / sd
            have[m] = True
    return Z, have


def split_half_stab(Z, grp, subj, n_split=20, seed=0):
    """在 grp 内按被试随机分半，两次估的均值位移是否同号同量级。"""
    rng = np.random.RandomState(seed)
    subs = np.array(sorted(set(subj[grp].tolist())))
    if len(subs) < 4:
        return np.ones(Z.shape[1]), np.zeros(Z.shape[1])
    ss, sm = [], []
    for _ in range(n_split):
        k = max(len(subs) // 2, 1)
        p = rng.choice(subs, k, replace=False)
        m1 = grp & np.isin(subj, p)
        m2 = grp & ~np.isin(subj, p)
        if m1.sum() < 20 or m2.sum() < 20:
            continue
        a, b = Z[m1].mean(0), Z[m2].mean(0)
        ss.append((np.sign(a) == np.sign(b)).astype(float))
        sm.append(np.minimum(np.abs(a), np.abs(b)) / np.maximum(np.abs(a), np.abs(b) + 1e-12))
    if not ss:
        return np.ones(Z.shape[1]), np.zeros(Z.shape[1])
    return np.mean(ss, 0), np.mean(sm, 0)


# ---------------------------------------------------------------- 评估
def eval_subspace(Xtr, ytr, Xva, yva, Xte, yte, idx, C=None, n_heads=5, seed=0,
                  membership=None):
    """在 idx 子空间里重训 5 个头并评估。membership 给出 FCE/RCE/Correct 掩码。"""
    idx = list(idx)
    P, C, vba = heads(Xtr[:, idx], ytr, Xva[:, idx], yva, Xte[:, idx],
                      C=C, pick=(C is None), n_heads=n_heads, seed=seed)
    cents, Ztew = maha_axis(Xte[:, idx], Xtr[:, idx], ytr)
    out, aux = evaluate(P, yte, cents, Ztew)
    out.update(K=len(idx), dims=idx, C=float(C) if C is not None else None,
               val_ba=float(vba))
    if membership is not None:
        u = aux["u"]
        for nm, pos, neg in (("fce_vs_correct", membership["fce"], membership["correct"]),
                             ("fce_vs_rce", membership["fce"], membership["rce"])):
            m = pos | neg
            if pos.sum() >= 15 and neg.sum() >= 30:
                out["auroc_u_" + nm] = float(auroc(u[m], pos[m].astype(int)))
                out["auroc_margin_" + nm] = float(auroc(-aux["margin"][m], pos[m].astype(int)))
                out["n_" + nm] = int(m.sum())
    return out, aux


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--feats", default="results/labram_feats.npz")
    ap.add_argument("--out", default="results/summary_err_global.json")
    ap.add_argument("--ks", default="3,5,8,10,20")
    ap.add_argument("--n-heads", type=int, default=5)
    ap.add_argument("--n-rand", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    F, y, subj, m_tr, m_va, m_te = load_all(args.res, args.feats)
    ks = [int(v) for v in args.ks.split(",")]
    sc = StandardScaler().fit(F[m_tr])
    Xtr, Xva, Xte = sc.transform(F[m_tr]), sc.transform(F[m_va]), sc.transform(F[m_te])
    ytr, yva, yte = y[m_tr], y[m_va], y[m_te]
    str_, sva, ste = subj[m_tr], subj[m_va], subj[m_te]
    print("[data] train/val/test = %d/%d/%d  dim=%d"
          % (m_tr.sum(), m_va.sum(), m_te.sum(), F.shape[1]))

    # ---- 全维基线
    P200, C200, vba200 = heads(Xtr, ytr, Xva, yva, Xte, n_heads=args.n_heads, seed=args.seed)
    base, aux200 = evaluate(P200, yte)
    pm200 = P200.mean(0)
    pred200 = pm200.argmax(1)
    s200 = np.sort(pm200, 1)
    m200 = s200[:, -1] - s200[:, -2]
    print("[200d] BA=%.3f A(U)=%.3f A(m)=%.3f d=%+.3f bins=%d/%d(z%d)"
          % (base["ba"], base["auroc_u"], base["auroc_margin"], base["delta"],
             base["n_bins_cross_0_5"], base["n_bins_reliable"], base["n_bins_cross_0_5_z"]))

    # ---- 全局分组（train 用 OOF，test 用集成预测）
    Poof = oof_probs(Xtr, ytr, C200, seed=args.seed)
    poof = Poof.argmax(1)
    ctr = class_centers(Xtr, ytr, poof)
    cte = class_centers(Xte, yte, pred200)
    Gtr = global_groups(Xtr, ytr, poof, ctr)
    Gte = global_groups(Xte, yte, pred200, cte)

    # 尺度归一版（口径敏感性）
    st_tr, st_te = class_scale(Xtr, ytr, poof, ctr), class_scale(Xte, yte, pred200, cte)
    Gtr_s = global_groups(Xtr, ytr, poof, ctr, scale=st_tr)
    Gte_s = global_groups(Xte, yte, pred200, cte, scale=st_te)
    agree = dict(
        train=float((Gtr["fce"] == Gtr_s["fce"]).mean()),
        test=float((Gte["fce"] == Gte_s["fce"]).mean()))
    # 只在错误样本上的一致率更有意义
    agree_err = dict(
        train=float((Gtr["fce"][Gtr["err"]] == Gtr_s["fce"][Gtr["err"]]).mean()),
        test=float((Gte["fce"][Gte["err"]] == Gte_s["fce"][Gte["err"]]).mean()))
    print("[group] train correct=%d err=%d fce=%d rce=%d | test correct=%d err=%d fce=%d rce=%d"
          % (Gtr["correct"].sum(), Gtr["err"].sum(), Gtr["fce"].sum(), Gtr["rce"].sum(),
             Gte["correct"].sum(), Gte["err"].sum(), Gte["fce"].sum(), Gte["rce"].sum()))
    print("[group] 尺度归一前后 FCE 判定一致率：全体 %.3f / %.3f，仅错误样本 %.3f / %.3f"
          % (agree["train"], agree["test"], agree_err["train"], agree_err["test"]))

    # 构成表
    def composition(y_, pred_, G):
        rows = []
        for a in range(5):
            for b in range(5):
                if a == b:
                    continue
                m = G["err"] & (y_ == a) & (pred_ == b)
                if m.sum() == 0:
                    continue
                rows.append(dict(true=NAMES[a], pred=NAMES[b], n=int(m.sum()),
                                 fce=int((m & G["fce"]).sum()),
                                 rce=int((m & G["rce"]).sum()),
                                 ratio_med=float(np.median(G["ratio"][m]))))
        rows.sort(key=lambda r: -r["n"])
        dist = {NAMES[c]: dict(fce=int((G["fce"] & (y_ == c)).sum()),
                               rce=int((G["rce"] & (y_ == c)).sum()),
                               correct=int((G["correct"] & (y_ == c)).sum()))
                for c in range(5)}
        return rows, dist

    comp_tr, dist_tr = composition(ytr, poof, Gtr)
    comp_te, dist_te = composition(yte, pred200, Gte)
    print("[comp] test 主要混淆对：" + "，".join(
        "%s→%s %d(F%d/R%d)" % (r["true"], r["pred"], r["n"], r["fce"], r["rce"])
        for r in comp_te[:6]))

    # ---- 逐维统计：naive（全体 Correct 作参照）vs cell（单元内标准化）
    Ztr, have_tr = cell_z(Xtr, ytr, str_, Gtr["correct"])
    print("[cell] 单元内标准化覆盖 %d/%d train 帧" % (have_tr.sum(), len(have_tr)))

    def naive_d(ref, grp):
        mu, sd = Xtr[ref].mean(0), Xtr[ref].std(0) + 1e-12
        return (Xtr[grp].mean(0) - mu) / sd

    d_naive_f = naive_d(Gtr["correct"], Gtr["fce"])
    d_naive_r = naive_d(Gtr["correct"], Gtr["rce"])
    d_cell_f = Ztr[Gtr["fce"]].mean(0)
    d_cell_r = Ztr[Gtr["rce"]].mean(0)

    ss_f, sm_f = split_half_stab(Ztr, Gtr["fce"], str_, seed=args.seed)
    ss_r, sm_r = split_half_stab(Ztr, Gtr["rce"], str_, seed=args.seed)
    stab_f, stab_r = ss_f * sm_f, ss_r * sm_r

    print("[dim] naive mean|d|  FCE=%.2f RCE=%.2f | cell mean|z| FCE=%.2f RCE=%.2f"
          % (np.mean(np.abs(d_naive_f)), np.mean(np.abs(d_naive_r)),
             np.mean(np.abs(d_cell_f)), np.mean(np.abs(d_cell_r))))
    print("[dim] 稳定性 FCE=%.2f RCE=%.2f" % (np.mean(stab_f), np.mean(stab_r)))

    # 三个候选打分
    S = {}
    S["fce"] = np.abs(d_cell_f) * stab_f
    S["contrast"] = np.abs(d_cell_f - d_cell_r) * np.minimum(stab_f, stab_r)
    S["both"] = np.minimum(np.abs(d_cell_f), np.abs(d_cell_r)) * np.minimum(stab_f, stab_r)
    # 对照：不区分 FCE/RCE，只用「全部错误 vs 判对」。若这一组与 fce 组表现相同，
    # 说明 FCE 定义没有超出「用错误标签选维」的额外信息。
    d_cell_e = Ztr[Gtr["err"]].mean(0)
    ss_e, sm_e = split_half_stab(Ztr, Gtr["err"], str_, seed=args.seed)
    stab_e = ss_e * sm_e
    S["allerr"] = np.abs(d_cell_e) * stab_e
    print("[dim] cell mean|z| 全错误=%.2f  稳定性=%.2f"
          % (np.mean(np.abs(d_cell_e)), np.mean(stab_e)))

    # margin 分层匹配：每个 margin 五分位内算 FCE-RCE 的位移差，按 FCE 样本数加权。
    # 若这一组也能带来增益，说明 FCE 的作用独立于「低 margin」；若塌掉，则增益是 margin 介导。
    mg_tr = Poof.max(1) - np.sort(Poof, 1)[:, -2]
    qe = np.quantile(mg_tr[Gtr["err"]], np.linspace(0, 1, 6))
    eb = np.clip(np.digitize(mg_tr, qe[1:-1]), 0, 4)
    d_mm = np.zeros(F.shape[1]); wsum = 0.0
    for b in range(5):
        mF = Gtr["fce"] & (eb == b)
        mR = Gtr["rce"] & (eb == b)
        if mF.sum() < 20 or mR.sum() < 20:
            continue
        d_mm += mF.sum() * (Ztr[mF].mean(0) - Ztr[mR].mean(0))
        wsum += mF.sum()
    d_mm = d_mm / max(wsum, 1)
    S["fce_mm"] = np.abs(d_mm) * stab_f
    # FCE 与 margin 的重叠度：AUROC(-margin, FCE) among errors
    from analyze import auroc as _au
    au_mg = float(_au(-mg_tr[Gtr["err"]], Gtr["fce"][Gtr["err"]].astype(int)))
    print("[dim] margin 匹配后 FCE-RCE 位移 mean|d|=%.3f；AUROC(-margin, FCE|err)=%.3f"
          % (np.mean(np.abs(d_mm)), au_mg))
    # 对照：全量 Fisher（多类）
    mu_all = Xtr.mean(0)
    num = sum((ytr == c).sum() * (Xtr[ytr == c].mean(0) - mu_all) ** 2 for c in range(5))
    den = sum(((Xtr[ytr == c] - Xtr[ytr == c].mean(0)) ** 2).sum(0) for c in range(5))
    S["fisher"] = num / (den + 1e-12)

    picks = {nm: {K: np.argsort(-v)[:K].tolist() for K in ks} for nm, v in S.items()}
    for nm in ("fce", "fce_mm", "allerr", "contrast"):
        print("[pick] %-8s Top-10 = %s" % (nm, picks[nm][10]))
    print("[pick] fce ∩ fisher(K=10) = %d/10, contrast ∩ fisher = %d/10"
          % (len(set(picks["fce"][10]) & set(picks["fisher"][10])),
             len(set(picks["contrast"][10]) & set(picks["fisher"][10]))))

    # ---- 跨集复现：train 的 d 与 test 的 d 对齐
    Zte, have_te = cell_z(Xte, yte, ste, Gte["correct"])
    d_te_f = Zte[Gte["fce"]].mean(0)
    d_te_r = Zte[Gte["rce"]].mean(0)
    repro = {}
    for nm, a, b in (("fce", d_cell_f, d_te_f), ("rce", d_cell_r, d_te_r)):
        repro[nm] = dict(rho=float(spearman(a, b)),
                         rho_abs=float(spearman(np.abs(a), np.abs(b))),
                         top10_in_test=float(np.mean([np.abs(b)[j] for j in picks["fce"][10]])),
                         mean_abs_test=float(np.mean(np.abs(b))),
                         sign_agree=float(np.mean([np.sign(a[j]) == np.sign(b[j])
                                                   for j in picks["fce"][10]])))
        print("[repro] %-3s rho=%+.3f  Top-10 在 test 的 mean|z|=%.3f vs 全体 %.3f  同号 %.2f"
              % (nm, repro[nm]["rho"], repro[nm]["top10_in_test"],
                 repro[nm]["mean_abs_test"], repro[nm]["sign_agree"]))

    # ---- 子空间评估
    rows = []
    r0, _ = eval_subspace(Xtr, ytr, Xva, yva, Xte, yte, range(F.shape[1]),
                          C=C200, n_heads=args.n_heads, seed=args.seed, membership=Gte)
    r0["tag"] = "full200"
    rows.append(r0)
    print("  %-14s BA=%.3f A(U)=%.3f A(m)=%.3f d=%+.3f | FCEvsOK A(U)=%.3f A(m)=%.3f"
          % (r0["tag"], r0["ba"], r0["auroc_u"], r0["auroc_margin"], r0["delta"],
             r0.get("auroc_u_fce_vs_correct", np.nan),
             r0.get("auroc_margin_fce_vs_correct", np.nan)))

    for nm in ("fce", "fce_mm", "allerr", "contrast", "both", "fisher"):
        for K in ks:
            r, _ = eval_subspace(Xtr, ytr, Xva, yva, Xte, yte, picks[nm][K],
                                 n_heads=args.n_heads, seed=args.seed + 7, membership=Gte)
            r["tag"] = "%s_K%d" % (nm, K)
            r["score"] = nm
            rows.append(r)
            print("  %-14s BA=%.3f A(U)=%.3f A(m)=%.3f d=%+.3f bin=%d/%d(z%d) | "
                  "FCEvsOK A(U)=%.3f A(m)=%.3f"
                  % (r["tag"], r["ba"], r["auroc_u"], r["auroc_margin"], r["delta"],
                     r["n_bins_cross_0_5"], r["n_bins_reliable"], r["n_bins_cross_0_5_z"],
                     r.get("auroc_u_fce_vs_correct", np.nan),
                     r.get("auroc_margin_fce_vs_correct", np.nan)))

    # ---- 随机 K 维零假设
    rng = np.random.RandomState(args.seed + 99)
    rand_rows = []
    for K in ks:
        Ck = None
        for j in range(args.n_rand):
            idx = rng.choice(F.shape[1], K, replace=False)
            if Ck is None:
                Ck, _ = pick_C(Xtr[:, idx], ytr, Xva[:, idx], yva)
            r, _ = eval_subspace(Xtr, ytr, Xva, yva, Xte, yte, idx, C=Ck,
                                 n_heads=args.n_heads, seed=args.seed + 50 + j,
                                 membership=Gte)
            r.update(K=K, rep=j)
            rand_rows.append(r)
        sub = [x for x in rand_rows if x["K"] == K]
        print("  rand K=%-3d BA=%.3f±%.3f A(U)=%.3f±%.3f A(m)=%.3f±%.3f"
              % (K, np.mean([x["ba"] for x in sub]), np.std([x["ba"] for x in sub]),
                 np.mean([x["auroc_u"] for x in sub]), np.std([x["auroc_u"] for x in sub]),
                 np.mean([x["auroc_maha"] for x in sub]), np.std([x["auroc_maha"] for x in sub])))

    # ---- BA 匹配对照
    match = []
    for r in rows:
        if r["tag"] == "full200":
            continue
        pool = [x for x in rand_rows if x["K"] == r["K"]]
        if not pool:
            continue
        d = np.abs(np.array([x["ba"] for x in pool]) - r["ba"])
        k = max(len(pool) // 3, 3)
        near = [pool[i] for i in np.argsort(d)[:k]]
        rec = dict(tag=r["tag"], K=r["K"], ba=r["ba"], auroc_u=r["auroc_u"],
                   rand_ba=float(np.mean([x["ba"] for x in near])),
                   rand_auroc_u=float(np.mean([x["auroc_u"] for x in near])),
                   rand_sd=float(np.std([x["auroc_u"] for x in near])),
                   gain=float(r["auroc_u"] - np.mean([x["auroc_u"] for x in near])),
                   pctile=float(np.mean([r["auroc_u"] > z["auroc_u"] for z in pool])))
        match.append(rec)
        print("  [match] %-14s BA=%.3f | rand(BA≈%.3f) A(U)=%.3f±%.3f → gain=%+.3f (pct %.2f)"
              % (r["tag"], r["ba"], rec["rand_ba"], rec["rand_auroc_u"], rec["rand_sd"],
                 rec["gain"], rec["pctile"]))

    # ---- 置换零分布：错误样本内打乱 FCE/RCE 标签后重选维、重评估
    perm = []
    err_tr = Gtr["err"]
    nf = int(Gtr["fce"].sum())
    idx_err = np.where(err_tr)[0]
    for p in range(args.n_perm):
        prng = np.random.RandomState(args.seed + 1000 + p)
        lab = np.zeros(len(ytr), bool)
        pick_idx = prng.permutation(idx_err)[:nf]
        lab[pick_idx] = True
        gp = lab & err_tr
        d_p = Ztr[gp].mean(0)
        s_p = np.abs(d_p) * stab_f
        for Kp in [k for k in (10, 20) if k in ks]:
            r, _ = eval_subspace(Xtr, ytr, Xva, yva, Xte, yte, np.argsort(-s_p)[:Kp],
                                 n_heads=args.n_heads, seed=args.seed + 60 + p,
                                 membership=Gte)
            r.update(rep=p, K=Kp)
            perm.append(r)
            print("  [perm %2d K=%d] BA=%.3f A(U)=%.3f A(m)=%.3f bin=%d/%d"
                  % (p, Kp, r["ba"], r["auroc_u"], r["auroc_margin"],
                     r["n_bins_cross_0_5"], r["n_bins_reliable"]))

    # ---- 跨被试（K=10）
    K = 10 if 10 in ks else ks[-1]
    cross = []
    subs = sorted(set(ste.tolist()))
    if len(subs) == 2:
        for src, dst in ((subs[0], subs[1]), (subs[1], subs[0])):
            ms, md = ste == src, ste == dst
            Zs, _ = cell_z(Xte[ms], yte[ms], ste[ms], Gte["correct"][ms])
            d_s = Zs[Gte["fce"][ms]].mean(0)
            idx = np.argsort(-(np.abs(d_s) * 1.0))[:K].tolist()
            r, _ = eval_subspace(Xtr, ytr, Xva, yva, Xte[md], yte[md], idx,
                                 n_heads=args.n_heads, seed=args.seed + 21,
                                 membership={k: v[md] for k, v in Gte.items()
                                             if isinstance(v, np.ndarray) and v.dtype == bool})
            r.update(tag="cross_%s_to_%s_K%d" % (src, dst, K), K=K,
                     overlap=int(len(set(idx) & set(picks["fce"][K]))), n=int(md.sum()))
            cross.append(r)
            print("  cross %s→%s A(U)=%.3f bin=%d/%d 与训练侧 Top-10 重叠 %d/10"
                  % (src, dst, r["auroc_u"], r["n_bins_cross_0_5"],
                     r["n_bins_reliable"], r["overlap"]))

    # ---- 诊断：Top-20 维
    top = [dict(dim=int(j), z_fce=float(d_cell_f[j]), z_rce=float(d_cell_r[j]),
                d_naive_fce=float(d_naive_f[j]), stab=float(stab_f[j]),
                score_fce=float(S["fce"][j]), score_contrast=float(S["contrast"][j]),
                fisher=float(S["fisher"][j]))
           for j in np.argsort(-S["fce"])[:20]]

    # ---- 汇总
    def dist_stats(name):
        G, Zd = (Gtr, Ztr) if name == "train" else (Gte, Zte)
        return dict(
            n_correct=int(G["correct"].sum()), n_err=int(G["err"].sum()),
            n_fce=int(G["fce"].sum()), n_rce=int(G["rce"].sum()),
            ratio_q=[float(v) for v in np.percentile(G["ratio"][G["err"]], [5, 25, 50, 75, 95])],
            # FCE 与 Correct 在单元内标准化空间的重叠：标准化后 FCE 仍偏离多少 sigma
            fce_z_abs_mean=float(np.mean(np.abs(Zd[G["fce"]].mean(0)))),
            rce_z_abs_mean=float(np.mean(np.abs(Zd[G["rce"]].mean(0)))),
            correct_z_abs_mean=float(np.mean(np.abs(Zd[G["correct"]].mean(0)))))

    # 置换组的汇总（同 K 下均值/SD）
    perm_sum = {}
    for Kp in sorted({r["K"] for r in perm}):
        sub = [r for r in perm if r["K"] == Kp]
        perm_sum[str(Kp)] = dict(
            n=len(sub), ba=float(np.mean([r["ba"] for r in sub])),
            ba_sd=float(np.std([r["ba"] for r in sub])),
            auroc_u=float(np.mean([r["auroc_u"] for r in sub])),
            auroc_u_sd=float(np.std([r["auroc_u"] for r in sub])),
            auroc_maha=float(np.mean([r["auroc_maha"] for r in sub])),
            n_bins=float(np.mean([r["n_bins_cross_0_5"] for r in sub])),
            n_bins_z=float(np.mean([r["n_bins_cross_0_5_z"] for r in sub])),
            vals=[float(r["auroc_u"]) for r in sub])
        print("[perm-sum] K=%-3d BA=%.3f±%.3f A(U)=%.3f±%.3f bin=%.1f(z%.1f)"
              % (Kp, perm_sum[str(Kp)]["ba"], perm_sum[str(Kp)]["ba_sd"],
                 perm_sum[str(Kp)]["auroc_u"], perm_sum[str(Kp)]["auroc_u_sd"],
                 perm_sum[str(Kp)]["n_bins"], perm_sum[str(Kp)]["n_bins_z"]))

    diag = dict(
        perm_summary=perm_sum,
        margin_overlap=dict(auroc_negmargin_fce=au_mg,
                            margin_q=[float(v) for v in qe],
                            d_mm_abs_mean=float(np.mean(np.abs(d_mm))),
                            overlap_fce_top10=int(len(set(np.argsort(-S["fce"])[:10])
                                                      & set(np.argsort(-S["fce_mm"])[:10])))),
        margin_stats=dict(
            med_fce=float(np.median(mg_tr[Gtr["fce"]])),
            med_rce=float(np.median(mg_tr[Gtr["rce"]])),
            med_correct=float(np.median(mg_tr[Gtr["correct"]]))),
        counts_tr=dist_stats("train"), counts_te=dist_stats("test"),
        composition_train=comp_tr, composition_test=comp_te,
        dist_by_class_train=dist_tr, dist_by_class_test=dist_te,
        metric_agreement=agree, metric_agreement_err=agree_err,
        c200=float(C200), val_ba200=float(vba200),
        picks={k: {str(K): v for K, v in d.items()} for k, d in picks.items()},
        repro=repro, top20=top,
        stab_quantiles=np.percentile(stab_f, [5, 25, 50, 75, 95]).tolist(),
        score_quantiles=np.percentile(S["fce"], [50, 90, 95, 99, 100]).tolist(),
        centered=int(have_tr.sum()), centered_test=int(have_te.sum()),
        class_scale_train=st_tr, class_scale_test=st_te)

    out = dict(config=vars(args), baseline=base, diagnostics=diag, rows=rows,
               random=rand_rows, perm=perm, cross=cross, matched=match,
               score_minus_margin=dict(
                   note="A(U)-A(maha) 逐行",
                   vals=[dict(tag=r["tag"], diff=float(r["auroc_u"] - r["auroc_maha"]))
                         for r in rows if "auroc_maha" in r]),
               note=("FCE/RCE 全局定义：对任意 y!=p̂，FCE 为 d(x,C_y)<d(x,C_p̂)，"
                     "RCE 反之；三个集合跨 15 个混淆对汇总。选维在 train 的 5 折 OOF 上做、"
                     "用 (真类×被试) 单元内标准化，test 只评估。perm_* 为错误样本内打乱 "
                     "FCE/RCE 标签的零分布。"))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1,
                  default=lambda o: int(o) if hasattr(o, "dtype") else float(o))
    print("[save] %s" % args.out)


if __name__ == "__main__":
    main()

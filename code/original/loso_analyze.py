# -*- coding: utf-8 -*-
"""LOSO 汇总：把 10 折的 test 预测拼成「每个被试都被测过一次」的全局表，
重算既有结论的核心指标，看它们在 20 人上是否复现。

口径与既有脚本严格一致
  margin = p_top1 − p_top2（跨 seed 平均后的概率）
  U      = 跨 seed 的「预测类概率」std（同 dim_ablate.py:97）
  FCE    = d(x,C_true) < d(x,C_pred)，欧氏距离，类中心只用该折 train 的判对样本
           （同 err_global.global_groups，scale=None）
  sw     = ±3 帧预测标签切换率（同 temporal_conflict.py）

为什么值得做：8:1:1 的 test 只有 2 个被试，所有 test 侧 CI 半宽被压到 0.004–0.007，
不能用于显著性。这里每个被试恰好当过一次 test，逐被试统计才有 20 个点。

用法
  python src/loso_analyze.py --root results/loso/main --out results/summary_loso.json
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import auroc                      # noqa: E402

N_CLASS = 5
NAMES = ["W", "N1", "N2", "N3", "REM"]


# ---------------------------------------------------------------- 工具
def switch_rate(lab, k=3):
    """单条连续序列的局部切换率：±k 邻域内与本帧不同的比例（不含自身）。"""
    n = len(lab)
    out = np.full(n, np.nan)
    if n < 2:
        return out
    lab = np.asarray(lab)
    for i in range(n):
        lo, hi = max(0, i - k), min(n, i + k + 1)
        nb = np.concatenate([lab[lo:i], lab[i + 1:hi]])
        if len(nb):
            out[i] = float(np.mean(nb != lab[i]))
    return out


def combined_auroc(a, b, label, seed=0):
    """两特征 logistic 的 CV 预测 AUC（5 折）。返回 (auc, coef, oof)。"""
    X = np.column_stack([a, b])
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    y = np.asarray(label).astype(int)
    if y.sum() < 20 or (~y.astype(bool)).sum() < 20:
        return np.nan, None, None
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, 5)
    oof = np.zeros(len(y))
    for f in folds:
        tr = np.setdiff1d(idx, f)
        clf = LogisticRegression(max_iter=200, C=1.0).fit(X[tr], y[tr])
        oof[f] = clf.predict_proba(X[f])[:, 1]
    clf = LogisticRegression(max_iter=200, C=1.0).fit(X, y)
    return float(auroc(oof, y)), clf.coef_[0].tolist(), oof


def stratified_auroc(score, target, strat, n_bin=5):
    """在 strat 的分位数桶内做配对比较，返回加权 AUROC 与逐桶明细。"""
    keep = ~np.isnan(score) & ~np.isnan(strat)
    s, t, st = score[keep], target[keep].astype(bool), strat[keep]
    q = np.quantile(st, np.linspace(0, 1, n_bin + 1))
    q[0], q[-1] = -np.inf, np.inf
    rows, wsum, asum = [], 0.0, 0.0
    for i in range(n_bin):
        m = (st >= q[i]) & (st < q[i + 1])
        n1, n0 = int((m & t).sum()), int((m & ~t).sum())
        a = auroc(s[m], t[m])
        rows.append(dict(bin=i, n=int(m.sum()), n1=n1, n0=n0,
                         auroc=None if np.isnan(a) else round(float(a), 4)))
        if not np.isnan(a) and n1 > 0 and n0 > 0:
            w = n1 * n0
            asum += a * w
            wsum += w
    return (float(asum / wsum) if wsum else np.nan), rows


# ---------------------------------------------------------------- 载入
def load_loso(root, seeds=None):
    """拼成全局表。返回 dict，含 P (n,S,5)、emb、y、subj、fold、fce、margin、u。"""
    mroot = os.path.join(root, "meta.json")
    if os.path.exists(mroot):
        meta = json.load(open(mroot, encoding="utf-8"))
        seeds = seeds or meta["seeds"]
    else:                       # 训练未结束时 meta.json 还没写
        if not seeds:
            raise SystemExit("meta.json 尚未生成，请用 --seeds 指定")
        meta = dict(seeds=list(seeds))
    folds = sorted(d for d in os.listdir(root) if d.startswith("fold"))

    # 第一遍：拿到每个被试的帧数与所属折
    sizes, subj_fold = {}, {}
    for fd in folds:
        p = os.path.join(root, fd, "run_seed%d.npz" % seeds[0])
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        for s in np.unique(d["test_subj"]):
            n = int((d["test_subj"] == s).sum())
            sizes[str(s)] = n
            subj_fold[str(s)] = int(fd[4:])
    subs = sorted(sizes)
    off = {s: int(v) for s, v in zip(subs, np.cumsum([0] + [sizes[s] for s in subs]))}
    n_all = int(sum(sizes.values()))

    P = np.zeros((n_all, len(seeds), N_CLASS), np.float32)
    E = np.zeros((n_all, 0), np.float32)
    Y = np.zeros(n_all, np.int64)
    SUB = np.empty(n_all, object)
    FOLD = np.zeros(n_all, np.int64)
    FCE = np.zeros(n_all, bool)
    RCE = np.zeros(n_all, bool)
    RATIO = np.full(n_all, np.nan, np.float32)
    filled = np.zeros(n_all, bool)

    for fd in folds:
        k = int(fd[4:])
        ps = [os.path.join(root, fd, "run_seed%d.npz" % s) for s in seeds]
        if not all(os.path.exists(p) for p in ps):
            print("[warn] %s 不全，跳过" % fd)
            continue
        ds = [np.load(p, allow_pickle=True) for p in ps]
        # test 侧
        s_arr = np.array([str(v) for v in ds[0]["test_subj"]])
        y = ds[0]["test_y"]
        emb = ds[0]["test_emb"]
        if E.shape[1] == 0:
            E = np.zeros((n_all, emb.shape[1]), np.float32)
        for s in np.unique(s_arr):
            m = s_arr == s
            sl = slice(off[s], off[s] + int(m.sum()))
            P[sl] = np.stack([d["test_probs"][m] for d in ds], axis=1)
            E[sl] = emb[m]
            Y[sl] = y[m]
            SUB[sl] = s
            FOLD[sl] = k
            filled[sl] = True
        # FCE：类中心只用该折 train 判对样本
        mu = ds[0]["train_class_mean"]
        cnt = ds[0]["train_class_n"]
        cls = np.where(cnt >= 20)[0]
        if len(cls) >= 2:
            Xm = emb
            D = np.linalg.norm(Xm[:, None, :] - mu[cls][None, :, :], axis=2)
            col = {c: j for j, c in enumerate(cls)}
            ok_t = np.isin(y, cls)
            ok_p = np.isin(np.argmax(np.mean([d["test_probs"] for d in ds], 0), 1), cls)
            keep = ok_t & ok_p
            it = np.array([col.get(int(c), -1) for c in y])
            pr = np.argmax(np.mean([d["test_probs"] for d in ds], 0), 1)
            ip = np.array([col.get(int(c), -1) for c in pr])
            dt = np.where(it >= 0, D[np.arange(len(y)), np.maximum(it, 0)], np.nan)
            dp = np.where(ip >= 0, D[np.arange(len(y)), np.maximum(ip, 0)], np.nan)
            e = pr != y
            fce = keep & e & (dt < dp)
            rce = keep & e & (dp < dt)
            for s in np.unique(s_arr):
                m = s_arr == s
                sl = slice(off[s], off[s] + int(m.sum()))
                FCE[sl] = fce[m]
                RCE[sl] = rce[m]
                RATIO[sl] = (dp[m] / np.maximum(dt[m], 1e-9)).astype(np.float32)

    keep = filled
    P, E, Y, SUB, FOLD = P[keep], E[keep], Y[keep], SUB[keep], FOLD[keep]
    FCE, RCE, RATIO = FCE[keep], RCE[keep], RATIO[keep]

    pbar = P.mean(1)
    pred = pbar.argmax(1)
    srt = np.sort(pbar, axis=1)
    margin = (srt[:, -1] - srt[:, -2]).astype(np.float32)
    u = P[np.arange(len(Y))[:, None], np.arange(len(seeds))[None, :], pred[:, None]].std(1)
    err = pred != Y

    sw = np.full(len(Y), np.nan)
    for s in np.unique(SUB):
        m = SUB == s
        sw[m] = switch_rate(pred[m], 3)

    mcp = None
    return dict(P=P, emb=E, y=Y, subj=SUB, fold=FOLD, pred=pred, pbar=pbar,
                margin=margin, u=u.astype(np.float32), err=err, sw=sw,
                fce=FCE, rce=RCE, ratio=RATIO, seeds=seeds, meta=meta,
                sizes={k: v for k, v in sizes.items()}, subj_fold=subj_fold)


# ---------------------------------------------------------------- 指标
def summarize(D, mask=None):
    if mask is None:
        mask = np.ones(len(D["y"]), bool)
    y, pred, err = D["y"][mask], D["pred"][mask], D["err"][mask]
    margin, u, sw = D["margin"][mask], D["u"][mask], D["sw"][mask]
    fce, rce = D["fce"][mask], D["rce"][mask]
    subj = D["subj"][mask]

    out = dict(
        n=int(len(y)), n_subj=int(len(np.unique(subj))),
        n_err=int(err.sum()), n_fce=int(fce.sum()), n_rce=int(rce.sum()),
        acc=float((pred == y).mean()),
        ba=float(balanced_accuracy_score(y, pred)),
    )

    # 全局错误检测
    out["a_margin_err"] = float(auroc(-margin, err))      # margin 高=更不易错，取负
    out["a_u_err"] = float(auroc(u, err))
    out["a_sw_err"] = float(auroc(sw, err))
    a_comb, cf, _ = combined_auroc(margin, u, err)
    out["a_comb_err"] = None if np.isnan(a_comb) else float(a_comb)
    a_comb3, _, _ = combined_auroc(margin, sw, err)
    out["a_comb3_err"] = None if np.isnan(a_comb3) else float(a_comb3)

    # FCE 上的判别力（只在错误样本内）
    out["a_margin_fce"] = float(auroc(-margin[err], fce[err]))
    out["a_u_fce"] = float(auroc(u[err], fce[err]))
    out["a_sw_fce"] = float(auroc(sw[err], fce[err]))
    # margin 分层
    a_strat, rows = stratified_auroc(u[err], fce[err], margin[err], 5)
    out["u_strat_margin"] = dict(auroc=None if np.isnan(a_strat) else float(a_strat),
                                 rows=rows)
    a_strat_sw, rows_sw = stratified_auroc(u[err], fce[err], sw[err], 5)
    out["u_strat_sw"] = dict(auroc=None if np.isnan(a_strat_sw) else float(a_strat_sw),
                             rows=rows_sw)
    a_strat_m_sw, _ = stratified_auroc(-margin[err], fce[err], sw[err], 5)
    out["margin_strat_sw"] = None if np.isnan(a_strat_m_sw) else float(a_strat_m_sw)

    # 相关性
    for tag, v in (("u", u), ("sw", sw)):
        m = ~np.isnan(v)
        out["rho_%s_margin" % tag] = float(np.corrcoef(
            np.argsort(np.argsort(v[m])), np.argsort(np.argsort(margin[m])))[0, 1])

    # 逐被试
    per = []
    for s in np.unique(subj):
        m = subj == s
        e = err[m]
        if e.sum() < 10:
            continue
        n1, n0 = int((e & fce[m]).sum()), int((e & rce[m]).sum())
        per.append(dict(
            subj=str(s), n=int(m.sum()), n_err=int(e.sum()), n_fce=n1, n_rce=n0,
            acc=float((pred[m] == y[m]).mean()),
            ba=float(balanced_accuracy_score(y[m], pred[m])),
            a_margin=float(auroc(-margin[m], e)),
            a_u=float(auroc(u[m], e)),
            a_sw=float(auroc(sw[m], e)),
            a_u_fce=None if (n1 < 5 or n0 < 5) else float(auroc(u[m][e], fce[m][e])),
            a_margin_fce=None if (n1 < 5 or n0 < 5) else float(auroc(-margin[m][e], fce[m][e])),
        ))
    out["per_subject"] = per
    du = [r["a_u"] - r["a_margin"] for r in per]
    out["per_subject_summary"] = dict(
        n=len(per),
        n_u_gt_margin=int(sum(v > 0 for v in du)),
        n_u_below_chance=int(sum(r["a_u"] < 0.5 for r in per)),
        median_du=float(np.median(du)),
        mean_du=float(np.mean(du)),
        median_margin=float(np.median([r["a_margin"] for r in per])),
        median_u=float(np.median([r["a_u"] for r in per])),
        median_sw=float(np.median([r["a_sw"] for r in per])),
        n_sw_gt_margin=int(sum(r["a_sw"] > r["a_margin"] for r in per)),
    )
    return out


def bootstrap_delta(D, n_boot=1000, seed=0):
    """被试级簇自助：重采样 20 个被试，给 Δ = A(联合) − A(margin) 的 CI。

    组合权重在 bootstrap 外一次拟合（2 个参数、20 个簇，偏差可忽略），
    bootstrap 只重采样评价集 —— 评价指标的簇自助法。
    p_pos = 重采样中 Δ>0 的比例，近似单侧 p = 1 − p_pos。
    """
    err, fce = D["err"], D["fce"]
    m, u, sw, subj = D["margin"], D["u"], D["sw"], D["subj"]
    _, _, oof_mu = combined_auroc(m, u, err)
    _, _, oof_ms = combined_auroc(m, sw, err)
    if oof_mu is None or oof_ms is None:
        return None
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
        a_m = auroc(-m[idx], e)
        a_u = auroc(u[idx], e)
        a_sw = auroc(sw[idx], e)
        rec.append((a_m, a_u, a_sw,
                    auroc(oof_mu[idx], e) - a_m,
                    auroc(oof_ms[idx], e) - a_m))
    if not rec:
        return None
    R = np.asarray(rec, float)
    out = {}
    for j, name in enumerate(("a_margin", "a_u", "a_sw", "d_comb_u", "d_comb_sw")):
        v = R[:, j]
        out[name] = dict(mean=float(v.mean()),
                         lo=float(np.percentile(v, 2.5)),
                         hi=float(np.percentile(v, 97.5)),
                         p_pos=float((v > 0).mean()))
    return dict(n_boot=int(len(R)), **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/loso/main")
    ap.add_argument("--out", default="results/summary_loso.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="只读指定的 seed（调试用；默认读 meta.json 全部）")
    args = ap.parse_args()

    D = load_loso(args.root, args.seeds)
    print("[data] n=%d subj=%d folds=%d seeds=%d  err=%d FCE=%d RCE=%d"
          % (len(D["y"]), len(np.unique(D["subj"])), len(np.unique(D["fold"])),
             len(D["seeds"]), D["err"].sum(), D["fce"].sum(), D["rce"].sum()))
    S = summarize(D)
    bad = [r["subj"] for r in S["per_subject"] if r["acc"] < 0.5]
    if bad:
        mb = ~np.isin(D["subj"], bad)
        S["sens_exclude"] = dict(excluded=bad, **summarize(D, mb))
    S["bootstrap"] = bootstrap_delta(D)
    print("[global] acc %.3f  BA %.3f" % (S["acc"], S["ba"]))
    print("[err]   A(margin)=%.3f A(U)=%.3f A(sw)=%.3f  comb(m,U)=%s"
          % (S["a_margin_err"], S["a_u_err"], S["a_sw_err"], S["a_comb_err"]))
    print("[fce]   A(margin)=%.3f A(U)=%.3f A(sw)=%.3f"
          % (S["a_margin_fce"], S["a_u_fce"], S["a_sw_fce"]))
    print("[strat] U|margin=%.3f   U|sw=%.3f   margin|sw=%s"
          % (S["u_strat_margin"]["auroc"] or np.nan, S["u_strat_sw"]["auroc"] or np.nan,
             S["margin_strat_sw"]))
    ps = S["per_subject_summary"]
    print("[per-subj] n=%d  A(U)>A(margin) %d/%d  median Δ=%.3f  median A(margin)=%.3f"
          % (ps["n"], ps["n_u_gt_margin"], ps["n"], ps["median_du"], ps["median_margin"]))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=1,
                  default=lambda o: float(o) if isinstance(o, (np.floating,)) else int(o))
    print("[saved] %s" % args.out)


if __name__ == "__main__":
    main()

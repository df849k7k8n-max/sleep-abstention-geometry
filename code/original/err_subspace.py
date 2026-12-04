"""错误靶向子空间（error-targeted subspace）——严格按混淆对几何定义重做。

定义（用户口径）
----------------
锁定混淆对 **W<->N1**，两个方向各自独立建参照：

  参照 Correct : 真类 c 且判对（N1 方向 n=451/44，W 方向 n=575/46；train/test）
  该对错误     : 真类 c、被判成另一半（N1->W 234/13，W->N1 184/29）
                RCE（合理）: d(x, C_错类) < d(x, C_真类)  —— 特征确实更像错类
                FCE（强制）: d(x, C_真类) < d(x, C_错类)  —— 明明更近真类却被判错

为什么不用 N1<->N3
------------------
test 上该对错误数为 **0**（N1->N3=0，N3->N1=0），train 上 19/13000。
模型根本不产生这个混淆，无法作为靶向目标。这一点本身是结论，写进报告。

选维（"错误靶向维度"）
----------------------
逐维效应量 d = (μ_group - μ_ref) / sd_ref，要求：
  ① |d| 在 RCE 与 FCE 上都大（两类错误都偏离参照）；
  ② 参照组内**稳定**：按被试二分，两半各自算 d，一致性高；
  ③ 参照组内的方差小（sd_ref 已作分母，等价于要求偏移相对正常波动显著）。
另外做 **被试内中心化**（每被试减自己的 Correct 均值）作为主口径，
否则选出的是"哪个被试错得多"而不是"错误样本长什么样"。

评估纪律
--------
选维一律在 train 被试的 5 折 OOF 预测上完成；test 只评估。
另跑 in-sample 版（test 上选维）量化选择偏差，只作上界参考。
桶内 AUROC 同时报原始与类内 z（§8 已证后者才是不含类构成假象的量）。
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

NAMES = ["W", "N1", "N2", "N3", "REM"]
PAIR = (0, 1)          # W <-> N1
C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


# ---------------------------------------------------------------- 基础
def load_all(res_dir, feats_file):
    d = np.load(feats_file, allow_pickle=True)
    F = d["feat"].astype(np.float64)
    y = d["y"].astype(int)
    subj = np.array([str(s) for s in d["subj"]])
    sp = json.load(open(os.path.join(res_dir, "split.json"), encoding="utf-8"))
    m = {k: np.isin(subj, sp["subjects_" + k]) for k in ("train", "val", "test")}
    return F, y, subj, m["train"], m["val"], m["test"]


def bal_acc(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def strat_boot(y, rng):
    return np.concatenate([rng.choice(np.where(y == c)[0], (y == c).sum(), replace=True)
                           for c in np.unique(y)])


def pick_C(Xtr, ytr, Xva, yva):
    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(Xtr, ytr)
        ba = bal_acc(yva, clf.predict(Xva))
        if best is None or ba > best[1]:
            best = (C, ba)
    return best


def oof_probs(X, y, C, n_fold=5, seed=0):
    rng = np.random.RandomState(seed)
    fold = np.zeros(len(y), int)
    for c in np.unique(y):
        pool = np.where(y == c)[0]
        rng.shuffle(pool)
        fold[pool] = np.arange(len(pool)) % n_fold
    P = np.zeros((len(y), 5))
    for f in range(n_fold):
        tr, te = fold != f, fold == f
        P[te] = LogisticRegression(C=C, max_iter=4000,
                                   class_weight="balanced").fit(X[tr], y[tr]).predict_proba(X[te])
    return P


# ---------------------------------------------------------------- 组定义
def pair_groups(Xref_src, y, pred, subj, pair=PAIR):
    """返回该混淆对的三组掩码。类中心用「真类==预测类」的样本（与 §7 一致）。

    ref   : 真类 ∈ pair 且判对
    rce   : 该对内错误且 d_pred < d_true（合理：特征更像错类）
    fce   : 该对内错误且 d_pred > d_true（强制：特征更近真类却判错）
    """
    a, b = pair
    cents = {}
    for c in (a, b):
        m = (y == c) & (pred == c)
        cents[c] = Xref_src[m].mean(0)
    # 用整体类中心算 d（非 pair 专属），距离在 200 维全空间定义
    allc = {}
    for c in range(5):
        m = (y == c) & (pred == c)
        if m.sum() >= 20:
            allc[c] = Xref_src[m].mean(0)
    d_true = np.linalg.norm(Xref_src - np.stack([allc[c] for c in y]), axis=1)
    d_pred = np.linalg.norm(Xref_src - np.stack([allc[c] for c in pred]), axis=1)

    inpair = np.isin(y, pair) & np.isin(pred, pair)
    errp = inpair & (pred != y)
    correct = inpair & (pred == y)
    rce = errp & (d_pred < d_true)
    fce = errp & (d_pred > d_true)
    return dict(ref=correct, rce=rce, fce=fce, err=errp, inpair=inpair,
                d_true=d_true, d_pred=d_pred, ratio=d_pred / np.maximum(d_true, 1e-9))


def center_by_subject(X, subj, mask_center):
    """用 mask_center 内每被试的均值做被试内中心化；无中心样本的被试返回原值并标记。"""
    Xc = X.copy()
    ok = np.zeros(len(X), bool)
    for s in np.unique(subj):
        m_all, m_c = subj == s, (subj == s) & mask_center
        if m_c.sum() >= 20:
            Xc[m_all] -= X[m_c].mean(0)
            ok[m_all] = True
    return Xc, ok


# ---------------------------------------------------------------- 逐维效应
def dim_effect(X, ref, grp, subj, n_split=20, seed=0):
    """d = (μ_grp - μ_ref)/sd_ref + 参照组内被试分半一致性。"""
    rng = np.random.RandomState(seed)
    mu_r, sd_r = X[ref].mean(0), X[ref].std(0) + 1e-12
    d = (X[grp].mean(0) - mu_r) / sd_r
    subs = np.array(sorted(set(subj[ref].tolist())))
    hs = []
    for _ in range(n_split):
        k = max(len(subs) // 2, 1)
        p = rng.choice(subs, k, replace=False)
        m1 = ref & np.isin(subj, p)
        m2 = ref & ~np.isin(subj, p)
        if m1.sum() < 30 or m2.sum() < 30:
            continue
        d1 = (X[grp].mean(0) - X[m1].mean(0)) / (X[m1].std(0) + 1e-12)
        d2 = (X[grp].mean(0) - X[m2].mean(0)) / (X[m2].std(0) + 1e-12)
        hs.append(1.0 - np.minimum(np.abs(d1 - d2) / 2.0, 1.0))
    stab = np.mean(hs, 0) if hs else np.ones_like(d)
    return dict(d=d, stab=stab, mu_ref=mu_r, sd_ref=sd_r)


def target_score(d_parts, stab):
    """四个 d（两方向 × RCE/FCE）都偏离才算靶向；幅度取下界，乘稳定性。

    注意：RCE 与 FCE 在同方向上应朝**相反**方向偏（一个朝错类、一个朝真类），
    所以这里只要求幅度，不要求同号。
    """
    mag = np.minimum.reduce([np.abs(v) for v in d_parts])
    return mag * stab


# ---------------------------------------------------------------- 子空间评估
def fit_cov(Z, shrink=0.1):
    S = np.atleast_2d(np.cov(Z, rowvar=False))
    d = S.shape[0]
    return (1 - shrink) * S + shrink * (np.trace(S) / d) * np.eye(d)


def whiten(S, rel_floor=1e-8):
    w, V = np.linalg.eigh(S)
    w = np.maximum(w, w.max() * rel_floor)
    return V @ np.diag(w ** -0.5) @ V.T


def maha_axis(Zte, Ztr, ytr):
    W = whiten(fit_cov(Ztr))
    mu = Ztr.mean(0)
    Ztr, Zte = (Ztr - mu) @ W, (Zte - mu) @ W
    cents = {c: Ztr[ytr == c].mean(0) for c in np.unique(ytr) if (ytr == c).sum() >= 20}
    return cents, Zte


def heads(Xtr, ytr, Xva, yva, Xte, C=None, n_heads=5, seed=0, pick=True):
    if pick:
        C, vba = pick_C(Xtr, ytr, Xva, yva)
    else:
        vba = float("nan")
    rng = np.random.RandomState(seed)
    P = []
    for _ in range(n_heads):
        ii = strat_boot(ytr, rng)
        P.append(LogisticRegression(C=C, max_iter=4000, class_weight="balanced")
                 .fit(Xtr[ii], ytr[ii]).predict_proba(Xte))
    return np.stack(P), C, vba


def evaluate(P, yte, cents=None, Zte=None, ref_margin=None, n_bins=5):
    p = P.mean(0)
    pred = p.argmax(1)
    r = np.arange(len(yte))
    u = P[:, r, pred].std(0)
    s = np.sort(p, 1)
    margin = s[:, -1] - s[:, -2]
    err = (pred != yte).astype(int)
    out = dict(n=int(len(yte)), n_err=int(err.sum()),
               ba=bal_acc(yte, pred), acc=float((pred == yte).mean()),
               auroc_u=float(auroc(u, err)), auroc_margin=float(auroc(-margin, err)),
               spearman_u_margin=float(spearman(u, margin)))
    out["delta"] = out["auroc_u"] - out["auroc_margin"]
    if ref_margin is not None:
        out["spearman_u_margin200"] = float(spearman(u, ref_margin))

    if cents is not None:
        # 与 §7 一致：maha_margin = d_次近 - d_最近，越大 = 越自信
        # 注意 dp-dt 在正确样本上恒为 0（pred==y），不可用作代理，这里不用它。
        cls = sorted(cents)
        D = np.stack([np.linalg.norm(Zte - cents[c], axis=1) for c in cls], 1)
        Ds = np.sort(D, 1)
        d1, d2 = Ds[:, 0], Ds[:, 1]
        mm = d2 - d1
        out["auroc_maha"] = float(auroc(-mm, err))          # >0.5 = 马氏 margin 越小越易错
        out["maha_gap_median"] = float(np.median(mm))
        out["maha_gap_err"] = float(np.median(mm[err == 1])) if err.sum() else float("nan")
        out["maha_gap_ok"] = float(np.median(mm[err == 0]))

    # 桶
    q = np.unique(np.round(np.quantile(margin, np.linspace(0, 1, n_bins + 1)), 6))
    if len(q) < 3:
        out["bins"] = []
        return out, dict(u=u, margin=margin, err=err, pred=pred)
    idx = np.clip(np.digitize(margin, q[1:-1]), 0, len(q) - 2)
    uz = np.zeros_like(u)
    for c in np.unique(pred):
        m = pred == c
        if m.sum() > 2 and u[m].std() > 0:
            uz[m] = (u[m] - u[m].mean()) / u[m].std()
    bins = []
    for b in range(len(q) - 1):
        m = idx == b
        rec = dict(bin=b, lo=float(q[b]), hi=float(q[b + 1]), n=int(m.sum()),
                   n_err=int(err[m].sum()), err_rate=float(err[m].mean()),
                   u_std=float(u[m].std()))
        rec["reliable"] = bool(m.sum() >= 30 and 15 <= err[m].sum() < m.sum() - 15)
        if rec["reliable"]:
            rec["auroc_u"] = float(auroc(u[m], err[m]))
            rec["auroc_u_z"] = float(auroc(uz[m], err[m]))
            rec["auroc_margin"] = float(auroc(-margin[m], err[m]))
        bins.append(rec)
    out["bins"] = bins
    rel = [b for b in bins if b["reliable"]]
    out["n_bins_reliable"] = len(rel)
    out["n_bins_cross_0_5"] = int(sum(b["auroc_u"] > 0.5 for b in rel))
    out["n_bins_cross_0_5_z"] = int(sum(b["auroc_u_z"] > 0.5 for b in rel))
    out["mean_bin"] = float(np.mean([b["auroc_u"] for b in rel])) if rel else float("nan")
    out["mean_bin_z"] = float(np.mean([b["auroc_u_z"] for b in rel])) if rel else float("nan")
    return out, dict(u=u, margin=margin, err=err, pred=pred)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--feats", default="results/labram_feats.npz")
    ap.add_argument("--out", default="results/summary_err_target.json")
    ap.add_argument("--ks", default="3,5,8,10,20")
    ap.add_argument("--n-heads", type=int, default=5)
    ap.add_argument("--n-rand", type=int, default=30)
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
    base, _ = evaluate(P200, yte)
    pm200 = P200.mean(0)
    s200 = np.sort(pm200, 1)
    m200 = s200[:, -1] - s200[:, -2]
    print("[200d] BA=%.3f A(U)=%.3f A(m)=%.3f d=%+.3f bins=%d/%d(z%d)"
          % (base["ba"], base["auroc_u"], base["auroc_margin"], base["delta"],
             base["n_bins_cross_0_5"], base["n_bins_reliable"], base["n_bins_cross_0_5_z"]))

    # ---- 组计数（train OOF / test 全维预测）
    Poof = oof_probs(Xtr, ytr, C200, seed=args.seed)
    poof = Poof.argmax(1)
    Gtr = pair_groups(Xtr, ytr, poof, str_)
    Gte = pair_groups(Xte, yte, base_pred := pm200.argmax(1), ste)
    cnt = dict(
        train=dict(ref=int(Gtr["ref"].sum()), rce=int(Gtr["rce"].sum()),
                   fce=int(Gtr["fce"].sum()), err=int(Gtr["err"].sum()),
                   n_N1_to_W=int(((ytr == 1) & (poof == 0)).sum()),
                   n_W_to_N1=int(((ytr == 0) & (poof == 1)).sum())),
        test=dict(ref=int(Gte["ref"].sum()), rce=int(Gte["rce"].sum()),
                  fce=int(Gte["fce"].sum()), err=int(Gte["err"].sum()),
                  n_N1_to_W=int(((yte == 1) & (base_pred == 0)).sum()),
                  n_W_to_N1=int(((yte == 0) & (base_pred == 1)).sum())))
    print("[pair] train ref=%d rce=%d fce=%d | test ref=%d rce=%d fce=%d"
          % (cnt["train"]["ref"], cnt["train"]["rce"], cnt["train"]["fce"],
             cnt["test"]["ref"], cnt["test"]["rce"], cnt["test"]["fce"]))
    print("[pair] N1->W: train %d / test %d | W->N1: train %d / test %d"
          % (cnt["train"]["n_N1_to_W"], cnt["test"]["n_N1_to_W"],
             cnt["train"]["n_W_to_N1"], cnt["test"]["n_W_to_N1"]))
    # N1<->N3 的事实
    cm = np.zeros((5, 5), int)
    for a, b in zip(yte, base_pred):
        cm[a, b] += 1
    n1n3 = int(cm[1, 3] + cm[3, 1])
    print("[pair] test N1<->N3 = %d  (N1->N3=%d, N3->N1=%d)" % (n1n3, cm[1, 3], cm[3, 1]))

    # ---- 逐维效应：方向 1 (N1->W)，方向 2 (W->N1)
    # 被试内中心化用「该被试的对内判对样本」作均值
    Xc, okc = center_by_subject(Xtr, str_, Gtr["ref"])
    print("[center] within-subject centered %d/%d train frames" % (okc.sum(), len(okc)))

    parts = {}
    for tag, refm, rcem, fcem in (
            ("N1toW", Gtr["ref"] & (ytr == 1), Gtr["rce"] & (ytr == 1), Gtr["fce"] & (ytr == 1)),
            ("WtoN1", Gtr["ref"] & (ytr == 0), Gtr["rce"] & (ytr == 0), Gtr["fce"] & (ytr == 0))):
        for space, X in (("raw", Xtr), ("cen", Xc)):
            parts["%s_%s_rce" % (tag, space)] = dim_effect(X, refm, rcem, str_, seed=args.seed)
            parts["%s_%s_fce" % (tag, space)] = dim_effect(X, refm, fcem, str_, seed=args.seed)
            print("[dim] %-6s %-3s  mean|d| rce=%.2f fce=%.2f  stab=%.2f"
                  % (tag, space,
                     np.mean(np.abs(parts["%s_%s_rce" % (tag, space)]["d"])),
                     np.mean(np.abs(parts["%s_%s_fce" % (tag, space)]["d"])),
                     np.mean(parts["%s_%s_rce" % (tag, space)]["stab"])))

    # 复合分数（主口径用 cen；raw 作对照）
    def build(space):
        ds = [parts["%s_%s_%s" % (t, space, k)]["d"]
              for t in ("N1toW", "WtoN1") for k in ("rce", "fce")]
        st = np.mean([parts["%s_%s_rce" % (t, space)]["stab"] for t in ("N1toW", "WtoN1")], 0)
        return target_score(ds, st), st

    s_cen, st_cen = build("cen")
    s_raw, st_raw = build("raw")

    # 参照：全量 Fisher（在多类上）与"只看 RCE/FCE 均值差"的朴素版
    fis = None
    mu = Xtr.mean(0)
    num = sum((ytr == c).sum() * (Xtr[ytr == c].mean(0) - mu) ** 2 for c in range(5))
    den = sum(((Xtr[ytr == c] - Xtr[ytr == c].mean(0)) ** 2).sum(0) for c in range(5))
    fis = num / (den + 1e-12)

    picks = {nm: {K: np.argsort(-s)[:K].tolist() for K in ks}
             for nm, s in (("cen", s_cen), ("raw", s_raw), ("fisher", fis))}
    print("[pick] cen  Top-10 = %s" % picks["cen"][10])
    print("[pick] raw  Top-10 = %s" % picks["raw"][10])
    print("[pick] fis  Top-10 = %s" % picks["fisher"][10])
    print("[pick] overlap cen/fisher = %d/10, cen/raw = %d/10"
          % (len(set(picks["cen"][10]) & set(picks["fisher"][10])),
             len(set(picks["cen"][10]) & set(picks["raw"][10]))))

    # ---- 靶向维的跨集复现（关键把关）
    Xte_c, _ = center_by_subject(Xte, ste, Gte["ref"])
    rep = {}
    for tag, refm, rcem, fcem in (
            ("N1toW", Gte["ref"] & (yte == 1), Gte["rce"] & (yte == 1), Gte["fce"] & (yte == 1)),
            ("WtoN1", Gte["ref"] & (yte == 0), Gte["rce"] & (yte == 0), Gte["fce"] & (yte == 0))):
        d_te_r = dim_effect(Xte_c, refm, rcem, ste, n_split=8, seed=args.seed)["d"]
        d_te_f = dim_effect(Xte_c, refm, fcem, ste, n_split=8, seed=args.seed)["d"]
        d_tr_r = parts["%s_cen_rce" % tag]["d"]
        d_tr_f = parts["%s_cen_fce" % tag]["d"]
        rep[tag] = dict(
            rho_rce=float(spearman(d_tr_r, d_te_r)),
            rho_fce=float(spearman(d_tr_f, d_te_f)),
            rho_mean=float(spearman(0.5 * (np.abs(d_tr_r) + np.abs(d_tr_f)),
                                    0.5 * (np.abs(d_te_r) + np.abs(d_te_f)))),
            top10_pctile=float(np.mean([(np.abs(0.5 * (np.abs(d_te_r) + np.abs(d_te_f)))
                                        <= np.abs(0.5 * (np.abs(d_te_r) + np.abs(d_te_f)))[j]).mean()
                                       for j in picks["cen"][10]])),
            mean_abs_d_test_top10=float(np.mean([np.abs(0.5 * (np.abs(d_te_r) + np.abs(d_te_f)))[j]
                                                 for j in picks["cen"][10]])),
            mean_abs_d_test_all=float(np.mean(0.5 * (np.abs(d_te_r) + np.abs(d_te_f)))),
            sign_agree=float(np.mean([np.sign(d_tr_r[j]) == np.sign(d_te_r[j])
                                      for j in picks["cen"][10]])))
        print("[repro] %-6s rho_rce=%+.3f rho_fce=%+.3f rho|d|=%+.3f  top10 in test: |d|=%.2f vs all %.2f"
              % (tag, rep[tag]["rho_rce"], rep[tag]["rho_fce"], rep[tag]["rho_mean"],
                 rep[tag]["mean_abs_d_test_top10"], rep[tag]["mean_abs_d_test_all"]))

    # ---- 子空间评估
    def run(idx, tag, pick=True, evalset=None):
        idx = list(idx)
        P, C, vba = heads(Xtr[:, idx], ytr, Xva[:, idx], yva, Xte[:, idx],
                          n_heads=args.n_heads, seed=args.seed + 7, pick=pick)
        cents, Ztew = maha_axis(Xte[:, idx], Xtr[:, idx], ytr)
        out, _ = evaluate(P, yte, cents, Ztew, ref_margin=m200)
        out.update(tag=tag, K=len(idx), dims=idx, C=float(C), val_ba=float(vba),
                   val_ba_full=float(vba200))
        # 对内的定向指标：W/N1 子集
        msub = np.isin(yte, PAIR)
        pm = P.mean(0)
        pr = pm.argmax(1)
        e2 = (pr != yte)[msub].astype(int)
        u2 = P[:, np.arange(len(yte)), pr].std(0)[msub]
        if 0 < e2.sum() < len(e2):
            out["sub_auroc_u"] = float(auroc(u2, e2))
            out["sub_n"] = int(msub.sum())
            out["sub_n_err"] = int(e2.sum())
        return out

    rows = [run(range(F.shape[1]), "full200")]
    for nm in ("cen", "raw", "fisher"):
        for K in ks:
            r = run(picks[nm][K], "%s_K%d" % (nm, K))
            rows.append(r)
            print("  %-11s BA=%.3f A(U)=%.3f A(m)=%.3f A(maha)=%.3f d=%+.3f bin=%d/%d(z%d) subA(U)=%.3f"
                  % (r["tag"], r["ba"], r["auroc_u"], r["auroc_margin"], r.get("auroc_maha", np.nan),
                     r["delta"], r["n_bins_cross_0_5"], r["n_bins_reliable"],
                     r["n_bins_cross_0_5_z"], r.get("sub_auroc_u", np.nan)))

    # 随机 K 维
    rng = np.random.RandomState(args.seed + 99)
    rand_rows = []
    for K in ks:
        Ck = None
        for j in range(args.n_rand):
            idx = rng.choice(F.shape[1], K, replace=False)
            if Ck is None:
                Ck, _ = pick_C(Xtr[:, idx], ytr, Xva[:, idx], yva)
            P, C, vba = heads(Xtr[:, idx], ytr, Xva[:, idx], yva, Xte[:, idx],
                              C=Ck, pick=False, n_heads=args.n_heads, seed=args.seed + j)
            cents, Ztew = maha_axis(Xte[:, idx], Xtr[:, idx], ytr)
            out, _ = evaluate(P, yte, cents, Ztew)
            out.update(K=K, rep=j)
            rand_rows.append(out)
        sub = [r for r in rand_rows if r["K"] == K]
        print("  rand K=%-3d BA=%.3f±%.3f A(U)=%.3f±%.3f A(maha)=%.3f±%.3f bin=%.1f"
              % (K, np.mean([r["ba"] for r in sub]), np.std([r["ba"] for r in sub]),
                 np.mean([r["auroc_u"] for r in sub]), np.std([r["auroc_u"] for r in sub]),
                 np.mean([r["auroc_maha"] for r in sub]), np.std([r["auroc_maha"] for r in sub]),
                 np.mean([r["n_bins_cross_0_5"] for r in sub])))

    # ---- BA 匹配对照：A(U) 与 BA 强负相关，必须同 BA 水平比
    match = []
    for r in rows:
        if not r["tag"].startswith("cen_K") and not r["tag"].startswith("raw_K") \
                and not r["tag"].startswith("fisher_K"):
            continue
        K = r["K"]
        pool = [x for x in rand_rows if x["K"] == K]
        if not pool:
            continue
        d = np.abs(np.array([x["ba"] for x in pool]) - r["ba"])
        k = max(len(pool) // 3, 3)
        near = [pool[i] for i in np.argsort(d)[:k]]
        match.append(dict(tag=r["tag"], K=K, ba=r["ba"], auroc_u=r["auroc_u"],
                          rand_ba=float(np.mean([x["ba"] for x in near])),
                          rand_auroc_u=float(np.mean([x["auroc_u"] for x in near])),
                          rand_sd=float(np.std([x["auroc_u"] for x in near])),
                          gain=float(r["auroc_u"] - np.mean([x["auroc_u"] for x in near])),
                          pctile=float(np.mean([r["auroc_u"] > z["auroc_u"] for z in pool]))))
        print("  [match] %-11s BA=%.3f | rand(BA≈%.3f) A(U)=%.3f±%.3f → gain=%+.3f (pct %.2f)"
              % (r["tag"], r["ba"], match[-1]["rand_ba"], match[-1]["rand_auroc_u"],
                 match[-1]["rand_sd"], match[-1]["gain"], match[-1]["pctile"]))

    # in-sample 泄漏版：test 上选维（只作上界）
    parts_te = {}
    for tag, refm, rcem, fcem in (
            ("N1toW", Gte["ref"] & (yte == 1), Gte["rce"] & (yte == 1), Gte["fce"] & (yte == 1)),
            ("WtoN1", Gte["ref"] & (yte == 0), Gte["rce"] & (yte == 0), Gte["fce"] & (yte == 0))):
        parts_te["%s_rce" % tag] = dim_effect(Xte_c, refm, rcem, ste, n_split=8, seed=args.seed)
        parts_te["%s_fce" % tag] = dim_effect(Xte_c, refm, fcem, ste, n_split=8, seed=args.seed)
    s_leak = target_score([parts_te[k]["d"] for k in
                           ("N1toW_rce", "N1toW_fce", "WtoN1_rce", "WtoN1_fce")],
                          np.ones(F.shape[1]))
    leak_rows = []
    for K in ks:
        idx = np.argsort(-s_leak)[:K].tolist()
        P, C, vba = heads(Xte[:, idx], yte, Xva[:, idx], yva, Xte[:, idx],
                          C=C200, pick=False, n_heads=args.n_heads, seed=args.seed + 13)
        cents, Ztew = maha_axis(Xte[:, idx], Xtr[:, idx], ytr)
        out, _ = evaluate(P, yte, cents, Ztew)
        out.update(tag="leak_K%d" % K, K=K, dims=idx)
        leak_rows.append(out)
        print("  LEAK K=%-3d A(U)=%.3f bin=%d/%d(z%d)"
              % (K, out["auroc_u"], out["n_bins_cross_0_5"],
                 out["n_bins_reliable"], out["n_bins_cross_0_5_z"]))

    # 跨被试：一个测试被试选维 → 另一个评估（K=10）
    K = 10 if 10 in ks else ks[-1]
    cross = []
    subs = sorted(set(ste.tolist()))
    if len(subs) == 2:
        for src, dst in ((subs[0], subs[1]), (subs[1], subs[0])):
            ms, md = ste == src, ste == dst
            Xs, _ = center_by_subject(Xte[ms], ste[ms], Gte["ref"][ms])
            parts_s = {}
            for tag, refm, rcem, fcem in (
                    ("N1toW", Gte["ref"][ms] & (yte[ms] == 1), Gte["rce"][ms] & (yte[ms] == 1),
                     Gte["fce"][ms] & (yte[ms] == 1)),
                    ("WtoN1", Gte["ref"][ms] & (yte[ms] == 0), Gte["rce"][ms] & (yte[ms] == 0),
                     Gte["fce"][ms] & (yte[ms] == 0))):
                parts_s["%s_rce" % tag] = dim_effect(Xs, refm, rcem, ste[ms], n_split=8, seed=args.seed)
                parts_s["%s_fce" % tag] = dim_effect(Xs, refm, fcem, ste[ms], n_split=8, seed=args.seed)
            s_s = target_score([parts_s[k]["d"] for k in
                                ("N1toW_rce", "N1toW_fce", "WtoN1_rce", "WtoN1_fce")],
                               np.ones(F.shape[1]))
            idx = np.argsort(-s_s)[:K].tolist()
            P, C, vba = heads(Xtr[:, idx], ytr, Xva[:, idx], yva, Xte[md][:, idx],
                              n_heads=args.n_heads, seed=args.seed + 21)
            cents, Ztew = maha_axis(Xte[md][:, idx], Xtr[:, idx], ytr)
            out, _ = evaluate(P, yte[md], cents, Ztew)
            out.update(tag="cross_%s_to_%s_K%d" % (src, dst, K), K=K,
                       overlap=int(len(set(idx) & set(picks["cen"][K]))), n=int(md.sum()))
            cross.append(out)
            print("  cross %s->%s A(U)=%.3f bin=%d/%d overlap=%d/10"
                  % (src, dst, out["auroc_u"], out["n_bins_cross_0_5"],
                     out["n_bins_reliable"], out["overlap"]))

    # 诊断表
    top20 = [dict(dim=int(j),
                  d_rce_N1toW=float(parts["N1toW_cen_rce"]["d"][j]),
                  d_fce_N1toW=float(parts["N1toW_cen_fce"]["d"][j]),
                  d_rce_WtoN1=float(parts["WtoN1_cen_rce"]["d"][j]),
                  d_fce_WtoN1=float(parts["WtoN1_cen_fce"]["d"][j]),
                  stab=float(st_cen[j]), score=float(s_cen[j]), fisher=float(fis[j]))
             for j in np.argsort(-s_cen)[:20]]

    diag = dict(counts=cnt, n_test_n1n3=n1n3, c200=float(C200), val_ba200=float(vba200),
                top20=top20, picks={k: {str(K): v for K, v in d.items()} for k, d in picks.items()},
                repro=rep, st_quantiles=np.percentile(st_cen, [5, 25, 50, 75, 95]).tolist(),
                score_quantiles=np.percentile(s_cen, [50, 90, 95, 99, 100]).tolist(),
                n_centered=int(okc.sum()))

    out = dict(config=vars(args), baseline=base, diagnostics=diag, rows=rows,
               random=rand_rows, leak=leak_rows, cross=cross, matched=match,
               note=("FCE/RCE 严格按混淆对几何定义：RCE = d_pred<d_true，FCE = d_pred>d_true，"
                     "均在 W<->N1 对内。选维用 train 的 5-fold OOF 预测 + 被试内中心化，"
                     "test 只评估。leak_* 为 test 上选维的选择偏差上界，cross_* 为跨测试被试。"))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("[save] %s" % args.out)


if __name__ == "__main__":
    main()

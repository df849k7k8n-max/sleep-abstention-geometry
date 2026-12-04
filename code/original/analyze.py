# -*- coding: utf-8 -*-
"""三阶段分析：H1 区域依赖性 / FCE 二元结构 / 弃权策略对比。

口径要点（每条都对应一个具体陷阱）：
1. 桶内统计必须看 U 的桶内离散度。条件化会压缩 U 的方差，AUROC 机械趋近 0.5，
   这不是"代理失效"，是范围限制。真正的检验是：给定 margin，U 还有没有增量信息。
2. margin 与 U 高度相关，必须显式比较 AUROC(margin) / AUROC(U) / AUROC(两者)，
   否则会把"margin 的判别力"误记成"不确定性的判别力"。
3. FCE 用 d_pred < d_true 判定时，5 类问题里几乎必然全为真（实测 0.89-0.98，退化）。
   因此同时给比率阈值 d_pred/d_true < τ 与置换基线（实测 ~0.74，不是 0.5）。
   且比率口径**被类中心间距污染**（两中心越近，正确样本 d_true 越小、ratio 越大），
   跨混淆对比较必须用几何归一化位置 pos（见 stage_fce 文档串）。
4. 弃权收益必须与同覆盖率随机弃权比；条件化只能用**预测**类别决定是否弃权。
5. 边界子集的评价不能用"整体准确率"——B 策略会把预测为 W/N1 的样本弃掉，
   剩下的边界样本整体准确率必然趋 0。要看 W↔N1 的内部混淆率。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LABEL_NAMES = ["W", "N1", "N2", "N3", "REM"]


# ---------------------------------------------------------------- 基础工具
def auroc(score, label):
    label = np.asarray(label).astype(bool)
    if label.sum() == 0 or (~label).sum() == 0:
        return np.nan
    order = np.argsort(score)
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = label.sum()
    n0 = len(label) - n1
    return (ranks[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def _rank(v):
    o = np.argsort(v)
    r = np.empty(len(v), float)
    r[o] = np.arange(len(v)) + 1.0
    s = v[o]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    ra, rb = _rank(a) - _rank(a).mean(), _rank(b) - _rank(b).mean()
    return float((ra * rb).sum() / np.sqrt((ra * ra).sum() * (rb * rb).sum()))


def load_runs(res_dir):
    import glob
    paths = sorted(glob.glob(os.path.join(res_dir, "run_seed*.npz")))
    if not paths:
        raise SystemExit("no run_seed*.npz in %s" % res_dir)
    return [np.load(p, allow_pickle=True) for p in paths]


def ensemble(runs, split="test"):
    P = np.stack([r["%s_probs" % split] for r in runs])
    pm = P.mean(0)
    y = runs[0]["%s_y" % split]
    subj = runs[0]["%s_subj" % split]
    srt = np.sort(pm, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    pred = pm.argmax(1)
    p_top1 = np.stack([r["%s_probs" % split][np.arange(len(y)), pred] for r in runs])
    u_ens = p_top1.std(0) if len(runs) > 1 else np.zeros(len(y))
    return dict(P=P, p_mean=pm, y=y, subj=subj, margin=margin, pred=pred, u_ens=u_ens)


def logreg_auroc(X, y):
    """两特征 logistic 回归后的 AUROC，用来判断 U 是否在 margin 之外有增量。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if len(np.unique(y)) < 2:
        return np.nan
    Xs = StandardScaler().fit_transform(X)
    m = LogisticRegression(max_iter=1000, C=1.0).fit(Xs, y)
    return float(auroc(m.decision_function(Xs), y))


def boot_indices(subj, rng):
    subs = np.array(sorted(set(subj.tolist())))
    pick = rng.choice(subs, len(subs), replace=True)
    return np.concatenate([np.where(subj == s)[0] for s in pick])


# ---------------------------------------------------------------- 阶段 2：H1
def stage_h1(runs, out_dir, n_boot=400, seed=0):
    d = ensemble(runs)
    y, pred, margin, u, subj = d["y"], d["pred"], d["margin"], d["u_ens"], d["subj"]
    err = (pred != y).astype(int)
    cl = np.array([str(s) for s in subj])

    qs = np.quantile(margin, [0, .2, .4, .6, .8, 1.0])
    edges = np.unique(np.round(qs, 4))
    nb = len(edges) - 1
    idx = np.clip(np.digitize(margin, edges[1:-1]), 0, nb - 1)

    rng = np.random.RandomState(seed)
    rows = []
    for b in range(nb):
        m = idx == b
        rec = dict(bin=b, lo=float(edges[b]), hi=float(edges[b + 1]), n=int(m.sum()))
        if m.sum() >= 30 and 0 < err[m].sum() < m.sum():
            rec["err_rate"] = float(err[m].mean())
            rec["auroc"] = float(auroc(u[m], err[m]))
            rec["spearman"] = float(spearman(u[m], err[m]))
            rec["u_std"] = float(u[m].std())
            rec["u_range"] = float(u[m].max() - u[m].min())
            rec["margin_std"] = float(margin[m].std())
            # 桶内 AUROC 的被试簇自助 CI：区间宽就说明该桶的估计不可靠
            sub_m = cl[m]
            au = []
            for _ in range(n_boot):
                ii = boot_indices(sub_m, rng)
                e2, u2 = err[m][ii], u[m][ii]
                if 0 < e2.sum() < len(e2):
                    au.append(auroc(u2, e2))
            if au:
                rec["auroc_ci95"] = [float(np.percentile(au, 2.5)),
                                     float(np.percentile(au, 97.5))]
        rows.append(rec)

    # 冗余性：U 与 margin 是不是在讲同一件事
    a_margin = float(auroc(-margin, err))
    a_u = float(auroc(u, err)) if 0 < err.sum() < len(err) else np.nan
    a_both = logreg_auroc(np.column_stack([margin, u]), err)
    d_au = []
    for _ in range(n_boot):
        ii = boot_indices(cl, rng)
        e2 = err[ii]
        if 0 < e2.sum() < len(e2):
            d_au.append(auroc(u[ii], e2) - auroc(-margin[ii], e2))
    ci = ([float(np.percentile(d_au, 2.5)), float(np.percentile(d_au, 97.5))]
          if d_au else [None, None])

    # 类内重复：控制类别构成
    per_class = {}
    for c in range(5):
        mc = cl == cl[0]  # placeholder, replaced below
        mc = y == c
        if mc.sum() < 100:
            continue
        per_class[LABEL_NAMES[c]] = dict(
            n=int(mc.sum()), err_rate=float(err[mc].mean()),
            auroc=float(auroc(u[mc], err[mc])) if 0 < err[mc].sum() < mc.sum() else None,
            spearman=float(spearman(u[mc], err[mc])),
            mean_margin=float(margin[mc].mean()), u_std=float(u[mc].std()))

    summary = dict(
        n=len(y), edges=[float(e) for e in edges], bins=rows,
        global_auroc_u=a_u, global_auroc_margin=a_margin, global_auroc_both=a_both,
        delta_auroc_u_minus_margin=a_u - a_margin if not np.isnan(a_u) else None,
        delta_ci95=ci,
        spearman_u_margin=float(spearman(u, margin)),
        spearman_u_err=float(spearman(u, err)),
        spearman_margin_err=float(spearman(margin, err)),
        global_err_rate=float(err.mean()),
        bins_fixed=[],
        per_class=per_class,
    )
    for lo, hi in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        m = (margin >= lo) & (margin < hi)
        rec = dict(lo=lo, hi=hi, n=int(m.sum()))
        if m.sum() >= 30 and 0 < err[m].sum() < m.sum():
            rec.update(err_rate=float(err[m].mean()), auroc=float(auroc(u[m], err[m])),
                       u_std=float(u[m].std()))
        summary["bins_fixed"].append(rec)

    np.savez(os.path.join(out_dir, "h1_data.npz"), y=y, pred=pred, margin=margin,
             u_ens=u, subj=cl, err=err, bin_idx=idx)
    return summary


# ---------------------------------------------------------------- 阶段 3：FCE
def stage_fce(runs, out_dir, n_boot=600, tau=0.9, seed=0):
    """FCE（强制误分类）占比，双口径：

    口径 1（原始比率）ratio = d_pred / d_true，判据 ratio < tau。
        —— 直观，但**被类中心间距污染**：两个类的中心越近，正确样本的 d_true 也越小，
           ratio 天然越大。跨混淆对直接比这个数会把"类中心近"误读成"错误更可恢复"。
    口径 2（几何归一化投影）pos = (d_true^2 - d_pred^2 + D^2) / (2 D^2)，D = ||c_true - c_pred||。
        0 = 落在真类中心，0.5 = 与两中心等距，1 = 落在错类中心。与 D 无关，可跨对比较。
    """
    d = ensemble(runs)
    y, pred, subj = d["y"], d["pred"], d["subj"]
    cl = np.array([str(s) for s in subj])
    E = np.stack([r["test_emb"] for r in runs]).mean(0)
    Etr = np.stack([r["train_emb"] for r in runs]).mean(0)
    ytr, ptr = runs[0]["train_y"], runs[0]["train_pred"]

    cents, ncen, classes = {}, {}, []
    for c in range(5):
        m = (ytr == c) & (ptr == c)
        if m.sum() >= 20:
            cents[c] = Etr[m].mean(0)
            ncen[c] = int(m.sum())
            classes.append(c)
    Dm = np.stack([((E - cents[c]) ** 2).sum(-1) ** 0.5 for c in classes], 1)
    col = {c: j for j, c in enumerate(classes)}
    d_true = Dm[np.arange(len(y)), np.array([col[c] for c in y])]
    d_pred = Dm[np.arange(len(y)), np.array([col[c] for c in pred])]
    err = pred != y
    ratio = d_pred / np.maximum(d_true, 1e-9)

    dd = {}
    for a in classes:
        for b in classes:
            dd[(a, b)] = float(np.linalg.norm(cents[a] - cents[b])) if a != b else 0.0
    Dab = np.array([dd[(int(a), int(b))] for a, b in zip(y, pred)])
    pos = (d_true ** 2 - d_pred ** 2 + Dab ** 2) / (2 * Dab ** 2 + 1e-12)

    def key(a, b):
        lo, hi = sorted((int(a), int(b)))
        return "%d-%d" % (lo, hi)

    pair_arr = np.array([key(y[i], pred[i]) for i in range(len(y))], dtype="<U5")
    groups = {"W-N1": key(0, 1), "N1-N2": key(1, 2), "W-N2": key(0, 2),
              "N2-N3": key(2, 3), "N2-REM": key(2, 4)}

    def stats(mask):
        n = int(mask.sum())
        if n == 0:
            return dict(n_err=0)
        r, p = ratio[mask], pos[mask]
        return dict(n_err=n, median_ratio=float(np.median(r)),
                    frac_lt_0_9=float((r < tau).mean()),
                    frac_dpred_lt_dtrue=float((r < 1.0).mean()),
                    median_pos=float(np.median(p)),
                    frac_pos_gt_0_5=float((p > 0.5).mean()),
                    frac_pos_gt_0_75=float((p > 0.75).mean()),
                    center_dist=float(np.median(Dab[mask])))

    rows = {}
    for name, pr in groups.items():
        mask = err & (pair_arr == pr)
        rows[name] = stats(mask)
        rows[name]["share_of_all_err"] = float(mask.sum() / max(err.sum(), 1))
        # 参照：该对两类的**正确分类**样本落在 a→b 轴上的位置（应集中在 0 一端）
        if rows[name]["n_err"]:
            a, b = [int(v) for v in pr.split("-")]
            ref = []
            for c, o in ((a, b), (b, a)):
                m = (~err) & (y == c)
                if m.sum() and o in col:
                    pp = (Dm[m, col[c]] ** 2 - Dm[m, col[o]] ** 2 + dd[(c, o)] ** 2) \
                        / (2 * dd[(c, o)] ** 2)
                    ref.append(pp)
            ref = np.concatenate(ref) if ref else np.array([])
            if ref.size:
                rows[name]["ref_correct_median_pos"] = float(np.median(ref))
                rows[name]["ref_correct_frac_pos_gt_0_75"] = float((ref > 0.75).mean())
    rows["ALL_ERRORS"] = stats(err)
    rows["ALL_ERRORS"]["share_of_all_err"] = 1.0

    # 置换基线：打乱标签后同一判据下的"结构性"比例（口径 1 专用）
    rng = np.random.RandomState(seed)
    null = []
    for _ in range(50):
        m = err & (rng.permutation(y) != pred)
        if m.sum() >= 10:
            null.append(float((ratio[m] < tau).mean()))
    rows["PERMUTATION_NULL"] = dict(n_err=len(null),
                                    frac_lt_0_9=float(np.mean(null)) if null else None,
                                    note="标签打乱后、同样判错样本的 frac(ratio<tau)")

    # 关键对比：W-N1 vs N2-N3，两个口径都做（被试簇自助）
    # 注意 boot_indices 返回的索引长度 ≠ n（被试被重复抽到时更长），必须先 v[ii] 再取布尔
    mA = err & (pair_arr == groups["W-N1"])
    mB = err & (pair_arr == groups["N2-N3"])
    metrics = {"raw_frac": (ratio, lambda v: float((v < tau).mean())),
               "median_pos": (pos, lambda v: float(np.median(v))),
               "frac_pos_gt_0_75": (pos, lambda v: float((v > 0.75).mean()))}
    contrasts = {}
    for nm, (v, fn) in metrics.items():
        ds = []
        for _ in range(n_boot):
            ii = boot_indices(cl, rng)
            vi = v[ii]
            a2, b2 = mA[ii], mB[ii]
            if a2.sum() >= 5 and b2.sum() >= 5:
                ds.append(fn(vi[a2]) - fn(vi[b2]))
        contrasts[nm] = dict(
            WN1=fn(v[mA]), N2N3=fn(v[mB]),
            diff=float(fn(v[mA]) - fn(v[mB])),
            ci95=([float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
                  if ds else [None, None]))

    summary = dict(groups=rows, tau_for_contrast=tau, n_test=int(len(y)),
                   n_err=int(err.sum()), contrasts_WN1_vs_N2N3=contrasts,
                   center_correct_n={LABEL_NAMES[c]: ncen[c] for c in classes},
                   diff_WN1_minus_N2N3=contrasts["raw_frac"]["diff"],
                   diff_ci95=contrasts["raw_frac"]["ci95"],
                   note=("两个口径。frac_lt_0.9 = 错误样本中 d_pred < 0.9·d_true 的比例（直观但受类中心间距污染）；"
                         "median_pos/frac_pos_gt_0.75 = 沿真类→错类轴的归一化位置（0 真类中心 / 0.5 等距 / 1 错类中心），"
                         "跨对可比。ref_correct_* 为该对两类正确样本在同一轴上的位置参照"
                         "（正确样本 d_true==d_pred，故只能按类中心距离另算）。"
                         "判据须两者一致才可下结论。"))
    np.savez(os.path.join(out_dir, "fce_data.npz"), ratio=ratio, pos=pos,
             d_true=d_true, d_pred=d_pred, Dab=Dab, err=err, y=y, pred=pred, subj=cl)
    return summary


# ---------------------------------------------------------------- 阶段 4：弃权
def stage_abstain(runs, out_dir, target_cov=0.85, n_random=300, n_boot=400, seed=0):
    """三策略对比。核心陷阱：

    1. 收益必须与**同覆盖率随机弃权**比，否则"弃掉一部分样本后准确率上升"是算术必然。
    2. 条件化只能用**预测**类别决定是否弃权（用真标签即泄漏）。
    3. 边界子集不能用整体准确率评价：B 会优先弃掉预测为 W/N1 的样本，
       剩下的边界样本整体准确率必然趋 0。要看"真 W/N1 且仍预测为 W/N1"内部的 W↔N1 混淆率。
    4. **预算可行性**：预测为 W/N1 的样本只占测试集约 13%，若弃权预算（15%）大于该层规模，
       B 策略会被迫把整层弃光，边界可读性无从谈起 —— 这不是"H3 不成立"，
       而是"该预算下 H3 不可检验"。必须报告可行区（cov 下限）。
    """
    d = ensemble(runs)
    y, pred, margin, subj = d["y"], d["pred"], d["margin"], d["subj"]
    cl = np.array([str(s) for s in subj])
    n = len(y)
    rng = np.random.RandomState(seed)
    k_keep = int(round(target_cov * n))
    order = np.argsort(margin)
    is_b = np.isin(pred, [0, 1])
    cand = np.where(is_b)[0]
    cand = cand[np.argsort(margin[cand])]
    wn1 = np.isin(y, [0, 1])

    def keep_A_of(drop_n):
        k = np.ones(n, bool)
        k[order[:drop_n]] = False
        return k

    def keep_B_of(drop_n):
        db = set(cand[:drop_n].tolist())
        if len(db) < drop_n:                       # 层内不够，剩下的额度退回全局顺序
            rest = np.array([i for i in order if i not in db])
            db.update(rest[:drop_n - len(db)].tolist())
        k = np.ones(n, bool)
        k[list(db)] = False
        return k, db

    def boundary_confusion(keep):
        sel = keep & wn1 & is_b
        if sel.sum() == 0:
            return None, 0
        return float((pred[sel] != y[sel]).mean()), int(sel.sum())

    drop = n - k_keep
    keep_A = keep_A_of(drop)
    keep_B, drop_B = keep_B_of(drop)

    acc_C = []
    for _ in range(n_random):
        k = np.ones(n, bool)
        k[rng.choice(n, drop, replace=False)] = False
        acc_C.append(float((pred[k] == y[k]).mean()))
    acc_C = np.array(acc_C)

    conf_A, nA = boundary_confusion(keep_A)
    conf_B, nB = boundary_confusion(keep_B)

    # B - A 的配对自助（同一批被试重采样，两策略在同一子样本上比较）
    def paired_delta(kA, kB):
        ds = []
        for _ in range(n_boot):
            ii = boot_indices(cl, rng)
            a = float((pred[ii][kA[ii]] == y[ii][kA[ii]]).mean())
            b = float((pred[ii][kB[ii]] == y[ii][kB[ii]]).mean())
            ds.append(b - a)
        return ([float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
                if ds else [None, None])

    dci = paired_delta(keep_A, keep_B)

    # 风险-覆盖率曲线（含边界保留数，用来判断 B 是否还有可读的边界样本）
    covs = np.arange(0.50, 1.0001, 0.02)
    curve = []
    for cov in covs:
        kk = int(round(cov * n))
        dp = n - kk
        ka = keep_A_of(dp)
        kb, _ = keep_B_of(dp)
        cA = float((pred[ka] == y[ka]).mean())
        cB = float((pred[kb] == y[kb]).mean())
        rs = []
        for _ in range(30):
            kr = np.ones(n, bool)
            kr[rng.choice(n, dp, replace=False)] = False
            rs.append(float((pred[kr] == y[kr]).mean()))
        curve.append(dict(cov=float(cov), drop=int(dp), acc_A=cA, acc_B=cB,
                          acc_C=float(np.mean(rs)),
                          n_bound_ret_A=int((ka & wn1 & is_b).sum()),
                          n_bound_ret_B=int((kb & wn1 & is_b).sum()),
                          conf_A=boundary_confusion(ka)[0],
                          conf_B=boundary_confusion(kb)[0]))

    deltas = np.array([c["acc_B"] - c["acc_A"] for c in curve])
    best = int(np.argmax(deltas))
    best_cov = float(curve[best]["cov"])
    kb_best, _ = keep_B_of(n - int(round(best_cov * n)))
    ka_best = keep_A_of(n - int(round(best_cov * n)))
    best_ci = paired_delta(ka_best, kb_best)

    # 预算可行性：预算 < 预测边界层规模时 B 才可能保留边界样本
    n_pred_b = int(is_b.sum())
    cov_min_feasible = 1.0 - (n_pred_b - 1) / float(n)

    # 匹配保留量对照：B 的边界保留集是否只是 A 的子集？
    # 若是，则"B 的边界可读性提升"必然等价于"B 保留了更少的边界样本"——
    # 因为两者都按 margin 排序，条件化只改变预算分摊到哪一层，不改变层内的保留顺序。
    matched = []
    for cv, c in zip(covs, curve):
        dp = c["drop"]
        kb = keep_B_of(dp)[0]
        ka = keep_A_of(dp)
        sb = set(np.where(kb & wn1 & is_b)[0].tolist())
        if not sb:
            continue
        sa = np.where(ka & wn1 & is_b)[0]
        sa = sa[np.argsort(-margin[sa])][:len(sb)]      # A 限制到同样个数的最高 margin 边界样本
        matched.append(dict(cov=float(cv), n_B=len(sb), n_A=int((ka & wn1 & is_b).sum()),
                            subset=bool(sb.issubset(set(np.where(ka & wn1 & is_b)[0].tolist()))),
                            conf_B=float((pred[list(sb)] != y[list(sb)]).mean()),
                            conf_A_matched=float((pred[sa] != y[sa]).mean())))

    res = dict(
        coverage=float(k_keep / n), n=int(n), n_boundary_true=int(wn1.sum()),
        acc_A=float((pred[keep_A] == y[keep_A]).mean()),
        acc_B=float((pred[keep_B] == y[keep_B]).mean()),
        acc_C_mean=float(acc_C.mean()),
        acc_C_ci95=[float(np.percentile(acc_C, 2.5)), float(np.percentile(acc_C, 97.5))],
        delta_B_minus_A=float((pred[keep_B] == y[keep_B]).mean() -
                              (pred[keep_A] == y[keep_A]).mean()),
        delta_B_minus_A_ci95=dci,
        frac_budget_on_boundary_B=float(len([i for i in drop_B if is_b[i]]) / max(drop, 1)),
        wn1_intra_conf_A=conf_A, wn1_intra_conf_B=conf_B,
        wn1_retained_A=nA, wn1_retained_B=nB,
        n_pred_boundary=n_pred_b,
        stratum_share=float(n_pred_b / n),
        cov_min_feasible=float(cov_min_feasible),
        target_cov_feasible=bool(target_cov >= cov_min_feasible),
        curve_best_cov=best_cov,
        curve_best_delta=float(deltas[best]),
        curve_best_delta_ci95=best_ci,
        curve=curve,
        n_wn1_both=int((wn1 & is_b).sum()),
        matched_boundary=matched,
        b_subset_of_a=bool(matched and all(m["subset"] for m in matched)),
        conf_matched_equal=bool(matched and all(
            abs(m["conf_B"] - m["conf_A_matched"]) < 1e-9 for m in matched)),
    )
    res["note_boundary"] = ("wn1_intra_conf = 真 W/N1 且仍预测为 W/N1 的样本里，W↔N1 判错的比例；"
                           "不能用整体准确率，因为 B 策略会弃掉预测为 W/N1 的样本。"
                           "wn1_retained_B = 0 表示该覆盖率下边界层已被整层弃光，H3 不可检验。")
    np.savez(os.path.join(out_dir, "abstain_data.npz"), y=y, pred=pred, margin=margin,
             subj=cl, keep_A=keep_A, keep_B=keep_B, covs=covs,
             cA=np.array([c["acc_A"] for c in curve]), cB=np.array([c["acc_B"] for c in curve]),
             cC=np.array([c["acc_C"] for c in curve]),
             nBoundA=np.array([c["n_bound_ret_A"] for c in curve]),
             nBoundB=np.array([c["n_bound_ret_B"] for c in curve]),
             accs_C=acc_C, wn1=wn1)
    return res


# ---------------------------------------------------------------- 阶段 3.5：代理对照
def stage_proxy(runs, out_dir, n_boot=400, target_seed=0):
    """把不确定性代理换成 MC dropout 的跨 pass std（以及平均预测分布的熵），
    重跑同一套 H1 口径。

    目的：判断「U 在 margin 之外没有增量信息、桶内 AUROC 塌到 0.5」
    究竟是**任务/模型特性**，还是**集成离散度这个代理的特性**。
    若换代理后结论不变 → 代理无关，可以写成任务层结论；
    若换代理后结论变了 → 原结论必须收敛为「集成离散度特定」。
    """
    d = ensemble(runs)
    y, pred, margin, u_ens, subj = d["y"], d["pred"], d["margin"], d["u_ens"], d["subj"]
    cl = np.array([str(s) for s in subj])
    err = (pred != y).astype(int)
    cl_i = cl.astype(str)

    MC = np.stack([r["test_mc_probs"] for r in runs])        # (S, T, n, 5)
    rows = np.arange(len(y))
    u_mc = MC[:, :, rows, pred].std(1).mean(0)               # 跨 pass std，再跨 seed 平均
    pm = d["p_mean"]
    ent = -(pm * np.log(np.clip(pm, 1e-12, 1.0))).sum(1)      # 平均预测分布的熵

    a_margin = float(auroc(-margin, err))
    proxies = {}
    for name, v in (("mc_dropout", u_mc), ("entropy", ent), ("ens_std", u_ens)):
        rng = np.random.RandomState(target_seed + 1)
        ds = []
        for _ in range(n_boot):
            ii = boot_indices(cl, rng)
            e2, v2, m2 = err[ii], v[ii], margin[ii]
            if 0 < e2.sum() < len(e2):
                ds.append(auroc(v2, e2) - auroc(-m2, e2))
        proxies[name] = dict(
            auroc=float(auroc(v, err)),
            auroc_both_with_margin=logreg_auroc(np.column_stack([margin, v]), err),
            gain_over_margin=float(logreg_auroc(np.column_stack([margin, v]), err) - a_margin),
            delta_vs_margin=float(auroc(v, err) - a_margin),
            delta_ci95=([float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
                        if ds else [None, None]),
            spearman_vs_ens_std=float(spearman(v, u_ens)),
            spearman_vs_margin=float(spearman(v, margin)),
            spearman_vs_err=float(spearman(v, err)),
            u_std=float(np.std(v)),
        )

    qs = np.quantile(margin, [0, .2, .4, .6, .8, 1.0])
    edges = np.unique(np.round(qs, 4))
    bidx = np.clip(np.digitize(margin, edges[1:-1]), 0, len(edges) - 2)
    bins = []
    for b in range(len(edges) - 1):
        m = bidx == b
        rec = dict(bin=b, lo=float(edges[b]), hi=float(edges[b + 1]), n=int(m.sum()))
        if m.sum() >= 30 and 0 < err[m].sum() < m.sum():
            rec.update(err_rate=float(err[m].mean()), n_err=int(err[m].sum()),
                       reliable=bool(err[m].sum() >= 15),
                       auroc_ens=float(auroc(u_ens[m], err[m])),
                       auroc_mc=float(auroc(u_mc[m], err[m])),
                       auroc_ent=float(auroc(ent[m], err[m])),
                       u_ens_std=float(u_ens[m].std()), u_mc_std=float(u_mc[m].std()))
        bins.append(rec)

    summary = dict(n=int(len(y)), auroc_margin=a_margin, proxies=proxies, bins=bins,
                   note=("三个代理在完全相同的数据与 margin 分桶下比较。"
                         "gain_over_margin = 两特征 logistic AUROC − 仅 margin 的 AUROC，"
                         "是用来判断「代理是否在 margin 之外还有增量信息」的关键量。"))
    np.savez(os.path.join(out_dir, "proxy_data.npz"), y=y, pred=pred, margin=margin,
             err=err, u_ens=u_ens, u_mc=u_mc, ent=ent, subj=cl, bin_idx=bidx)
    return summary


# ---------------------------------------------------------------- 阶段 5：连续轴
EPOCH_SEC = 30.0


def build_axis(proc_dir, res_dir):
    """重建测试帧在**原始记录内**的两个连续坐标。

    到最近分期转换点的距离（秒）—— 这是 Track 3 里「time-to-onset」在分期任务上的
    自然对应物：那边是「距离目标事件的时长」，这里是「距离最近一次分期切换的时长」。
    另一个是记录内位置（自睡眠起点起的秒数），用作稳健性对照轴。

    顺序必须与 train.py 的 load_all 一致（sorted glob 后拼接），否则概率对不上帧。
    """
    files = sorted(glob.glob(os.path.join(proc_dir, "*.npz")))
    ys, ss, dd, pp = [], [], [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        y = d["y"].astype(int)
        n = len(y)
        tr = np.where(np.diff(y) != 0)[0] + 1
        k = np.arange(n)
        yy = (np.abs(k[:, None] - tr[None, :]).min(1) if len(tr) else np.full(n, n))
        ys.append(y)
        ss.append(np.repeat(str(d["subject"]), n))
        dd.append(yy)
        pp.append(k)
    all_y, all_s = np.concatenate(ys), np.concatenate(ss)
    split = json.load(open(os.path.join(res_dir, "split.json"), encoding="utf-8"))
    m = np.isin(all_s, split["subjects_test"])
    return (np.concatenate(dd)[m] * EPOCH_SEC, np.concatenate(pp)[m] * EPOCH_SEC,
            all_y[m])


def _zero_cross(x, y):
    """返回 y 穿过 0 的位置（线性插值）。全程同号则返回空列表。"""
    out = []
    for i in range(len(y) - 1):
        if y[i] * y[i + 1] < 0:
            t = abs(y[i]) / (abs(y[i]) + abs(y[i + 1]))
            out.append(float(x[i] + t * (x[i + 1] - x[i])))
    return out


def stage_axis(runs, out_dir, proc_dir="data/proc", n_boot=400, seed=0,
               edges_sec=(0, 30, 60, 90, 180, 300, 600, 1200)):
    """沿「到最近分期转换点的距离」条件化，检验 Track 3 的结构能否复现。

    Track 3（回归）的结构是：不确定性对误差的相关性在**边界窄带内为正**，
    越过某个零穿越点后**反号**。若该结构任务无关，这里应当同样出现：
    边界窄带 ρ>0，稳定区 ρ<0。

    三个必须一起报的量，缺一个就会误判：
      1. 该档内信号的 AUROC（不是全局 AUROC）；
      2. 该档内信号的**离散度**（若塌到 0，低 AUROC 属范围限制而非失效）；
      3. 该档内**所有**信号的表现 —— 若 margin 也一起塌，就不能说「U 在此失效」。
    """
    d = ensemble(runs)
    y, pred, margin, u_ens, subj = d["y"], d["pred"], d["margin"], d["u_ens"], d["subj"]
    cl = np.array([str(v) for v in subj])
    dist_s, pos_s, y_axis = build_axis(proc_dir, out_dir)
    assert len(dist_s) == len(y) and bool((y_axis == y).all()), "轴与预测顺序不一致"

    err = (pred != y).astype(float)
    pm = d["p_mean"]
    rows = np.arange(len(y))
    sev = -np.log(np.clip(pm[rows, y], 1e-12, 1.0))       # 误差严重度（连续版）
    MC = np.stack([r["test_mc_probs"] for r in runs])
    u_mc = MC[:, :, rows, pred].std(1).mean(0)
    ent = -(pm * np.log(np.clip(pm, 1e-12, 1.0))).sum(1)

    # 方向统一成「值越大越可能出错」
    sig = {"ens_std": u_ens, "neg_margin": -margin, "mc_dropout": u_mc, "entropy": ent}
    rng = np.random.RandomState(seed)

    def bin_stats(mask):
        rec = dict(n=int(mask.sum()), n_err=int(err[mask].sum()))
        if rec["n_err"] < 5 or rec["n"] - rec["n_err"] < 5:
            rec["reliable"] = False
            return rec
        rec["reliable"] = True
        rec["err_rate"] = float(err[mask].mean())
        rec["sev_mean"] = float(sev[mask].mean())
        for k, v in sig.items():
            rec["auroc_" + k] = float(auroc(v[mask], err[mask]))
            rec["std_" + k] = float(np.std(v[mask]))
        ds = []
        for _ in range(n_boot):
            ii = boot_indices(cl, rng)
            m2 = mask[ii]
            if m2.sum() > 10 and 0 < err[ii][m2].sum() < m2.sum():
                ds.append(auroc(u_ens[ii][m2], err[ii][m2]))
        rec["auroc_u_ci95"] = ([float(np.percentile(ds, 2.5)),
                                float(np.percentile(ds, 97.5))] if ds else None)
        return rec

    bins = []
    for i in range(len(edges_sec) - 1):
        lo, hi = edges_sec[i], edges_sec[i + 1]
        m = (dist_s >= lo) & (dist_s < hi)
        r = bin_stats(m)
        r.update(lo=float(lo), hi=float(hi))
        r["class_mix"] = np.bincount(y[m], minlength=5).tolist() if r["n"] else []
        bins.append(r)

    # 边界带 vs 内部：配对自助（同一批被试重采样）
    bnd = dist_s < 60
    inner = dist_s >= 300
    contrasts = {}
    for k, v in sig.items():
        diffs = []
        for _ in range(n_boot):
            ii = boot_indices(cl, rng)
            a, b = bnd[ii], inner[ii]
            if a.sum() > 10 and 0 < err[ii][a].sum() < a.sum() and b.sum() > 10:
                diffs.append(auroc(v[ii][a], err[ii][a]) - auroc(v[ii][b], err[ii][b]))
        contrasts[k] = dict(
            boundary=float(auroc(v[bnd], err[bnd])),
            interior=float(auroc(v[inner], err[inner])),
            diff=float(auroc(v[bnd], err[bnd]) - auroc(v[inner], err[inner])),
            ci95=([float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
                  if diffs else [None, None]))

    # ---- 类别构成混杂：W/N1 几乎不可能距转换点 300 s 以上，故「内部」天然无 W/N1。
    # 因此上面的边界 vs 内部对比实为「边界 vs 稳定 N2/N3/REM」，必须补两件事：
    #   (a) 只在两带都存在的类别内比较；(b) DiD（U 与 margin 的劣化幅度之差）。
    both = [c for c in range(5) if (bnd & (y == c)).sum() >= 20
            and (inner & (y == c)).sum() >= 20]
    m_both = np.isin(y, both)
    cs = {"all_frames": np.ones(len(y), bool), "classes_in_both_bands": m_both}
    class_matched = {}
    for nm, base in cs.items():
        mb, mi = bnd & base, inner & base
        rows_c = {}
        for k, v in sig.items():
            rows_c[k] = dict(
                boundary=float(auroc(v[mb], err[mb])),
                interior=float(auroc(v[mi], err[mi])),
                diff=float(auroc(v[mb], err[mb]) - auroc(v[mi], err[mi])))
        did = []
        for _ in range(n_boot):
            ii = boot_indices(cl, rng)
            a, b = mb[ii], mi[ii]
            if (a.sum() > 10 and 0 < err[ii][a].sum() < a.sum()
                    and b.sum() > 10 and 0 < err[ii][b].sum() < b.sum()):
                du = auroc(u_ens[ii][a], err[ii][a]) - auroc(u_ens[ii][b], err[ii][b])
                dm = auroc(-margin[ii][a], err[ii][a]) - auroc(-margin[ii][b], err[ii][b])
                did.append(du - dm)
        rows_c["DiD_u_minus_margin"] = dict(
            value=float(rows_c["ens_std"]["diff"] - rows_c["neg_margin"]["diff"]),
            ci95=([float(np.percentile(did, 2.5)), float(np.percentile(did, 97.5))]
                  if did else [None, None]))
        rows_c["n_boundary"] = int(mb.sum())
        rows_c["n_interior"] = int(mi.sum())
        rows_c["n_err_boundary"] = int(err[mb].sum())
        rows_c["n_err_interior"] = int(err[mi].sum())
        class_matched[nm] = rows_c

    # 滑动窗局部 Spearman（这才是 Track 3 做的量，不是分桶 AUROC）
    o = np.argsort(dist_s)
    ds_, us_, ss_, ms_ = dist_s[o], u_ens[o], sev[o], margin[o]
    W, step = 300, 50
    curve = []
    if len(o) > W:
        for st in range(0, len(o) - W + 1, step):
            sl = slice(st, st + W)
            curve.append(dict(center=float(np.median(ds_[sl])),
                              lo=float(ds_[sl][0]), hi=float(ds_[sl][-1]),
                              rho_u_sev=float(spearman(us_[sl], ss_[sl])),
                              rho_m_sev=float(spearman(ms_[sl], ss_[sl])),
                              rho_u_margin=float(spearman(us_[sl], ms_[sl])),
                              u_std=float(np.std(us_[sl])),
                              marg_std=float(np.std(ms_[sl]))))
    cz = _zero_cross([c["center"] for c in curve], [c["rho_u_sev"] for c in curve])

    # 边界带内部的单调性检查（AUROC 掉到 0.5 附近常是非单调，而非无信息）
    quint = []
    if bnd.sum() > 20:
        q = np.quantile(u_ens[bnd], [0, .2, .4, .6, .8, 1.0])
        for i in range(5):
            m = bnd & (u_ens >= q[i]) & ((u_ens <= q[i + 1]) if i == 4 else (u_ens < q[i + 1]))
            quint.append(dict(q=i, n=int(m.sum()),
                              err_rate=float(err[m].mean()) if m.sum() else None))

    # 稳健性对照轴：记录内四等分
    quarters = []
    for i in range(4):
        lo, hi = np.quantile(pos_s, [i / 4.0, (i + 1) / 4.0])
        m = (pos_s >= lo) & (pos_s <= hi if i == 3 else pos_s < hi)
        r = bin_stats(m)
        r.update(lo=float(lo), hi=float(hi))
        quarters.append(r)

    # 逐类（仅在两带都有 ≥20 帧的类），供判断混杂程度
    per_class = []
    for c in range(5):
        mb, mi = bnd & (y == c), inner & (y == c)
        rec = dict(cls=LABEL_NAMES[c], n_boundary=int(mb.sum()), n_interior=int(mi.sum()),
                   n_err_boundary=int(err[mb].sum()), n_err_interior=int(err[mi].sum()))
        for tag, mask in (("boundary", mb), ("interior", mi)):
            if mask.sum() >= 20 and 5 <= err[mask].sum() <= mask.sum() - 5:
                rec["auroc_u_" + tag] = float(auroc(u_ens[mask], err[mask]))
                rec["auroc_margin_" + tag] = float(auroc(-margin[mask], err[mask]))
        per_class.append(rec)

    summary = dict(
        axis="seconds_to_nearest_stage_transition",
        n=int(len(y)), edges_sec=[float(v) for v in edges_sec], bins=bins,
        contrasts_boundary_vs_interior=contrasts,
        boundary_def="dist<60s", interior_def="dist>=300s",
        boundary_class_mix=np.bincount(y[bnd], minlength=5).tolist(),
        interior_class_mix=np.bincount(y[inner], minlength=5).tolist(),
        class_matched=class_matched, classes_in_both_bands=[LABEL_NAMES[c] for c in both],
        per_class=per_class,
        curve=curve, zero_crossings_sec=cz,
        rho_u_sev_min=float(min(c["rho_u_sev"] for c in curve)) if curve else None,
        rho_u_sev_max=float(max(c["rho_u_sev"] for c in curve)) if curve else None,
        quintiles_boundary=quint, quarters_of_record=quarters,
        note=("Track 3 的结构 = 「ρ(U,误差) 在边界窄带为正、越过零穿越点后反号」。"
              "本阶段直接检验该结构在分类任务上是否出现。"
              "zero_crossings_sec 为空 = 局部 ρ 全程同号，该结构未复现。"
              "低 AUROC 必须同时看 std_* 列：std 塌缩属范围限制，std 正常则是真的排序失效。"
              "关键混杂：W/N1 极少连续超过 300 s，故 interior 带内没有 W/N1 帧，"
              "「边界 vs 内部」实为「边界 vs 稳定 N2/N3/REM」；class_matched 给出仅在三类内的对照与 DiD。"),
    )
    np.savez(os.path.join(out_dir, "axis_data.npz"), dist_s=dist_s, pos_s=pos_s,
             y=y, pred=pred, err=err, sev=sev, margin=margin, u_ens=u_ens,
             u_mc=u_mc, ent=ent, subj=cl)
    return summary


# ---------------------------------------------------------------- 出图
def make_figs(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160})

    h = np.load(os.path.join(out_dir, "h1_data.npz"), allow_pickle=True)
    margin, u, err, idx = h["margin"], h["u_ens"], h["err"], h["bin_idx"]
    nb = int(idx.max()) + 1
    xs, errs, aucs, los, his, us = [], [], [], [], [], []
    for b in range(nb):
        m = idx == b
        if m.sum() < 30:
            continue
        xs.append(float(np.median(margin[m])))
        errs.append(float(err[m].mean()))
        a = auroc(u[m], err[m])
        aucs.append(a if not np.isnan(a) else np.nan)
        us.append(float(u[m].std()))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].bar(range(len(xs)), errs, color="#4C72B0")
    axes[0].set_xticks(range(len(xs)))
    axes[0].set_xticklabels(["%.2f" % x for x in xs], fontsize=7)
    axes[0].set_xlabel("margin (bin median)")
    axes[0].set_ylabel("error rate")
    axes[0].set_title("(a) error rate by margin bin")
    axes[1].plot(range(len(aucs)), aucs, "o-", color="#C44E52")
    axes[1].axhline(0.5, ls="--", c="gray", lw=1)
    axes[1].set_xticks(range(len(aucs)))
    axes[1].set_xticklabels(["%.2f" % x for x in xs], fontsize=7)
    axes[1].set_ylim(0.2, 0.8)
    axes[1].set_xlabel("margin (bin median)")
    axes[1].set_ylabel("AUROC(U ; error) within bin")
    axes[1].set_title("(b) within-bin discrimination")
    axes[2].bar(range(len(us)), us, color="#55A868")
    axes[2].set_xticks(range(len(us)))
    axes[2].set_xticklabels(["%.2f" % x for x in xs], fontsize=7)
    axes[2].set_xlabel("margin (bin median)")
    axes[2].set_ylabel("std of U within bin")
    axes[2].set_title("(c) why (b) collapses: variance loss")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_margin_bins.png"))
    plt.close(fig)

    f = np.load(os.path.join(out_dir, "fce_data.npz"), allow_pickle=True)
    summ = json.load(open(os.path.join(out_dir, "summary.json"), encoding="utf-8"))
    g = summ["fce"]["groups"]
    names = [k for k in ["W-N1", "N1-N2", "W-N2", "N2-N3", "N2-REM"]
             if g.get(k, {}).get("n_err")]
    vals = [g[k]["frac_lt_0_9"] for k in names]
    ns = [g[k]["n_err"] for k in names]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0))

    ax = axes[0]
    bars = ax.bar(range(len(names)), vals, color="#55A868")
    null = g["PERMUTATION_NULL"]["frac_lt_0_9"]
    ax.axhline(null, ls="--", c="gray", lw=1, label="permutation null (%.2f)" % null)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["%s\n(n=%d)" % (k, v) for k, v in zip(names, ns)], fontsize=8)
    ax.set_xlabel("confusion pair (sorted class ids)")
    ax.set_ylabel("frac($d_{pred} < 0.9\\,d_{true}$)")
    ax.set_title("(a) raw distance ratio — confounded by class spacing")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, "%.2f" % v, ha="center", fontsize=7)

    ax = axes[1]
    pos, yy, pp, err = f["pos"], f["y"], f["pred"], f["err"]
    key = np.array(["%d-%d" % tuple(sorted((int(a), int(b)))) for a, b in zip(yy, pp)])
    pk = {"W-N1": (0, 1), "N1-N2": (1, 2), "W-N2": (0, 2), "N2-N3": (2, 3), "N2-REM": (2, 4)}
    data, refs = [], []
    for nm in names:
        k = "%d-%d" % tuple(sorted(pk[nm]))
        data.append(pos[err & (key == k)])
        refs.append(g[nm].get("ref_correct_median_pos", np.nan))
    bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True,
                    medianprops=dict(color="#22333b", lw=1.4))
    for p in bp["boxes"]:
        p.set_facecolor("#9ec9e2")
        p.set_edgecolor("#4C72B0")
    ax.axhline(0.5, ls="--", c="gray", lw=1)
    ax.plot(range(1, len(names) + 1), refs, "d", c="#C44E52", ms=5,
            label="correct-sample reference")
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(["%s\n(n=%d)" % (k, v) for k, v in zip(names, ns)], fontsize=8)
    ax.set_xlabel("confusion pair (sorted class ids)")
    ax.set_ylabel("normalised position on true→pred axis")
    ax.set_title("(b) geometry-normalised position (comparable across pairs)")
    ax.set_ylim(-0.1, 1.15)
    ax.text(0.5, 0.035, "0 = true centre    0.5 = equidistant    1 = wrong centre",
            transform=ax.transAxes, fontsize=7, color="#555", ha="center")
    ax.legend(frameon=False, fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_fce.png"))
    plt.close(fig)

    a = np.load(os.path.join(out_dir, "abstain_data.npz"), allow_pickle=True)
    sa = summ["abstain"]
    crv = sa["curve"]
    cv = [c["cov"] for c in crv]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.9))
    ax = axes[0]
    ax.axvspan(0.50, sa["cov_min_feasible"], color="#f0f0f0", zorder=0)
    ax.plot(cv, [c["acc_A"] for c in crv], "-", label="A global margin", color="#4C72B0")
    ax.plot(cv, [c["acc_B"] for c in crv], "-", label="B conditional (W/N1)", color="#C44E52")
    ax.plot(cv, [c["acc_C"] for c in crv], "--", label="C random", color="gray")
    ax.axvline(sa["coverage"], ls=":", c="k", lw=1)
    i_best = int(np.argmin([abs(c["cov"] - sa["curve_best_cov"]) for c in crv]))
    ax.plot([cv[i_best]], [crv[i_best]["acc_B"]], "o", mfc="none", mec="#C44E52", ms=8)
    ax.annotate("max Δ(B−A)=%+.3f" % sa["curve_best_delta"],
                xy=(cv[i_best], crv[i_best]["acc_B"]), xytext=(10, -26),
                textcoords="offset points", fontsize=6.5, color="#C44E52", ha="left",
                bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.text(sa["cov_min_feasible"] - 0.006, 0.955,
            "B wipes out the whole\nboundary stratum here", fontsize=6.5, color="#777",
            ha="right", va="top")
    ax.set_xlabel("coverage")
    ax.set_ylabel("accuracy on retained")
    ax.set_title("(a) risk-coverage (grey = budget exceeds boundary stratum)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")

    ax = axes[1]
    ax.plot(cv, [np.nan if c["n_bound_ret_A"] == 0 else c["conf_A"] for c in crv],
            "-", color="#4C72B0", label="A global")
    ax.plot(cv, [np.nan if c["n_bound_ret_B"] == 0 else c["conf_B"] for c in crv],
            "-", color="#C44E52", label="B conditional")
    ax2 = ax.twinx()
    ax2.plot(cv, [c["n_bound_ret_A"] for c in crv], ":", color="#4C72B0", lw=1)
    ax2.plot(cv, [c["n_bound_ret_B"] for c in crv], ":", color="#C44E52", lw=1)
    ax2.set_ylabel("boundary samples retained (dotted)", fontsize=7)
    ax2.tick_params(labelsize=7)
    ax.set_xlabel("coverage")
    ax.set_ylabel("W↔N1 confusion rate (retained)")
    ax.set_title("(b) boundary readability — empty where stratum wiped out")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_risk_coverage.png"))
    plt.close(fig)

    # ---------------------------------------------------------------- fig4 代理对照
    sp = summ.get("proxy")
    if sp:
        pb = [b for b in sp["bins"] if "auroc_ens" in b]
        lab = ["%.2f-%.2f\n(n_err=%d)" % (b["lo"], b["hi"], b["n_err"]) for b in pb]
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9))
        ax = axes[0]
        for key, col, nm in (("auroc_ens", "#4C72B0", "ensemble std"),
                             ("auroc_mc", "#C44E52", "MC dropout"),
                             ("auroc_ent", "#55A868", "entropy")):
            ax.plot(range(len(pb)), [b[key] for b in pb], "o-", color=col, label=nm,
                    mfc="white" if False else col)
        for i, b in enumerate(pb):
            if not b.get("reliable", True):
                ax.axvspan(i - 0.4, i + 0.4, color="#f4f4f4", zorder=0)
        ax.axhline(0.5, ls="--", c="gray", lw=1)
        ax.set_xticks(range(len(pb)))
        ax.set_xticklabels(lab, fontsize=7)
        ax.set_ylim(0.2, 0.85)
        ax.set_xlabel("margin bin")
        ax.set_ylabel("AUROC(proxy ; error) within bin")
        ax.set_title("(a) within-bin signal differs by proxy")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        ax.text(0.99, 0.02, "grey = n_err<15 (unusable)", transform=ax.transAxes,
                fontsize=6.5, color="#777", ha="right")

        ax = axes[1]
        names = ["ens_std", "mc_dropout", "entropy"]
        gains = [sp["proxies"][n]["gain_over_margin"] for n in names]
        cols = ["#4C72B0", "#C44E52", "#55A868"]
        bars = ax.bar(range(3), gains, color=cols, width=0.55)
        ax.axhline(0, c="k", lw=0.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["%s\nAUROC=%.3f" % (n, sp["proxies"][n]["auroc"]) for n in names],
                           fontsize=7)
        ax.set_ylabel("ΔAUROC from adding proxy to margin")
        ax.set_title("(b) incremental value over margin (all ≈ 0)")
        for b, v in zip(bars, gains):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.0004, "%+.4f" % v,
                    ha="center", fontsize=7)
        ax.set_ylim(-0.002, max(gains) * 1.6)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig4_proxy.png"))
        plt.close(fig)

    # ---------------------------------------------------------------- fig5 连续轴
    sax = json.load(open(os.path.join(out_dir, "summary.json"),
                         encoding="utf-8")).get("axis")
    if sax:
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
        bb = [b for b in sax["bins"] if b.get("reliable")]
        xs = [(b["lo"] + b["hi"]) / 2.0 for b in bb]
        ax = axes[0]
        for key, col, nm, mk in (("auroc_ens_std", "#4C72B0", "ensemble std", "o"),
                                 ("auroc_neg_margin", "#333333", "margin", "s"),
                                 ("auroc_mc_dropout", "#C44E52", "MC dropout", "^"),
                                 ("auroc_entropy", "#55A868", "entropy", "D")):
            ax.plot(xs, [b[key] for b in bb], mk + "-", color=col, label=nm, ms=4, mfc="white")
        lo_ci = [b["auroc_u_ci95"][0] if b.get("auroc_u_ci95") else np.nan for b in bb]
        hi_ci = [b["auroc_u_ci95"][1] if b.get("auroc_u_ci95") else np.nan for b in bb]
        ax.fill_between(xs, lo_ci, hi_ci, color="#4C72B0", alpha=0.12, lw=0)
        ax.axhline(0.5, ls="--", c="gray", lw=1)
        ax.axvline(60, ls=":", c="#C44E52", lw=1)
        ax.text(68, 0.995, "boundary (<60 s)", fontsize=6.5, color="#C44E52", va="top")
        ax.set_xscale("log")
        ax.set_xticks([30, 60, 120, 300, 600])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: "%g" % v))
        ax.minorticks_off()
        ax.set_xlabel("seconds to nearest stage transition")
        ax.set_ylabel("AUROC(signal ; error) within band")
        ax.set_title("(a) every signal degrades near boundaries")
        ax.legend(frameon=False, fontsize=6.8, loc="lower right")
        ax.set_ylim(0.35, 1.02)

        ax = axes[1]
        c = sax["curve"]
        cx = [max(v["center"], 15.0) for v in c]
        ax.plot(cx, [v["rho_u_sev"] for v in c], "-", color="#4C72B0",
                label=r"$\rho$(U, error severity)")
        ax.plot(cx, [v["rho_m_sev"] for v in c], "-", color="#333333",
                label=r"$\rho$(margin, error severity)")
        ax.plot(cx, [v["rho_u_margin"] for v in c], ":", color="#55A868", lw=1.6,
                label=r"$\rho$(U, margin)")
        ax.axhline(0, c="k", lw=0.9)
        ax.set_xscale("log")
        ax.set_xticks([30, 60, 120, 300, 600])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: "%g" % v))
        ax.minorticks_off()
        ax.set_xlabel("window centre (s to nearest transition)")
        ax.set_ylabel("local Spearman (window of 300)")
        ax.set_title("(b) local $\\rho$ never changes sign")
        ax.set_ylim(-1.10, 1.10)
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
        ax.text(0.03, 0.30, "Track 3 reported a zero\ncrossing; none here",
                transform=ax.transAxes, fontsize=6.5, color="#555", ha="left")

        ax = axes[2]
        q = sax["quintiles_boundary"]
        ax.bar(range(len(q)), [v["err_rate"] for v in q], color="#4C72B0", width=0.6)
        for i, v in enumerate(q):
            ax.text(i, v["err_rate"] + 0.015, "%.2f" % v["err_rate"], ha="center", fontsize=7)
        ax.set_xticks(range(len(q)))
        ax.set_xticklabels(["Q%d" % (v["q"] + 1) for v in q], fontsize=7)
        ax.set_xlabel("quintile of U within the boundary band (<60 s)")
        ax.set_ylabel("error rate")
        ax.set_ylim(0, 0.75)
        ax.set_title("(c) not monotone inside the band")
        ax.text(0.5, 0.93, "only the lowest-U quintile is reliable",
                transform=ax.transAxes, fontsize=6.5, color="#555", ha="center")

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig5_axis.png"))
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--only", default="all",
                    choices=["all", "h1", "fce", "abstain", "proxy", "axis", "figs"])
    args = ap.parse_args()
    runs = load_runs(args.res)
    print("[load] %d runs" % len(runs))
    summ = {}
    p = os.path.join(args.res, "summary.json")
    if os.path.exists(p):
        summ = json.load(open(p, encoding="utf-8"))

    if args.only in ("all", "h1"):
        summ["h1"] = stage_h1(runs, args.res)
        h = summ["h1"]
        print("[h1] AUROC  U=%.3f  margin=%.3f  both=%.3f  (U-margin=%+.3f, CI %s)"
              % (h["global_auroc_u"], h["global_auroc_margin"], h["global_auroc_both"],
                 h["delta_auroc_u_minus_margin"],
                 h["delta_ci95"]))
        print("     Spearman(U,margin)=%.3f  (U,err)=%.3f  (margin,err)=%.3f"
              % (h["spearman_u_margin"], h["spearman_u_err"], h["spearman_margin_err"]))
        for r in h["bins"]:
            print("     bin %.2f-%.2f n=%4d err=%.3f auroc=%s ci=%s u_std=%.4f"
                  % (r["lo"], r["hi"], r["n"], r.get("err_rate", float("nan")),
                     "%.3f" % r["auroc"] if r.get("auroc") is not None else "-",
                     ("[%.2f,%.2f]" % tuple(r["auroc_ci95"])) if r.get("auroc_ci95") else "-",
                     r.get("u_std", float("nan"))))
    if args.only in ("all", "fce"):
        summ["fce"] = stage_fce(runs, args.res)
        for k, v in summ["fce"]["groups"].items():
            print("[fce] %-16s %s" % (k, json.dumps(v, ensure_ascii=False)))
        print("[fce] W-N1 minus N2-N3 (raw, confounded) = %+.3f  CI %s"
              % (summ["fce"]["diff_WN1_minus_N2N3"], summ["fce"]["diff_ci95"]))
        for nm, v in summ["fce"]["contrasts_WN1_vs_N2N3"].items():
            print("      %-16s WN1=%.3f N2N3=%.3f diff=%+.3f CI[%s]"
                  % (nm, v["WN1"], v["N2N3"], v["diff"],
                     ", ".join("%.3f" % x if x is not None else "-" for x in v["ci95"])))
    if args.only in ("all", "proxy"):
        summ["proxy"] = stage_proxy(runs, args.res)
        for nm, v in summ["proxy"]["proxies"].items():
            print("[proxy] %-11s AUROC=%.3f  +margin=%.4f  (gain %+.4f)  rho(margin)=%+.3f"
                  % (nm, v["auroc"], v["auroc_both_with_margin"],
                     v["gain_over_margin"], v["spearman_vs_margin"]))
        for b in summ["proxy"]["bins"]:
            print("        bin %.2f-%.2f n_err=%-3s ens=%.3f mc=%.3f ent=%.3f %s"
                  % (b["lo"], b["hi"], b.get("n_err", "-"), b.get("auroc_ens", float("nan")),
                     b.get("auroc_mc", float("nan")), b.get("auroc_ent", float("nan")),
                     "" if b.get("reliable", True) else "(n_err<15, 不可用)"))
    if args.only in ("all", "axis"):
        summ["axis"] = stage_axis(runs, args.res)
        ax_ = summ["axis"]
        print("[axis] 到最近转换点的距离；边界<60s vs 内部>=300s")
        for b in ax_["bins"]:
            print("   %4.0f-%4.0fs n=%3d err=%.2f  U=%s marg=%s MC=%s ent=%s  u_std=%s"
                  % (b["lo"], b["hi"], b["n"], b.get("err_rate", float("nan")),
                     "%.3f" % b["auroc_ens_std"] if b.get("auroc_ens_std") is not None else "-",
                     "%.3f" % b["auroc_neg_margin"] if b.get("auroc_neg_margin") is not None else "-",
                     "%.3f" % b["auroc_mc_dropout"] if b.get("auroc_mc_dropout") is not None else "-",
                     "%.3f" % b["auroc_entropy"] if b.get("auroc_entropy") is not None else "-",
                     "%.4f" % b["std_ens_std"] if b.get("std_ens_std") is not None else "-"))
        for k, v in ax_["contrasts_boundary_vs_interior"].items():
            print("   %-11s boundary=%.3f interior=%.3f diff=%+.3f CI[%s]"
                  % (k, v["boundary"], v["interior"], v["diff"],
                     ", ".join("%.3f" % x if x is not None else "-" for x in v["ci95"])))
        print("   rho(U,sev) 区间 = [%+.3f, %+.3f]  零穿越点 = %s"
              % (ax_["rho_u_sev_min"], ax_["rho_u_sev_max"],
                 ax_["zero_crossings_sec"] or "无（全程同号）"))
        if ax_["quintiles_boundary"]:
            print("   边界带内 U 五分位错误率 = %s"
                  % " / ".join("%.2f" % q["err_rate"] for q in ax_["quintiles_boundary"]))
        print("   两带都有样本的类: %s" % ax_["classes_in_both_bands"])
        for nm, r in ax_["class_matched"].items():
            print("   [%s] n_b=%d n_i=%d  U %.3f->%.3f (%+.3f)  margin %.3f->%.3f (%+.3f)"
                  % (nm, r["n_boundary"], r["n_interior"],
                     r["ens_std"]["boundary"], r["ens_std"]["interior"], r["ens_std"]["diff"],
                     r["neg_margin"]["boundary"], r["neg_margin"]["interior"],
                     r["neg_margin"]["diff"]))
            d = r["DiD_u_minus_margin"]
            print("        DiD(U 劣化 − margin 劣化) = %+.3f  CI[%s]"
                  % (d["value"], ", ".join("%.3f" % x if x is not None else "-"
                                           for x in d["ci95"])))
    if args.only in ("all", "abstain"):
        summ["abstain"] = stage_abstain(runs, args.res)
        print("[abstain] " + json.dumps(summ["abstain"], ensure_ascii=False))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    if args.only in ("all", "figs"):
        make_figs(args.res)
        print("[figs] written")


if __name__ == "__main__":
    main()

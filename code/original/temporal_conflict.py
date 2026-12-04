"""时序冲突（局部切换率）作为独立于 margin 的第二信息源。

问题
----
§11 的结论是：FCE / RCE 的几何划分只能救活「选维」这一步，救不活「U 本身」；
要继续往下走需要一个**独立于特征几何**的信息源。EEG 分期在时间上高度连续，
所以「预测标签在邻域里被推翻」本身就是一条独立证据。本节把它做成可测量的量，
再按 §11 的口径做 margin 分层匹配。

指标
----
把 test / train 的帧按「被试 + 原始时间顺序」还原成序列（特征文件即按此顺序存储，
每个被试只有一晚，检查见 `seq_check`），再在 ±k 邻域内计算：

  sw_k  局部切换率 = 邻域（不含自身）中预测标签与自己不同的比例          ← 主指标，k=3
  pdis_k 邻域后验冲突 = 1 − 邻域对本帧预测类的平均后验概率
  rlen   游程长度   = 穿过本帧的连续同标签帧数（越短越不稳定）
  swT_k  真标签切换率：同样的量用真标签算，用来区分「预测不稳」与「真的在转换期」
  wnear  用户举例的成对版本：预测为 N1 且 ±3 内有 W

为什么必须分层
--------------
1. **类构成**：W/N1 天生短、切换率高。不控类，sw 只是「这一帧被判成 W/N1」的代理。
2. **margin**：低 margin 的帧本来就在边界上，邻域标签更容易不同。sw 与 margin 必然负相关
   （本报告先过 |ρ|>0.85 共线门槛，再在 margin 五分位内做匹配）。
3. **真转换期**：swT 高的帧是真实的期转换，错误率高是应该的。所以必须另报
   「只在真标签邻域完全一致的帧里」sw 是否仍有判别力。

评估纪律
--------
主推断放在 **train 的 5 折 OOF 序列**（16 被试、%d 帧），test（2 被试）只作确认；
零假设用**被试内循环移位**（保留标签边缘分布与游程统计，只破坏时间对齐），
不用标签置换（§11 已证置换是错误零假设）。
"""

import argparse
import json
import os
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import auroc, spearman  # noqa: E402
from err_global import (class_centers, class_scale, global_groups)  # noqa: E402
from err_subspace import heads, load_all, oof_probs  # noqa: E402

NAMES = ["W", "N1", "N2", "N3", "REM"]


# ---------------------------------------------------------------- 序列
def groups_of(subj):
    """按被试切出**保持原始时间顺序**的下标数组（特征文件即时间序）。"""
    return [np.where(subj == s)[0] for s in sorted(set(subj.tolist()))]


def seq_check(subj, proc_dir="data/proc"):
    """核对每个被试的帧数与 proc 记录长度一致 => 序列无缺帧、下标相邻即时间相邻。"""
    out = {}
    for s in sorted(set(subj.tolist())):
        p = os.path.join(proc_dir, "%s1.npz" % s)
        n_proc = len(np.load(p)["y"]) if os.path.exists(p) else -1
        out[s] = dict(n_feat=int((subj == s).sum()), n_proc=int(n_proc))
    out["all_match"] = all(v["n_feat"] == v["n_proc"] for k, v in out.items()
                           if isinstance(v, dict))
    return out


def neighbour_gaps(gs):
    """在全局下标上检查被试内是否连续（连续则邻居=相邻帧）。"""
    return int(sum(0 if np.all(np.diff(g) == 1) else
                   int(np.sum(np.diff(g) != 1)) for g in gs))


def _padded(v, k, fill):
    n = len(v)
    if v.ndim == 1:
        pad = np.full(n + 2 * k, fill, dtype=v.dtype)
        pad[k:k + n] = v
    else:
        pad = np.full((n + 2 * k,) + v.shape[1:], fill, dtype=v.dtype)
        pad[k:k + n] = v
    return pad


def switch_rate(lab, gs, k):
    """局部切换率：邻域内标签与本帧不同的比例（不含自身，边界只算存在的邻居）。"""
    out = np.full(len(lab), np.nan)
    for g in gs:
        v = lab[g]
        W = sliding_window_view(_padded(v, k, -1), 2 * k + 1)
        valid = W != -1
        diff = (W != v[:, None]) & valid
        cnt = valid.sum(1) - 1
        out[g] = diff.sum(1) / np.maximum(cnt, 1)
    return out


def neighbour_pmass(prob, pred, gs, k):
    """邻域对本帧预测类的平均后验，取 1−p 作为冲突度。"""
    out = np.full(len(pred), np.nan)
    for g in gs:
        n = len(g)
        P = _padded(prob[g], k, -1.0)
        W = sliding_window_view(P, 2 * k + 1, axis=0)          # (n, 5, 2k+1)
        valid = W[:, 0, :] >= 0
        sel = W[np.arange(n)[:, None], pred[g][:, None], np.arange(2 * k + 1)[None, :]]
        sel = np.where(valid, sel, np.nan)
        cnt = valid.sum(1) - 1
        out[g] = 1.0 - np.nansum(sel, 1) / np.maximum(cnt, 1)
    return out


def run_length(lab, gs):
    """穿过本帧的连续同标签帧数。"""
    out = np.zeros(len(lab), float)
    for g in gs:
        v = lab[g]
        n = len(v)
        start = 0
        for i in range(1, n + 1):
            if i == n or v[i] != v[start]:
                out[g[start:i]] = i - start
                start = i
    return out


def shifted(pred, gs, shift):
    """被试内循环移位：破坏时间对齐，保留每个被试的标签边缘分布与游程结构。"""
    out = pred.copy()
    for g in gs:
        out[g] = np.roll(pred[g], shift)
    return out


# ---------------------------------------------------------------- 统计
def strat_auroc(score, pos, strat, min_pos=8, min_neg=8, max_cells=None):
    """分层 AUROC：每个层内单独算，按层内正负样本对数 n1*n0 加权。"""
    rows, wsum, asum = [], 0.0, 0.0
    for b in np.unique(strat):
        m = strat == b
        n1, n0 = int((m & pos).sum()), int((m & ~pos).sum())
        if n1 < min_pos or n0 < min_neg:
            continue
        a = auroc(score[m], pos[m].astype(int))
        w = n1 * n0
        rows.append(dict(bin=int(b), n1=n1, n0=n0, auroc=float(a), w=int(w)))
        asum += a * w
        wsum += w
    return (asum / wsum if wsum > 0 else float("nan")), rows


def strat_diff(x, pos, strat, min_pos=8, min_neg=8):
    """分层内的配对差（pos 均值 − neg 均值），按 pos 数量加权。等价于 §11 的 fce_mm 思路。"""
    num, den, rows = 0.0, 0.0, []
    for b in np.unique(strat):
        m = strat == b
        n1, n0 = int((m & pos).sum()), int((m & ~pos).sum())
        if n1 < min_pos or n0 < min_neg:
            continue
        d = float(np.mean(x[m & pos]) - np.mean(x[m & ~pos]))
        rows.append(dict(bin=int(b), n1=n1, n0=n0, diff=d,
                         sd=float(np.std(np.concatenate([x[m & pos], x[m & ~pos]])) )))
        num += d * n1
        den += n1
    return (num / den if den > 0 else float("nan")), rows


def margin_bins(margin, mask, q=5):
    """在 mask 内按 margin 分位切成 q 层；mask 外给 −1。"""
    edges = np.quantile(margin[mask], np.linspace(0, 1, q + 1))
    b = np.full(len(margin), -1, int)
    b[mask] = np.clip(np.digitize(margin[mask], np.unique(edges)[1:-1]), 0, q - 1)
    return b


def cv_auroc(X, y, fold=5, seed=0):
    """交叉验证的 logistic AUROC：避免 in-sample 拟合带来的乐观偏差。"""
    y = np.asarray(y).astype(int)
    if y.sum() < 10 or (y == 0).sum() < 10:
        return float("nan")
    skf = StratifiedKFold(n_splits=fold, shuffle=True, random_state=seed)
    s = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, C=1.0)).fit(X[tr], y[tr])
        s[te] = m.decision_function(X[te])
    return float(auroc(s, y))


def zscore(x):
    s = np.nanstd(x)
    return (x - np.nanmean(x)) / (s + 1e-12)


def binom_sf(k, n, p=0.5):
    """单侧二项检验 P(X>=k)，用于逐被试同号的符号检验。"""
    from math import comb
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--feats", default="results/labram_feats.npz")
    ap.add_argument("--out", default="results/summary_temporal.json")
    ap.add_argument("--n-heads", type=int, default=5)
    ap.add_argument("--n-shift", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    F, y, subj, m_tr, m_va, m_te = load_all(args.res, args.feats)
    sc = StandardScaler().fit(F[m_tr])
    Xtr, Xva, Xte = sc.transform(F[m_tr]), sc.transform(F[m_va]), sc.transform(F[m_te])
    ytr, yte = y[m_tr], y[m_te]
    str_, ste = subj[m_tr], subj[m_te]
    print("[data] train %d / val %d / test %d" % (m_tr.sum(), m_va.sum(), m_te.sum()))

    # 几何（与 §11 完全同口径）
    Pte, C, vba = heads(Xtr, ytr, Xva, y[m_va], Xte, n_heads=args.n_heads, seed=args.seed)
    Poof = oof_probs(Xtr, ytr, C, seed=args.seed)
    ctr = class_centers(Xtr, ytr, Poof.argmax(1))
    cte = class_centers(Xte, yte, Pte.mean(0).argmax(1))
    Gtr = global_groups(Xtr, ytr, Poof.argmax(1), ctr)
    Gte = global_groups(Xte, yte, Pte.mean(0).argmax(1), cte)
    print("[geom] train FCE %d / RCE %d ; test FCE %d / RCE %d (C=%.4f, val BA=%.3f)"
          % (Gtr["fce"].sum(), Gtr["rce"].sum(), Gte["fce"].sum(), Gte["rce"].sum(),
             C, vba))

    gs_tr, gs_te = groups_of(str_), groups_of(ste)
    print("[seq] train 被试 %d、断点 %d；test 被试 %d、断点 %d"
          % (len(gs_tr), neighbour_gaps(gs_tr), len(gs_te), neighbour_gaps(gs_te)))
    chk_tr = seq_check(str_)
    chk_te = seq_check(ste)
    print("[seq] 帧数与 proc 记录长度一致：train %s / test %s"
          % (chk_tr["all_match"], chk_te["all_match"]))

    # ---- 两个数据集的分析：train 用 OOF（主推断），test 用 5 头集成（确认）
    res, aux = {}, {}
    for tag, pr, yy, ss, gs, G in (("train", Poof, ytr, str_, gs_tr, Gtr),
                                   ("test", Pte.mean(0), yte, ste, gs_te, Gte)):
        p = pr
        pred = p.argmax(1)
        srt = np.sort(p, 1)
        margin = srt[:, -1] - srt[:, -2]
        err = pred != yy
        sw = switch_rate(pred, gs, 3)
        pdis = neighbour_pmass(p, pred, gs, 3)
        rlen = run_length(pred, gs)
        swT = switch_rate(yy, gs, 3)
        fce, rce = G["fce"], G["rce"]
        d = dict(tag=tag, n=int(len(yy)), n_err=int(err.sum()),
                 n_fce=int(fce.sum()), n_rce=int(rce.sum()),
                 seq=dict(n_gap=neighbour_gaps(gs), groups=len(gs),
                          n_interior=float(np.mean(~np.isnan(sw)))),
                 collinear=dict(rho_margin=float(spearman(sw, margin)),
                                rho_margin_pdis=float(spearman(pdis, margin)),
                                rho_sw_swT=float(spearman(sw, swT)),
                                rho_rlen_margin=float(spearman(rlen, margin))),
                 sw_by_pred={NAMES[c]: dict(n=int((pred == c).sum()),
                                            med=float(np.nanmedian(sw[pred == c])),
                                            err=float(err[pred == c].mean()))
                             for c in range(5) if (pred == c).sum() > 0},
                 sw_by_true={NAMES[c]: dict(n=int((yy == c).sum()),
                                            med=float(np.nanmedian(sw[yy == c])),
                                            err=float(err[yy == c].mean()))
                             for c in range(5) if (yy == c).sum() > 0})
        both = fce | rce
        d["global"] = dict(
            a_sw_err=float(auroc(sw, err)),
            a_pdis_err=float(auroc(pdis, err)),
            a_swT_err=float(auroc(swT, err)),
            a_rlen_err=float(auroc(-rlen, err)),
            a_margin_err=float(auroc(-margin, err)),
            a_comb_err=cv_auroc(np.c_[sw, -margin], err),
            a_comb2_err=cv_auroc(np.c_[sw, pdis, -margin], err),
            a_sw_fce=float(auroc(sw[both], fce[both].astype(int))),
            a_pdis_fce=float(auroc(pdis[both], fce[both].astype(int))),
            a_swT_fce=float(auroc(swT[both], fce[both].astype(int))),
            a_rlen_fce=float(auroc(-rlen[both], fce[both].astype(int))),
            a_margin_fce=float(auroc(-margin[both], fce[both].astype(int))),
            a_comb_fce=cv_auroc(np.c_[sw, -margin][both], fce[both]),
            med_sw_fce=float(np.nanmedian(sw[fce])),
            med_sw_rce=float(np.nanmedian(sw[rce])),
            med_swT_fce=float(np.nanmedian(swT[fce])),
            med_swT_rce=float(np.nanmedian(swT[rce])),
            med_margin_fce=float(np.median(margin[fce])),
            med_margin_rce=float(np.median(margin[rce])))

        # margin 分层（错误内）
        mb_err = margin_bins(margin, err)
        a_str, rows_str = strat_auroc(sw, fce, mb_err)
        d_str, rows_d = strat_diff(sw, fce, mb_err)
        d["margin_strat"] = dict(auroc=float(a_str), rows=rows_str,
                                 diff=float(d_str), diff_rows=rows_d)
        # margin 五分位（全体帧）内 FCE 发生率
        mb_all = margin_bins(margin, np.ones(len(yy), bool))
        occ = []
        for b in range(5):
            m = mb_all == b
            if m.sum():
                occ.append(dict(bin=b, n=int(m.sum()), n_err=int(err[m].sum()),
                                fce_share=float(fce[m].sum() / max(err[m].sum(), 1)),
                                med_sw=float(np.nanmedian(sw[m]))))
        d["fce_share_by_margin"] = occ
        # 类 × margin 双匹配
        cell = np.array([c * 10 + b for c, b in zip(yy, mb_err)])
        a_cell, rows_cell = strat_auroc(sw, fce, cell)
        d_cell, _ = strat_diff(sw, fce, cell)
        d["cell_match"] = dict(auroc=float(a_cell), diff=float(d_cell),
                               n_cells=len(rows_cell), rows=rows_cell)
        # sw 五分位内的 FCE 发生率（类构成是否随之变）
        swb = np.full(len(yy), -1, int)
        swb[both] = np.clip(np.digitize(sw[both],
                                        np.unique(np.quantile(sw[both], [.2, .4, .6, .8]))),
                            0, 4)
        qrows = []
        for b in range(5):
            m = (swb == b) & both
            if m.sum():
                qrows.append(dict(bin=b, n=int(m.sum()), fce_rate=float(fce[m].mean()),
                                  margin_med=float(np.median(margin[m])),
                                  pred_share={NAMES[c]: float((pred[m] == c).mean())
                                              for c in range(5)}))
        d["fce_rate_by_sw"] = qrows

        # ---- 对称检验：分层在 sw 上，看 margin 还剩多少 FCE 判别力
        # 若 sw 只是 margin 的翻版，这一列应该接近 0.5；反之说明 margin 也有独立成分。
        swb_err = np.full(len(yy), -1, int)
        sb = np.clip(np.digitize(sw[both], np.unique(np.quantile(sw[both], [.2, .4, .6, .8]))),
                     0, 4)
        swb_err[both] = sb
        a_m_by_sw, rows_m_by_sw = strat_auroc(-margin, fce, swb_err)
        d["sw_strat_margin"] = dict(auroc=float(a_m_by_sw), rows=rows_m_by_sw,
                                    a_unstrat=float(auroc(-margin[both], fce[both].astype(int))))

        # ---- 用户的原话：低 margin 里 sw 高的样本是否更容易是 FCE
        mlo = margin <= np.quantile(margin[both], 0.5)
        shi = sw >= np.quantile(sw[both], 0.5)
        tab = []
        for im, mlab in ((mlo, "low"), (~mlo, "high")):
            for isw, slab in ((~shi, "low"), (shi, "high")):
                m = both & im & isw
                tab.append(dict(margin=mlab, sw=slab, n=int(m.sum()),
                                n_fce=int(fce[m].sum()), n_rce=int(rce[m].sum()),
                                fce_rate=float(fce[m].mean()) if m.sum() else None,
                                med_margin=float(np.median(margin[m])) if m.sum() else None))
        d["contingency"] = tab

        # ---- 「凭空切换」诊断量：预测切换率减去真标签切换率
        # RCE 多发生在真实转换期（swT 高），FCE 发生在稳定期内部（swT 低）。
        # 注意：swT 需要真标签，这个量只能离线诊断，不能在线使用。
        dsw = sw - swT
        d["sw_minus_swT"] = dict(
            a_fce=float(auroc(dsw[both], fce[both].astype(int))),
            a_err=float(auroc(dsw, err)),
            med_fce=float(np.nanmedian(dsw[fce])),
            med_rce=float(np.nanmedian(dsw[rce])),
            med_ok=float(np.nanmedian(dsw[~err])),
            a_strat=float(strat_auroc(dsw, fce, mb_err)[0]),
            a_cell=float(strat_auroc(dsw, fce, np.array(
                [c * 10 + b for c, b in zip(yy, mb_err)]))[0]))

        # ---- 二维网格：margin 五分位 × sw 五分位 的 FCE 率（直接看两个维度是否可替代）
        grid = []
        for a in range(5):
            for b in range(5):
                m = both & (mb_err == a) & (swb_err == b)
                if m.sum() >= 15:
                    grid.append(dict(mb=a, sb=b, n=int(m.sum()),
                                     fce_rate=float(fce[m].mean())))
        d["grid"] = grid

        # 真转换期控制
        m_stable = (swT == 0)
        if fce[m_stable].sum() >= 15 and rce[m_stable].sum() >= 15:
            b2 = m_stable & both
            d["stable_only"] = dict(
                n=int(m_stable.sum()), n_fce=int(fce[m_stable].sum()),
                n_rce=int(rce[m_stable].sum()),
                a_sw_fce=float(auroc(sw[b2], fce[b2].astype(int))),
                a_margin_fce=float(auroc(-margin[b2], fce[b2].astype(int))),
                a_sw_err=float(auroc(sw[m_stable], err[m_stable])),
                a_comb_err=cv_auroc(np.c_[sw, -margin][m_stable], err[m_stable]))
        else:
            d["stable_only"] = None

        # margin 高/低区
        hi = margin >= np.quantile(margin, 0.6)
        lo = margin <= np.quantile(margin, 0.4)
        d["high_margin"] = dict(n=int(hi.sum()), n_err=int(err[hi].sum()),
                                a_sw_err=float(auroc(sw[hi], err[hi])),
                                a_margin_err=float(auroc(-margin[hi], err[hi])),
                                a_comb_err=cv_auroc(np.c_[sw, -margin][hi], err[hi]))
        d["low_margin"] = dict(n=int(lo.sum()), n_err=int(err[lo].sum()),
                               a_sw_err=float(auroc(sw[lo], err[lo])),
                               a_margin_err=float(auroc(-margin[lo], err[lo])),
                               a_comb_err=cv_auroc(np.c_[sw, -margin][lo], err[lo]))

        # 用户举例：预测 N1 且 ±3 内有 W
        wn = np.zeros(len(yy), bool)
        for g in gs:
            v = pred[g]
            W = sliding_window_view(_padded(v, 3, -1), 7)
            wn[g] = (v == 1) & np.any(W == 0, axis=1)
        sub = wn & err
        s2 = err & (pred == 1) & ~wn
        d["n1_wake"] = dict(
            n=int(wn.sum()), n_err=int(sub.sum()),
            fce_rate_with=float(fce[sub].mean()) if sub.sum() else None,
            rce_rate_with=float(rce[sub].mean()) if sub.sum() else None,
            n_without=int(s2.sum()),
            fce_rate_without=float(fce[s2].mean()) if s2.sum() else None)

        # 逐被试（只在有足够 FCE/RCE 的被试上）
        per = []
        for s in sorted(set(ss.tolist())):
            ms = ss == s
            if fce[ms].sum() < 8 or rce[ms].sum() < 8:
                continue
            b2 = ms & both
            per.append(dict(subj=s, n=int(ms.sum()), n_fce=int(fce[ms].sum()),
                            n_rce=int(rce[ms].sum()),
                            a_sw_fce=float(auroc(sw[b2], fce[b2].astype(int))),
                            a_margin_fce=float(auroc(-margin[b2], fce[b2].astype(int))),
                            med_sw_fce=float(np.nanmedian(sw[ms & fce])),
                            med_sw_rce=float(np.nanmedian(sw[ms & rce]))))
        d["per_subject"] = per
        k1 = int(sum(p["a_sw_fce"] > 0.5 for p in per))
        k2 = int(sum(p["med_sw_fce"] > p["med_sw_rce"] for p in per))
        d["per_subject_summary"] = dict(
            n=len(per), n_sw_gt_half=k1, n_med_gt=k2,
            n_sw_gt_margin=int(sum(p["a_sw_fce"] > p["a_margin_fce"] for p in per)),
            p_sign_half=float(binom_sf(k1, len(per))),
            p_sign_med=float(binom_sf(k2, len(per))))

        # ---- 邻域宽度 k 的敏感性（主口径取 k=3，与提问的「前后各 3 帧」一致）
        ksweep = []
        for kk in (1, 2, 3, 5, 8):
            sq = switch_rate(pred, gs, kk)
            ksweep.append(dict(k=kk,
                               a_err=float(auroc(sq, err)),
                               a_fce=float(auroc(sq[both], fce[both].astype(int))),
                               a_fce_strat=float(strat_auroc(sq, fce, mb_err)[0]),
                               rho_margin=float(spearman(sq, margin)),
                               rho_swT=float(spearman(sq, swT))))
        d["k_sweep"] = ksweep
        print("   k 敏感性：" + "，".join(
            "k=%d A(err)=%.3f A(FCE)=%.3f 分层 %.3f"
            % (r["k"], r["a_err"], r["a_fce"], r["a_fce_strat"]) for r in ksweep))

        # ---- 对齐零假设：被试内循环移位
        rng = np.random.RandomState(args.seed + 7)
        null = []
        for r in range(args.n_shift):
            sh = int(rng.randint(1, max(2, int(np.median([len(g) for g in gs]))) - 1))
            pr2 = shifted(pred, gs, sh)
            sw2 = switch_rate(pr2, gs, 3)
            a2 = auroc(sw2[both], fce[both].astype(int))
            a2s, _ = strat_auroc(sw2, fce, mb_err)
            null.append(dict(shift=sh, a_sw_fce=float(a2), a_sw_fce_strat=float(a2s)))
        obs = d["global"]["a_sw_fce"]
        obs_s = d["margin_strat"]["auroc"]
        nv = np.array([x["a_sw_fce"] for x in null])
        nvs = np.array([x["a_sw_fce_strat"] for x in null])
        d["shift_null"] = dict(
            n=len(null), mean=float(nv.mean()), sd=float(nv.std()),
            mean_strat=float(np.nanmean(nvs)), sd_strat=float(np.nanstd(nvs)),
            p=float((nv >= obs).mean()), p_strat=float((nvs >= obs_s).mean()),
            obs=float(obs), obs_strat=float(obs_s),
            vals=[float(v) for v in nv[:60]])
        res[tag] = d
        aux[tag] = dict(sw=sw, pdis=pdis, rlen=rlen, swT=swT, margin=margin,
                        pred=pred, err=err, fce=fce, rce=rce, y=yy, subj=ss,
                        groups=gs)
        print("[%s] n=%d err=%d FCE=%d RCE=%d | rho(sw,margin)=%+.3f rho(sw,swT)=%+.3f"
              % (tag, d["n"], d["n_err"], d["n_fce"], d["n_rce"],
                 d["collinear"]["rho_margin"], d["collinear"]["rho_sw_swT"]))
        print("   A(sw,err)=%.3f A(-m,err)=%.3f A(comb,err)=%.3f | A(sw,FCE|err)=%.3f "
              "A(-m,FCE|err)=%.3f A(comb,FCE|err)=%.3f"
              % (d["global"]["a_sw_err"], d["global"]["a_margin_err"],
                 d["global"]["a_comb_err"], d["global"]["a_sw_fce"],
                 d["global"]["a_margin_fce"], d["global"]["a_comb_fce"]))
        print("   margin 分层 A(sw,FCE)=%.3f（未分层 %.3f）配对差 %+.3f | 类×margin 双匹配 %.3f"
              % (d["margin_strat"]["auroc"], d["global"]["a_sw_fce"],
                 d["margin_strat"]["diff"], d["cell_match"]["auroc"]))
        print("   真转换期一致帧内 A(sw,FCE)=%s | 高 margin 区 A(sw,err)=%.3f (margin %.3f)"
              % ("%.3f" % d["stable_only"]["a_sw_fce"] if d["stable_only"] else "n/a",
                 d["high_margin"]["a_sw_err"], d["high_margin"]["a_margin_err"]))
        print("   逐被试：%d 人可算，A(sw,FCE)>0.5 的 %d 人(p=%.4f)，超过 margin 的 %d 人，"
              "FCE 中位 sw 高于 RCE 的 %d 人(p=%.4f)"
              % (d["per_subject_summary"]["n"], d["per_subject_summary"]["n_sw_gt_half"],
                 d["per_subject_summary"]["p_sign_half"],
                 d["per_subject_summary"]["n_sw_gt_margin"],
                 d["per_subject_summary"]["n_med_gt"],
                 d["per_subject_summary"]["p_sign_med"]))
        print("   sw 分层后 margin 对 FCE 的 A=%.3f（未分层 %.3f）"
              % (d["sw_strat_margin"]["auroc"], d["sw_strat_margin"]["a_unstrat"]))
        print("   凭空切换量 sw−swT：A(FCE|err)=%.3f（分层 %.3f / 双匹配 %.3f）"
              % (d["sw_minus_swT"]["a_fce"], d["sw_minus_swT"]["a_strat"],
                 d["sw_minus_swT"]["a_cell"]))
        print("   列联表 FCE 率：" + " | ".join(
            "m=%s,sw=%s n=%d FCE=%.2f" % (r["margin"], r["sw"], r["n"], r["fce_rate"] or np.nan)
            for r in d["contingency"]))
        print("   移位零假设：A(sw,FCE) 实测 %.3f vs 零分布 %.3f±%.3f (p=%.3f)；"
              "分层版 %.3f vs %.3f±%.3f (p=%.3f)"
              % (obs, nv.mean(), nv.std(), d["shift_null"]["p"],
                 obs_s, np.nanmean(nvs), np.nanstd(nvs), d["shift_null"]["p_strat"]))

    # ---- CNN 复制（test 5 seed）
    cnn = None
    try:
        runs = [np.load("results/run_seed%d.npz" % i, allow_pickle=True) for i in range(5)]
        Pt = np.stack([r["test_probs"] for r in runs]).mean(0)
        ycnn, scnn = runs[0]["test_y"].astype(int), np.array([str(s) for s in runs[0]["test_subj"]])
        # FCE/RCE 几何用 LaBraM 口径会串味；这里只做「sw 对错误的判别力」，
        # 不报 FCE，避免把两个空间的几何混在一起。
        gsc = groups_of(scnn)
        predc = Pt.argmax(1)
        srt = np.sort(Pt, 1)
        mc = srt[:, -1] - srt[:, -2]
        errc = predc != ycnn
        swc = switch_rate(predc, gsc, 3)
        cnn = dict(ba=float(np.mean([(predc[ycnn == c] == c).mean() for c in np.unique(ycnn)])),
                   rho_margin=float(spearman(swc, mc)),
                   rho_swT=float(spearman(swc, switch_rate(ycnn, gsc, 3))),
                   a_sw_err=float(auroc(swc, errc)),
                   a_margin_err=float(auroc(-mc, errc)),
                   a_comb_err=cv_auroc(np.c_[swc, -mc], errc),
                   hi_margin=dict(
                       n=int((mc >= np.quantile(mc, 0.6)).sum()),
                       a_sw_err=float(auroc(swc[mc >= np.quantile(mc, 0.6)],
                                            errc[mc >= np.quantile(mc, 0.6)])),
                       a_margin_err=float(auroc(-mc[mc >= np.quantile(mc, 0.6)],
                                                errc[mc >= np.quantile(mc, 0.6)]))),
                   med_sw_err=float(np.nanmedian(swc[errc])),
                   med_sw_ok=float(np.nanmedian(swc[~errc])))
        print("[cnn] BA=%.3f rho(sw,m)=%+.3f A(sw,err)=%.3f A(-m,err)=%.3f A(comb)=%.3f"
              % (cnn["ba"], cnn["rho_margin"], cnn["a_sw_err"], cnn["a_margin_err"],
                 cnn["a_comb_err"]))
    except FileNotFoundError:
        pass

    # 单特征消融：只把 sw 当作弃权信号时的风险-覆盖率（与 margin 比）
    risk = {}
    for tag in ("train", "test"):
        a = aux[tag]
        e, m, s = a["err"], a["margin"], a["sw"]
        cov = np.linspace(0.6, 1.0, 9)
        rows = []
        for c in cov:
            keep_m = m >= np.quantile(m, 1 - c)
            keep_s = s <= np.quantile(s, c)
            keep_b = (zscore(m) - zscore(s)) >= np.quantile(zscore(m) - zscore(s), 1 - c)
            rows.append(dict(cov=float(c),
                             risk_margin=float(e[keep_m].mean()),
                             risk_sw=float(e[keep_s].mean()),
                             risk_both=float(e[keep_b].mean())))
        risk[tag] = rows

    out = dict(config=vars(args), train=res["train"], test=res["test"],
               cnn=cnn, risk_coverage=risk,
               seq_check=dict(train=chk_tr, test=chk_te),
               note=("sw_k = ±k 邻域内预测标签与本帧不同的比例（不含自身）；FCE/RCE 沿用 §11 的"
                     "200 维欧氏几何口径；主推断在 train OOF（16 被试），test 只作确认；"
                     "零假设为被试内循环移位。"))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1,
                  default=lambda o: int(o) if hasattr(o, "dtype") else float(o))
    print("[save] %s" % args.out)

    np.savez("results/temporal_data.npz",
             **{("%s_%s" % (k, nm)): v for k, a in aux.items()
                for nm, v in a.items() if isinstance(v, np.ndarray)})


if __name__ == "__main__":
    main()

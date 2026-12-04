# -*- coding: utf-8 -*-
"""马氏距离：修正 FCE 的几何归一化，顺带作为第四个不确定性代理。

背景：stage_fce 已经给了两套口径，结论方向相反（原始比率说 N2-N3 更结构性，
几何归一化说 W-N1 略强）。本脚本要回答的是「到底哪一套可信」，
而不是再叠一个指标上去。结论见下（跑完会打印）。

四件事，按重要性排：
  A  类中心间距的尺度污染：欧氏口径下 W-N1/N2-N3 = 0.55，白化后变 1.60。
     说明「W-N1 中心更近」是**特征各维尺度不同**造成的假象，不是可分性差。
  A2 旧判据 frac_pos>0.75 本身不成立：真实类样本自己在白化空间的 pos 分布
     中心就在 0.7 附近、sd 0.2，0.75 这个阈值落在该类本体内部，
     所以「错误样本 63% 超过 0.75」和「正确样本 40% 超过 0.75」几乎等价。
  B  修正判据：方向特异的标准化位置
         z(a->b) = (median pos of a->b errors - mean pos of genuine b) / sd
     pos=1 表示落在错类中心（完全像该类本员），z=0 表示「错误与真实成员无法区分」
     （=标签歧义/不可恢复），z<0 表示错误仍保留真类特征（=模型能力问题/可恢复）。
     这个量跨混淆对可比，且不需要人为阈值。
  C  作为代理：先过 Spearman(·,margin) 的 0.85 门槛，再看 AUROC 与桶内。
  D  类内（按预测类）：与输入扰动敏感度 dp 对照。
  E  类条件协方差敏感性：每类自己的 Σ。会更差，原因见打印。

实现：pooled 类内协方差的 Ledoit-Wolf 收缩 → 整体白化。白化后马氏距离即欧氏距离，
投影公式 (dT^2-dP^2+D^2)/(2D^2) 在这一空间里精确成立。之所以坚持 pooled 而非
类条件，见 E 的结论。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import (LABEL_NAMES, auroc, boot_indices, ensemble,  # noqa: E402
                     load_runs, logreg_auroc, spearman)

PAIRS = {"W-N1": (0, 1), "N1-N2": (1, 2), "W-N2": (0, 2),
         "N2-N3": (2, 3), "N2-REM": (2, 4)}


# ---------------------------------------------------------------- 度量
def pooled_cov(X, shrink="lw"):
    """pooled 类内协方差（对全局均值中心化，去掉类间散度）。

    X 必须只含「真类 == 预测类」的训练样本，与 stage_fce 的类中心定义一致；
    否则协方差里混进类间散度，白化等于把 margin 一起除掉。
    """
    from sklearn.covariance import LedoitWolf, OAS
    mu = X.mean(0)
    Xc = X - mu
    if shrink == "lw":
        c = LedoitWolf().fit(Xc)
        return mu, c.covariance_, float(c.shrinkage_)
    if shrink == "oas":
        c = OAS().fit(Xc)
        return mu, c.covariance_, float(c.shrinkage_)
    return mu, np.cov(Xc, rowvar=False), float("nan")


def whiten(S, rel_floor=1e-6):
    w, V = np.linalg.eigh(S)
    cond = float(w[-1] / max(w[0], 1e-12))
    floor = max(w[-1] * rel_floor, 1e-12)
    nclip = int((w < floor).sum())
    w = np.maximum(w, floor)
    return V @ np.diag(w ** -0.5) @ V.T, cond, nclip


def centers(Z, ytr, ptr, min_n=20):
    out, n = {}, {}
    for c in range(5):
        m = (ytr == c) & (ptr == c)
        if m.sum() >= min_n:
            out[c] = Z[m].mean(0)
            n[c] = int(m.sum())
    return out, n


def axis_pos(Z, ca, cb, idx):
    """把 idx 投影到 ca→cb 轴上，返回归一化位置（0=ca 中心，1=cb 中心）。"""
    D = float(np.linalg.norm(ca - cb))
    if D < 1e-9 or len(idx) == 0:
        return np.array([])
    u = (cb - ca) / D
    return ((Z[idx] - ca) @ u) / D


def dist_matrix(Z, C, classes):
    return np.stack([np.linalg.norm(Z - C[c], axis=1) for c in classes], 1)


# ---------------------------------------------------------------- 主流程
def run(args):
    runs = load_runs(args.res)
    d = ensemble(runs)
    y, pred, margin, subj = d["y"], d["pred"], d["margin"], d["subj"]
    cl = np.array([str(s) for s in subj])
    err = pred != y

    E = np.stack([r["test_emb"] for r in runs]).mean(0)
    Etr = np.stack([r["train_emb"] for r in runs]).mean(0)
    ytr, ptr = runs[0]["train_y"], runs[0]["train_pred"]

    mu, S, shrink = pooled_cov(Etr[ytr == ptr], args.shrink)
    Wm, cond, nclip = whiten(S)
    Zte = (E - mu) @ Wm
    Ztr = (Etr - mu) @ Wm
    Ce, ncen = centers(Etr, ytr, ptr)
    Cm, _ = centers(Ztr, ytr, ptr)
    classes = sorted(Cm)
    print("[cov] n_fit=%d dim=%d shrink=%.4f cond=%.0f clipped=%d"
          % (int((ytr == ptr).sum()), E.shape[1], shrink, cond, nclip), flush=True)

    res = {"cov": {"n_fit": int((ytr == ptr).sum()), "dim": int(E.shape[1]),
                   "shrinkage": shrink, "cond": cond, "clipped_eig": nclip,
                   "method": args.shrink},
           "center_correct_n": {LABEL_NAMES[c]: ncen[c] for c in classes}}

    # ---------------- A. 类中心间距：尺度污染
    def cd(C):
        return {(a, b): float(np.linalg.norm(C[a] - C[b]))
                for a in classes for b in classes}

    de, dm = cd(Ce), cd(Cm)
    res["center_dist"] = {
        "euclid": {"%d-%d" % k: v for k, v in de.items() if k[0] != k[1]},
        "maha": {"%d-%d" % k: v for k, v in dm.items() if k[0] != k[1]},
        "ratio_WN1_over_N2N3": {"euclid": de[(0, 1)] / de[(2, 3)],
                                "maha": dm[(0, 1)] / dm[(2, 3)]},
    }
    print("\n== A. 类中心间距 ==")
    print("  欧氏：W-N1=%.3f  N2-N3=%.3f  比值=%.3f" % (de[(0, 1)], de[(2, 3)], de[(0, 1)] / de[(2, 3)]))
    print("  马氏：W-N1=%.3f  N2-N3=%.3f  比值=%.3f" % (dm[(0, 1)], dm[(2, 3)], dm[(0, 1)] / dm[(2, 3)]))

    # ---------------- A2 + B. 方向特异参照
    # A2 的关键：阈值判据 pos>0.75 会饱和——真类成员自己有 43%~100% 超过 0.75，
    # 于是错误样本的超过率也被顶到高位，2 个 sd 的差异被压成「86% vs 100%」。
    # 因此同时输出 z（均值差/sd），它是阈值判据的连续版。
    rng = np.random.RandomState(args.seed)
    res["direction"] = {}

    def zstat(a, b):
        """a->b 错误的标准化位置：相对「真 b 成员」在同一轴上的分布。"""
        ie = np.where(err & (y == a) & (pred == b))[0]
        ic = np.where((~err) & (y == b))[0]
        if len(ie) < args.min_err or len(ic) < 30:
            return None
        pe = axis_pos(Zte, Cm[a], Cm[b], ie)
        pc = axis_pos(Zte, Cm[a], Cm[b], ic)
        sd = max(pc.std(), 1e-6)
        return dict(n_err=len(ie), n_ref=len(ic),
                    med_pos=float(np.median(pe)),
                    ref_mean=float(pc.mean()), ref_sd=float(pc.std()),
                    z=float((np.median(pe) - pc.mean()) / sd),
                    frac_err_gt_075=float((pe > 0.75).mean()),
                    frac_ref_gt_075=float((pc > 0.75).mean()),
                    _ie=ie, _ic=ic)

    for a in classes:
        for b in classes:
            if a == b:
                continue
            r = zstat(a, b)
            if not r:
                continue
            key = "%s->%s" % (LABEL_NAMES[a], LABEL_NAMES[b])
            zs, per_subj = [], {}
            for _ in range(args.boot):
                ii = boot_indices(cl, rng)
                ie, ic = np.intersect1d(r["_ie"], ii), np.intersect1d(r["_ic"], ii)
                if len(ie) < 5 or len(ic) < 20:
                    continue
                pe = axis_pos(Zte, Cm[a], Cm[b], ie)
                pc = axis_pos(Zte, Cm[a], Cm[b], ic)
                if pc.std() < 1e-6:
                    continue
                zs.append((np.median(pe) - pc.mean()) / pc.std())
            # 双被试时簇自助只有几种组合，CI 端点全落在单个被试的取值上，
            # 因此直接给逐被试值更有信息量（同一公式，只用该被试的样本）。
            for s in sorted(set(cl.tolist())):
                m = cl == s
                ie = r["_ie"][m[r["_ie"]]]
                ic = r["_ic"][m[r["_ic"]]]
                if len(ie) >= 5 and len(ic) >= 12:
                    pe = axis_pos(Zte, Cm[a], Cm[b], ie)
                    pc = axis_pos(Zte, Cm[a], Cm[b], ic)
                    if pc.std() > 1e-6:
                        per_subj[s] = {"n_err": len(ie), "n_ref": len(ic),
                                       "z": float((np.median(pe) - pc.mean()) / pc.std()),
                                       "low_ref": bool(len(ic) < 20)}
            rec = {k: v for k, v in r.items() if not k.startswith("_")}
            rec["z_ci95"] = [float(np.percentile(zs, 2.5)), float(np.percentile(zs, 97.5))] \
                if len(zs) > 20 else None
            rec["z_by_subject"] = per_subj
            rec["sign_stable"] = (len(per_subj) >= 2 and
                                  all(v["z"] < 0 for v in per_subj.values()))
            res["direction"][key] = rec

    print("\n== B. 方向特异标准化位置 z（0 = 与真实成员无法区分；越负 = 错误越稀疏/可恢复） ==")
    print("  方向       n_err  中位pos  真成员pos    z(95%CI)       逐被试 z(错/参照)    阈值判据：错误 vs 真成员 >0.75")
    print("  * = 该被试参照样本 <20，sd 估计不稳")
    for k, v in sorted(res["direction"].items(), key=lambda kv: kv[1]["z"]):
        ci = v["z_ci95"]
        ps = " ".join("%s:%+.2f(%d/%d%s)" % (s, x["z"], x["n_err"], x["n_ref"],
                                             "*" if x.get("low_ref") else "")
                      for s, x in v["z_by_subject"].items())
        print("  %-9s %5d   %.3f    %.2f±%.2f   %+5.2f %s   %-18s %.2f vs %.2f"
              % (k, v["n_err"], v["med_pos"], v["ref_mean"], v["ref_sd"], v["z"],
                 "[%+.2f,%+.2f]" % tuple(ci) if ci else "n/a", ps,
                 v["frac_err_gt_075"], v["frac_ref_gt_075"]))

    # ---------------- C. 作为代理
    Dm = dist_matrix(Zte, Cm, classes)
    col = {c: j for j, c in enumerate(classes)}
    d_pred = Dm[np.arange(len(pred)), [col[c] for c in pred]]
    Do = Dm.copy()
    Do[np.arange(len(pred)), [col[c] for c in pred]] = np.inf
    d_other = Do.min(1)
    maha_m = d_other - d_pred                      # 越大越自信
    score = -maha_m
    rho = spearman(maha_m, margin)
    res["proxy"] = {"auroc_maha": float(auroc(score, err)),
                    "auroc_margin": float(auroc(-margin, err)),
                    "auroc_union": logreg_auroc(np.c_[score, -margin], err.astype(int)),
                    "spearman_maha_margin": rho,
                    "gate_pass": bool(abs(rho) <= 0.85), "stratified": []}
    qs = np.quantile(margin, np.linspace(0, 1, 6))
    for i in range(5):
        m = (margin >= qs[i]) & (margin <= qs[i + 1] if i == 4 else margin < qs[i + 1])
        if m.sum() > 40 and 5 <= err[m].sum() <= m.sum() - 5:
            res["proxy"]["stratified"].append({
                "bin": i + 1, "n": int(m.sum()), "n_err": int(err[m].sum()),
                "auroc_maha": float(auroc(score[m], err[m])),
                "maha_std": float(maha_m[m].std()), "margin_std": float(margin[m].std())})

    print("\n== C. 作为代理 ==")
    print("  Spearman(maha, margin) = %+.3f  -> %s"
          % (rho, "PASS" if abs(rho) <= 0.85 else "FAIL (|rho|>0.85)"))
    print("  AUROC(maha)=%.3f  AUROC(margin)=%.3f  union=%.3f"
          % (res["proxy"]["auroc_maha"], res["proxy"]["auroc_margin"],
             res["proxy"]["auroc_union"]))
    for b in res["proxy"]["stratified"]:
        print("    Q%d n=%4d err=%3d  AUROC(maha)=%.3f  maha_sd=%.4f  margin_sd=%.4f"
              % (b["bin"], b["n"], b["n_err"], b["auroc_maha"], b["maha_std"], b["margin_std"]))

    # ---------------- D. 类内（按预测类）
    dz = np.load(args.perturb)
    dpv = dz["dp_noise_s10"].mean(0)
    res["per_class_pred"] = {}
    print("\n== D. 类内（按预测类） ==")
    for c in classes:
        s = np.where(pred == c)[0]
        if len(s) < 60 or err[s].sum() < 10 or (~err[s]).sum() < 10:
            res["per_class_pred"][LABEL_NAMES[c]] = {"n": int(len(s)), "note": "样本或错误数不足"}
            continue
        rec = {"n": int(len(s)), "err_rate": float(err[s].mean()),
               "auroc_margin": float(auroc(-margin[s], err[s])),
               "auroc_maha": float(auroc(score[s], err[s])),
               "auroc_dp": float(auroc(dpv[s], err[s]))}
        A, B, Cp = [], [], []
        for _ in range(args.boot):
            j = s[rng.randint(0, len(s), len(s))]
            if err[j].sum() < 3 or (~err[j]).sum() < 3:
                continue
            A.append(auroc(score[j], err[j]))
            B.append(auroc(-margin[j], err[j]))
            Cp.append(auroc(dpv[j], err[j]))
        if A:
            da = np.array(A) - np.array(B)
            dd = np.array(Cp) - np.array(B)
            rec.update({"diff_maha_margin": float(da.mean()),
                        "diff_maha_ci": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
                        "diff_dp_margin": float(dd.mean()),
                        "diff_dp_ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]})
        res["per_class_pred"][LABEL_NAMES[c]] = rec
        print("  %-4s n=%3d err=%.2f  maha=%.3f (%+.3f %s)  margin=%.3f  dp=%.3f (%+.3f)"
              % (LABEL_NAMES[c], rec["n"], rec["err_rate"], rec["auroc_maha"],
                 rec.get("diff_maha_margin", np.nan),
                 "[%+.3f,%+.3f]" % tuple(rec["diff_maha_ci"]) if "diff_maha_ci" in rec else "",
                 rec["auroc_margin"], rec["auroc_dp"], rec.get("diff_dp_margin", np.nan)))

    # ---------------- E. 类条件协方差（敏感性，预期更差）
    if args.class_cond:
        from sklearn.covariance import LedoitWolf
        Dc = np.full((len(pred), 5), np.nan)
        info = {}
        for c in classes:
            ok = (ytr == c) & (ptr == c)
            X = Etr[ok]
            mu_c = X.mean(0)
            c_lw = LedoitWolf().fit(X - mu_c)
            Wc, cnd, _ = whiten(c_lw.covariance_)
            Dc[:, c] = np.linalg.norm((E - mu_c) @ Wc, axis=1)
            info[LABEL_NAMES[c]] = {"n": int(ok.sum()), "shrinkage": float(c_lw.shrinkage_),
                                    "cond": cnd}
        dcp = Dc[np.arange(len(pred)), [col[c] for c in pred]]
        Dco = Dc.copy()
        Dco[np.arange(len(pred)), [col[c] for c in pred]] = np.inf
        mc = Dco.min(1) - dcp
        res["class_cond"] = {
            "fit": info, "auroc": float(auroc(-mc, err)),
            "auroc_margin": float(auroc(-margin, err)),
            "spearman_margin": spearman(mc, margin),
            "per_class": {LABEL_NAMES[c]: {"n": int((pred == c).sum()),
                                           "auroc": float(auroc(-mc[pred == c], err[pred == c]))}
                          for c in classes
                          if (pred == c).sum() >= 60 and 10 <= err[pred == c].sum() <= (pred == c).sum() - 10},
        }
        print("\n== E. 类条件协方差（每类各自的 Sigma） ==")
        print("  AUROC=%.3f  vs pooled=%.3f  vs margin=%.3f   Spearman(margin)=%+.3f"
              % (res["class_cond"]["auroc"], res["proxy"]["auroc_maha"],
                 res["class_cond"]["auroc_margin"], res["class_cond"]["spearman_margin"]))
        for k, v in res["class_cond"]["per_class"].items():
            print("    类内 %-4s n=%3d  AUROC=%.3f" % (k, v["n"], v["auroc"]))

    os.makedirs(args.res, exist_ok=True)
    with open(os.path.join(args.res, "summary_maha.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    np.savez_compressed(
        os.path.join(args.res, "maha_data.npz"),
        pos_maha=np.array([axis_pos(Zte, Cm[int(a)], Cm[int(b)], np.array([i]))[0]
                           if a != b else 0.5 for i, (a, b) in enumerate(zip(y, pred))]),
        d_pred=d_pred, d_other=d_other, maha_margin=maha_m, margin=margin,
        pred=pred, y=y, err=err, subj=cl)
    print("\n[done] summary_maha.json / maha_data.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--perturb", default="results/perturb_data.npz")
    ap.add_argument("--shrink", default="lw", choices=["lw", "oas", "none"])
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--min-err", type=int, default=12)
    ap.add_argument("--class-cond", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()

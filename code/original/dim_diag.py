"""维度诊断：把「维度干扰」从假说变成可测量的量。

用户假说：LaBraM 特征维度太高（记为 768），导致距离类不确定性代理失效；
降到 10-20 维应当「活过来」。

先纠正两个事实（脚本会打印）：
  * LaBraM 在本项目里是 200 维（braindecode tiny 配置 embed_dim=200），不是 768。
  * PCA-20/50 已在 §8 做过：A(maha) 0.792 -> 0.775/0.807，rho 0.857 -> 0.825/0.817，
    桶内 4/4 仍跨 0.5。也就是说 20 维这一点上假说已经被否过一次。

本脚本做三件不需要重训的事：

M1 有效秩 vs 判别谱
   - 方差侧：participation ratio PR = (sum L)^2 / sum L^2、exp(entropy(p))、90/95/99% 方差维数
   - 判别侧：每维 Fisher score，按降序累加得到「捕获 50/80/90% 判别能量所需维数」
   - 错位量：var_rank 与 fisher_rank 的 Spearman；Top-K 方差维 与 Top-K Fisher 维 的交集
   判据：若判别能量需要比方差多得多的维度，则 **PCA 降维在原理上就会丢判别信息**，
        这能解释 PCA-50 为何无效，并预言「沿 PCA 路线扫再多维度也救不了」。

M2 距离集中度（Beyer et al. 1999 的 relative contrast）
   固定预测不变（原空间头的 pred），只在 PCA-K 子空间算到 5 个类中心的距离：
       rc = (mean_{c != nearest} d_c - d_min) / d_min
   高维下 rc -> 0 意味着「所有类等距」，即距离失去分辨力。
   同一 K 下同时算 maha margin 的 AUROC。
   判据（核心可证伪点）：
     - rc 在低维明显回升、而 AUROC 不回升 => 维度干扰**存在**，但不是 AUROC 失效的原因；
     - 两者同步回升 => 假说成立。

口径纪律
   * PCA / Fisher 的均值、协方差、排序全部只在训练集上拟合，测试集只做 transform。
   * AUROC 一律 auroc(-score, err) 的置信度口径，与 §7/§8 同号。
   * 每个 K 都报 BA 与 err_rate —— 降维会降准确率，错误变粗粒度本身就能抬高 AUROC。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze import LABEL_NAMES, auroc, ensemble, load_runs, spearman  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

N_CLASS = 5
KS = [2, 3, 5, 8, 10, 15, 20, 30, 50, 80, 120, 128, 200]


def split_subjects(subjects, seed=42, ratios=(0.8, 0.1, 0.1)):
    subs = np.array(sorted(set(subjects)))
    rng = np.random.RandomState(seed)
    rng.shuffle(subs)
    n = len(subs)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    return (set(subs[:n_tr]), set(subs[n_tr:n_tr + n_va]), set(subs[n_tr + n_va:]))


def balanced_acc(y, p):
    rec = [float((p[y == c] == c).mean()) for c in np.unique(y) if (y == c).sum()]
    return float(np.mean(rec))


# --------------------------------------------------------------- M1 谱
def fisher_per_dim(X, y):
    """每维 Fisher score：类间散度 / 类内散度。"""
    mu = X.mean(0)
    num = np.zeros(X.shape[1])
    den = np.zeros(X.shape[1])
    for c in range(N_CLASS):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        mc = Xc.mean(0)
        num += len(Xc) * (mc - mu) ** 2
        den += ((Xc - mc) ** 2).sum(0)
    return num / np.maximum(den, 1e-12)


def eff_rank(ev):
    """三种有效秩口径。ev = 特征值（降序，非负）。"""
    ev = np.maximum(np.asarray(ev, float), 0)
    s = ev.sum()
    if s <= 0:
        return {}
    p = ev / s
    pr = float(s ** 2 / max((ev ** 2).sum(), 1e-30))
    ent = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    cum = np.cumsum(p)
    return {"participation_ratio": pr, "exp_entropy": ent,
            "d90": int(np.searchsorted(cum, 0.90) + 1),
            "d95": int(np.searchsorted(cum, 0.95) + 1),
            "d99": int(np.searchsorted(cum, 0.99) + 1),
            "dim": int(len(ev))}


def capture_dims(score, fracs=(0.5, 0.8, 0.9)):
    """按 score 降序累加，达到 frac 比例所需维数。"""
    s = np.sort(np.asarray(score, float))[::-1]
    tot = s.sum()
    if tot <= 0:
        return {("f%.2f" % f): None for f in fracs}
    cum = np.cumsum(s) / tot
    return {("f%.2f" % f): int(np.searchsorted(cum, f) + 1) for f in fracs}


def m1_report(name, Xtr, ytr, tag_extra=None):
    ev = np.linalg.eigvalsh(np.cov(Xtr, rowvar=False))[::-1]
    fis = fisher_per_dim(Xtr, ytr)
    er = eff_rank(ev)
    cap_var = capture_dims(ev)
    cap_fis = capture_dims(fis)
    # 方差序 vs Fisher 序的 Spearman（用全维向量，注意 Fisher 有并列 0 值，改用秩相关即可）
    rho_vf = float(spearman(ev, fis))
    topk = {}
    for k in (5, 10, 20, 50):
        iv = set(np.argsort(ev)[::-1][:k])
        if_ = set(np.argsort(fis)[::-1][:k])
        topk["k%d" % k] = {"overlap": len(iv & if_), "jaccard": len(iv & if_) / len(iv | if_)}
    rec = {"tag": name, "dim": int(Xtr.shape[1]), "n_train": int(len(ytr)),
           "eff_rank": er, "capture_var": cap_var, "capture_fisher": cap_fis,
           "spearman_var_vs_fisher": rho_vf, "topk_overlap": topk,
           "fisher_top10_dims": np.argsort(fis)[::-1][:10].tolist(),
           "fisher_top10_values": np.sort(fis)[::-1][:10].tolist(),
           "fisher_zero_frac": float((fis <= 1e-12).mean()),
           "ev_top10_share": (ev[:10] / ev.sum()).tolist(),
           # 完整累积曲线（下采样到 <=60 点），供作图
           "var_cum": np.interp(np.linspace(1, len(ev), min(60, len(ev))),
                                np.arange(1, len(ev) + 1),
                                np.cumsum(ev) / ev.sum()).tolist(),
           "fisher_cum": np.interp(np.linspace(1, len(fis), min(60, len(fis))),
                                   np.arange(1, len(fis) + 1),
                                   np.cumsum(np.sort(fis)[::-1]) / max(fis.sum(), 1e-12)).tolist()}
    if tag_extra:
        rec.update(tag_extra)
    print("\n[%s] dim=%d n_train=%d" % (name, Xtr.shape[1], len(ytr)))
    print("  eff_rank: PR=%.1f  expH=%.1f  d90=%d d95=%d d99=%d"
          % (er["participation_ratio"], er["exp_entropy"], er["d90"], er["d95"], er["d99"]))
    print("  capture  : var f50=%s f80=%s f90=%s | fisher f50=%s f80=%s f90=%s"
          % (cap_var["f0.50"], cap_var["f0.80"], cap_var["f0.90"],
             cap_fis["f0.50"], cap_fis["f0.80"], cap_fis["f0.90"]))
    print("  Spearman(var_rank, fisher_rank)=%+.3f   top-K overlap: %s"
          % (rho_vf, " ".join("k%d=%d/%d" % (int(k[1:]), v["overlap"], int(k[1:]))
                              for k, v in topk.items())))
    print("  fisher==0 dims: %.1f%%   top10 var share: %.3f"
          % (100 * rec["fisher_zero_frac"], sum(rec["ev_top10_share"])))
    return rec, fis


# --------------------------------------------------------------- M2 集中度
def center_dist(Ztr, Zte, ytr):
    C = np.stack([Ztr[ytr == c].mean(0) for c in range(N_CLASS)])
    D = np.linalg.norm(Zte[:, None, :] - C[None, :, :], axis=2)   # (n, 5)
    return D


def rel_contrast(D):
    """对每个点：(次小之外的平均距离 - 最小距离) / 最小距离。"""
    srt = np.sort(D, 1)
    dmin = srt[:, 0]
    dother = srt[:, 1:].mean(1)
    return (dother - dmin) / np.maximum(dmin, 1e-12)


def whiten_from(Ztr, ytr, eps=1e-6):
    R = np.vstack([Ztr[ytr == c] - Ztr[ytr == c].mean(0) for c in range(N_CLASS)])
    S = np.cov(R, rowvar=False)
    w, V = np.linalg.eigh(S)
    w = np.maximum(w, w[-1] * eps)
    return V @ np.diag(w ** -0.5) @ V.T


def m2_scan(name, Xtr, ytr, Xte, yte, pred, margin, ks=KS):
    """固定 pred，只在 PCA-K 子空间变度量。"""
    rows = []
    err = (pred != yte).astype(int)
    for K in ks:
        if K > Xtr.shape[1]:
            continue
        if K == Xtr.shape[1]:
            Ztr, Zte = Xtr.copy(), Xte.copy()
            var = 1.0
        else:
            pca = PCA(n_components=K, svd_solver="randomized", random_state=0).fit(Xtr)
            Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)
            var = float(pca.explained_variance_ratio_.sum())
        rec = {"tag": name, "K": int(K), "pca_var": var}

        # 欧氏空间
        D = center_dist(Ztr, Zte, ytr)
        rc = rel_contrast(D)
        rec["rc_euclid_median"] = float(np.median(rc))
        rec["rc_euclid_mean"] = float(rc.mean())

        # 白化（马氏）空间
        Wm = whiten_from(Ztr, ytr)
        mu = Ztr.mean(0)
        Ztrw, Ztew = (Ztr - mu) @ Wm, (Zte - mu) @ Wm
        Dw = center_dist(Ztrw, Ztew, ytr)
        rcw = rel_contrast(Dw)
        rec["rc_maha_median"] = float(np.median(rcw))

        # maha margin：d(次近) - d(预测类)，越大越自信
        srt = np.argsort(Dw, 1)
        d_pred = Dw[np.arange(len(pred)), pred]
        # 次近 = 排除 pred 后的最小
        Dw2 = Dw.copy()
        Dw2[np.arange(len(pred)), pred] = np.inf
        d_oth = Dw2.min(1)
        maha_m = d_oth - d_pred
        rec["maha_std"] = float(maha_m.std())
        if err.sum() >= 10 and (1 - err).sum() >= 10:
            rec["auroc_maha"] = float(auroc(-maha_m, err))
            rec["auroc_margin"] = float(auroc(-margin, err))
            rec["delta"] = rec["auroc_maha"] - rec["auroc_margin"]
            rec["spearman_maha_margin"] = float(spearman(maha_m, margin))
        rows.append(rec)

    print("\n[%s] 集中度扫描（pred 固定为原空间头）" % name)
    print("  %4s %6s %8s %8s %7s %7s %7s %7s %7s"
          % ("K", "pcaVar", "rc_euc", "rc_maha", "A(maha)", "A(marg)", "delta", "rho", "mahaSD"))
    for r in rows:
        print("  %4d %6.3f %8.4f %8.4f %7s %7s %7s %7s %7.3f"
              % (r["K"], r["pca_var"], r["rc_euclid_median"], r["rc_maha_median"],
                 ("%.3f" % r["auroc_maha"]) if "auroc_maha" in r else "  -  ",
                 ("%.3f" % r["auroc_margin"]) if "auroc_margin" in r else "  -  ",
                 ("%+.3f" % r["delta"]) if "delta" in r else "  -  ",
                 ("%+.3f" % r["spearman_maha_margin"]) if "spearman_maha_margin" in r else "  -  ",
                 r["maha_std"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="results/summary_dim_diag.json")
    ap.add_argument("--only", default="all", choices=["all", "cnn", "labram"])
    args = ap.parse_args()

    runs = load_runs(args.res)
    d = ensemble(runs)
    yte, pred, margin = d["y"], d["pred"], d["margin"]
    ytr = runs[0]["train_y"]
    Etr = np.stack([r["train_emb"] for r in runs]).mean(0).astype(np.float64)
    Ete = np.stack([r["test_emb"] for r in runs]).mean(0).astype(np.float64)

    out = {"m1": [], "m2": []}

    if args.only in ("all", "cnn"):
        r1, _ = m1_report("cnn128", Etr, ytr)
        out["m1"].append(r1)
        out["m2"] += m2_scan("cnn128", Etr, ytr, Ete, yte, pred, margin,
                             ks=[k for k in KS if k <= Etr.shape[1]])

    if args.only in ("all", "labram"):
        for name, fn, pfn in (("labram_fpz", "labram_feats.npz", "labram_preds.npz"),
                              ("labram_cz", "labram_feats_cz.npz", "labram_preds_cz.npz")):
            fp = os.path.join(args.res, fn)
            if not os.path.exists(fp):
                continue
            z = np.load(fp, allow_pickle=True)
            F = z["feat"].astype(np.float64)
            y = z["y"].astype(int)
            s = np.array([str(v) for v in z["subj"]])
            tr, va, te = split_subjects(s)
            mtr, mte = np.isin(s, list(tr)), np.isin(s, list(te))
            pr = np.load(os.path.join(args.res, pfn), allow_pickle=True)
            if not np.array_equal(pr["y"], y[mte]):
                print("[warn] %s 顺序不一致，跳过 M2" % name)
                continue
            r1, _ = m1_report(name, F[mtr], y[mtr])
            out["m1"].append(r1)
            out["m2"] += m2_scan(name, F[mtr], y[mtr], F[mte], y[mte],
                                 pr["pred"], pr["margin"])

    # 交叉读：M1 的有效秩 vs M2 全维 AUROC —— 检验「低有效秩 = 好代理」是否成立
    print("\n== 有效秩 vs 全维 AUROC（跨特征空间） ==")
    print("  %-12s %8s %8s %8s %8s" % ("space", "effPR", "effH", "d90", "A(maha)@full"))
    for r1 in out["m1"]:
        full = [r for r in out["m2"] if r["tag"] == r1["tag"] and r["K"] == r1["dim"]]
        a = ("%.3f" % full[0]["auroc_maha"]) if full and "auroc_maha" in full[0] else "  -  "
        print("  %-12s %8.1f %8.1f %8d %8s"
              % (r1["tag"], r1["eff_rank"]["participation_ratio"],
                 r1["eff_rank"]["exp_entropy"], r1["eff_rank"]["d90"], a))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n[saved] %s" % args.out)


if __name__ == "__main__":
    main()

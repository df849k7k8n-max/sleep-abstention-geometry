"""维度 / 样本量对马氏度量的影响：pooled + shrinkage 的失效边界。

动机（用户提出）：马氏需要类内协方差 Σ。768 维下每类只有几百个样本，Σ 会奇异。
本脚本把这件事从「担心」变成「测量」：

  1. pooled 类内协方差 + Ledoit-Wolf 收缩（共享协方差，样本量最多的方案）
  2. 维度消融：全维 vs PCA-50 vs PCA-20（训练集拟合 PCA，不碰测试集）
  3. 样本量消融：固定全维，把最小类（N3）的参与样本数压到 2000/600/300/150，
     直接找 Σ 从哪里开始失效——以及失效时它**退化成什么**（不是变奇异，是变欧氏）
  4. 两个判据照旧：(a) 同 margin 桶内的 AUROC 能否跨过 0.5；(b) 与 margin 的 Spearman 是否下降

口径说明：本节用标准 pooled within-class 协方差
    Σ = (1/(N-K)) Σ_c Σ_{i∈c} (x_i - μ_c)(x_i - μ_c)^T
它只需要真标签，不需要训练期预测，因此 CNN 与 LaBraM 两个特征空间可以严格同口径比较。
（§7 用的是「真类==预测类」子集估计，两者会在输出里并排给出，用于确认结论不依赖这个细节。）
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze import (LABEL_NAMES, auroc, ensemble, load_runs,  # noqa: E402
                     logreg_auroc, spearman)

from sklearn.covariance import LedoitWolf  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

N_CLASS = 5


# ------------------------------------------------------------------ 工具
def split_subjects(subjects, seed=42, ratios=(0.8, 0.1, 0.1)):
    subs = np.array(sorted(set(subjects)))
    rng = np.random.RandomState(seed)
    rng.shuffle(subs)
    n = len(subs)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    return (set(subs[:n_tr]), set(subs[n_tr:n_tr + n_va]), set(subs[n_tr + n_va:]))


def pooled_within(X, y, n_cap=None, rng=None):
    """按类中心化后池化。n_cap 限制每类参与估计的样本数（模拟小样本）。"""
    parts, used = [], []
    for c in range(N_CLASS):
        idx = np.where(y == c)[0]
        if n_cap is not None and len(idx) > n_cap:
            idx = rng.choice(idx, n_cap, replace=False)
        Xc = X[idx]
        parts.append(Xc - Xc.mean(0))
        used.append(len(idx))
    return np.vstack(parts), used


def fit_cov(R, method="lw", lam=1e-2):
    """返回 (Sigma, shrinkage)。plain 用于展示不加正则时有多病态。"""
    k, d = R.shape
    if method == "lw":
        c = LedoitWolf().fit(R)
        return c.covariance_, float(c.shrinkage_)
    S = np.cov(R, rowvar=False)
    if method == "plain":
        return S, 0.0
    if method == "diag":  # 对角线加载：Σ + λ·mean(diag)·I
        return S + lam * np.trace(S) / d * np.eye(d), float("nan")
    raise ValueError(method)


def whiten(S, rel_floor=1e-6):
    w, V = np.linalg.eigh(S)
    wmax = float(w[-1])
    cond = float(wmax / max(w[0], 1e-12))
    floor = max(wmax * rel_floor, 1e-12)
    nclip = int((w < floor).sum())
    w = np.maximum(w, floor)
    return V @ np.diag(w ** -0.5) @ V.T, cond, nclip


def class_means(Z, y):
    return {c: Z[y == c].mean(0) for c in range(N_CLASS) if (y == c).sum() >= 20}


def maha_margin(Ztr, Zte, ytr, pred):
    """share-Σ 马氏 distance margin：d(次近类) − d(预测类)，越大越自信。"""
    C = class_means(Ztr, ytr)
    classes = sorted(C)
    D = np.stack([np.linalg.norm(Zte - C[c], axis=1) for c in classes], 1)
    col = {c: i for i, c in enumerate(classes)}
    d_pred = D[np.arange(len(pred)), [col[c] for c in pred]]
    D2 = D.copy()
    D2[np.arange(len(pred)), [col[c] for c in pred]] = np.inf
    d_other = D2.min(1)
    return d_other - d_pred, d_pred, d_other, C


def euc_like(Ztr, Zte, ytr, pred, mode="euclid"):
    """欧氏 / 余弦端点：用来标定「白化消失时度量退化成什么」。"""
    C = class_means(Ztr, ytr)
    classes = sorted(C)
    if mode == "euclid":
        S = -np.stack([np.linalg.norm(Zte - C[c], axis=1) for c in classes], 1)
    else:
        Zn = Zte / np.maximum(np.linalg.norm(Zte, axis=1, keepdims=True), 1e-12)
        S = np.stack([Zn @ (C[c] / max(np.linalg.norm(C[c]), 1e-12)) for c in classes], 1)
    col = {c: i for i, c in enumerate(classes)}
    s_pred = S[np.arange(len(pred)), [col[c] for c in pred]]
    S2 = S.copy()
    S2[np.arange(len(pred)), [col[c] for c in pred]] = -np.inf
    return s_pred - S2.max(1)


def standardize_within(s, pred, n_class=N_CLASS):
    """按预测类做 z 标准化：剥掉「类身份」带来的整体偏移。"""
    out = np.zeros_like(s)
    for c in range(n_class):
        m = pred == c
        if m.sum() > 1:
            out[m] = (s[m] - s[m].mean()) / max(s[m].std(), 1e-9)
    return out


def stratify(score, margin, err, nbins=5, min_err=15):
    """按 margin 分位分桶。与 §7 同口径（linspace(0,1,6)）。"""
    qs = np.quantile(margin, np.linspace(0, 1, nbins + 1))
    out = []
    for b in range(nbins):
        lo, hi = qs[b], qs[b + 1]
        m = (margin >= lo) & (margin <= hi) if b == nbins - 1 else (margin >= lo) & (margin < hi)
        n, ne = int(m.sum()), int(err[m].sum())
        rec = {"bin": b + 1, "n": n, "n_err": ne,
               "err_rate": float(err[m].mean()) if n else None,
               "maha_std": float(score[m].std()) if n > 1 else None,
               "margin_std": float(margin[m].std()) if n > 1 else None,
               "reliable": bool(ne >= min_err and (n - ne) >= min_err)}
        if rec["reliable"]:
            rec["auroc_maha"] = float(auroc(score[m], err[m]))
            rec["auroc_margin"] = float(auroc(-margin[m], err[m]))
        out.append(rec)
    return out


def evaluate(tag, Etr, ytr, Ete, yte, pred, margin, method="lw", n_cap=None,
             pca_dim=None, seed=0):
    """返回一条完整结果记录。"""
    rng = np.random.RandomState(seed)
    rec = {"tag": tag, "method": method, "n_cap": n_cap, "pca_dim": pca_dim}

    Xtr, Xte = Etr.copy(), Ete.copy()
    k, d = Xtr.shape

    if pca_dim is not None and pca_dim < d:
        pca = PCA(n_components=pca_dim, svd_solver="randomized", random_state=0)
        pca.fit(Xtr)                      # 只在训练集上拟合
        Xtr = pca.transform(Xtr)
        Xte = pca.transform(Xte)
        rec["pca_var"] = float(pca.explained_variance_ratio_.sum())
        d = pca_dim

    R, used = pooled_within(Xtr, ytr, n_cap=n_cap, rng=rng)
    rec.update({"dim": int(d), "n_fit": int(R.shape[0]), "per_class_fit": used,
                "ratio_n_over_d": float(R.shape[0] / d)})

    S, shrink = fit_cov(R, method)
    rec["shrinkage"] = shrink
    Wm, cond, nclip = whiten(S)
    rec["cond"] = cond
    rec["clipped_eig"] = nclip

    mu = Xtr.mean(0)
    Ztr, Zte = (Xtr - mu) @ Wm, (Xte - mu) @ Wm

    maha_m, d_pred, d_other, _ = maha_margin(Ztr, Zte, ytr, pred)
    rec["maha_margin_mean"] = float(maha_m.mean())
    rec["maha_margin_std"] = float(maha_m.std())

    err = (pred != yte).astype(int)
    score = -maha_m                       # 越大越易错
    rec["err_rate"] = float(err.mean())

    # 类内标准化版本：剥掉「类身份」偏移，检验分桶优势是否只是类构成
    mz = standardize_within(maha_m, pred)
    gz = standardize_within(margin, pred)
    rec["class_std"] = {}
    if err.sum() >= 10 and (1 - err).sum() >= 10:
        rec["auroc_maha"] = float(auroc(score, err))
        rec["auroc_margin"] = float(auroc(-margin, err))
        rec["auroc_union"] = float(logreg_auroc(np.c_[score, -margin], err))
        rec["delta_maha"] = rec["auroc_maha"] - rec["auroc_margin"]
        rec["increment"] = rec["auroc_union"] - rec["auroc_margin"]
        rec["class_std"]["auroc_maha"] = float(auroc(-mz, err))
        rec["class_std"]["auroc_margin"] = float(auroc(-gz, err))
        rec["class_std"]["spearman"] = float(spearman(mz, margin))
    rec["spearman"] = float(spearman(maha_m, margin))   # 与 §7 同符号约定：置信度 vs 置信度

    # 端点：白化消失时度量退化成什么。必须在**未白化**的空间里算，否则与马氏等价。
    for mode in ("euclid", "cosine"):
        v = euc_like(Xtr, Xte, ytr, pred, mode=mode)
        if err.sum() >= 10 and (1 - err).sum() >= 10:
            rec["endpoint_" + mode] = {"auroc": float(auroc(-v, err)),
                                       "spearman": float(spearman(v, margin))}

    rec["bins"] = stratify(score, margin, err.astype(bool))
    rec["bins_std"] = stratify(-mz, margin, err.astype(bool))
    rec["bins_margin_std"] = stratify(-gz, margin, err.astype(bool))
    rel = [b for b in rec["bins"] if b["reliable"]]
    rec["bin_auroc_maha"] = [b["auroc_maha"] for b in rel]
    rec["n_bins_crossing_0_5"] = int(sum(1 for b in rel if b["auroc_maha"] > 0.5))
    rec["n_bins_reliable"] = len(rel)

    # 类内（按预测类）——与 §7 同口径留一个可比的正面结果
    cls = {}
    for c in range(N_CLASS):
        s = pred == c
        if s.sum() >= 60 and err[s].sum() >= 10 and (1 - err[s]).sum() >= 10:
            cls[LABEL_NAMES[c]] = {"n": int(s.sum()),
                                   "auroc_maha": float(auroc(score[s], err[s])),
                                   "auroc_margin": float(auroc(-margin[s], err[s]))}
    rec["per_class_pred"] = cls
    rec["maha_mean_by_class"] = {
        LABEL_NAMES[c]: {"mean": float(maha_m[pred == c].mean()),
                         "sd": float(maha_m[pred == c].std()),
                         "err_rate": float((pred[pred == c] != yte[pred == c]).mean()),
                         "n": int((pred == c).sum())}
        for c in range(N_CLASS) if (pred == c).sum() > 1}
    return rec


def load_labram(path, seed=42):
    z = np.load(path, allow_pickle=True)
    F, y, s = z["feat"].astype(np.float64), z["y"], np.array([str(v) for v in z["subj"]])
    tr, va, te = split_subjects(s, seed=seed)
    mtr, mte = np.isin(s, list(tr)), np.isin(s, list(te))
    return F[mtr], y[mtr], F[mte], y[mte], s[mte]


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="results/summary_maha_dim.json")
    args = ap.parse_args()

    runs = load_runs(args.res)
    d = ensemble(runs)
    yte, pred, margin = d["y"], d["pred"], d["margin"]
    ytr = runs[0]["train_y"]
    Etr = np.stack([r["train_emb"] for r in runs]).mean(0).astype(np.float64)
    Ete = np.stack([r["test_emb"] for r in runs]).mean(0).astype(np.float64)
    print("[cnn] train=%s test=%d dim=%d" % (Etr.shape, len(yte), Ete.shape[1]))

    rows = []
    spectrum = {}

    # ---- CNN 128 维：全维 / PCA → 模拟「降维后算」
    for pd in (None, 50, 20):
        rows.append(evaluate("cnn128" + ("" if pd is None else "-pca%d" % pd),
                             Etr, ytr, Ete, yte, pred, margin, pca_dim=pd))
    spectrum["cnn128"] = np.cumsum(PCA().fit(Etr).explained_variance_ratio_).tolist()

    # ---- LaBraM 200 维：全维 / PCA → 50 / 20
    lab = {}
    for name, fn in (("labram_fpz", "labram_feats.npz"), ("labram_cz", "labram_feats_cz.npz")):
        p = os.path.join(args.res, fn)
        if not os.path.exists(p):
            continue
        Ltr, Lytr, Lte, Lyte, Lsubj = load_labram(p)
        pr = np.load(os.path.join(args.res, "labram_preds%s.npz"
                                  % ("" if name.endswith("fpz") else "_cz")),
                     allow_pickle=True)
        if not np.array_equal(pr["y"], Lyte):
            print("[warn] %s 测试集顺序与 preds 不一致，跳过" % name)
            continue
        lab[name] = (Ltr, Lytr, Lte, Lyte, pr["pred"], pr["margin"])
        spectrum[name] = np.cumsum(PCA().fit(Ltr).explained_variance_ratio_).tolist()
        print("[%s] train=%s test=%d dim=%d" % (name, Ltr.shape, len(Lyte), Lte.shape[1]))
        for pd in (None, 50, 20):
            rows.append(evaluate(name + ("" if pd is None else "-pca%d" % pd),
                                 Ltr, Lytr, Lte, Lyte, pr["pred"], pr["margin"], pca_dim=pd))

    # ---- 样本量消融：固定全维，压最小类的参与样本数
    print("\n== 样本量消融（全维，不加 PCA） ==")
    for name in list(lab):
        Ltr, Lytr, Lte, Lyte, lpred, lmargin = lab[name]
        for cap in (2000, 600, 300, 150, 60):
            rows.append(evaluate("%s-cap%d" % (name, cap), Ltr, Lytr, Lte, Lyte,
                                 lpred, lmargin, n_cap=cap))
    for cap in (600, 300, 150, 60):
        rows.append(evaluate("cnn128-cap%d" % cap, Etr, ytr, Ete, yte, pred, margin,
                             n_cap=cap))

    # ---- 不加正则的对照组：同一数据、plain 协方差，看条件数与裁剪数
    print("\n== 无正则对照（plain Σ，靠 rel_floor 裁剪） ==")
    for name in list(lab):
        Ltr, Lytr, Lte, Lyte, lpred, lmargin = lab[name]
        for cap in (None, 300, 150):
            rows.append(evaluate("%s-plain%s" % (name, "" if cap is None else "-cap%d" % cap),
                                 Ltr, Lytr, Lte, Lyte, lpred, lmargin,
                                 method="plain", n_cap=cap))

    # ---- 打印
    print("\n%-26s %4s %6s %7s %9s %7s %7s %7s %7s %7s %7s %7s %6s"
          % ("setting", "dim", "n_fit", "n/d", "cond", "shrink", "A(maha)", "A(std)",
             "A(euc)", "A(marg)", "union", "rho", "bin>0.5"))
    for r in rows:
        print("%-26s %4d %6d %7.1f %9.1e %7s %7s %7s %7s %7s %7s %7s %3d/%-2d"
              % (r["tag"], r["dim"], r["n_fit"], r["ratio_n_over_d"], r["cond"],
                 ("%.3f" % r["shrinkage"]) if r.get("shrinkage") is not None and
                 not np.isnan(r.get("shrinkage", np.nan)) else "  -  ",
                 ("%.3f" % r["auroc_maha"]) if "auroc_maha" in r else "  -  ",
                 ("%.3f" % r["class_std"]["auroc_maha"])
                 if r.get("class_std", {}).get("auroc_maha") else "  -  ",
                 ("%.3f" % r["endpoint_euclid"]["auroc"]) if "endpoint_euclid" in r else "  -  ",
                 ("%.3f" % r["auroc_margin"]) if "auroc_margin" in r else "  -  ",
                 ("%.3f" % r["auroc_union"]) if "auroc_union" in r else "  -  ",
                 "%+.3f" % r["spearman"],
                 r["n_bins_crossing_0_5"], r["n_bins_reliable"]))

    print("\n== 桶内 AUROC（仅可靠桶；raw = 原分数，std = 类内标准化后） ==")
    for r in rows:
        bs = [b for b in r["bins"] if b["reliable"]]
        if not bs:
            continue
        bz = [b for b in r["bins_std"] if b["reliable"]]
        print("  %-26s raw %s  | std %s"
              % (r["tag"],
                 " ".join("%.3f" % b["auroc_maha"] for b in bs),
                 " ".join("%.3f" % b["auroc_maha"] for b in bz)))

    out = {"rows": rows,
           "spectrum": spectrum,
           "note": "pooled within-class Σ (per-class centre + pool) + Ledoit-Wolf; "
                   "PCA fit on train only; bins = margin quintiles, reliable if n_err>=15; "
                   "bins_std = same after z-scoring the score within each predicted class"}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n[saved] %s" % args.out)


if __name__ == "__main__":
    main()

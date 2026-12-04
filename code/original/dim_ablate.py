"""降维消融（M3）与定向加噪（M4）。

M3 降维路径对照
   三条路径，同一 K：PCA（保方差）/ Fisher（保判别，仅用训练集标签）/ Random（随机 K 维，零信息对照）
   每层重选 C（验证集 BA），5 个 bootstrap 头给 U，口径与 labram_probe.py 完全一致。
   报 BA、err_rate、U 均值、AUROC(U)、AUROC(-margin)、delta、rho，以及桶内与「预测 N1 类内」。
   判据：delta>0 且 CI 不含 0 才算「活过来」；同时 BA 掉超过 3 点则标记「任务变简单」。

M4 定向加噪
   embedding 上按维度 std 归一化（已 StandardScaler，故 σ 即相对 std 倍数），**只扰测试侧**
   （训练侧加噪会让模型适应，语义就变成 data augmentation，看不到敏感性）。
   四组等维数对照，K=10：
     A 全维 200   —— 噪声按 sqrt(K/200) 折算，保证总能量与 K 维组一致
     B Fisher Top-10（强维）
     C Random 10（零假设：若 B≈C，则「强维」无特殊性，实验退化为纯剂量-反应）
     D Fisher Bottom-10（弱维）
   σ ∈ {0.2,0.4,0.8}，每档 3 次噪声重复取均值。
   说明：用 Fisher Top-K 定义强维再在强维上加噪看「更疼」，本身是同义反复（Fisher 高即类间差异大）。
   本设计不追求「B 更疼」，而看 B 是否显著区别于 C —— 只有区别于零假设才有信息。
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze import auroc, spearman  # noqa: E402
from dim_diag import balanced_acc, fisher_per_dim  # noqa: E402

N_CLASS = 5
LABEL_NAMES = ["W", "N1", "N2", "N3", "REM"]


def load_split(res_dir):
    s = json.load(open(os.path.join(res_dir, "split.json"), encoding="utf-8"))
    return s["subjects_train"], s["subjects_val"], s["subjects_test"]


def load_space(path, res_dir):
    z = np.load(path, allow_pickle=True)
    F = z["feat"].astype(np.float64)
    y = z["y"].astype(int)
    subj = np.array([str(v) for v in z["subj"]])
    s_tr, s_va, s_te = load_split(res_dir)
    m = {"tr": np.isin(subj, s_tr), "va": np.isin(subj, s_va), "te": np.isin(subj, s_te)}
    return F, y, subj, m


def pick_C(Xtr, ytr, Xva, yva, grid):
    best = None
    for C in grid:
        clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        ba = balanced_acc(yva, clf.predict(Xva))
        if best is None or ba > best[1]:
            best = (C, float(ba))
    return best


def strat_boot(y, rng):
    return np.concatenate([rng.choice(np.where(y == c)[0], (y == c).sum(), replace=True)
                           for c in np.unique(y)])


def train_heads(Xtr, ytr, C, n_heads, seed):
    """训练 5 个 bootstrap 头，返回 (clf 列表, 头所用的 bootstrap 下标)。
    M4 需要对同一批头喂不同的加噪测试集，所以必须把头留住。"""
    rng = np.random.RandomState(seed)
    clfs = []
    for _ in range(n_heads):
        ii = strat_boot(ytr, rng)
        clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced")
        clf.fit(Xtr[ii], ytr[ii])
        clfs.append(clf)
    return clfs


def heads_proba(clfs, X):
    return np.stack([c.predict_proba(X) for c in clfs])


def fit_heads(Xtr, ytr, Xte, C, n_heads, seed):
    return heads_proba(train_heads(Xtr, ytr, C, n_heads, seed), Xte)


def summarize(P, yte, tag, extra=None):
    p_mean = P.mean(0)
    pred = p_mean.argmax(1)
    sp = np.sort(p_mean, 1)
    margin = sp[:, -1] - sp[:, -2]
    u = P[:, np.arange(len(yte)), pred].std(0)
    err = (pred != yte).astype(int)
    rec = dict(tag=tag, n=int(len(yte)), n_err=int(err.sum()),
               acc=float((pred == yte).mean()), ba=balanced_acc(yte, pred),
               err_rate=float(err.mean()), u_mean=float(u.mean()), u_sd=float(u.std()),
               margin_mean=float(margin.mean()), margin_sd=float(margin.std()))
    if err.sum() >= 10 and (1 - err).sum() >= 10:
        rec["auroc_u"] = float(auroc(u, err))
        rec["auroc_margin"] = float(auroc(-margin, err))
        rec["delta"] = rec["auroc_u"] - rec["auroc_margin"]
        rec["spearman"] = float(spearman(u, margin))
    # 桶内（margin 五分位，n_err>=15 才算可靠）
    qs = np.quantile(margin, np.linspace(0, 1, 6))
    bins = []
    for b in range(5):
        m = (margin >= qs[b]) & (margin <= qs[b + 1] if b == 4 else margin < qs[b + 1])
        n, ne = int(m.sum()), int(err[m].sum())
        d = {"bin": b + 1, "n": n, "n_err": ne, "err_rate": float(err[m].mean()) if n else None,
             "u_std": float(u[m].std()) if n > 1 else None,
             "reliable": bool(ne >= 15 and (n - ne) >= 15)}
        if d["reliable"]:
            d["auroc_u"] = float(auroc(u[m], err[m]))
            d["auroc_margin"] = float(auroc(-margin[m], err[m]))
        bins.append(d)
    rec["bins"] = bins
    rec["n_bins_cross_0_5"] = int(sum(1 for b in bins if b["reliable"] and b["auroc_u"] > 0.5))
    rec["n_bins_reliable"] = int(sum(1 for b in bins if b["reliable"]))
    # 预测 N1 类内（§7 唯一正结果的口径）
    cls = {}
    for c in range(N_CLASS):
        m = pred == c
        if m.sum() >= 60 and err[m].sum() >= 10 and (1 - err[m]).sum() >= 10:
            cls[LABEL_NAMES[c]] = {"n": int(m.sum()),
                                   "auroc_u": float(auroc(u[m], err[m])),
                                   "auroc_margin": float(auroc(-margin[m], err[m]))}
    rec["per_class_pred"] = cls
    rec["_aux"] = {"u": u, "margin": margin, "err": err, "pred": pred}
    return rec


# ------------------------------------------------------------------ M3
def m3(name, F, y, m, ks, n_heads=5, seed=0, grid=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0)):
    Ftr_raw, Fva_raw, Fte_raw = F[m["tr"]], F[m["va"]], F[m["te"]]
    ytr, yva, yte = y[m["tr"]], y[m["va"]], y[m["te"]]
    sc0 = StandardScaler().fit(Ftr_raw)
    Ftr_s, Fva_s, Fte_s = sc0.transform(Ftr_raw), sc0.transform(Fva_raw), sc0.transform(Fte_raw)

    fis = fisher_per_dim(Ftr_s, ytr)

    rows = []
    print("\n== M3 [%s] 降维路径对照（d=%d）==" % (name, F.shape[1]))
    print("  %-16s %4s %5s %7s %7s %7s %7s %7s %7s %6s"
          % ("setting", "K", "C", "valBA", "BA", "err", "Umean", "A(U)", "A(marg)", "rho"))

    def add(path, K, Xtr, Xva, Xte, extra):
        C, vba = pick_C(Xtr, ytr, Xva, yva, grid)
        P = fit_heads(Xtr, ytr, Xte, C, n_heads, seed)
        tag = "%s-%s" % (name, path if K is None else "%s%d" % (path, K))
        rec = summarize(P, yte, tag, extra)
        rec.update(dict(path=path, K=K, C=C, val_ba=vba))
        rows.append(rec)
        print("  %-16s %4s %5.3f %7.3f %7.3f %7.3f %7.4f %7s %7s %s"
              % (path, "-" if K is None else K, C, vba, rec["ba"], rec["err_rate"],
                 rec["u_mean"], "%.3f" % rec.get("auroc_u", np.nan),
                 "%.3f" % rec.get("auroc_margin", np.nan),
                 ("%+.3f" % rec["delta"]) if "delta" in rec else "-"))
        return rec

    add("full", None, Ftr_s, Fva_s, Fte_s, {"pca_var": 1.0})

    rs = np.random.RandomState(seed + 7)
    for K in ks:
        if K >= F.shape[1]:
            continue
        # PCA
        pca = PCA(n_components=K, svd_solver="randomized", random_state=0).fit(Ftr_s)
        add("pca", K, pca.transform(Ftr_s), pca.transform(Fva_s), pca.transform(Fte_s),
            {"pca_var": float(pca.explained_variance_ratio_.sum())})
        # Fisher（仅训练集标签）
        idx = np.argsort(fis)[::-1][:K]
        add("fisher", K, Ftr_s[:, idx], Fva_s[:, idx], Fte_s[:, idx], {"dims": idx.tolist()})
        # Random（3 次重复，报均值）
        accs = []
        for r in range(3):
            ridx = rs.choice(F.shape[1], K, replace=False)
            accs.append(add("rand%d" % (r + 1), K, Ftr_s[:, ridx], Fva_s[:, ridx],
                            Fte_s[:, ridx], {"dims": ridx.tolist()}))
        base = {k: np.mean([a[k] for a in accs]) for k in
                ("ba", "err_rate", "u_mean", "auroc_u", "auroc_margin", "delta", "spearman")
                if all(k in a for a in accs)}
        print("  %-16s %4d %5s %7s %7.3f %7.3f %7.4f %7s %7s %s"
              % ("rand-mean", K, "-", "-", base.get("ba", np.nan), base.get("err_rate", np.nan),
                 base.get("u_mean", np.nan), "%.3f" % base.get("auroc_u", np.nan),
                 "%.3f" % base.get("auroc_margin", np.nan),
                 ("%+.3f" % base["delta"]) if "delta" in base else "-"))
    return rows


# ------------------------------------------------------------------ M4
def m4(name, F, y, m, K=10, sigmas=(0.2, 0.4, 0.8), n_heads=5, seed=0, n_rep=3,
       grid=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0)):
    Ftr_raw, Fva_raw, Fte_raw = F[m["tr"]], F[m["va"]], F[m["te"]]
    ytr, yva, yte = y[m["tr"]], y[m["va"]], y[m["te"]]
    sc = StandardScaler().fit(Ftr_raw)
    Xtr, Xva, Xte = sc.transform(Ftr_raw), sc.transform(Fva_raw), sc.transform(Fte_raw)
    d = Xte.shape[1]
    fis = fisher_per_dim(Xtr, ytr)
    order = np.argsort(fis)[::-1]
    groups = {"strong": order[:K], "weak": order[-K:], "full": np.arange(d)}
    scale = {"strong": 1.0, "weak": 1.0, "random": 1.0, "full": float(np.sqrt(K / d))}

    C, vba = pick_C(Xtr, ytr, Xva, yva, grid)
    clfs = train_heads(Xtr, ytr, C, n_heads, seed)
    clean = summarize(heads_proba(clfs, Xte), yte, "%s-clean" % name)
    print("\n== M4 [%s] 定向加噪 (K=%d, C=%.3f, valBA=%.3f) ==" % (name, K, C, vba))
    print("  clean: BA=%.3f err=%.3f Umean=%.4f A(U)=%.3f A(marg)=%.3f delta=%+.3f"
          % (clean["ba"], clean["err_rate"], clean["u_mean"],
             clean.get("auroc_u", np.nan), clean.get("auroc_margin", np.nan),
             clean.get("delta", np.nan)))

    rng = np.random.RandomState(seed + 11)
    groups["random"] = rng.choice(d, K, replace=False)

    rows = []
    print("  %-8s %5s %7s %7s %7s %7s %7s %7s %6s %6s %6s"
          % ("group", "sigma", "BA", "err", "Umean", "A(U)", "A(marg)", "delta", "flip", "bin>", "reliab"))
    for g in ("full", "strong", "random", "weak"):
        idx = groups[g]
        for sg in sigmas:
            reps = []
            for r in range(n_rep):
                Xn = Xte.copy()
                rs = np.random.RandomState((hash((g, round(sg, 3), r)) % (2 ** 31 - 1)))
                Xn[:, idx] += sg * scale[g] * rs.randn(len(Xte), len(idx))
                rr = summarize(heads_proba(clfs, Xn), yte, "")
                rr["flip_rate"] = float((rr["_aux"]["pred"] != clean["_aux"]["pred"]).mean())
                reps.append(rr)
            keys = ("ba", "err_rate", "u_mean", "auroc_u", "auroc_margin", "delta", "flip_rate")
            agg = {k: float(np.mean([r[k] for r in reps])) for k in keys}
            rec = dict(tag="%s-%s-s%.2f" % (name, g, sg), group=g, sigma=sg,
                       n_dims=int(len(idx)), noise_scale=scale[g],
                       n_bins_cross_0_5=float(np.mean([r["n_bins_cross_0_5"] for r in reps])),
                       n_bins_reliable=reps[0]["n_bins_reliable"], **agg)
            # 桶内取 3 次重复的均值
            rec["bins"] = []
            for i in range(5):
                if not reps[0]["bins"][i]["reliable"]:
                    continue
                rec["bins"].append({
                    "bin": reps[0]["bins"][i]["bin"],
                    "n": reps[0]["bins"][i]["n"],
                    "n_err": reps[0]["bins"][i]["n_err"],
                    "err_rate": float(np.mean([r["bins"][i]["err_rate"] for r in reps])),
                    "u_std": float(np.mean([r["bins"][i]["u_std"] for r in reps])),
                    "auroc_u": float(np.mean([r["bins"][i]["auroc_u"] for r in reps])),
                    "auroc_margin": float(np.mean([r["bins"][i]["auroc_margin"] for r in reps])),
                })
            rows.append(rec)
            print("  %-8s %.2f  %7.3f %7.3f %7.4f %7.3f %7.3f %+.3f %6.3f %6.1f %6d"
                  % (g, sg, agg["ba"], agg["err_rate"], agg["u_mean"],
                     agg["auroc_u"], agg["auroc_margin"], agg["delta"],
                     agg["flip_rate"], rec["n_bins_cross_0_5"], rec["n_bins_reliable"]))
    return clean, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="results/summary_dim_ablate.json")
    args = ap.parse_args()

    out = {"m3": [], "m4": []}
    spaces = [("labram_fpz", "labram_feats.npz"), ("labram_cz", "labram_feats_cz.npz")]
    for name, fn in spaces:
        fp = os.path.join(args.res, fn)
        if not os.path.exists(fp):
            continue
        F, y, subj, m = load_space(fp, args.res)
        ks = [2, 5, 10, 20, 50, 100]
        out["m3"] += m3(name, F, y, m, ks)
        clean, rows = m4(name, F, y, m, K=10, sigmas=(0.5, 1.0, 2.0), n_rep=3)
        out["m4"].append({"clean": clean, "rows": rows})

    for grp in ("m3",):
        for r in out[grp]:
            r.pop("_aux", None)
    for blk in out["m4"]:
        blk["clean"].pop("_aux", None)
        for r in blk["rows"]:
            r.pop("_aux", None)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n[saved] %s" % args.out)


if __name__ == "__main__":
    main()

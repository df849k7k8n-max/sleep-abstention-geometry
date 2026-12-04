# -*- coding: utf-8 -*-
"""HMC：多中心下 τ 恒等式是否仍成立、几何含义是否改变（对齐主集 §14.12 结果五）。

两层要分开：
  代数层：τ<0.5 ⟺ dt<dp 是恒等式，只要 dt/dp/L 同源，GMM 最近子中心下仍应 0 违反。
  几何层：τ 的投影含义要求 dt/dp/L 构成同一三角形。多中心下锚点逐样本漂移，
          若仍用原型心间距 L_mean 而不用最近子中心间距 L_rep，三角形不闭合。

口径：距离仍是 128 维欧氏；只把单中心换成 GMM2 最近子中心；CNN 预测固定。
数据源 results/hmc/main_emb（--save-train-emb 重训产物）。

用法：
  PYTHONPATH= python src/hmc_tau_multi.py --root results/hmc/main_emb \
      --out results/summary_hmc_tau_multi.json
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr
from sklearn.mixture import GaussianMixture

NAMES = ["W", "N1", "N2", "N3", "REM"]


def min_dist_index(X, reps):
    D = np.linalg.norm(X[:, None, :] - reps[None, :, :], axis=2)
    return D.min(1), D.argmin(1)


def tau_of(dt, dp, L):
    return (dt ** 2 + L ** 2 - dp ** 2) / (2.0 * L ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/hmc/main_emb")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/summary_hmc_tau_multi.json")
    args = ap.parse_args()

    folds = sorted(f for f in os.listdir(args.root) if f.startswith("fold"))
    rec = []
    for fd in folds:
        for sd in args.seeds:
            p = os.path.join(args.root, fd, "run_seed%d.npz" % sd)
            if not os.path.exists(p):
                continue
            d = np.load(p, allow_pickle=True)
            Xtr = d["train_emb"].astype(np.float64)
            ytr = d["train_y"].astype(int)
            Xte = d["test_emb"].astype(np.float64)
            yte = d["test_y"].astype(int)
            pr = d["test_probs"].astype(np.float64)
            pr = pr / pr.sum(1, keepdims=True)
            pred = pr.argmax(1)
            err = pred != yte
            mu1 = np.stack([Xtr[ytr == c].mean(0) for c in range(5)])

            reps_mean = [mu1[c][None, :] for c in range(5)]
            reps_gmm = []
            for c in range(5):
                gm = GaussianMixture(n_components=2, covariance_type="diag",
                                     reg_covar=1e-4, n_init=3, max_iter=300,
                                     random_state=sd).fit(Xtr[ytr == c])
                reps_gmm.append(gm.means_.astype(np.float64))

            D0 = np.empty((len(Xte), 5))
            Dg = np.empty((len(Xte), 5))
            for c in range(5):
                D0[:, c], _ = min_dist_index(Xte, reps_mean[c])
                Dg[:, c], _ = min_dist_index(Xte, reps_gmm[c])

            ar = np.arange(len(yte))
            dt0, dp0 = D0[ar, yte], D0[ar, pred]
            dt, dp = Dg[ar, yte], Dg[ar, pred]
            L_mean = np.linalg.norm(mu1[pred] - mu1[yte], axis=1)
            # 按样本取各自真类/预测类的最近子中心，L_rep 才是同一三角形的第三边
            Rt = np.asarray(reps_gmm)[yte]          # (n,2,128)
            Rp = np.asarray(reps_gmm)[pred]
            it = np.linalg.norm(Xte[:, None, :] - Rt, axis=2).argmin(1)
            ip = np.linalg.norm(Xte[:, None, :] - Rp, axis=2).argmin(1)
            rt, rp = Rt[ar, it], Rp[ar, ip]
            L_rep = np.linalg.norm(rt - rp, axis=1)

            ok = (L_mean > 1e-9) & (L_rep > 1e-9) & err
            t_mean = np.full(len(yte), np.nan)
            t_rep = np.full(len(yte), np.nan)
            t_mean[ok] = tau_of(dt[ok], dp[ok], L_mean[ok])
            t_rep[ok] = tau_of(dt[ok], dp[ok], L_rep[ok])
            fce0 = err & (dt0 < dp0)
            fce_g = err & (dt < dp)
            violate = int((ok & ((t_rep < 0.5) != (dt < dp))).sum())
            rms = float(np.sqrt(np.nanmean((t_mean[ok] - t_rep[ok]) ** 2)))

            # 逐对 ΔFCE 与收缩比（错误样本自身）
            rows = []
            for a in range(5):
                for b in range(5):
                    if a == b:
                        continue
                    m = err & (yte == a) & (pred == b)
                    if m.sum() < 15:
                        continue
                    st = np.median(dt[m] / np.maximum(dt0[m], 1e-9))
                    sp = np.median(dp[m] / np.maximum(dp0[m], 1e-9))
                    rows.append(dict(src=NAMES[a], tgt=NAMES[b], n=int(m.sum()),
                                     fce0=float(fce0[m].mean()), fce_g=float(fce_g[m].mean()),
                                     d_fce=float(fce_g[m].mean() - fce0[m].mean()),
                                     log_ratio=float(np.log(max(sp / max(st, 1e-9), 1e-9)))))
            rec.append(dict(fold=int(fd[4:]), seed=sd, n_err=int(err.sum()),
                            fce0=float(fce0.sum()), fce_g=float(fce_g.sum()),
                            violate=violate, rms_tau_mean_vs_rep=rms, pairs=rows))

    # 汇总逐对（按对合并 n 加权）
    pair_all = {}
    for r in rec:
        for p in r["pairs"]:
            k = "%s>%s" % (p["src"], p["tgt"])
            pair_all.setdefault(k, dict(n=0, d_fce_sum=0.0, lr_sum=0.0, w=0))
            z = pair_all[k]
            z["n"] += p["n"]
            z["d_fce_sum"] += p["n"] * p["d_fce"]
            z["lr_sum"] += p["n"] * p["log_ratio"]
            z["w"] += p["n"]
    pairs = [dict(pair=k, n=v["n"], d_fce=v["d_fce_sum"] / max(v["w"], 1),
                  log_ratio=v["lr_sum"] / max(v["w"], 1))
             for k, v in pair_all.items() if v["w"] >= 15]
    lr = np.array([p["log_ratio"] for p in pairs])
    df = np.array([p["d_fce"] for p in pairs])
    rho = spearmanr(lr, df)

    out = dict(n_units=len(rec),
               n_violate=int(sum(r["violate"] for r in rec)),
               rms_tau_mean_vs_rep=dict(mean=float(np.mean([r["rms_tau_mean_vs_rep"] for r in rec])),
                                        sd=float(np.std([r["rms_tau_mean_vs_rep"] for r in rec]))),
               fce0_frac=float(sum(r["fce0"] for r in rec) / max(sum(r["n_err"] for r in rec), 1)),
               fce_g_frac=float(sum(r["fce_g"] for r in rec) / max(sum(r["n_err"] for r in rec), 1)),
               pairs=sorted(pairs, key=lambda p: -abs(p["d_fce"])),
               rho_logratio_dfce=dict(rho=float(rho.statistic), p=float(rho.pvalue),
                                      n=len(pairs)),
               note="tau identity holds algebraically under nearest-subcenter reps; "
                    "L_mean vs L_rep mismatch quantifies loss of geometric meaning.",
               per_unit=rec)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1,
                  default=lambda o: float(o) if isinstance(o, np.floating) else int(o))
    print("units=%d  violate=%d  FCE %.3f -> %.3f  RMS(tau_mean,tau_rep)=%.3f±%.3f"
          % (out["n_units"], out["n_violate"], out["fce0_frac"], out["fce_g_frac"],
             out["rms_tau_mean_vs_rep"]["mean"], out["rms_tau_mean_vs_rep"]["sd"]))
    print("rho(log s_pred/s_true, dFCE)=%+.3f (p=%.3g, %d pairs)"
          % (rho.statistic, rho.pvalue, len(pairs)))
    for p in out["pairs"][:8]:
        print("  %-9s n=%4d dFCE=%+.3f log_ratio=%+.3f"
              % (p["pair"], p["n"], p["d_fce"], p["log_ratio"]))
    print("[saved]", args.out)


if __name__ == "__main__":
    main()

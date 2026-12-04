# -*- coding: utf-8 -*-
"""HMC 第二数据集：τ 恒等式与 FCE 判据位置的数值核对。

与主集 src/paper_theory_check.py 第 1/2 部分逐字同口径，只换数据源
(results/hmc/main，15 人 LOSO，5 折 × 3 人 test，5 seed，20 epoch)：

  1) 欧氏 + 单类中心：FCE ⟺ τ<0.5 是否逐样本成立（应为 0 违反）
     τ = (dt² + L² − dp²) / (2L²)，L=||mu_pred − mu_true||
  2) 共享协方差马氏：同一恒等式在白化空间是否成立（Prop. 3）
  3) 最近中心判决与 CNN 判决的一致率（说明 FCE 是两种判决的分歧）
  4) 逐混淆对 FCE 率（n≥15），检查与主集同构/异构

**判读纪律**：0 违反是代数恒等式的必然结果，不是经验发现；本脚本的作用是
确认 HMC 上口径未漂移（dt/dp/L 锚点同源），并给出逐对读数。

用法：
  PYTHONPATH= python src/hmc_tau.py --root results/hmc/main \
      --out results/summary_hmc_tau.json
"""
import argparse
import json
import os

import numpy as np

NAMES = ["W", "N1", "N2", "N3", "REM"]


def tau_of(dt, dp, L):
    return (dt ** 2 + L ** 2 - dp ** 2) / (2.0 * L ** 2)


def pair_dist(E, mu):
    return np.linalg.norm(E[:, None, :] - mu[None, :, :], axis=2)


def collect(root, seeds):
    """逐 (fold, seed) 收集错误子集上的 dt/dp/L 与马氏版本。"""
    folds = sorted(f for f in os.listdir(root) if f.startswith("fold"))
    acc = {k: [] for k in ("y", "pred", "dt", "dp", "L", "dtm", "dpm", "Lm",
                           "agree_nc", "subj", "fold", "seed")}
    for fd in folds:
        for sd in seeds:
            d = np.load(os.path.join(root, fd, "run_seed%d.npz" % sd), allow_pickle=True)
            E = d["test_emb"].astype(np.float64)
            y = d["test_y"].astype(int)
            pr = d["test_probs"].astype(np.float64)
            pr = pr / pr.sum(1, keepdims=True)
            pred = pr.argmax(1)
            mu = d["train_class_mean"].astype(np.float64)
            Si = d["train_class_cov_inv"].astype(np.float64)

            dist = pair_dist(E, mu)
            ar = np.arange(len(y))
            dt = dist[ar, y]
            dp = dist[ar, pred]
            L = np.linalg.norm(mu[pred] - mu[y], axis=1)

            def maha(x, m):
                z = x - m
                return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", z, Si, z), 0.0))

            dtm = maha(E, mu[y])
            dpm = maha(E, mu[pred])
            Lm = np.sqrt(np.maximum(
                np.einsum("ij,jk,ik->i", mu[y] - mu[pred], Si, mu[y] - mu[pred]), 0.0))

            acc["y"].append(y)
            acc["pred"].append(pred)
            acc["dt"].append(dt)
            acc["dp"].append(dp)
            acc["L"].append(L)
            acc["dtm"].append(dtm)
            acc["dpm"].append(dpm)
            acc["Lm"].append(Lm)
            acc["agree_nc"].append(dist.argmin(1) == pred)
            acc["subj"].append(d["test_subj"])
            acc["fold"].append(np.full(len(y), int(fd[4:])))
            acc["seed"].append(np.full(len(y), sd))
    return {k: np.concatenate(v) for k, v in acc.items()}


def summarize(D, mask=None, tag="all"):
    y, pred = D["y"], D["pred"]
    err = pred != y
    if mask is not None:
        err = err & mask
    ok = D["L"] > 1e-9
    tau = np.full(len(y), np.nan)
    tau[ok] = tau_of(D["dt"][ok], D["dp"][ok], D["L"][ok])
    fce = err & (D["dt"] < D["dp"])
    bad = int((err & ok & ((tau < 0.5) != (D["dt"] < D["dp"]))).sum())

    okm = D["Lm"] > 1e-9
    taum = np.full(len(y), np.nan)
    taum[okm] = tau_of(D["dtm"][okm], D["dpm"][okm], D["Lm"][okm])
    fce_m = err & (D["dtm"] < D["dpm"])
    bad_m = int((err & okm & ((taum < 0.5) != (D["dtm"] < D["dpm"]))).sum())
    inter = int((fce & fce_m).sum())

    rows = []
    for a in range(5):
        for b in range(5):
            if a == b:
                continue
            m = err & (y == a) & (pred == b)
            n = int(m.sum())
            if n < 15:
                continue
            rows.append(dict(src=NAMES[a], tgt=NAMES[b], n=n,
                             fce_rate=float((D["dt"][m] < D["dp"][m]).mean()),
                             L_med=float(np.median(D["L"][m])),
                             tau_med=float(np.nanmedian(tau[m]))))
    rows.sort(key=lambda r: -r["fce_rate"])

    out = dict(
        tag=tag,
        n=int(len(y)), n_err=int(err.sum()), n_fce=int(fce.sum()),
        fce_frac=float(fce.sum() / max(err.sum(), 1)),
        n_violate=bad,
        tau_fce_max=float(np.nanmax(tau[fce])) if fce.sum() else None,
        tau_rce_min=float(np.nanmin(tau[err & ~fce])) if (err & ~fce).sum() else None,
        tau_fce_med=float(np.nanmedian(tau[fce])) if fce.sum() else None,
        tau_rce_med=float(np.nanmedian(tau[err & ~fce])) if (err & ~fce).sum() else None,
        n_violate_maha=bad_m,
        n_fce_maha=int(fce_m.sum()),
        jaccard_euclid_maha=float(inter / max(int((fce | fce_m).sum()), 1)),
        agree_nearest_centroid=float(D["agree_nc"].mean()),
        pairs=rows,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/hmc/main")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/summary_hmc_tau.json")
    args = ap.parse_args()

    D = collect(args.root, args.seeds)
    out = dict(all_5seed=summarize(D, tag="all 5 seeds"),
               seed0=summarize(D, mask=(D["seed"] == 0), tag="seed 0"),
               note="HMC LOSO; tau=(dt^2+L^2-dp^2)/(2L^2); 0 violations is an "
                    "algebraic identity, not an empirical finding; d_true/d_pred "
                    "and L all use the same fold's train_class_mean (or its "
                    "whitened image), so the geometric premise holds.")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1,
                  default=lambda o: float(o) if isinstance(o, np.floating) else int(o))

    for key in ("all_5seed", "seed0"):
        r = out[key]
        print("[%s] n=%d err=%d FCE=%d (%.3f) 违反=%d | 马氏违反=%d Jaccard=%.3f"
              % (key, r["n"], r["n_err"], r["n_fce"], r["fce_frac"],
                 r["n_violate"], r["n_violate_maha"], r["jaccard_euclid_maha"]))
        print("     tau: FCE med %.4f max %.6f | RCE med %.4f min %.6f | 最近中心一致 %.3f"
              % (r["tau_fce_med"], r["tau_fce_max"], r["tau_rce_med"],
                 r["tau_rce_min"], r["agree_nearest_centroid"]))
        print("     逐对 FCE 率 (n>=15, 降序):")
        for p in r["pairs"][:10]:
            print("       %s->%-4s n=%4d rate=%.3f L_med=%.3f"
                  % (p["src"], p["tgt"], p["n"], p["fce_rate"], p["L_med"]))
    print("[saved]", args.out)


if __name__ == "__main__":
    main()

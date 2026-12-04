"""H1o：只给 W 与 N1 两类做 GMM 多中心，保持距离口径/τ 投影规则，重算逐对 FCE 率。

用户提案（原话要点）：
  · 取 CNN/LaBraM 测试集特征 X 与真实标签 Y；
  · 单中心基线，算每个混淆对的 FCE 率（用户引用 N1→W=44.3%）；
  · 只用训练集的 W 样本跑 GMM(K=2/3)，只用训练集的 N1 样本跑 GMM；
  · 保持 τ 投影规则不变，只把「点到单一中心距离」换成「点到最近子中心距离」，重算 FCE 率；
  · 判据：若 W 的 FCE 率显著下降、而 N1/REM 混淆对不变 → 说明 W 的高 FCE 率是
    「单中心表征引起的几何畸变」，可用多中心缓解。

本脚本忠实实现上述口径，但额外加三个证伪对照（否则「FCE 率下降」无法与
「最近代表天然更近」这一机械效应区分，见 §14.11 结果五 / README 坑 30）：
  C1 零结构对照 shufK：把同类训练样本纯随机均分成 K 组取组均值。K 相同、
     机械收缩也相近，但没有子结构。GMM 相对 shuf 的超额变化才是形状净贡献。
  C2 单类消融 onlyW / onlyN1：拆开看是 W 还是 N1 的动作在驱动。
  C3 反向对照 onlyN2/onlyREM：给一个「本不该被修」的类加代表，看它的 FCE 率
     是否照样动——若照样动，则 FCE 率变化与 W 的形状无关，纯粹是口径读数。

三个必须写明的口径事实（否则会拿错数对标）：
  · 用户引用的 44.3%(N1→W) 出自 §14.6 的 LOSO 口径（results/loso/main，用每折
    train_class_mean，20 被试）；LOSO fold 未存 train_emb，无法在其上拟合 GMM。
  · 能拟合 GMM 的是 8:1:1 五 seed（run_seed*.npz 有 train_emb 14779×128），
    这也是 §14.11 的口径。该口径下 N1→W 的 base FCE 率是 0.076（不是 0.443）。
  · 因此本脚本在 8:1:1 五 seed 上做，逐对率与 §14.11 可直接对标；
    44.3% 只作为 LOSO 参照值在报告里说明，不参与数值判定。

关键口径（沿用 §14.11，坑 31）：
  固定 CNN 预测 pred_cnn = argmax(test_probs)，不重新分类。
  FCE ⟺ dt < dp，dt = d(x, C_true)、dp = d(x, C_pred)。
  若用 argmin_c d 当预测，则 FCE 恒为 0（预测与判据同源，循环论证）。

τ 投影：tau = (dt^2 + L^2 - dp^2) / (2 L^2)，L = 真/预测类中心间距。
  用户要求「保持 τ 投影规则不变」。多中心下 L 的定义被迫改变（取最近子中心对
  的间距），本脚本同时给两种 L：L_mean（原型心间距，保持单中心定义）与
  L_rep（最近子中心对间距）。并直接检验恒等式 tau<0.5 ⟺ dt<dp 是否仍成立——
  这是附录 C 命题 2/3 的边界：换锚点会破坏恒等式。

用法：python src/fce_gmm_pair.py
"""
import argparse
import json

import numpy as np
from sklearn.mixture import GaussianMixture

NAMES = ["W", "N1", "N2", "N3", "REM"]
KS = [2, 3]
R_SHUF = 20


def gmm_reps(Xc, K, seed, cov="diag"):
    gm = GaussianMixture(n_components=K, covariance_type=cov, reg_covar=1e-4,
                         n_init=3, max_iter=300, random_state=seed).fit(Xc)
    return gm.means_.astype(np.float32)


def shuffle_reps(Xc, K, rng):
    idx = rng.permutation(len(Xc))
    return np.stack([Xc[p].mean(0) for p in np.array_split(idx, K)]).astype(np.float32)


def dists(X, reps):
    """返回 (n,5) 距离 + (n,5) 最近子中心下标。"""
    out = np.empty((len(X), len(reps)), np.float32)
    arg = np.empty((len(X), len(reps)), np.int32)
    for c, M in enumerate(reps):
        dd = np.linalg.norm(X[:, None, :] - M[None, :, :], axis=2)
        arg[:, c] = dd.argmin(1)
        out[:, c] = dd.min(1)
    return out, arg


def acc_ba(y, pred):
    acc = float((y == pred).mean())
    rs = [(pred[y == c] == c).mean() for c in range(5) if (y == c).sum() > 0]
    return acc, float(np.mean(rs))


def pair_fce(y, pred, dt, dp, base, min_n=10):
    """逐混淆对 FCE 率 + 该对错误样本自身的收缩比 s_true/s_pred。"""
    err = pred != y
    rows = []
    for a in range(5):
        for b in range(5):
            if a == b:
                continue
            m = err & (y == a) & (pred == b)
            n = int(m.sum())
            if n < min_n:
                continue
            rows.append(dict(
                src=NAMES[a], tgt=NAMES[b], n=n,
                rate=float((dt[m] < dp[m]).mean()),
                s_true=float(np.median(dt[m] / np.maximum(base[m, a], 1e-9))),
                s_pred=float(np.median(dp[m] / np.maximum(base[m, b], 1e-9)))))
    return rows


def tau_of(dt, dp, L):
    return (dt ** 2 + L ** 2 - dp ** 2) / (2.0 * np.maximum(L, 1e-9) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--r", type=int, default=R_SHUF)
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--out", default="results/summary_fce_gmm_pair.json")
    args = ap.parse_args()

    per_seed = []
    for sd in args.seeds:
        d = np.load("results/run_seed%d.npz" % sd, allow_pickle=True)
        Xtr, ytr = d["train_emb"].astype(np.float64), d["train_y"]
        Xte, yte = d["test_emb"].astype(np.float64), d["test_y"]
        pr = d["test_probs"].astype(np.float64)
        pr = pr / pr.sum(1, keepdims=True)
        pred_cnn = pr.argmax(1)
        err = pred_cnn != yte
        idx = np.arange(len(yte))

        mu1 = np.stack([Xtr[ytr == c].mean(0) for c in range(5)]).astype(np.float32)
        one = [mu1[c][None, :] for c in range(5)]
        Dbase, _ = dists(Xte, one)
        # 单中心 L：真/预测类原型心间距
        Lmean = np.linalg.norm(mu1[:, None, :] - mu1[None, :, :], axis=2).astype(np.float32)

        # 子中心容器：gmm[K][c] = 第 c 类在 K 个成分下的 (K,128) 均值
        gmm = {K: [gmm_reps(Xtr[ytr == c], K, sd) for c in range(5)] for K in KS}

        def build(active, K):
            """active: 需要换成 GMM 的类集合；其余保持单中心。"""
            reps = [one[c] if c not in active else gmm[K][c] for c in range(5)]
            return reps

        def evaluate(reps, tag):
            Dm, arg = dists(Xte, reps)
            dt = Dm[idx, yte]
            dp = Dm[idx, pred_cnn]
            # L 两种口径
            L_mean = Lmean[yte, pred_cnn]
            # L_rep：该样本最近子中心对之间的间距
            rep_true = np.stack([reps[c][arg[:, c]] for c in range(5)], 1)  # (n,5,128)
            a = rep_true[idx, yte]
            b = rep_true[idx, pred_cnn]
            L_rep = np.linalg.norm(a - b, axis=1).astype(np.float32)
            tau_m = tau_of(dt, dp, L_mean)
            tau_r = tau_of(dt, dp, L_rep)
            fce = dt < dp
            # 恒等式检验只能在错误样本上做：y==pred 时 L=0（同类到自身），
            # tau 退化为 0/0，会把全部正确样本误判成「失配」（本项目老坑）。
            mism_m = int(((tau_m[err] < 0.5) != fce[err]).sum())
            mism_r = int(((tau_r[err] < 0.5) != fce[err]).sum())
            # 「投影失真」：多中心下若仍用原型心间距 L_mean 算 τ，三角形不闭合，
            # τ 不再是 x 在 真类→预测类 轴上的投影。用最近子中心对间距 L_rep
            # 重算的 τ 才是新锚点下的真投影。两者 RMS 差量化失真幅度。
            proj_gap = float(np.sqrt(np.mean((tau_m[err] - tau_r[err]) ** 2)))
            L_ratio = float(np.median(L_rep[err] / np.maximum(L_mean[err], 1e-9)))
            pred_new = Dm.argmin(1)
            ac, ba = acc_ba(yte, pred_new)
            shrink = [float(np.median(Dm[yte == c, c] / np.maximum(Dbase[yte == c, c], 1e-9)))
                      for c in range(5)]
            # 「W 的 FCE 率」两种理解都报：按预测类聚合 / 按真类聚合
            by_tgt = {NAMES[c]: (float(fce[err & (pred_cnn == c)].mean())
                                 if (err & (pred_cnn == c)).sum() >= 5 else None)
                      for c in range(5)}
            by_src = {NAMES[c]: (float(fce[err & (yte == c)].mean())
                                 if (err & (yte == c)).sum() >= 5 else None)
                      for c in range(5)}
            return dict(tag=tag, acc=ac, ba=ba,
                        agree_cnn=float((pred_new == pred_cnn).mean()),
                        shrink=shrink,
                        fce_frac=float(fce[err].mean()) if err.sum() else np.nan,
                        tau_mismatch_mean_L=int(mism_m),
                        tau_mismatch_rep_L=int(mism_r),
                        tau_mismatch_n=int(err.sum()),
                        tau_proj_gap_rms=proj_gap,
                        tau_L_ratio_rep_over_mean=L_ratio,
                        fce_by_target=by_tgt, fce_by_source=by_src,
                        pairs=pair_fce(yte, pred_cnn, dt, dp, Dbase, min_n=args.min_n))

        res = {}
        res["base"] = evaluate(one, "base")

        # ---- 用户方案：只给 W(c=0) 与 N1(c=1) 加 GMM ----
        for K in KS:
            res["W_N1_gmm%d" % K] = evaluate(build({0, 1}, K), "W_N1_gmm%d" % K)
        # ---- C1 零结构对照 shufK（只 W/N1 随机均分） ----
        for K in KS:
            rng = np.random.default_rng(3000 + sd + K)
            runs = []
            for r in range(args.r):
                reps = [one[c] if c not in {0, 1} else shuffle_reps(Xtr[ytr == c], K, rng)
                        for c in range(5)]
                runs.append(evaluate(reps, "W_N1_shuf%d#%d" % (K, r)))
            keys = sorted({k for rr in runs for p in rr["pairs"]
                           for k in ["%s>%s" % (p["src"], p["tgt"])]})
            prate = {k: float(np.median([next((p["rate"] for p in rr["pairs"]
                                                if "%s>%s" % (p["src"], p["tgt"]) == k), np.nan)
                                          for rr in runs])) for k in keys}
            srat = {k: float(np.median([next((p["s_pred"] / max(p["s_true"], 1e-9)
                                              for p in rr["pairs"]
                                              if "%s>%s" % (p["src"], p["tgt"]) == k), np.nan)
                                        for rr in runs])) for k in keys}
            res["W_N1_shuf%d" % K] = dict(
                acc=float(np.mean([rr["acc"] for rr in runs])),
                ba=float(np.mean([rr["ba"] for rr in runs])),
                acc_sd=float(np.std([rr["acc"] for rr in runs], ddof=1)),
                ba_sd=float(np.std([rr["ba"] for rr in runs], ddof=1)),
                shrink=np.array([rr["shrink"] for rr in runs]).mean(0).tolist(),
                fce_frac=float(np.nanmean([rr["fce_frac"] for rr in runs])),
                fce_frac_sd=float(np.nanstd([rr["fce_frac"] for rr in runs], ddof=1)),
                pairs_median=prate, s_ratio_median=srat)

        # ---- C2 单类消融 ----
        for c in [0, 1]:
            for K in [2]:
                res["only%s_gmm%d" % (NAMES[c], K)] = evaluate(build({c}, K),
                                                                "only%s_gmm%d" % (NAMES[c], K))
        # ---- C3 反向对照：只给 N2 / REM 加 ----
        for c in [2, 4]:
            res["only%s_gmm2" % NAMES[c]] = evaluate(build({c}, 2),
                                                     "only%s_gmm2" % NAMES[c])
        # ---- §14.11 全类 GMM2 对照（验证复现） ----
        res["all_gmm2"] = evaluate(build({0, 1, 2, 3, 4}, 2), "all_gmm2")

        per_seed.append(dict(seed=sd, n=int(len(yte)), n_err=int(err.sum()),
                             base_fce=float(res["base"]["fce_frac"]), res=res))

        # 控制台摘要
        print("[seed %d] base fce_frac=%.3f err=%d" % (sd, res["base"]["fce_frac"], err.sum()),
              flush=True)
        for tag in ["base", "W_N1_gmm2", "W_N1_gmm3", "W_N1_shuf2", "all_gmm2"]:
            r = res[tag]
            n1w = next((p["rate"] for p in r.get("pairs", [])
                        if p["src"] == "N1" and p["tgt"] == "W"), np.nan)
            print("   %-12s fce=%.3f  BA=%.3f  N1>W=%.3f  shrink(W,N1)=%.3f/%.3f"
                  % (tag, r["fce_frac"], r["ba"], n1w,
                     r["shrink"][0], r["shrink"][1]), flush=True)

    json.dump(dict(per_seed=per_seed,
                   notes=dict(
                       baseline_44pct="N1→W 44.3% 出自 §14.6 LOSO 口径(train_class_mean, 20 被试)。"
                                      "LOSO fold 未存 train_emb 故无法拟合 GMM；本脚本为 8:1:1 五 seed，"
                                      "同口径 base N1→W≈0.076，与 §14.11 可直接对标。",
                       fce_def="FCE ⟺ dt<dp，dt=d(x,C_true)、dp=d(x,C_pred)，固定 CNN 预测。",
                       tau="tau=(dt²+L²-dp²)/(2L²)；多中心下 L 用最近子中心对间距(L_rep) "
                           "或原型心间距(L_mean)两种，并报 tau<0.5 与 dt<dp 的不一致帧数。")),
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()

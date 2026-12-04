"""保持距离口径不变、只改「类代表参数化」：单中心 -> GMM 多成分均值。

要回答的问题（H1m 遗留的干预实验）：
  §14.9 说 W 是「形状问题」（两簇被一个中心抹平），N1/REM 是「信息问题」。
  §14.8 又证明「换距离度量」会同时换掉「谁算 FCE」，无法隔离形状。

隔离设计：
  · 距离口径严格不变——仍是原 128 维空间的欧氏距离，未白化/未标准化/未降维。
  · 唯一变量是「每类的代表集合」：1 个 -> K 个，d_c(x)=min_k ||x-m_{c,k}||。
  · 对照 shuffle-K：同类训练样本随机均分 K 组取均值。K 相同、「最近代表天然更近」
    这一机械收益也相同，但没有子结构。GMM 相对 shuffle 的超额降幅 = 形状净贡献。

四种方案族：
  全类     gmm{K} / shuf{K}            K∈{2,3,4}
  定向     only{X}2 / only{X}shuf2     只给某一类加代表，其余保持单中心
  改口径   ras2                        K=2 + 每类距离除以该类 RMS 半径（对照，非主结果）

五项诊断（前两条单独看都会误判）：
  D1 收缩比  median(min_k d / d_to_mean)，GMM vs shuffle。GMM 明显更低 = 真找到结构。
  D2 分离度  GMM 两成分均值间距 / 类内 RMS。理想等大双峰 ≈ 2.0；<1.2 说明两簇重叠。
  D3 FCE 率  固定 CNN 预测，只换距离算判据（FCE 的唯一有效口径，见下）。
  D4 端到端  argmin_c d 重新预测的 acc / BA。
  D5 逐类 P/R  谁被牺牲、谁被过度预测。

关于 FCE 口径的重要澄清（本脚本实测）：
  若 pred = argmin_c d(x,c)，则 d(x,pred) <= d(x,true) 恒成立，故 FCE=(dt<dp) 恒为 0。
  FCE 只在「分类器判决」与「距离口径」不一致时才非零。它度量的是两者的分歧，
  不是距离口径自身的属性。因此本脚本只报固定 CNN 预测下的 FCE 率。

口径与统计：8:1:1 单划分 5 个 seed（LOSO 的 fold npz 未存 train_emb）。
shuffle 重复 R=20 次取中位数并保留全体，用于置换式定位。

用法：python src/gmm_represent.py
"""
import argparse
import json

import numpy as np
from sklearn.mixture import GaussianMixture

NAMES = ["W", "N1", "N2", "N3", "REM"]
KS = [2, 3, 4]
R_SHUF = 20


def gmm_reps(Xc, K, seed, cov="diag"):
    gm = GaussianMixture(n_components=K, covariance_type=cov, reg_covar=1e-4,
                         n_init=3, max_iter=300, random_state=seed).fit(Xc)
    means = gm.means_.astype(np.float32)
    if K >= 2:
        gram = np.linalg.norm(means[:, None, :] - means[None, :, :], axis=2)
        gram[np.diag_indices(K)] = np.inf
        sep = float(gram.min())
    else:
        sep = np.nan
    rms = float(np.sqrt(((Xc - Xc.mean(0)) ** 2).sum(1).mean()))
    return means, dict(sep=sep, rms=rms, sep_norm=sep / max(rms, 1e-9),
                       bic=float(gm.bic(Xc)))


def shuffle_reps(Xc, K, rng):
    idx = rng.permutation(len(Xc))
    parts = np.array_split(idx, K)
    return np.stack([Xc[p].mean(0) for p in parts]).astype(np.float32)


def min_dists(X, reps):
    out = np.empty((len(X), len(reps)), np.float32)
    for c, M in enumerate(reps):
        out[:, c] = np.linalg.norm(X[:, None, :] - M[None, :, :], axis=2).min(1)
    return out


def acc_ba(y, pred):
    acc = float((y == pred).mean())
    rs = [(pred[y == c] == c).mean() for c in range(5) if (y == c).sum() > 0]
    return acc, float(np.mean(rs))


def class_pr(y, pred):
    out = []
    for c in range(5):
        tp = int(((pred == c) & (y == c)).sum())
        npred = int((pred == c).sum())
        ntrue = int((y == c).sum())
        out.append(dict(cls=NAMES[c], n=ntrue,
                        precision=tp / npred if npred else np.nan,
                        recall=tp / ntrue if ntrue else np.nan,
                        n_pred=npred))
    return out


def pair_fce(y, pred, dt, dp, min_n=15, base=None):
    """逐混淆对的 FCE 率：FCE ⟺ dt < dp。

    同时给出该对错误样本自身的收缩比 s_true / s_pred（相对单中心口径），
    因为理论关系是 dt_new<dp_new ⟺ (dt/dp) < s_pred/s_true，
    用类中位收缩比会失真（错误样本不是类的随机子集）。
    """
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
            row = dict(src=NAMES[a], tgt=NAMES[b], n=n,
                       rate=float((dt[m] < dp[m]).mean()))
            if base is not None:
                row["s_true"] = float(np.median(dt[m] / np.maximum(base[m, a], 1e-9)))
                row["s_pred"] = float(np.median(dp[m] / np.maximum(base[m, b], 1e-9)))
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--r", type=int, default=R_SHUF)
    ap.add_argument("--out", default="results/summary_gmm_represent.json")
    args = ap.parse_args()

    per_seed = []
    for sd in args.seeds:
        d = np.load("results/run_seed%d.npz" % sd, allow_pickle=True)
        Xtr, ytr = d["train_emb"].astype(np.float64), d["train_y"]
        Xte, yte = d["test_emb"].astype(np.float64), d["test_y"]
        pr = d["test_probs"].astype(np.float64)
        pr = pr / pr.sum(1, keepdims=True)
        pred_cnn = pr.argmax(1)
        err_cnn = pred_cnn != yte
        idx = np.arange(len(yte))

        mu1 = np.stack([Xtr[ytr == c].mean(0) for c in range(5)]).astype(np.float32)
        base = min_dists(Xte, [mu1[c][None, :] for c in range(5)])
        rms_c = np.array([np.sqrt(((Xtr[ytr == c] - mu1[c]) ** 2).sum(1).mean())
                          for c in range(5)], np.float32)

        def evaluate(Dm, tag):
            pred_new = Dm.argmin(1)
            dt = Dm[idx, yte]
            dp = Dm[idx, pred_cnn]
            shrink = []
            for c in range(5):
                m = yte == c
                shrink.append(float(np.median(Dm[m, c] / np.maximum(base[m, c], 1e-9))))
            a, ba = acc_ba(yte, pred_new)
            return dict(tag=tag, acc=a, ba=ba,
                        agree_cnn=float((pred_new == pred_cnn).mean()),
                        agree_base=float((pred_new == base.argmin(1)).mean()),
                        shrink=shrink, pr=class_pr(yte, pred_new),
                        n_err_cnn=int(err_cnn.sum()),
                        fce_frac=float((dt[err_cnn] < dp[err_cnn]).mean()) if err_cnn.sum() else np.nan,
                        pairs=pair_fce(yte, pred_cnn, dt, dp, base=base))

        # ---------------- 方案构造 ----------------
        plans = {"base": ([mu1[c][None, :] for c in range(5)], None)}
        diag_gmm = {}
        for K in KS:
            reps, dg = [], {}
            for c in range(5):
                M, info = gmm_reps(Xtr[ytr == c], K, seed=sd)
                reps.append(M)
                dg[NAMES[c]] = info
            plans["gmm%d" % K] = (reps, None)
            diag_gmm["gmm%d" % K] = dg

        for K in KS:
            rng = np.random.default_rng(1000 + sd)
            runs = []
            for r in range(args.r):
                reps = [shuffle_reps(Xtr[ytr == c], K, rng) for c in range(5)]
                runs.append(evaluate(min_dists(Xte, reps), "shuf%d#%d" % (K, r)))
            plans["shuf%d" % K] = (None, runs)

        # 定向：只给一类加代表
        for c in range(5):
            M, _ = gmm_reps(Xtr[ytr == c], 2, seed=sd)
            reps = [mu1[k][None, :] for k in range(5)]
            reps[c] = M
            plans["only%s2" % NAMES[c]] = (reps, None)
            rng = np.random.default_rng(2000 + sd + c)
            runs = []
            for r in range(args.r):
                reps2 = [mu1[k][None, :] for k in range(5)]
                reps2[c] = shuffle_reps(Xtr[ytr == c], 2, rng)
                runs.append(evaluate(min_dists(Xte, reps2), "only%sshuf2#%d" % (NAMES[c], r)))
            plans["only%sshuf2" % NAMES[c]] = (None, runs)

        # 改口径对照：K=2 且按类 RMS 归一化（非主结果）
        g2 = [gmm_reps(Xtr[ytr == c], 2, seed=sd)[0] for c in range(5)]
        Dg = min_dists(Xte, g2)
        plans["ras2"] = (None, [evaluate(Dg / rms_c[None, :], "ras2")])

        # ---------------- 评估 ----------------
        res = {}
        for name, (reps, runs) in plans.items():
            if reps is not None:
                res[name] = evaluate(min_dists(Xte, reps), name)
            else:
                # 汇总多次 shuffle：acc/ba 取均值，pairs 取逐对率中位数
                accs = np.array([[r["acc"], r["ba"]] for r in runs])
                keys = sorted({k for r in runs for p in r["pairs"]
                               for k in ["%s>%s" % (p["src"], p["tgt"])]})
                prate = {k: float(np.median([next((p["rate"] for p in r["pairs"]
                                                   if "%s>%s" % (p["src"], p["tgt"]) == k), np.nan)
                                             for r in runs])) for k in keys}
                res[name] = dict(acc=float(accs[:, 0].mean()),
                                 ba=float(accs[:, 1].mean()),
                                 acc_sd=float(accs[:, 0].std(ddof=1)),
                                 ba_sd=float(accs[:, 1].std(ddof=1)),
                                 shrink=np.array([r["shrink"] for r in runs]).mean(0).tolist(),
                                 fce_frac=float(np.nanmean([r["fce_frac"] for r in runs])),
                                 pr=[dict(cls=NAMES[c],
                                          precision=float(np.mean([r["pr"][c]["precision"] for r in runs])),
                                          recall=float(np.mean([r["pr"][c]["recall"] for r in runs])))
                                     for c in range(5)],
                                 pairs_median=prate,
                                 acc_all=accs.tolist())

        per_seed.append(dict(seed=sd, n=int(len(yte)),
                             base_acc=float(res["base"]["acc"]),
                             base_ba=float(res["base"]["ba"]),
                             base_fce=float(res["base"]["fce_frac"]),
                             n_err=int(err_cnn.sum()),
                             res=res, gmm_diag=diag_gmm, rms=rms_c.tolist()))
        print("[seed %d] base acc=%.4f BA=%.4f FCE=%.3f err=%d"
              % (sd, res["base"]["acc"], res["base"]["ba"],
                 res["base"]["fce_frac"], err_cnn.sum()), flush=True)
        for K in KS:
            g, s = res["gmm%d" % K], res["shuf%d" % K]
            print("   K=%d gmm acc=%.4f BA=%.4f FCE=%.3f shrink=%.3f | shuf acc=%.4f BA=%.4f FCE=%.3f shrink=%.3f"
                  % (K, g["acc"], g["ba"], g["fce_frac"], np.mean(g["shrink"]),
                     s["acc"], s["ba"], s["fce_frac"], np.mean(s["shrink"])), flush=True)
        for c in range(5):
            n = "only%s2" % NAMES[c]
            print("   %-10s acc=%.4f BA=%.4f | shuf acc=%.4f BA=%.4f"
                  % (n, res[n]["acc"], res[n]["ba"],
                     res["only%sshuf2" % NAMES[c]]["acc"],
                     res["only%sshuf2" % NAMES[c]]["ba"]), flush=True)

    json.dump(dict(per_seed=per_seed), open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()

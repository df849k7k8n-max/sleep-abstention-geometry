"""机制检验：为什么「embedding 定向加噪」翻不动预测，以及 Fisher 逐维筛选为何不如 PCA。

M5-a  logit 尺度对照
   加噪是否改变预测，取决于 σ 引起的 logit 位移与类间 logit 间距之比：
       ratio = std(Δlogit) / median(top1 - top2 logit gap)
   ratio << 1 时，无论噪声加在哪个维度，argmax 都不会动 —— "四组无差别"是数学必然，
   而不是"强维与弱维等价"。这一条决定了 M4 的零结果该怎样解读。

M5-b  权重集中度
   全维 LR 的 |w| 有多少落在 Fisher Top-10 上？若两者高度重叠且集中，则加噪理应很疼；
   若不重叠，则说明「逐维 Fisher」与「多变量判别」不是同一个方向 —— 这正是 M3 里
   Fisher-K 路径反而输给 PCA-K 的原因（逐维筛选忽略维间冗余）。

M5-c  冗余度
   Fisher Top-10 内部的相关结构：PCA 谱、有效秩、以及「只用 Top-3 维」能保住多少判别力。
   若 Top-10 的有效秩只有 2-3，则它实际上是同一个方向被算了十次。
"""
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze import auroc, spearman  # noqa: E402
from dim_ablate import balanced_acc, load_split, strat_boot  # noqa: E402
from dim_diag import eff_rank, fisher_per_dim  # noqa: E402


def main():
    res = "results"
    out = {}
    for name, fn in (("labram_fpz", "labram_feats.npz"), ("labram_cz", "labram_feats_cz.npz")):
        fp = os.path.join(res, fn)
        if not os.path.exists(fp):
            continue
        z = np.load(fp, allow_pickle=True)
        F, y = z["feat"].astype(np.float64), z["y"].astype(int)
        subj = np.array([str(v) for v in z["subj"]])
        s_tr, s_va, s_te = load_split(res)
        mtr, mva, mte = (np.isin(subj, s_tr), np.isin(subj, s_va), np.isin(subj, s_te))
        sc = StandardScaler().fit(F[mtr])
        Xtr, Xva, Xte = sc.transform(F[mtr]), sc.transform(F[mva]), sc.transform(F[mte])
        ytr, yva, yte = y[mtr], y[mva], y[mte]
        d = Xte.shape[1]

        fis = fisher_per_dim(Xtr, ytr)
        order = np.argsort(fis)[::-1]

        # 用主口径 C（与 labram_probe 一致的那一档）训练 5 头
        C = 0.003 if name.endswith("fpz") else 0.01
        rng = np.random.RandomState(0)
        clfs = []
        for _ in range(5):
            ii = strat_boot(ytr, rng)
            c = LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(Xtr[ii], ytr[ii])
            clfs.append(c)

        def logits(X):
            return np.stack([c.decision_function(X) for c in clfs]).mean(0)

        L0 = logits(Xte)                                   # (n, 5)
        srt = np.sort(L0, 1)
        gap = srt[:, -1] - srt[:, -2]

        # ---- M5-a logit 尺度
        rows = []
        for g, idx, scl in (("full", np.arange(d), np.sqrt(10 / d)),
                            ("strong", order[:10], 1.0),
                            ("random", np.random.RandomState(11).choice(d, 10, replace=False), 1.0),
                            ("weak", order[-10:], 1.0)):
            for sg in (0.5, 1.0, 2.0):
                dl = []
                for r in range(5):
                    Xn = Xte.copy()
                    rs = np.random.RandomState((hash((g, sg, r)) % (2 ** 31 - 1)))
                    Xn[:, idx] += sg * scl * rs.randn(len(Xte), len(idx))
                    dl.append(logits(Xn) - L0)
                DL = np.concatenate(dl)
                # 只看 top1 类的 logit 位移（决定 argmax 的那一个）
                d1 = np.concatenate([x[np.arange(len(Xte)), L0.argmax(1)] for x in dl])
                rows.append({"group": g, "sigma": sg,
                             "dlogit_sd": float(DL.std()),
                             "dlogit_top1_sd": float(d1.std()),
                             "gap_median": float(np.median(gap)),
                             "ratio": float(d1.std() / max(np.median(gap), 1e-9))})
        print("\n== M5-a [%s] logit 尺度对照 ==" % name)
        print("  %-8s %5s %10s %12s %10s %8s"
              % ("group", "sigma", "dlogit_sd", "dlogit_top1sd", "gap_med", "ratio"))
        for r in rows:
            print("  %-8s %.2f %10.4f %12.4f %10.4f %8.3f"
                  % (r["group"], r["sigma"], r["dlogit_sd"], r["dlogit_top1_sd"],
                     r["gap_median"], r["ratio"]))

        # ---- M5-b 权重集中度
        W = np.stack([c.coef_ for c in clfs])               # (5, 5, d)
        w_abs = np.abs(W).mean(0).sum(0)                   # 每维的平均绝对权重（跨类求和）
        w_frac = np.sort(w_abs)[::-1]
        cum = np.cumsum(w_frac) / w_frac.sum()
        top10 = set(np.argsort(w_abs)[::-1][:10])
        fis10 = set(order[:10])
        rho_fw = float(spearman(w_abs, fis))
        wrec = {"top10_share": float(cum[9]), "top20_share": float(cum[19]),
                "top50_share": float(cum[49]),
                "d90_weight": int(np.searchsorted(cum, 0.90) + 1),
                "overlap_top10": len(top10 & fis10),
                "spearman_w_fisher": rho_fw,
                "eff_rank_weight": eff_rank(w_frac)}
        print("  权重集中度: Top10=%.3f Top20=%.3f Top50=%.3f  d90=%d  与FisherTop10重叠=%d/10  "
              "Spearman(|w|,fisher)=%+.3f"
              % (wrec["top10_share"], wrec["top20_share"], wrec["top50_share"],
                 wrec["d90_weight"], wrec["overlap_top10"], rho_fw))

        # ---- M5-c Fisher Top-10 的冗余
        Xs = Xtr[:, order[:10]]
        pca10 = PCA().fit(Xs)
        red = {"pca10_var_top3": float(pca10.explained_variance_ratio_[:3].sum()),
               "eff_rank_top10": eff_rank(pca10.explained_variance_),
               "cond_top10": float(pca10.explained_variance_[0] /
                                   max(pca10.explained_variance_[-1], 1e-12))}
        # 判别力：Top-1 / 2 / 3 / 5 / 10 维的验证 BA（单靠这些维）
        ba_k = {}
        for k in (1, 2, 3, 5, 10):
            clf = LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced")
            clf.fit(Xtr[:, order[:k]], ytr)
            ba_k["k%d" % k] = float(balanced_acc(yva, clf.predict(Xva[:, order[:k]])))
        print("  Fisher Top-10 冗余: 前3维占方差 %.3f  cond=%.1f  effPR=%.1f | val BA: %s"
              % (red["pca10_var_top3"], red["cond_top10"],
                 red["eff_rank_top10"]["participation_ratio"],
                 " ".join("%s=%.3f" % (k, v) for k, v in ba_k.items())))

        out[name] = {"logit_scale": rows, "weight": wrec, "fisher10": {**red, "val_ba": ba_k}}

    with open(os.path.join(res, "summary_dim_sanity.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n[saved] results/summary_dim_sanity.json")


if __name__ == "__main__":
    main()

"""直接测量类内形状，检验「W 异质、N1 被污染」两个假说（不经 FCE 判据）。

为什么不用多中心 + FCE 率来检验：fce_multicenter.py 已证明，把单中心换成一类多中心后，
KMeans 与「随机初始化不优化」的类内距离收缩比几乎相同（W 0.849 vs 0.853），
即多中心没有捕捉到子结构，只是让「最近中心」均匀变近；而 FCE 率随收缩比系统漂移
（N2 收缩 0.669 → FCE 率反降；W 收缩 0.849 → 反升）。因此那条路无法隔离
「类的形状」这一个变量，必须直接测量形状本身。

三个量（都只用 train，不看 test）：
  1. 多模态性 —— KMeans K=1..6 的 inertia 相对下降 δ_K=(I1-IK)/I1，
     以及 K=2 的 silhouette。异质类（W）应在小幅 K 就有大涨、silhouette 更高。
  2. 类内离散 —— 到类中心距离的变异系数 CV = sd/mean。
  3. 污染率 —— 用「train 上判对样本」算的 correct-only 中心，
     统计真类 c 的样本里「离某个别类中心更近」的比例。N1 若被 N2 淹没，此项应显著高。

用法：python src/fce_class_shape.py
"""
import argparse
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

NAMES = ["W", "N1", "N2", "N3", "REM"]
KS = [2, 3, 4, 5, 6]


def seed_eval(X, y, pred, rng, n_sil=4000):
    out = {}
    # correct-only 中心（避免误判样本把中心拉偏，与 §7/§11 口径一致）
    C = {}
    for c in range(5):
        m = (y == c) & (pred == c)
        if m.sum() >= 20:
            C[c] = X[m].mean(0)
    cls = sorted(C)
    Cm = np.stack([C[c] for c in cls])
    col = {c: j for j, c in enumerate(cls)}

    for c in range(5):
        m = y == c
        Xc = X[m]
        if len(Xc) < 50 or c not in col:
            continue
        r = dict(n=int(len(Xc)))

        # ---- 1. 多模态性
        inert = {}
        for K in [1] + KS:
            km = KMeans(n_clusters=K, n_init=3, random_state=0).fit(Xc)
            inert[K] = float(km.inertia_)
        r["inertia"] = inert
        r["delta"] = {K: float((inert[1] - inert[K]) / inert[1]) for K in KS}
        idx = rng.choice(len(Xc), min(n_sil, len(Xc)), replace=False)
        km2 = KMeans(n_clusters=2, n_init=5, random_state=0).fit(Xc)
        r["silhouette_k2"] = float(silhouette_score(Xc[idx], km2.labels_[idx]))

        # ---- 2. 类内离散
        d = np.linalg.norm(Xc - Xc.mean(0), axis=1)
        r["cv"] = float(d.std() / (d.mean() + 1e-9))
        r["d_med"] = float(np.median(d))

        # ---- 3. 污染率：真类 c 的样本离哪个 correct-only 中心最近
        D = np.linalg.norm(Xc[:, None, :] - Cm[None, :, :], axis=2)
        nearest = np.array(cls)[D.argmin(1)]
        r["off_center"] = float((nearest != c).mean())
        r["off_to"] = {NAMES[k]: int((nearest == k).sum()) for k in cls if k != c}
        out[NAMES[c]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/summary_fce_class_shape.json")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    per_seed = []
    for sd in args.seeds:
        d = np.load("results/run_seed%d.npz" % sd, allow_pickle=True)
        X = d["train_emb"].astype(np.float32)
        y = d["train_y"]
        pred = d["train_pred"]
        r = seed_eval(X, y, pred, rng)
        per_seed.append(r)
        print("[seed %d] done  (train n=%d, acc=%.4f)" % (sd, len(y), (y == pred).mean()))

    def agg(key, sub=None):
        v = {}
        for c in NAMES:
            vals = [r[c][key] if sub is None else r[c][key][sub] for r in per_seed if c in r]
            v[c] = (float(np.mean(vals)), float(np.min(vals)), float(np.max(vals)))
        return v

    print("\n[1] 多模态性：KMeans inertia 相对下降 δ_K=(I1-IK)/I1（5 seed 均值 [min,max]）")
    print("%-5s %16s %16s %16s %16s" % ("cls", "K=2", "K=3", "K=4", "K=6"))
    delta = {}
    for c in NAMES:
        vals = []
        for K in [2, 3, 4, 6]:
            a = [r[c]["delta"][K] for r in per_seed if c in r]
            vals.append((np.mean(a), np.min(a), np.max(a)))
        delta[c] = vals
        print("%-5s " % c + " ".join("%.3f[%.3f,%.3f]" % t for t in vals))

    print("\n[2] K=2 silhouette（越高=两簇越可分）与类内距离 CV")
    sil, cv = agg("silhouette_k2"), agg("cv")
    print("%-5s %20s %20s" % ("cls", "silhouette_k2", "cv"))
    for c in NAMES:
        print("%-5s %20s %20s" % (c, "%.3f[%.3f,%.3f]" % sil[c], "%.3f[%.3f,%.3f]" % cv[c]))

    print("\n[3] 污染率：真类样本中「离别类 correct-only 中心更近」的比例")
    off = agg("off_center")
    print("%-5s %20s   主要流向" % ("cls", "off_center"))
    for c in NAMES:
        tot = {}
        for r in per_seed:
            if c in r:
                for k, v in r[c]["off_to"].items():
                    tot[k] = tot.get(k, 0) + v
        s = sum(tot.values()) or 1
        top = sorted(tot.items(), key=lambda kv: -kv[1])[:2]
        print("%-5s %20s   %s" % (c, "%.3f[%.3f,%.3f]" % off[c],
                                  ", ".join("%s %.0f%%" % (k, 100 * v / s) for k, v in top)))

    # ---- 判据汇总
    print("\n[判据] 假说 A：W 的多模态性 > N1/N2/N3；假说 B：N1 的污染率 > 其他类")
    print("  W   δ2=%.3f sil=%.3f   N1 δ2=%.3f sil=%.3f   N2 δ2=%.3f sil=%.3f" % (
        delta["W"][0][0], sil["W"][0], delta["N1"][0][0], sil["N1"][0],
        delta["N2"][0][0], sil["N2"][0]))
    print("  污染率 W=%.3f N1=%.3f N2=%.3f N3=%.3f REM=%.3f" % tuple(
        off[c][0] for c in NAMES))

    S = dict(per_seed=[{c: per_seed[i][c] for c in per_seed[i]} for i in range(len(per_seed))],
             delta=delta, silhouette=sil, cv=cv, off_center=off, seeds=args.seeds)
    json.dump(S, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n[saved]", args.out)


if __name__ == "__main__":
    main()

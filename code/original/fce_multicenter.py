"""用「每类多中心」替换单中心，检验 §14.7 提出的「一个模型两种病」。

背景：单中心欧氏判据下，W 作目标时 FCE 率极高（N1->W 44.3%），N1 作目标时极低
（N2->N1 2.8%）。两个假说：
  A. W 是异质类（闭眼 alpha 与睁眼低幅混合），单个均值只是折中，判据被迫外扩；
  B. N1 的中心被外来样本占满（预测 2204 帧仅 540 帧真 N1），判据被压成贴脸核心。

若 A 成立，允许每类有多个中心（贴合子结构）后，**W 作目标**的 FCE 率应显著下降，
而 N1 作目标的 FCE 率基本不动（N1 的病不是形状问题，多中心救不了）。

设计（只改一个变量）：
  d_c(x) = min_k || x - c_{c,k} ||
  base     K=1，c = train 类均值（= 原口径，用于校验一致性）
  kmeans   K∈{2,4,8}，每类在 train_emb 上跑 KMeans
  rand1    K=4，init=random + 1 次迭代（不优化子结构）—— 对照，剥离「中心变多」本身

预注册判据（先写死，避免事后解释）：
  H_A 成立 <=> ① Δ(W 作目标) 的降幅 > Δ(N1 作目标) 的降幅；且 ② kmeans 的降幅 > rand1。
  若 kmeans ≈ rand1，则多中心增益只来自「中心数目变多」（最近中心天然更近），
  异质性假说不成立，§14.7 的「两种病」应降级为「一个病：判据尺度」。

口径说明：LOSO 的 fold npz 未存 train_emb，无法在 LOSO 上做 KMeans。
因此改用 8:1:1 单划分的 5 个 seed（results/run_seed*.npz，test=1607/seed），
5 次重复只检验符号一致性，不报 p 值（共享 test 集，非独立样本）。

用法：python src/fce_multicenter.py
"""
import argparse
import json

import numpy as np
from sklearn.cluster import KMeans

NAMES = ["W", "N1", "N2", "N3", "REM"]
KS = [2, 4, 8]


def centers_kmeans(X, y, K, seed=0):
    out = []
    for c in range(5):
        Xc = X[y == c]
        if len(Xc) <= K:
            out.append(Xc.astype(np.float32).copy())
        else:
            km = KMeans(n_clusters=K, n_init=5, random_state=seed).fit(Xc)
            out.append(km.cluster_centers_.astype(np.float32))
    return out


def centers_rand1(X, y, K, seed=0):
    out = []
    for c in range(5):
        km = KMeans(n_clusters=K, init="random", n_init=1, max_iter=1,
                    random_state=seed).fit(X[y == c])
        out.append(km.cluster_centers_.astype(np.float32))
    return out


def dists(X, C):
    D = np.empty((len(X), 5), np.float32)
    for c in range(5):
        D[:, c] = np.linalg.norm(X[:, None, :] - C[c][None, :, :], axis=2).min(1)
    return D


def acc_ba(y, pred):
    acc = float((y == pred).mean())
    rs = [(pred[y == c] == c).mean() for c in range(5) if (y == c).sum() > 0]
    return acc, float(np.mean(rs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/summary_fce_multicenter.json")
    args = ap.parse_args()

    schemes = ["base", "kmeans2", "kmeans4", "kmeans8", "rand1_4"]
    # 累积 5 个 seed 的逐样本结果
    acc = {s: dict(y=[], pred=[], fce=[], err=[], dt=[], dp=[], pred_new=[]) for s in schemes}
    acc["pred_softmax"] = []
    per_seed = []

    for sd in args.seeds:
        d = np.load("results/run_seed%d.npz" % sd, allow_pickle=True)
        Xtr = d["train_emb"].astype(np.float32)
        ytr = d["train_y"]
        Xte = d["test_emb"].astype(np.float32)
        yte = d["test_y"]
        pred = d["test_probs"].argmax(1)
        mu = np.stack([Xtr[ytr == c].mean(0) for c in range(5)]).astype(np.float32)

        C = {"base": [mu[c][None, :] for c in range(5)],
             "rand1_4": centers_rand1(Xtr, ytr, 4, seed=sd)}
        for K in KS:
            C["kmeans%d" % K] = centers_kmeans(Xtr, ytr, K, seed=sd)

        row = dict(seed=sd, acc=float((pred == yte).mean()), ba=acc_ba(yte, pred)[1], bt={})
        for s in schemes:
            D = dists(Xte, C[s])
            dt = D[np.arange(len(yte)), yte]
            dp = D[np.arange(len(yte)), pred]
            err = pred != yte
            fce = err & (dt < dp)
            for k, v in (("y", yte), ("pred", pred), ("fce", fce), ("err", err),
                         ("dt", dt), ("dp", dp), ("pred_new", D.argmin(1))):
                acc[s][k].append(v)
            row["bt"][s] = {NAMES[t]: (float(fce[err & (pred == t)].mean())
                                       if (err & (pred == t)).sum() > 0 else float("nan"))
                            for t in range(5)}
        acc["pred_softmax"].append(pred)
        per_seed.append(row)
        print("[seed %d] acc=%.4f BA=%.4f n_err=%d" % (sd, row["acc"], row["ba"], int((pred != yte).sum())))

    for s in schemes:
        for k in acc[s]:
            acc[s][k] = np.concatenate(acc[s][k])
    y = acc["base"]["y"]; pred = acc["base"]["pred"]; err = pred != y

    # ---- 0. 一致性校验：base 的 FCE 占比应等于 §11 单划分口径（56%）
    base_fce = float(acc["base"]["fce"][err].mean())
    print("\n[check] base: n=%d err=%d FCE=%d (%.1f%%)"
          % (len(y), err.sum(), acc["base"]["fce"].sum(), 100 * base_fce))

    # ---- 1. 每对 FCE 率（5 seed 合并）
    def pair_table(s):
        t = {}
        for a in range(5):
            for b in range(5):
                if a == b:
                    continue
                m = err & (y == a) & (pred == b)
                if m.sum() >= 15:
                    t["%s->%s" % (NAMES[a], NAMES[b])] = dict(
                        n=int(m.sum()), rate=float(acc[s]["fce"][m].mean()))
        return t
    tabs = {s: pair_table(s) for s in schemes}
    keys = sorted(tabs["base"], key=lambda k: -tabs["base"][k]["rate"])
    print("\n[每对 FCE 率] n>=15（5 seed 合并），按 base 降序")
    print("%-10s %5s %7s %7s %7s %7s %7s" % ("pair", "n", "base", "km2", "km4", "km8", "rand4"))
    for k in keys:
        print("%-10s %5d %7.3f %7.3f %7.3f %7.3f %7.3f" % (
            k, tabs["base"][k]["n"], tabs["base"][k]["rate"], tabs["kmeans2"].get(k, {}).get("rate", np.nan),
            tabs["kmeans4"].get(k, {}).get("rate", np.nan), tabs["kmeans8"].get(k, {}).get("rate", np.nan),
            tabs["rand1_4"].get(k, {}).get("rate", np.nan)))

    # ---- 2. 按目标类聚合
    def by_tgt(s):
        out = {}
        for t in range(5):
            m = err & (pred == t)
            out[NAMES[t]] = float(acc[s]["fce"][m].mean()) if m.sum() > 0 else np.nan
        return out
    bt = {s: by_tgt(s) for s in schemes}
    print("\n[按目标类聚合] 该目标类错误中的 FCE 占比")
    print("%-5s %8s %8s %8s %8s %8s" % ("tgt", "base", "km2", "km4", "km8", "rand4"))
    for c in NAMES:
        print("%-5s %8.3f %8.3f %8.3f %8.3f %8.3f" % (
            c, bt["base"][c], bt["kmeans2"][c], bt["kmeans4"][c], bt["kmeans8"][c], bt["rand1_4"][c]))
    print("(W 作目标 = 判错成 W；N1 作目标 = 判错成 N1)")

    # ---- 3. 关键对比
    print("\n[关键判据] W / N1 作目标的 FCE 率降幅（正=下降）")
    drop = {}
    for s in ("kmeans2", "kmeans4", "kmeans8", "rand1_4"):
        dW = bt["base"]["W"] - bt[s]["W"]
        dN1 = bt["base"]["N1"] - bt[s]["N1"]
        drop[s] = dict(dW=float(dW), dN1=float(dN1), diff=float(dW - dN1))
        print("  %-9s dW=%+.3f  dN1=%+.3f  dW-dN1=%+.3f" % (s, dW, dN1, dW - dN1))

    print("\n[逐 seed 符号一致性] dW-dN1")
    for s in ("kmeans4", "rand1_4"):
        signs = []
        for r in per_seed:
            dW = r["bt"]["base"]["W"] - r["bt"][s]["W"]
            dN1 = r["bt"]["base"]["N1"] - r["bt"][s]["N1"]
            signs.append(float(dW - dN1))
        print("  %-9s %s  同号 %d/%d" % (
            s, " ".join("%+.3f" % v for v in signs),
            max(sum(v > 0 for v in signs), sum(v < 0 for v in signs)), len(signs)))

    # ---- 4. 端到端
    print("\n[端到端] 5 seed 合并（acc / BA）")
    e2e = {"softmax": acc_ba(y, np.concatenate(acc["pred_softmax"]))}
    print("  %-16s acc=%.4f BA=%.4f" % ("softmax", e2e["softmax"][0], e2e["softmax"][1]))
    for s in schemes:
        e2e[s] = acc_ba(y, acc[s]["pred_new"])
        print("  %-16s acc=%.4f BA=%.4f" % (s, e2e[s][0], e2e[s][1]))
    print("  （端到端会改预测本身，与「固定预测只换判据」是两个问题，不能混谈）")

    # ---- 5. 类内距离收缩
    print("\n[每类最近中心距离中位数] 以及相对 base 的收缩比")
    shrink = {}
    for c in range(5):
        m = y == c
        v = {s: float(np.median(acc[s]["dt"][m])) for s in ("base", "kmeans2", "kmeans4", "rand1_4")}
        shrink[NAMES[c]] = {s: v[s] / v["base"] for s in v}
        print("%-5s " % NAMES[c] + "  ".join(
            "%s=%.2f(%.3f)" % (s, v[s], v[s] / v["base"]) for s in ("base", "kmeans2", "kmeans4", "rand1_4")))

    S = dict(n=int(len(y)), n_err=int(err.sum()), base_fce=base_fce, seeds=args.seeds,
             pairs=tabs, by_target=bt, drop=drop, end_to_end=e2e, shrink=shrink,
             per_seed=[dict(seed=r["seed"], acc=r["acc"], ba=r["ba"],
                            base_bt=r["bt"]["base"], km4_bt=r["bt"]["kmeans4"]) for r in per_seed])
    json.dump(S, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n[saved]", args.out)


if __name__ == "__main__":
    main()

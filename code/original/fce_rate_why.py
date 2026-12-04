"""为什么每一对混淆的 FCE 率不一样（2.8% ~ 44.3%，差 16 倍）。

几何设定：A=真类、B=预测类，同一折内的类中心距离 L，样本到 A / B 中心的距离
dt、dp。由余弦定理，样本在 A->B 轴上的相对位置唯一确定为

    tau = (dt^2 + L^2 - dp^2) / (2 * L^2)        tau=0 在 A 中心，tau=1 在 B 中心

而 FCE 判据 dt < dp 等价于 tau < 0.5。于是

    每对的 FCE 率 == 该对误判样本「还没有走到两中心中点」的比例

即：FCE 率就是 CNN 判据在这条轴上相对几何中点的位置。tau 中位 = 0.5 表示边界
正好压在中点（一半误判在源半空间开火）；tau 中位 -> 1 表示要等样本几乎贴上
预测类中心才改判。

本脚本输出：
  1) 每对的 tau 分位与 FCE 率（恒等式校验）；
  2) 目标类的「接受半径」dp/sigma_tgt —— 判成 B 的样本离 B 中心有多远；
  3) 方向不对称：A->B 与 B->A 的 FCE 率差（检验它是不是「两类有多像」的函数）；
  4) 目标类哑变量对 FCE 率的解释力，以及残差与 L 的关系。

用法：python src/fce_rate_why.py
"""
import argparse
import json
import math
import os

import numpy as np

NAMES = ["W", "N1", "N2", "N3", "REM"]


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    d = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def load(root, seeds):
    folds = sorted(d for d in os.listdir(root) if d.startswith("fold"))
    out = {k: [] for k in ("y", "pred", "dt", "dp", "L", "scale", "fold", "subj")}
    sigma, cmu = {}, {}
    for fd in folds:
        ps = [os.path.join(root, fd, "run_seed%d.npz" % s) for s in seeds]
        if not all(os.path.exists(p) for p in ps):
            print("[warn] %s 不全，跳过" % fd)
            continue
        ds = [np.load(p, allow_pickle=True) for p in ps]
        d0 = ds[0]
        y = d0["test_y"]
        pred = np.mean([d["test_probs"] for d in ds], axis=0).argmax(1)
        mu = d0["train_class_mean"].astype(np.float32)
        emb = d0["test_emb"]
        Dm = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        Dx = np.linalg.norm(emb[:, None, :] - mu[None, :, :], axis=2)
        iu = np.triu_indices(5, 1)
        scale = float(Dm[iu].mean())
        dt = Dx[np.arange(len(y)), y]
        dp = Dx[np.arange(len(y)), pred]
        fid = int(fd[4:])
        out["y"].append(y); out["pred"].append(pred)
        out["dt"].append(dt); out["dp"].append(dp)
        out["L"].append(Dm[y, pred])
        out["scale"].append(np.full(len(y), scale))
        out["fold"].append(np.full(len(y), fid))
        out["subj"].append(np.array([str(v) for v in d0["test_subj"]]))
        for c in range(5):
            m = y == c
            if m.sum() >= 5:
                sigma[(fid, c)] = float(np.median(dt[m]))
        cmu[fid] = Dm / scale
    for k in out:
        out[k] = np.concatenate(out[k])
    out["sigma"] = sigma
    out["cmu"] = cmu
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/loso/main")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--out", default="results/summary_fce_rate_why.json")
    args = ap.parse_args()

    D = load(args.root, args.seeds)
    y, pred = D["y"], D["pred"]
    dt, dp = D["dt"], D["dp"]
    L, scale, fold = D["L"], D["scale"], D["fold"]
    err = pred != y
    fce = err & (dt < dp)

    Ln = L / scale
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = (dt ** 2 + L ** 2 - dp ** 2) / (2.0 * L ** 2)
    sig_tgt = np.array([D["sigma"].get((f, b), np.nan) for f, b in zip(fold, pred)]) / scale
    sig_src = np.array([D["sigma"].get((f, a), np.nan) for f, a in zip(fold, y)]) / scale

    bad = int(((tau[err] < 0.5) != fce[err]).sum())
    rid = int(err.sum())
    print("[identity] tau<0.5 与 dt<dp 不一致 %d / %d (%.4f%%)"
          % (bad, rid, 100.0 * bad / max(rid, 1)))

    S = dict(n=int(len(y)), n_err=rid, n_fce=int(fce.sum()),
             identity_mismatch=bad,
             identity_check="tau<0.5 == FCE（dt<dp）；tau 为样本在 真类中心->预测类中心 轴上的相对位置")

    # ---- 1. 每对
    rows = []
    for a in range(5):
        for b in range(5):
            if a == b:
                continue
            m = err & (y == a) & (pred == b)
            n = int(m.sum())
            if n < args.min_n:
                continue
            t = tau[m]
            r = dp[m] / scale[m]                  # 到预测类中心的绝对距离（归一化）
            st = np.nanmedian(sig_tgt[m])
            rows.append(dict(
                name="%s->%s" % (NAMES[a], NAMES[b]), src=NAMES[a], tgt=NAMES[b],
                src_i=int(a), tgt_i=int(b), n=n,
                n_fce=int((m & fce).sum()),
                fce_rate=float((m & fce).sum() / n),
                L=float(np.median(Ln[m])),
                sigma_src=float(np.nanmedian(sig_src[m])),
                sigma_tgt=float(st),
                # 判成 B 时，样本离 B 中心还有几个 B 的散度
                reach_r=float(np.median(r)),
                reach_sig=float(np.median(r) / max(st, 1e-9)),
                tau_med=float(np.median(t)),
                tau_q10=float(np.percentile(t, 10)),
                tau_q90=float(np.percentile(t, 90)),
                err_share=float(n / rid),
                fce_share=float((m & fce).sum() / max(fce.sum(), 1))))
    rows.sort(key=lambda r: -r["fce_rate"])
    S["pairs"] = rows

    # ---- 2. 目标类解释力：14 对里，FCE 率能被「目标类」解释多少
    tgt_ids = sorted({r["tgt_i"] for r in rows})
    obs = np.array([r["fce_rate"] for r in rows])
    wts = np.array([r["n"] for r in rows], float)
    wmean = np.array([np.average([r["fce_rate"] for r in rows if r["tgt_i"] == t],
                                 weights=[r["n"] for r in rows if r["tgt_i"] == t])
                      for t in tgt_ids])
    idmap = {t: i for i, t in enumerate(tgt_ids)}
    pred_t = np.array([wmean[idmap[r["tgt_i"]]] for r in rows])
    ss_tot = (wts * (obs - np.average(obs, weights=wts)) ** 2).sum()
    ss_res = (wts * (obs - pred_t) ** 2).sum()
    S["target_class_model"] = dict(
        r2_weighted=float(1 - ss_res / max(ss_tot, 1e-12)),
        means={NAMES[t]: float(v) for t, v in zip(tgt_ids, wmean)},
        spearman=float(spearman(pred_t, obs)))
    resid = obs - pred_t
    S["residual"] = dict(
        spearman_resid_L=spearman([r["L"] for r in rows], resid),
        spearman_resid_sigma_tgt=spearman([r["sigma_tgt"] for r in rows], resid),
        resid=[dict(name=r["name"], resid=float(v)) for r, v in zip(rows, resid)])

    # ---- 2b. 双因子模型：目标类哑变量 + 1/L（距离越远，越难提前开火）
    def wls(X, t, w):
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], t * sw, rcond=None)
        fit = X @ beta
        ss_tot = (w * (t - np.average(t, weights=w)) ** 2).sum()
        ss_res = (w * (t - fit) ** 2).sum()
        n, p = X.shape
        r2 = 1 - ss_res / max(ss_tot, 1e-12)
        adj = 1 - (1 - r2) * (n - 1) / max(n - p, 1)
        return beta, fit, float(r2), float(adj)

    tgt_idx = np.array([r["tgt_i"] for r in rows])
    Dm_ = np.zeros((len(rows), len(tgt_ids)))
    for i, r in enumerate(rows):
        Dm_[i, idmap[r["tgt_i"]]] = 1.0
    X1 = Dm_
    X2 = np.column_stack([Dm_, 1.0 / np.array([r["L"] for r in rows])])
    b1, f1, r2_1, a1 = wls(X1, obs, wts)
    b2, f2, r2_2, a2 = wls(X2, obs, wts)
    S["two_factor_model"] = dict(
        r2_target_only=r2_1, adj_r2_target_only=a1,
        r2_target_plus_invL=r2_2, adj_r2_target_plus_invL=a2,
        beta_invL=float(b2[-1]),
        note="加权最小二乘（权重=该对样本量）；1/L 的系数为负表示轴越短 FCE 率越高",
        fit=[dict(name=r["name"], obs=r["fce_rate"], fit=float(v))
             for r, v in zip(rows, f2)])


    # ---- 3. 方向不对称
    asym = []
    for r in rows:
        m = next((q for q in rows if q["src_i"] == r["tgt_i"] and q["tgt_i"] == r["src_i"]), None)
        if m:
            asym.append(dict(key="-".join(sorted([r["src"], r["tgt"]])),
                             ab=r["name"], ba=m["name"],
                             rate_ab=r["fce_rate"], rate_ba=m["fce_rate"],
                             n_ab=r["n"], n_ba=m["n"],
                             diff=abs(r["fce_rate"] - m["fce_rate"]),
                             L=r["L"]))
    asym.sort(key=lambda r: -r["diff"])
    S["asymmetry"] = asym

    # ---- 4. 每类作为源 / 作为目标
    cls_rows = []
    for c in range(5):
        e_out = err & (y == c)
        e_in = err & (pred == c)
        cls_rows.append(dict(
            cls=NAMES[c], idx=c,
            n_err_out=int(e_out.sum()), n_err_in=int(e_in.sum()),
            rate_as_source=float((e_out & fce).sum() / max(e_out.sum(), 1)),
            rate_as_target=float((e_in & fce).sum() / max(e_in.sum(), 1)),
            sigma=float(np.nanmedian(sig_src[y == c])),
            reach_sig=float(np.nanmedian(dp[e_in] / scale[e_in] / sig_tgt[e_in]))
            if e_in.sum() else float("nan")))
    S["by_class"] = cls_rows

    json.dump(S, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(os.path.dirname(args.out) or ".", "fce_rate_why.npz"),
                        tau=tau.astype(np.float32), y=y, pred=pred, fce=fce,
                        Ln=Ln.astype(np.float32), sig_tgt=sig_tgt.astype(np.float32),
                        sig_src=sig_src.astype(np.float32))

    # ---- 打印
    print("n=%d err=%d FCE=%d" % (S["n"], rid, S["n_fce"]))
    print("\n[每对] tau: 0=真类中心, 1=预测类中心; FCE <=> tau<0.5")
    print("  %-9s %5s %6s %6s %6s %6s %6s %6s"
          % ("pair", "n", "FCE率", "L", "sig_tgt", "reach/sig", "tau10", "tau中位"))
    for r in rows:
        print("  %-9s %5d %6.3f %6.2f %6.2f %6.2f %6.2f %6.2f"
              % (r["name"], r["n"], r["fce_rate"], r["L"], r["sigma_tgt"],
                 r["reach_sig"], r["tau_q10"], r["tau_med"]))
    tc = S["target_class_model"]
    print("\n[目标类模型] 加权 R2=%.3f  目标类均值: %s"
          % (tc["r2_weighted"],
             "  ".join("%s %.3f" % (k, v) for k, v in tc["means"].items())))
    rs = S["residual"]
    print("[残差] vs L rho=%.2f   vs sigma_tgt rho=%.2f"
          % (rs["spearman_resid_L"], rs["spearman_resid_sigma_tgt"]))
    tf = S["two_factor_model"]
    print("\n[双因子模型] 目标类 R2=%.3f (adj %.3f) | +1/L R2=%.3f (adj %.3f)  beta(1/L)=%.3f"
          % (tf["r2_target_only"], tf["adj_r2_target_only"],
             tf["r2_target_plus_invL"], tf["adj_r2_target_plus_invL"], tf["beta_invL"]))
    print("\n[方向不对称] A->B vs B->A")
    for r in asym:
        print("  %-9s %.3f (n=%4d)  vs  %-9s %.3f (n=%4d)  diff=%.3f  L=%.2f"
              % (r["ab"], r["rate_ab"], r["n_ab"], r["ba"], r["rate_ba"],
                 r["n_ba"], r["diff"], r["L"]))
    print("\n[每类] 作为源 / 作为目标 / 接受半径(σ_tgt)")
    for r in cls_rows:
        print("  %-4s 源 %.3f (n=%4d)  目标 %.3f (n=%4d)  sigma %.2f  reach %.2fσ"
              % (r["cls"], r["rate_as_source"], r["n_err_out"], r["rate_as_target"],
                 r["n_err_in"], r["sigma"], r["reach_sig"]))
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()

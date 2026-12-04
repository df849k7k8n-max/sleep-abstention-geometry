"""FCE 的「跨度」分解：它到底是从哪里跳到哪里。

FCE 定义（与 loso_analyze 一致）：错误 & d(x, mu_true) < d(x, mu_pred)。
即几何上更靠近真类，却被判成另一类。

本脚本回答三件事：
  1. 混淆对构成：FCE / RCE 各自由哪些 (真类 -> 预测类) 组成，比例是否均等；
  2. 跨度等级：把混淆对按睡眠结构邻接性分成 short / medium / long；
  3. 几何跨度：FCE 的 d_pred/d_true 分布、以及真类是否仍是最近类中心。

用法：python src/fce_span.py
"""
import argparse
import glob
import json
import os

import numpy as np

NAMES = ["W", "N1", "N2", "N3", "REM"]

# 睡眠结构的「深度轴」位置：W-N1-N2-N3 连续加深，REM 单列
DEPTH = {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0, 4: np.nan}


def pair_span(a, b):
    """混淆对的跨度等级。

    short  : AASM 判读公认的难点对（同一邻域，EEG 形态接近）
    medium : 中间隔一个期
    long   : 跨越两个及以上，或 REM 与深睡之间
    """
    key = tuple(sorted((int(a), int(b))))
    short = {(0, 1), (1, 2), (2, 3), (2, 4)}     # W-N1, N1-N2, N2-N3, N2-REM
    medium = {(0, 2), (1, 3), (1, 4), (3, 4)}    # W-N2, N1-N3, N1-REM, N3-REM
    if key in short:
        return "short"
    if key in medium:
        return "medium"
    return "long"                                 # W-N3, W-REM


def depth_gap(a, b):
    a, b = int(a), int(b)
    if a == 4 or b == 4:                          # REM 不在深度轴上
        return np.nan
    return abs(DEPTH[a] - DEPTH[b])


def load(root, seeds=None):
    meta_p = os.path.join(root, "meta.json")
    if os.path.exists(meta_p):
        seeds = seeds or json.load(open(meta_p, encoding="utf-8"))["seeds"]
    if not seeds:
        raise SystemExit("需要 --seeds")
    folds = sorted(d for d in os.listdir(root) if d.startswith("fold"))

    rows = []          # 每帧一行 dict 太重，改用并列数组
    out = dict(y=[], pred=[], subj=[], fce=[], rce=[], dt=[], dp=[],
               ptop1=[], ptrue=[], mu_dist=[], fold=[])
    for fd in folds:
        ps = [os.path.join(root, fd, "run_seed%d.npz" % s) for s in seeds]
        if not all(os.path.exists(p) for p in ps):
            print("[warn] %s 不全，跳过" % fd)
            continue
        ds = [np.load(p, allow_pickle=True) for p in ps]
        d0 = ds[0]
        y = d0["test_y"]
        subj = np.array([str(v) for v in d0["test_subj"]])
        emb = d0["test_emb"]
        pbar = np.mean([d["test_probs"] for d in ds], axis=0)
        pred = pbar.argmax(1)
        mu = d0["train_class_mean"].astype(np.float32)
        cnt = d0["train_class_n"]

        # 类中心之间的距离矩阵（欧氏，同一折内）
        Dm = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        Dx = np.linalg.norm(emb[:, None, :] - mu[None, :, :], axis=2)   # (n,5)
        dt = Dx[np.arange(len(y)), y]
        dp = Dx[np.arange(len(y)), pred]
        cls = np.where(cnt >= 20)[0]
        keep = np.isin(y, cls) & np.isin(pred, cls)
        e = pred != y
        fce = keep & e & (dt < dp)
        rce = keep & e & (dp < dt)

        srt = np.sort(pbar, 1)
        out["y"].append(y)
        out["pred"].append(pred)
        out["subj"].append(subj)
        out["fce"].append(fce)
        out["rce"].append(rce)
        out["dt"].append(dt)
        out["dp"].append(dp)
        out["ptop1"].append(srt[:, -1])
        out["ptrue"].append(pbar[np.arange(len(y)), y])
        # 每帧 5 个类中心距离，用于「真类是否最近类中心」
        out["mu_dist"].append(Dx)
        out["fold"].append(np.full(len(y), int(fd[4:])))

    for k in out:
        out[k] = np.concatenate(out[k])
    return out


def table_pairs(y, pred, sel, tag):
    rows = []
    tot = int(sel.sum())
    for a in range(5):
        for b in range(5):
            if a == b:
                continue
            m = sel & (y == a) & (pred == b)
            n = int(m.sum())
            if n:
                rows.append(dict(true=a, pred=b, n=n, share=n / max(tot, 1),
                                 span=pair_span(a, b), gap=depth_gap(a, b),
                                 name="%s->%s" % (NAMES[a], NAMES[b])))
    rows.sort(key=lambda r: -r["n"])
    return dict(tag=tag, n=tot, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/loso/main")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--out", default="results/summary_fce_span.json")
    args = ap.parse_args()

    D = load(args.root, args.seeds)
    y, pred, fce, rce = D["y"], D["pred"], D["fce"], D["rce"]
    err = pred != y
    dt, dp = D["dt"], D["dp"]
    ratio = dp / np.maximum(dt, 1e-9)

    S = dict(n=int(len(y)), n_err=int(err.sum()),
             n_fce=int(fce.sum()), n_rce=int(rce.sum()))
    S["fce_share"] = float(fce.sum() / max(err.sum(), 1))
    S["fce_rce_ratio"] = float(fce.sum() / max(rce.sum(), 1))

    # ---- 1. 混淆对构成
    S["pairs_fce"] = table_pairs(y, pred, fce, "fce")
    S["pairs_rce"] = table_pairs(y, pred, rce, "rce")
    S["pairs_all"] = table_pairs(y, pred, err, "all_error")

    # ---- 2. 跨度等级构成
    def by_span(sel):
        o = dict(short=0, medium=0, long=0)
        for a in range(5):
            for b in range(5):
                if a == b:
                    continue
                m = sel & (y == a) & (pred == b)
                o[pair_span(a, b)] += int(m.sum())
        n = sum(o.values())
        return dict(n=n, **{k: dict(n=v, share=v / max(n, 1)) for k, v in o.items()})

    S["span_fce"] = by_span(fce)
    S["span_rce"] = by_span(rce)
    S["span_all"] = by_span(err)

    # ---- 3. 每一对内部，FCE 占该对错误的比例（回答「比例不是 1:1」）
    pair_fce_rate = []
    for a in range(5):
        for b in range(5):
            if a == b:
                continue
            m = err & (y == a) & (pred == b)
            n = int(m.sum())
            if n >= 10:
                pair_fce_rate.append(dict(
                    name="%s->%s" % (NAMES[a], NAMES[b]), true=int(a), pred=int(b),
                    n=n, n_fce=int((m & fce).sum()), fce_rate=float((m & fce).sum() / n),
                    span=pair_span(a, b)))
    pair_fce_rate.sort(key=lambda r: -r["n"])
    S["pair_fce_rate"] = pair_fce_rate

    # ---- 4. 几何跨度
    f_r, r_r = ratio[fce], ratio[rce]
    # FCE 的定义是 dt<dp，故 ratio=dp/dt>1；RCE 相反 <1
    S["ratio"] = dict(
        fce=dict(med=float(np.median(f_r)),
                 q10=float(np.percentile(f_r, 10)), q90=float(np.percentile(f_r, 90)),
                 mean=float(f_r.mean())),
        rce=dict(med=float(np.median(r_r)),
                 q10=float(np.percentile(r_r, 10)), q90=float(np.percentile(r_r, 90)),
                 mean=float(r_r.mean())))
    # 真类是否仍是最近类中心（对 FCE 恒为真，作为定义校验）
    MD = D["mu_dist"]
    nearest = MD.argmin(1)
    S["nearest_is_true"] = dict(
        fce=float((nearest[fce] == y[fce]).mean()),
        rce=float((nearest[rce] == y[rce]).mean()),
        all_err=float((nearest[err] == y[err]).mean()))
    # 最近类中心分类器的准确率（纯几何基线）
    S["geo_baseline_acc"] = float((nearest == y).mean())

    # ---- 5. 确信度：FCE 是不是「自信地错」
    S["conf"] = dict(
        fce=dict(ptop1_med=float(np.median(D["ptop1"][fce])),
                 ptrue_med=float(np.median(D["ptrue"][fce]))),
        rce=dict(ptop1_med=float(np.median(D["ptop1"][rce])),
                 ptrue_med=float(np.median(D["ptrue"][rce]))))

    # ---- 5b. 富集：FCE 的真类 / 预测类 相对全体的倍数
    def enrich(sel, axis):
        base = y if axis == "true" else pred
        out = []
        for c in range(5):
            n_all = int((base == c).sum())
            n_sel = int((sel & (base == c)).sum())
            share_all = n_all / len(y)
            share_sel = n_sel / max(int(sel.sum()), 1)
            out.append(dict(cls=NAMES[c], idx=c, n_all=n_all, n_sel=n_sel,
                            share_all=float(share_all), share_sel=float(share_sel),
                            enrich=float(share_sel / max(share_all, 1e-9))))
        return out

    S["enrich_true_fce"] = enrich(fce, "true")
    S["enrich_pred_fce"] = enrich(fce, "pred")
    S["enrich_true_rce"] = enrich(rce, "true")
    S["enrich_pred_rce"] = enrich(rce, "pred")

    # ---- 5c. 每类的 precision / recall（找吸引子与边界扩张）
    pr = []
    for c in range(5):
        tp = int(((y == c) & (pred == c)).sum())
        n_pred = int((pred == c).sum())
        n_true = int((y == c).sum())
        pr.append(dict(cls=NAMES[c], idx=c, n_true=n_true, n_pred=n_pred,
                       precision=float(tp / max(n_pred, 1)),
                       recall=float(tp / max(n_true, 1)),
                       fce_rate=float(((fce) & (y == c)).sum() / max(int(((err) & (y == c)).sum()), 1))))
    S["precision_recall"] = pr

    # ---- 5d. 每个预测类的 FCE 率（该类错误里有多少是 FCE）
    S["fce_rate_by_pred"] = []
    for c in range(5):
        e = int((err & (pred == c)).sum())
        f = int((fce & (pred == c)).sum())
        S["fce_rate_by_pred"].append(dict(cls=NAMES[c], idx=c, n_err=e, n_fce=f,
                                          rate=float(f / max(e, 1))))

    # ---- 5e. 类中心两两距离（逐折算、按该折平均间距归一化，再平均）
    # 不能「先平均类中心再算距离」：类中心在各折间漂移，平均后被压向中心，距离系统性偏小。
    ms, scales = [], []
    for fd in sorted(d for d in os.listdir(args.root) if d.startswith("fold")):
        p = os.path.join(args.root, fd, "run_seed%d.npz" % (args.seeds or [0])[0])
        if not os.path.exists(p):
            continue
        mu_ = np.load(p, allow_pickle=True)["train_class_mean"]
        Dm = np.linalg.norm(mu_[:, None, :] - mu_[None, :, :], axis=2)
        iu = np.triu_indices(5, 1)
        sc = Dm[iu].mean()
        scales.append(sc)
        ms.append(Dm / sc)
    if ms:
        DM = np.mean(ms, axis=0)
        S["class_dist"] = dict(
            matrix=DM.tolist(),
            scale_raw=float(np.mean(scales)),
            scale_sd=float(np.std(scales, ddof=1)),
            note="每折算距离矩阵、除以该折 10 个类对距离的均值后平均；1.0 = 平均间距",
            pairs=[dict(a=NAMES[i], b=NAMES[j], d=float(DM[i, j]))
                   for i in range(5) for j in range(i + 1, 5)])

    # ---- 5f. 真类是否为最近类中心（FCE 的定义校验 + 三角情形）
    rr = np.argsort(np.argsort(MD, 1), 1)
    rank_hist = [int((fce & (rr[np.arange(len(y)), y] == k)).sum()) for k in range(5)]
    S["fce_true_rank"] = dict(hist=rank_hist,
                              share=[h / max(int(fce.sum()), 1) for h in rank_hist])

    # ---- 6. 逐被试 FCE 占比（比例是否稳定）
    per = []
    for s in sorted(set(D["subj"].tolist())):
        m = D["subj"] == s
        n_e = int((m & err).sum())
        n_f = int((m & fce).sum())
        if n_e >= 20:
            per.append(dict(subj=s, n_err=n_e, n_fce=n_f, fce_rate=n_f / n_e))
    rates = np.array([p["fce_rate"] for p in per])
    S["per_subject"] = per
    S["per_subject_summary"] = dict(n=len(per), mean=float(rates.mean()),
                                    sd=float(rates.std(ddof=1)),
                                    min=float(rates.min()), max=float(rates.max()),
                                    n_gt_0_5=int((rates > 0.5).sum()))

    json.dump(S, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else float(o))
    np.savez_compressed(os.path.join(os.path.dirname(args.out) or ".", "fce_span_ratio.npz"),
                        fce=ratio[fce].astype(np.float32),
                        rce=ratio[rce].astype(np.float32),
                        y=y, pred=pred, fce_mask=fce, rce_mask=rce,
                        subj=D["subj"], dt=dt, dp=dp)

    # ---- 打印
    print("n=%d err=%d FCE=%d (%.1f%%) RCE=%d  FCE:RCE = 1:%.2f"
          % (S["n"], S["n_err"], S["n_fce"], 100 * S["fce_share"], S["n_rce"],
             S["n_rce"] / max(S["n_fce"], 1)))
    print("\n[FCE 的混淆对 top8]")
    for r in S["pairs_fce"]["rows"][:8]:
        print("  %-8s n=%4d share=%.3f  span=%s" % (r["name"], r["n"], r["share"], r["span"]))
    print("\n[RCE 的混淆对 top8]")
    for r in S["pairs_rce"]["rows"][:8]:
        print("  %-8s n=%4d share=%.3f  span=%s" % (r["name"], r["n"], r["share"], r["span"]))
    print("\n[跨度等级]")
    for k in ("short", "medium", "long"):
        print("  %-7s FCE %.3f (n=%4d)   RCE %.3f (n=%4d)   ALL %.3f"
              % (k, S["span_fce"][k]["share"], S["span_fce"][k]["n"],
                 S["span_rce"][k]["share"], S["span_rce"][k]["n"],
                 S["span_all"][k]["share"]))
    print("\n[每一对内部的 FCE 占比，按样本量]")
    for r in S["pair_fce_rate"][:10]:
        print("  %-8s n=%4d FCE=%3d rate=%.3f span=%s"
              % (r["name"], r["n"], r["n_fce"], r["fce_rate"], r["span"]))
    print("\n[ratio d_pred/d_true] FCE med %.3f [%.3f, %.3f] | RCE med %.3f [%.3f, %.3f]"
          % (S["ratio"]["fce"]["med"], S["ratio"]["fce"]["q10"], S["ratio"]["fce"]["q90"],
             S["ratio"]["rce"]["med"], S["ratio"]["rce"]["q10"], S["ratio"]["rce"]["q90"]))
    print("[最近类中心即真类] FCE %.3f  RCE %.3f  纯几何基线 acc %.3f"
          % (S["nearest_is_true"]["fce"], S["nearest_is_true"]["rce"], S["geo_baseline_acc"]))
    print("[确信度] FCE p_top1 med %.3f p_true %.3f | RCE %.3f / %.3f"
          % (S["conf"]["fce"]["ptop1_med"], S["conf"]["fce"]["ptrue_med"],
             S["conf"]["rce"]["ptop1_med"], S["conf"]["rce"]["ptrue_med"]))
    ps = S["per_subject_summary"]
    print("[逐被试 FCE 占比] n=%d mean %.3f sd %.3f range %.3f-%.3f, >0.5 的 %d 人"
          % (ps["n"], ps["mean"], ps["sd"], ps["min"], ps["max"], ps["n_gt_0_5"]))
    print("\n[真类为最近类中心的比例] FCE %.3f  RCE %.3f  全体错误 %.3f"
          % (S["nearest_is_true"]["fce"], S["nearest_is_true"]["rce"], S["nearest_is_true"]["all_err"]))
    print("[FCE 中 d_true 的位次] " + " ".join(
        "第%d近 %.3f" % (k + 1, v) for k, v in enumerate(S["fce_true_rank"]["share"])))
    print("\n[富集] 真类: " + " ".join("%s %.2fx" % (r["cls"], r["enrich"]) for r in S["enrich_true_fce"]))
    print("[富集] 预测类: " + " ".join("%s %.2fx" % (r["cls"], r["enrich"]) for r in S["enrich_pred_fce"]))
    print("\n[精确率/召回率] " + " | ".join(
        "%s P%.2f R%.2f" % (r["cls"], r["precision"], r["recall"]) for r in S["precision_recall"]))
    print("\n[各类中心间距] " + "  ".join("%s-%s %.2f" % (r["a"], r["b"], r["d"])
                                      for r in S["class_dist"]["pairs"]))
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()

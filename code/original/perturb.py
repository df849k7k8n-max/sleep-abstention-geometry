# -*- coding: utf-8 -*-
"""输入扰动分析：不看输出方差，看输入端。

核心问题：模型对「微小时间抖动 / 高斯噪声」的敏感度，是否携带 margin 之外的信息？

三个判据（顺序不能颠倒）：
1. 门槛：Spearman(扰动敏感度, margin)。若 |rho| > 0.85，本族与 margin 近共线，直接判负。
2. 条件化：同 margin 五分位桶内，敏感度能否区分错误（桶内 AUROC）。
3. 方向性：扰动后的类别转移是否跟着**生理连续性**走（W<->N1）而非仅跟着边界走（N2<->N3）。
   第 3 条必须在同 margin 层内比较，否则被「这两类本来就更难」混杂。

分桶与 pred0/err/margin 一律复用 results/run_seed0.npz，保证与 REPORT 其余各表同口径。

产物：results/perturb_data.npz + results/summary_perturb.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SmallEEGNet        # noqa: E402
from train import N_CLASS, load_all, split_subjects  # noqa: E402
from analyze import (LABEL_NAMES, auroc, ensemble, load_runs,  # noqa: E402
                     logreg_auroc, spearman)

KINDS = ["noise_s05", "noise_s10", "noise_s20", "jit_t1", "jit_t2", "jit_t3"]


def forward_probs(model, X, batch=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).unsqueeze(1)
            logit, _ = model(xb)
            out.append(torch.softmax(logit, 1).numpy())
    return np.concatenate(out)


def apply_perturb(X, kind, rng):
    """返回扰动副本。X: (n,T) float32，已逐帧 z-score。"""
    if kind.startswith("noise"):
        sigma = float(kind.split("_s")[1]) / 100.0
        return (X + rng.normal(0.0, sigma, X.shape).astype(np.float32)).astype(np.float32)
    if kind.startswith("jit"):
        k = int(kind.split("_t")[1])
        shift = rng.choice([-k, k], size=len(X))
        out = np.empty_like(X)
        for i, s in enumerate(shift):
            out[i] = np.roll(X[i], s)
        return out
    raise ValueError(kind)


def top_margin(p):
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def bin_idx(m, q=5):
    edges = np.quantile(m, np.linspace(0, 1, q + 1)[1:-1])
    return np.digitize(m, edges)


def class_table(group, d, mg, err, boot, rng):
    """按某个分组变量（预测类或真类）做类内判别力对比。

    两种口径含义不同，必须分开报：
    - 按**预测**类：部署时可用的条件化（不知道真值）。dp 高 = 这个判断依赖脆弱特征。
    - 按**真**类：问「这一类的样本，模型会不会判错」，与 REPORT 表 4 的 U 口径一致。
    """
    out = {}
    for c in range(5):
        sel = group == c
        n = int(sel.sum())
        if n < 30 or err[sel].sum() < 8 or (~err[sel]).sum() < 8:
            out[LABEL_NAMES[c]] = {"n": n, "auroc_dp": None}
            continue
        a, m, e = d[sel], mg[sel], err[sel]
        A, B, D = [], [], []
        for _ in range(boot):
            i = rng.randint(0, len(e), len(e))
            if e[i].sum() == 0 or (~e[i]).sum() == 0:
                continue
            x, z = auroc(a[i], e[i]), auroc(-m[i], e[i])
            A.append(x); B.append(z); D.append(x - z)
        terc = []
        q = np.quantile(m, [1 / 3, 2 / 3])
        for t, mask in enumerate([m <= q[0], (m > q[0]) & (m <= q[1]), m > q[1]]):
            terc.append({"t": t + 1, "n": int(mask.sum()),
                         "err_rate": float(e[mask].mean()) if mask.sum() else None,
                         "auroc_dp": float(auroc(a[mask], e[mask])) if mask.sum() > 10 else None,
                         "auroc_margin": float(auroc(-m[mask], e[mask])) if mask.sum() > 10 else None})
        out[LABEL_NAMES[c]] = {
            "n": n, "err_rate": float(e.mean()),
            "dp_mean": float(a.mean()), "dp_std": float(a.std()), "margin_std": float(m.std()),
            "auroc_dp": float(auroc(a, e)), "auroc_margin": float(auroc(-m, e)),
            "auroc_both": logreg_auroc(np.c_[a, m], e.astype(int)),
            "auroc_dp_ci": [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))],
            "auroc_margin_ci": [float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))],
            "diff_ci": [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))],
            "p_diff_positive": float(np.mean(np.array(D) > 0)),
            "terciles": terc,
        }
    return out


def run(args):
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    X, y, subj = load_all(args.proc)
    tr_s, va_s, te_s = split_subjects(subj, 42)
    m_te = np.isin(subj, list(te_s))
    Xte, yte = X[m_te], y[m_te]
    n = len(yte)

    # 口径基准：与 stage_h1 / 表 2 完全一致（5 种子集成平均概率）
    ens = ensemble(load_runs(args.out), split="test")
    if not np.array_equal(ens["y"], yte):
        raise SystemExit("test 顺序与 run_seed*.npz 不一致，无法复用口径")
    pred0 = ens["pred"]
    mg = ens["margin"]
    bidx = bin_idx(mg)
    err = pred0 != yte
    print("[data] test n=%d  err=%d  bins=%s  AUROC(margin)=%.3f"
          % (n, err.sum(), np.bincount(bidx, minlength=5).tolist(), auroc(-mg, err)),
          flush=True)

    R = args.repeats
    flip = {k: np.zeros((len(args.seeds), n)) for k in KINDS}
    dp = {k: np.zeros((len(args.seeds), n)) for k in KINDS}
    trans_bin = {k: np.zeros((5, 5, 5)) for k in KINDS}   # [bin, clean, after]
    seed_margin = np.zeros((len(args.seeds), n))
    seed_pred = np.zeros((len(args.seeds), n), dtype=np.int64)

    for si, seed in enumerate(args.seeds):
        ck = os.path.join(args.model_dir, "seed%d.pt" % seed)
        model = SmallEEGNet(N_CLASS)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        model.eval()
        p0 = forward_probs(model, Xte)
        pred0_s = p0.argmax(1)
        seed_pred[si] = pred0_s
        seed_margin[si] = top_margin(p0)
        print("[seed%d] clean acc=%.3f  agree_with_ref=%.1f%%"
              % (seed, (pred0_s == yte).mean(), 100 * (pred0_s == pred0).mean()), flush=True)

        for ki, kind in enumerate(KINDS):
            rng = np.random.RandomState(1000 * seed + 37 * ki)
            f = np.zeros(n, np.float64)
            d = np.zeros(n, np.float64)
            t = np.zeros((5, 5, 5), np.float64)
            for r in range(R):
                Xp = apply_perturb(Xte, kind, rng)
                p1 = forward_probs(model, Xp)
                pred1 = p1.argmax(1)
                f += (pred1 != pred0_s)
                d += np.abs(p1 - p0).sum(1) / 2.0        # total variation
                for c in range(5):
                    sel = pred0_s == c
                    if not sel.any():
                        continue
                    pb, p1s = bidx[sel], pred1[sel]
                    for bi in range(5):
                        mm = pb == bi
                        if mm.any():
                            t[bi, c] += np.bincount(p1s[mm], minlength=5)
            flip[kind][si] = f / R
            dp[kind][si] = d / R
            trans_bin[kind] += t
            print("  %-10s flip=%.3f  dp=%.4f"
                  % (kind, flip[kind][si].mean(), dp[kind][si].mean()), flush=True)

    # ---------------- 判据 1 / 2
    res = {"n_test": int(n), "n_err": int(err.sum()), "repeats": R,
           "kinds": KINDS, "primary": "noise_s10", "dir_kind": "noise_s20",
           "bin_sizes": np.bincount(bidx, minlength=5).tolist(),
           "per_kind": {}, "direction": {}}

    for kind in KINDS:
        f = flip[kind].mean(0)
        d = dp[kind].mean(0)
        bins = []
        for b in range(5):
            sel = bidx == b
            if sel.sum() < 30 or err[sel].sum() < 10:
                bins.append({"bin": b, "n": int(sel.sum()), "reliable": False})
                continue
            bins.append({
                "bin": b, "n": int(sel.sum()), "n_err": int(err[sel].sum()),
                "auroc_dp": float(auroc(d[sel], err[sel])),
                "auroc_margin": float(auroc(-mg[sel], err[sel])),
                "dp_std": float(d[sel].std()), "margin_std": float(mg[sel].std()),
                "flip_mean": float(f[sel].mean()), "reliable": True,
            })
        # 类内加权（按预测类）：与表 20b 的 per_class 同口径，用于逐档对比
        ws = []
        for c in range(5):
            sel = pred0 == c
            if sel.sum() >= 30 and err[sel].sum() >= 8 and (~err[sel]).sum() >= 8:
                ws.append((auroc(d[sel], err[sel]), int(sel.sum())))
        wc = float(sum(a * m for a, m in ws) / sum(m for _, m in ws)) if ws else None
        res["per_kind"][kind] = {
            "flip_mean": float(f.mean()), "dp_mean": float(d.mean()),
            "spearman_dp_margin": float(spearman(d, mg)),
            "spearman_flip_margin": float(spearman(f, mg)),
            "auroc_dp_err": float(auroc(d, err)),
            "auroc_flip_err": float(auroc(f, err)),
            "auroc_margin_err": float(auroc(-mg, err)),   # 取负号，统一为「越大越易错」
            "within_class_auroc": wc,
            "bins": bins,
        }

    # ---------------- 判据 2b：类内条件化
    # 同 margin 桶内仍有强类别构成异质性：N3 的 dp 极大（噪声抹掉慢波）但错误率极低，
    # 会把「dp 越大越易错」的类内趋势整个压反（Simpson 悖论）。必须再按预测类别条件化。
    d = dp[res["primary"]].mean(0)
    res["per_class"] = class_table(pred0, d, mg, err, args.boot, np.random.RandomState(0))
    res["per_class_true"] = class_table(yte, d, mg, err, args.boot, np.random.RandomState(1))
    valid = [(v["auroc_dp"], v["n"]) for v in res["per_class"].values() if v.get("auroc_dp")]
    res["within_class_auroc_weighted"] = (
        float(sum(a * n for a, n in valid) / sum(n for _, n in valid)) if valid else None)

    # ---------------- 判据 3：同 margin 层内的转移方向
    # 用翻转事件最多的档（σ=0.20）估计转移比例，否则 σ=0.10 下事件太少、比例不稳
    kind_dir = res["dir_kind"]
    T = trans_bin[kind_dir]
    rowsum = T.sum(2, keepdims=True)
    Tn = T / np.maximum(rowsum, 1)
    res["transition_by_bin"] = Tn.tolist()
    Tg = T.sum(0).astype(float)
    Tg = Tg / np.maximum(Tg.sum(1, keepdims=True), 1)
    res["transition_matrix"] = Tg.tolist()
    for b in range(5):
        rec = {"bin": b, "n": int((bidx == b).sum())}
        # 对称的跨类转移率：两类之间来回的总次数 / 两类的总计数（不含自身）
        for name, (c, dd) in [("wn1", (0, 1)), ("n23", (2, 3))]:
            denom = rowsum[b, c, 0] + rowsum[b, dd, 0]
            num = T[b, c, dd] + T[b, dd, c]
            if denom >= 30:
                rec[name + "_cross"] = float(num / denom)
                rec[name + "_n"] = int(denom // R)
                rec[name + "_margin"] = float(
                    mg[(bidx == b) & np.isin(pred0, [c, dd])].mean())
        # 每类的「流出到哪」：取最大目的地
        for c in range(5):
            others = np.delete(Tn[b, c], c)
            if rowsum[b, c, 0] >= 30:
                dest = int(np.argmax(others))
                dest = dest + 1 if dest >= c else dest
                rec["out_%s" % LABEL_NAMES[c]] = [float(others.max()), LABEL_NAMES[dest]]
        res["direction"]["bin%d" % b] = rec

    # ---------------- 保存
    np.savez_compressed(
        os.path.join(args.out, "perturb_data.npz"),
        y=yte, pred0=pred0, err=err, margin=mg, bin_idx=bidx,
        seed_pred=seed_pred, seed_margin=seed_margin,
        **{"flip_" + k: flip[k] for k in KINDS},
        **{"dp_" + k: dp[k] for k in KINDS},
        **{"trans_" + k: trans_bin[k] for k in KINDS},
    )
    with open(os.path.join(args.out, "summary_perturb.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)

    # ---------------- 打印
    print("\n== 判据 1：与 margin 的共线性（|rho|>0.85 判负） ==")
    for k in KINDS:
        r = res["per_kind"][k]
        flag = "NEG" if abs(r["spearman_dp_margin"]) > 0.85 else "ok "
        print("  %-10s rho=%+.3f [%s]  AUROC(dp)=%.3f  AUROC(margin)=%.3f"
              % (k, r["spearman_dp_margin"], flag, r["auroc_dp_err"], r["auroc_margin_err"]))

    print("\n== 判据 2：桶内 AUROC（primary=%s） ==" % res["primary"])
    for b in res["per_kind"][res["primary"]]["bins"]:
        if b.get("reliable"):
            print("  bin%d n=%4d err=%3d  AUROC(dp)=%.3f  dp_std=%.4f"
                  % (b["bin"], b["n"], b["n_err"], b["auroc_dp"], b["dp_std"]))
        else:
            print("  bin%d n=%4d  不可靠" % (b["bin"], b["n"]))

    print("\n== 判据 2b：类内 AUROC（两种条件化口径，结论不同，必须都看） ==")
    for tag, key in (("按预测类", "per_class"), ("按真类  ", "per_class_true")):
        print(" [%s]" % tag)
        for k, v in res[key].items():
            if v.get("auroc_dp"):
                print("  %-4s n=%3d err=%.2f  A(dp)=%.3f  A(mg)=%.3f  diff=%+.3f "
                      "CI[%+.3f,%+.3f] P(diff>0)=%.2f"
                      % (k, v["n"], v["err_rate"], v["auroc_dp"], v["auroc_margin"],
                         v["auroc_dp"] - v["auroc_margin"], v["diff_ci"][0], v["diff_ci"][1],
                         v["p_diff_positive"]))
            else:
                print("  %-4s n=%3d  样本或错误数不足" % (k, v["n"]))
    print("  加权类内 AUROC（按预测类）= %.3f" % res["within_class_auroc_weighted"])

    print("\n== 判据 3：对称跨类转移率（%s，同 margin 层内） ==" % kind_dir)
    for b in range(5):
        r = res["direction"]["bin%d" % b]
        print("  bin%d  W<->N1=%.3f(n=%s)  N2<->N3=%.3f(n=%s)"
              % (b, r.get("wn1_cross", float("nan")), r.get("wn1_n", "-"),
                 r.get("n23_cross", float("nan")), r.get("n23_n", "-")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--model-dir", default="models/cnn")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    run(ap.parse_args())


if __name__ == "__main__":
    main()

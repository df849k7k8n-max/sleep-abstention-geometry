# -*- coding: utf-8 -*-
"""附录 C 的数值核对：
1) 欧氏 + 类均值：tau<0.5 <=> d_true<d_pred 是否逐样本成立（应为 0 例外）
2) 共享协方差马氏：同一恒等式是否在白化空间成立（Prop. 3）
3) 类内协方差各自（QDA 判别）：恒等式失效幅度
4) kNN 距离（非线性、分段）：失效幅度
5) 实际 CNN 的线性头：边界法向与类均值方向的夹角、偏移、与最近中心判决的一致率
"""
import json
import os

import numpy as np

ROOT = "results/loso/main"
NAMES = ["W", "N1", "N2", "N3", "REM"]
OUT = {}


def tau_of(dt, dp, L):
    return (dt ** 2 + L ** 2 - dp ** 2) / (2.0 * L ** 2)


def pair_dist(E, mu):
    """(n,5) 距离矩阵"""
    return np.linalg.norm(E[:, None, :] - mu[None, :, :], axis=2)


# ---------------------------------------------------------------- 1. 欧氏（LOSO）
folds = [f for f in sorted(os.listdir(ROOT)) if f.startswith("fold")]
E, Y, P, Dt, Dp, L = [], [], [], [], [], []
for fd in folds:
    d = np.load(os.path.join(ROOT, fd, "run_seed0.npz"), allow_pickle=True)
    e = d["test_emb"].astype(np.float64)
    y = d["test_y"].astype(int)
    pr = d["test_probs"].astype(np.float64)
    pr = pr / pr.sum(1, keepdims=True)
    pred = pr.argmax(1)
    mu = d["train_class_mean"].astype(np.float64)
    dist = pair_dist(e, mu)
    ar = np.arange(len(y))
    E.append(e); Y.append(y); P.append(pred)
    Dt.append(dist[ar, y]); Dp.append(dist[ar, pred])
    L.append(np.linalg.norm(mu[pred] - mu[y], axis=1))

E = np.concatenate(E); Y = np.concatenate(Y); P = np.concatenate(P)
Dt = np.concatenate(Dt); Dp = np.concatenate(Dp); L = np.concatenate(L)
err = P != Y
ok = L > 1e-9
tau = np.full(len(Y), np.nan)
tau[ok] = tau_of(Dt[ok], Dp[ok], L[ok])
fce = err & (Dt < Dp)

bad = int((err & ok & ((tau < 0.5) != (Dt < Dp))).sum())
OUT["euclid"] = dict(n=int(len(Y)), n_err=int(err.sum()), n_fce=int(fce.sum()),
                     n_violate=bad,
                     tau_fce_max=float(np.nanmax(tau[fce])),
                     tau_rce_min=float(np.nanmin(tau[err & ~fce])))
print("[1] 欧氏: n=%d err=%d fce=%d 违反=%d  (FCE max tau=%.6f, RCE min tau=%.6f)"
      % (len(Y), err.sum(), fce.sum(), bad, OUT["euclid"]["tau_fce_max"],
         OUT["euclid"]["tau_rce_min"]))

# ------------------------------------------------- 2. 共享协方差马氏（LOSO，逐折 Sigma）
Dt2, Dp2, LS = [], [], []
agree = []
for fd in folds:
    d = np.load(os.path.join(ROOT, fd, "run_seed0.npz"), allow_pickle=True)
    e = d["test_emb"].astype(np.float64)
    y = d["test_y"].astype(int)
    pr = d["test_probs"].astype(np.float64)
    pred = pr.argmax(1)
    mu = d["train_class_mean"].astype(np.float64)
    Si = d["train_class_cov_inv"].astype(np.float64)
    def maha(x, m):
        z = x - m
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", z, Si, z), 0.0))
    dt = maha(e, mu[y]); dp = maha(e, mu[pred])
    dm = np.sqrt(np.maximum(
        np.einsum("ij,jk,ik->i", mu[y] - mu[pred], Si, mu[y] - mu[pred]), 0.0))
    Dt2.append(dt); Dp2.append(dp); LS.append(dm)
    # 最近中心（欧氏）与 CNN 判决的一致率
    dist = pair_dist(e, mu)
    agree.append((dist.argmin(1) == pred))

Dt2 = np.concatenate(Dt2); Dp2 = np.concatenate(Dp2); LS = np.concatenate(LS)
agree = np.concatenate(agree)
t2 = tau_of(Dt2, Dp2, LS)
bad2 = int((err & (LS > 1e-9) & ((t2 < 0.5) != (Dt2 < Dp2))).sum())
# 马氏下的 FCE 集合与欧氏下的重合情况
fce_m = err & (Dt2 < Dp2)
inter = int((fce & fce_m).sum())
OUT["maha_shared"] = dict(n_violate=bad2, n_fce_maha=int(fce_m.sum()),
                          overlap_with_euclid=inter,
                          jaccard=float(inter / max(int((fce | fce_m).sum()), 1)),
                          agree_nearest_centroid=float(agree.mean()))
print("[2] 共享 Sigma 马氏: 违反=%d ; FCE 数=%d 与欧氏重合=%d (Jaccard %.3f) ; 最近中心与 CNN 一致率=%.3f"
      % (bad2, fce_m.sum(), inter, OUT["maha_shared"]["jaccard"], agree.mean()))

r = np.load("results/run_seed0.npz", allow_pickle=True)
Xtr = r["train_emb"].astype(np.float64); ytr = r["train_y"].astype(int)
Xte = r["test_emb"].astype(np.float64); yte = r["test_y"].astype(int)
pte = r["test_probs"].astype(np.float64); pte = pte / pte.sum(1, keepdims=True)
pred_te = pte.argmax(1)
mu = np.stack([Xtr[ytr == c].mean(0) for c in range(5)])
dist = pair_dist(Xte, mu)
ar = np.arange(len(yte))
dt = dist[ar, yte]; dp = dist[ar, pred_te]
Lg = np.linalg.norm(mu[pred_te] - mu[yte], axis=1)
tau_te = tau_of(dt, dp, Lg)
err_te = pred_te != yte
left = tau_te < 0.5

# 线性头复现检查
import torch
sd = torch.load("models/cnn/seed0.pt", map_location="cpu")
W = sd["fc.weight"].numpy().astype(np.float64)
b = sd["fc.bias"].numpy().astype(np.float64)
logit = Xte @ W.T + b
p_fc = np.exp(logit - logit.max(1, keepdims=True))
p_fc /= p_fc.sum(1, keepdims=True)
OUT["head_linear_maxdiff"] = float(np.abs(p_fc - pte).max())
print("[3] 线性头复现 test_probs: max|dp| = %.3e" % OUT["head_linear_maxdiff"])

# --------------------------------------------- 3a. 单划分：欧氏与共享 Sigma 马氏
bad_e_te = int(((dist[ar, yte] < dist[ar, pred_te]) != left).sum())
OUT["single_euclid"] = dict(n=int(len(yte)), n_err=int(err_te.sum()),
                            n_disagree=bad_e_te)

# 类内共享协方差（按类加权），白化后再算距离
Sg = np.zeros((Xtr.shape[1], Xtr.shape[1]))
for c in range(5):
    Z = Xtr[ytr == c] - mu[c]
    Sg += Z.T @ Z
Sg /= (len(Xtr) - 5)
Sg += 1e-6 * np.trace(Sg) / Xtr.shape[1] * np.eye(Xtr.shape[1])
Sg_inv = np.linalg.inv(Sg)

def maha_s(x, m):
    z = x - m
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", z, Sg_inv, z), 0.0))

dt_s = maha_s(Xte, mu[yte]); dp_s = maha_s(Xte, mu[pred_te])
L_s = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", mu[yte] - mu[pred_te], Sg_inv,
                                   mu[yte] - mu[pred_te]), 0.0))
tau_s = tau_of(dt_s, dp_s, L_s)
bad_s_te = int(((dt_s < dp_s) != (tau_s < 0.5)).sum())
OUT["single_maha"] = dict(n_disagree=bad_s_te, n_fce=int((err_te & (dt_s < dp_s)).sum()))

agree_te = float((dist.argmin(1) == pred_te).mean())
OUT["single_agree"] = agree_te
print("[3a] 单划分: 欧氏违反=%d ; 共享Sigma 违反=%d ; 最近中心与 CNN 一致率=%.3f"
      % (bad_e_te, bad_s_te, agree_te))


# QDA 判别（收缩协方差 + 行列式项 + 经验先验）
def class_cov(Xc, alpha=0.10):
    S = np.cov(Xc, rowvar=False)
    S = (1 - alpha) * S + alpha * np.diag(np.diag(S))
    return S + 1e-6 * np.eye(S.shape[0])

Sigs = [class_cov(Xtr[ytr == c]) for c in range(5)]
Sinv = [np.linalg.inv(S) for S in Sigs]
logdet = np.array([np.linalg.slogdet(S)[1] for S in Sigs])
logprior = np.log(np.array([(ytr == c).mean() for c in range(5)]))

Sinv_arr = np.stack(Sinv)          # (5, d, d)，便于按样本下标取

def qda_disc(x, c):
    """c 可为标量或下标数组；返回每个样本对类别 c 的判别值。"""
    c = np.asarray(c)
    z = x - mu[c]
    return (-0.5 * np.einsum("ij,ijk,ik->i", z, Sinv_arr[c], z)
            - 0.5 * logdet[c] + logprior[c])

g = qda_disc(Xte, yte) - qda_disc(Xte, pred_te)   # >0 表示更偏向预测类（即 FCE 侧）
bad_q = int(((g > 0) != left).sum())
bad_q_err = int((err_te & ((g > 0) != left)).sum())
OUT["qda"] = dict(n=len(yte), n_err=int(err_te.sum()), n_disagree=bad_q,
                  rate=float(bad_q / len(yte)),
                  n_disagree_on_err=bad_q_err,
                  rate_on_err=float(bad_q_err / max(int(err_te.sum()), 1)))
print("[4] QDA 判别 vs tau<0.5: 全样本不一致 %d/%d (%.1f%%) ; 错误内 %d/%d (%.1f%%)"
      % (bad_q, len(yte), 100 * bad_q / len(yte), bad_q_err, err_te.sum(),
         100 * bad_q_err / max(int(err_te.sum()), 1)))

# kNN：到每类第 k 近邻的距离（非线性、分段边界）
from sklearn.neighbors import NearestNeighbors
K = 25
idx = {c: np.where(ytr == c)[0] for c in range(5)}
dk = np.zeros((len(yte), 5))
for c in range(5):
    nn = NearestNeighbors(n_neighbors=K, algorithm="brute", metric="euclidean").fit(Xtr[idx[c]])
    dd, _ = nn.kneighbors(Xte)
    dk[:, c] = dd[:, -1]
dtk = dk[ar, yte]; dpk = dk[ar, pred_te]
g_k = dpk - dtk                                    # >0 表示预测类更近 => FCE 侧
bad_k = int(((g_k > 0) != left).sum())
bad_k_err = int((err_te & ((g_k > 0) != left)).sum())
OUT["knn"] = dict(k=K, n_disagree=bad_k, rate=float(bad_k / len(yte)),
                  n_disagree_on_err=bad_k_err,
                  rate_on_err=float(bad_k_err / max(int(err_te.sum()), 1)))
print("[5] kNN(k=%d) vs tau<0.5: 全样本不一致 %d/%d (%.1f%%) ; 错误内 %d/%d (%.1f%%)"
      % (K, bad_k, len(yte), 100 * bad_k / len(yte), bad_k_err, err_te.sum(),
         100 * bad_k_err / max(int(err_te.sum()), 1)))

# --------------------------------------------- 6. 线性头的锚点 vs 类均值（逐对）
pairs = []
for a in range(5):
    for c in range(a + 1, 5):
        n = W[c] - W[a]
        kap = b[a] - b[c]                       # 边界: n·x = kap
        D = mu[c] - mu[a]
        Lp = np.linalg.norm(D)
        cos = float(n @ D / (np.linalg.norm(n) * Lp))
        m = 0.5 * (mu[a] + mu[c])
        rel = float(abs(n @ m - kap) / (np.linalg.norm(n) * Lp / 2))
        pairs.append(dict(a=NAMES[a], b=NAMES[c], cos=cos, rel_offset=rel, L=float(Lp)))
pairs.sort(key=lambda r: -abs(r["cos"]))
OUT["pairs"] = pairs
print("[6] 线性头 vs 类均值中垂面（|cos| 降序）")
for r_ in pairs:
    print("    %-3s-%-3s  cos(n,dmu)=%+.3f  偏移=%.3f*L/2" % (r_["a"], r_["b"], r_["cos"], r_["rel_offset"]))
OUT["head_vs_centroid"] = dict(
    agree=float(agree.mean()),
    cos_med=float(np.median([abs(p["cos"]) for p in pairs])),
    cos_min=float(min(abs(p["cos"]) for p in pairs)),
    rel_med=float(np.median([p["rel_offset"] for p in pairs])),
)

os.makedirs("results", exist_ok=True)
json.dump(OUT, open("results/summary_paper_theory.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\nsaved results/summary_paper_theory.json")

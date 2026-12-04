# -*- coding: utf-8 -*-
"""Core recomputation for the sleep-staging uncertainty paper.

Everything here works from cached per-fold predictions (``cache/loso/main``,
``cache/hmc/main``): epoch-level class probabilities for five seeds, the
held-out embeddings, and the training-fold class centroids.  No raw EDF, no
training, no GPU.

The formulas are copied from the analysis scripts that produced the paper --
``src/loso_analyze.py`` (global metrics), ``src/within_bin_err.py`` (binned
AUROC on an all-sample denominator) and ``src/fce_rate_why.py`` (per-pair FCE
rates and the two-factor weighted regression) -- so that a fresh run can be
compared with the frozen reference number by number.

Only numpy is required.
"""
import json
import os

import numpy as np

N_CLASS = 5
NAMES = ["W", "N1", "N2", "N3", "REM"]


# ------------------------------------------------------------------ metrics
def auroc(score, label):
    """Rank-based AUROC with mid-ranks for ties (identical to src/analyze.py)."""
    score = np.asarray(score, float)
    label = np.asarray(label).astype(bool)
    if label.sum() == 0 or (~label).sum() == 0:
        return np.nan
    order = np.argsort(score)
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = label.sum()
    n0 = len(label) - n1
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def balanced_accuracy(y, pred):
    """Macro-averaged recall (identical to sklearn.metrics.balanced_accuracy_score)."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def switch_rate(lab, k=3):
    """Fraction of +-k neighbours whose label differs from this frame's."""
    n = len(lab)
    out = np.full(n, np.nan)
    if n < 2:
        return out
    lab = np.asarray(lab)
    for i in range(n):
        lo, hi = max(0, i - k), min(n, i + k + 1)
        nb = np.concatenate([lab[lo:i], lab[i + 1:hi]])
        if len(nb):
            out[i] = float(np.mean(nb != lab[i]))
    return out


# ------------------------------------------------------------------- loader
def load_folds(root, seeds=None):
    """Stitch the held-out folds into one row per epoch.

    Returns P (n, n_seed, 5), emb, y, subj, fold, pred, margin, u, err, sw.
    Mirrors load_loso() in src/loso_analyze.py, including the subject ordering
    and the float32 arithmetic, so that predictions and margins are identical.
    """
    mpath = os.path.join(root, "meta.json")
    if os.path.exists(mpath):
        meta = json.load(open(mpath, encoding="utf-8"))
        seeds = seeds or meta["seeds"]
    else:
        if not seeds:
            raise SystemExit("meta.json not found; pass --seeds")
        meta = dict(seeds=list(seeds))
    folds = sorted(d for d in os.listdir(root)
                   if d.startswith("fold") and os.path.isdir(os.path.join(root, d)))

    sizes = {}
    for fd in folds:
        p = os.path.join(root, fd, "run_seed%d.npz" % seeds[0])
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        for s in np.unique(d["test_subj"]):
            sizes[str(s)] = int((d["test_subj"] == s).sum())
    subs = sorted(sizes)
    off = {s: int(v) for s, v in zip(subs, np.cumsum([0] + [sizes[s] for s in subs]))}
    n_all = int(sum(sizes.values()))

    P = np.zeros((n_all, len(seeds), N_CLASS), np.float32)
    E = np.zeros((n_all, 0), np.float32)
    Y = np.zeros(n_all, np.int64)
    SUB = np.empty(n_all, object)
    FOLD = np.zeros(n_all, np.int64)
    FCE = np.zeros(n_all, bool)
    filled = np.zeros(n_all, bool)

    for fd in folds:
        k = int(fd[4:])
        ps = [os.path.join(root, fd, "run_seed%d.npz" % s) for s in seeds]
        if not all(os.path.exists(p) for p in ps):
            print("[warn] %s incomplete, skipped" % fd)
            continue
        ds = [np.load(p, allow_pickle=True) for p in ps]
        s_arr = np.array([str(v) for v in ds[0]["test_subj"]])
        y = ds[0]["test_y"]
        emb = ds[0]["test_emb"]
        if E.shape[1] == 0:
            E = np.zeros((n_all, emb.shape[1]), np.float32)
        pbar = np.mean([d["test_probs"] for d in ds], 0)
        pred = pbar.argmax(1)
        for s in np.unique(s_arr):
            m = s_arr == s
            sl = slice(off[s], off[s] + int(m.sum()))
            P[sl] = np.stack([d["test_probs"][m] for d in ds], axis=1)
            E[sl] = emb[m]
            Y[sl] = y[m]
            SUB[sl] = s
            FOLD[sl] = k
            filled[sl] = True
        # FCE: centroids are built from correctly classified training frames only
        mu = ds[0]["train_class_mean"]
        cnt = ds[0]["train_class_n"]
        cls = np.where(cnt >= 20)[0]
        if len(cls) >= 2:
            D = np.linalg.norm(emb[:, None, :] - mu[cls][None, :, :], axis=2)
            col = {c: j for j, c in enumerate(cls)}
            ok_t = np.isin(y, cls)
            ok_p = np.isin(pred, cls)
            keep = ok_t & ok_p
            it = np.array([col.get(int(c), -1) for c in y])
            ip = np.array([col.get(int(c), -1) for c in pred])
            dt = np.where(it >= 0, D[np.arange(len(y)), np.maximum(it, 0)], np.nan)
            dp = np.where(ip >= 0, D[np.arange(len(y)), np.maximum(ip, 0)], np.nan)
            e = pred != y
            fce = keep & e & (dt < dp)
            for s in np.unique(s_arr):
                m = s_arr == s
                sl = slice(off[s], off[s] + int(m.sum()))
                FCE[sl] = fce[m]

    keep = filled
    P, E, Y, SUB, FOLD, FCE = P[keep], E[keep], Y[keep], SUB[keep], FOLD[keep], FCE[keep]

    pbar = P.mean(1)
    pred = pbar.argmax(1)
    srt = np.sort(pbar, axis=1)
    margin = (srt[:, -1] - srt[:, -2]).astype(np.float32)
    u = P[np.arange(len(Y))[:, None], np.arange(len(seeds))[None, :], pred[:, None]].std(1)
    err = pred != Y

    sw = np.full(len(Y), np.nan)
    for s in np.unique(SUB):
        m = SUB == s
        sw[m] = switch_rate(pred[m], 3)

    return dict(P=P, emb=E, y=Y, subj=SUB, fold=FOLD, pred=pred, margin=margin,
                u=u.astype(np.float32), err=err, sw=sw, fce=FCE, seeds=list(seeds))


# ------------------------------------------------------------------- blocks
def block_global(D):
    """Table 2 of the paper: discrimination of the error label."""
    return {
        "n": int(len(D["y"])),
        "n_subjects": int(len(np.unique(D["subj"]))),
        "n_errors": int(D["err"].sum()),
        "n_fce": int(D["fce"].sum()),
        "n_rce": int(D["err"].sum() - D["fce"].sum()),
        "acc": float((D["pred"] == D["y"]).mean()),
        "ba": balanced_accuracy(D["y"], D["pred"]),
        "auroc_margin": auroc(-D["margin"], D["err"]),
        "auroc_u": auroc(D["u"], D["err"]),
        "auroc_sw": auroc(D["sw"], D["err"]),
    }


def block_per_subject(D):
    """Section 4.1 and Table 4: how often U beats margin subject by subject."""
    per = []
    for s in np.unique(D["subj"]):
        m = D["subj"] == s
        if D["err"][m].sum() < 10:
            continue
        per.append(dict(subj=str(s),
                        acc=float((D["pred"][m] == D["y"][m]).mean()),
                        a_margin=auroc(-D["margin"][m], D["err"][m]),
                        a_u=auroc(D["u"][m], D["err"][m]),
                        a_sw=auroc(D["sw"][m], D["err"][m])))
    du = [r["a_u"] - r["a_margin"] for r in per]
    return {"n": len(per),
            "n_u_beats_margin": int(sum(v > 0 for v in du)),
            "median_delta_u_minus_margin": float(np.median(du)),
            "median_a_margin": float(np.median([r["a_margin"] for r in per])),
            "median_a_u": float(np.median([r["a_u"] for r in per])),
            "n_subjects_below_chance_u": int(sum(r["a_u"] < 0.5 for r in per))}


def block_within_bin(D):
    """Section 4.5: AUROC(U, err) inside margin quintiles, all-sample denominator."""
    m, u, err = D["margin"], D["u"], D["err"]
    keep = ~np.isnan(m) & ~np.isnan(u)
    m, u, err = m[keep], u[keep], err[keep]
    q = np.quantile(m, np.linspace(0, 1, 6))
    q[0], q[-1] = -np.inf, np.inf
    rows, wsum, asum = [], 0.0, 0.0
    for i in range(5):
        b = (m >= q[i]) & (m < q[i + 1])
        n1, n0 = int((b & err).sum()), int((b & ~err).sum())
        a = auroc(u[b], err[b]) if (n1 > 0 and n0 > 0) else float("nan")
        rows.append(dict(bin=i + 1, n=int(b.sum()), n_err=n1,
                         auroc=None if np.isnan(a) else round(a, 6),
                         std_u=float(np.std(u[b]))))
        if not np.isnan(a):
            w = n1 * n0
            asum += a * w
            wsum += w
    return {"weighted_auroc": float(asum / wsum), "bins": rows}


def identity_check(root, seeds=None):
    """FCE <=> tau < 0.5 on every error, using each fold's own centroids."""
    meta_path = os.path.join(root, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    seeds = seeds or meta.get("seeds", [0, 1, 2, 3, 4])
    folds = sorted(d for d in os.listdir(root)
                   if d.startswith("fold") and os.path.isdir(os.path.join(root, d)))
    n = n_fce = viol = ties = 0
    tau_min = np.inf
    tau_max = -np.inf
    for fd in folds:
        ps = [os.path.join(root, fd, "run_seed%d.npz" % s) for s in seeds]
        if not all(os.path.exists(p) for p in ps):
            continue
        ds = [np.load(p, allow_pickle=True) for p in ps]
        y = ds[0]["test_y"]
        pred = np.mean([d["test_probs"] for d in ds], 0).argmax(1)
        mu = ds[0]["train_class_mean"]
        emb = ds[0]["test_emb"]
        Dm = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        Dx = np.linalg.norm(emb[:, None, :] - mu[None, :, :], axis=2)
        dt = Dx[np.arange(len(y)), y].astype(float)
        dp = Dx[np.arange(len(y)), pred].astype(float)
        L = Dm[y, pred].astype(float)
        err = pred != y
        tau = (dt ** 2 + L ** 2 - dp ** 2) / (2.0 * np.maximum(L, 1e-12) ** 2)
        fce = dt < dp
        ties += int(np.sum(err & (dt == dp)))
        e = err & (L > 0)
        n += int(e.sum())
        n_fce += int((e & fce).sum())
        viol += int(np.sum(e & (fce != (tau < 0.5))))
        if e.any():
            tau_min = float(min(tau_min, tau[e].min()))
            tau_max = float(max(tau_max, tau[e].max()))
    return {"n_checked": n, "n_fce": n_fce, "n_violations": viol,
            "n_exact_ties": ties,
            "tau_min": tau_min, "tau_max": tau_max}


def block_pairs(root, seeds=None, min_n=10):
    """Section 5.4/5.5 and Table S14: per-pair FCE rates and the two-factor fit."""
    meta_path = os.path.join(root, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    seeds = seeds or meta.get("seeds", [0, 1, 2, 3, 4])
    folds = sorted(d for d in os.listdir(root)
                   if d.startswith("fold") and os.path.isdir(os.path.join(root, d)))
    Y, PRED, DT, DP, L, SCALE = [], [], [], [], [], []
    for fd in folds:
        ps = [os.path.join(root, fd, "run_seed%d.npz" % s) for s in seeds]
        if not all(os.path.exists(p) for p in ps):
            continue
        ds = [np.load(p, allow_pickle=True) for p in ps]
        d0 = ds[0]
        y = d0["test_y"]
        pred = np.mean([d["test_probs"] for d in ds], 0).argmax(1)
        mu = d0["train_class_mean"].astype(np.float32)
        emb = d0["test_emb"]
        Dm = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        Dx = np.linalg.norm(emb[:, None, :] - mu[None, :, :], axis=2)
        iu = np.triu_indices(N_CLASS, 1)
        scale = float(Dm[iu].mean())
        Y.append(y)
        PRED.append(pred)
        DT.append(Dx[np.arange(len(y)), y])
        DP.append(Dx[np.arange(len(y)), pred])
        L.append(Dm[y, pred])
        SCALE.append(np.full(len(y), scale))
    y = np.concatenate(Y)
    pred = np.concatenate(PRED)
    dt = np.concatenate(DT)
    dp = np.concatenate(DP)
    L = np.concatenate(L)
    scale = np.concatenate(SCALE)
    err = pred != y
    fce = err & (dt < dp)
    Ln = L / scale

    rows = []
    for a in range(N_CLASS):
        for b in range(N_CLASS):
            if a == b:
                continue
            m = err & (y == a) & (pred == b)
            n = int(m.sum())
            if n < min_n:
                continue
            rows.append(dict(name="%s->%s" % (NAMES[a], NAMES[b]),
                             true=a, pred=b, n=n,
                             n_fce=int((m & fce).sum()),
                             fce_rate=float((m & fce).sum() / n),
                             L=float(np.median(Ln[m]))))
    rows.sort(key=lambda r: -r["fce_rate"])

    # two-factor weighted least squares: target-class dummies + 1/L
    tgt_ids = sorted({r["pred"] for r in rows})
    idmap = {t: i for i, t in enumerate(tgt_ids)}
    obs = np.array([r["fce_rate"] for r in rows], float)
    wts = np.array([r["n"] for r in rows], float)
    Dm_ = np.zeros((len(rows), len(tgt_ids)))
    for i, r in enumerate(rows):
        Dm_[i, idmap[r["pred"]]] = 1.0

    def wls(X, t, w):
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], t * sw, rcond=None)
        fit = X @ beta
        ss_tot = (w * (t - np.average(t, weights=w)) ** 2).sum()
        ss_res = (w * (t - fit) ** 2).sum()
        n_, p_ = X.shape
        r2 = 1 - ss_res / max(ss_tot, 1e-12)
        adj = 1 - (1 - r2) * (n_ - 1) / max(n_ - p_, 1)
        return float(r2), float(adj), beta

    r2_1, adj1, _ = wls(Dm_, obs, wts)
    X2 = np.column_stack([Dm_, 1.0 / np.array([r["L"] for r in rows])])
    r2_2, adj2, b2 = wls(X2, obs, wts)

    return {"n_pairs": len(rows),
            "r2_target_only": r2_1, "adj_r2_target_only": adj1,
            "r2_target_plus_invL": r2_2, "adj_r2_target_plus_invL": adj2,
            "beta_invL": float(b2[-1]),
            "rate_min": float(min(r["fce_rate"] for r in rows)),
            "rate_max": float(max(r["fce_rate"] for r in rows)),
            "rows": rows}


# --------------------------------------------------------------------- all
def compute(root, seeds=None, with_pairs=True):
    D = load_folds(root, seeds)
    out = {
        "global": block_global(D),
        "per_subject": block_per_subject(D),
        "within_bin": block_within_bin(D),
    }
    if with_pairs:
        out["pairs"] = block_pairs(root, seeds)
        out["identity"] = identity_check(root, seeds)
    return out

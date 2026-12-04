"""Linear probe on frozen LaBraM features, with the same uncertainty
bookkeeping used for the CNN (margin, ensemble std, AUROC, margin bins).

Why bootstrap heads rather than "seeds"
--------------------------------------
The CNN experiment defined U as the cross-seed std of the predicted
probability.  A frozen encoder has no seed-to-seed variation, so the
closest analogue is an ensemble of linear heads fitted on bootstrap
resamples of the training set: same feature space, same head family,
variation only in which training frames the head saw.  That is what
"ensemble std" means for a linear probe, and it is reported as such --
it is *not* the same object as the CNN's seed std.

Everything else (margin = p_top1 - p_top2, AUROC(U), AUROC(-margin),
AUROC(both), Spearman, quintile bins with in-bin U dispersion) is
identical to analyze.py so the two feature spaces are comparable.
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import (auroc, boot_indices, ensemble, load_runs, logreg_auroc,  # noqa: E402
                     spearman)

LABEL_NAMES = ["W", "N1", "N2", "N3", "REM"]


def load_split(res_dir):
    s = json.load(open(os.path.join(res_dir, "split.json"), encoding="utf-8"))
    return s["subjects_train"], s["subjects_val"], s["subjects_test"]


def pick_C(Xtr, ytr, Xva, yva, grid):
    best, rows = None, []
    for C in grid:
        clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        ba = balanced_acc(yva, clf.predict(Xva))
        rows.append(dict(C=C, val_ba=float(ba)))
        if best is None or ba > best[1]:
            best = (C, ba)
    return best[0], rows


def balanced_acc(y, p):
    rec = []
    for c in np.unique(y):
        m = y == c
        if m.sum():
            rec.append(float((p[m] == c).mean()))
    return float(np.mean(rec))


def stratified_bootstrap(y, rng):
    idx = []
    for c in np.unique(y):
        pool = np.where(y == c)[0]
        idx.append(rng.choice(pool, size=len(pool), replace=True))
    return np.concatenate(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--feats", default="results/labram_feats.npz")
    ap.add_argument("--n-heads", type=int, default=5)
    ap.add_argument("--grid", default="0.001,0.003,0.01,0.03,0.1,0.3,1.0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    d = np.load(args.feats, allow_pickle=True)
    F, y = d["feat"].astype(np.float64), d["y"].astype(int)
    subj = np.array([str(s) for s in d["subj"]])
    s_tr, s_va, s_te = load_split(args.res)
    m_tr, m_va, m_te = (np.isin(subj, s_tr), np.isin(subj, s_va), np.isin(subj, s_te))
    print("[probe] n train/val/test = %d/%d/%d" % (m_tr.sum(), m_va.sum(), m_te.sum()))

    sc = StandardScaler().fit(F[m_tr])
    Xtr, Xva, Xte = sc.transform(F[m_tr]), sc.transform(F[m_va]), sc.transform(F[m_te])
    ytr, yva, yte = y[m_tr], y[m_va], y[m_te]
    ste = subj[m_te]

    grid = [float(v) for v in args.grid.split(",")]
    C, grid_rows = pick_C(Xtr, ytr, Xva, yva, grid)
    print("[probe] C=%.4g (val BA %.3f)" % (C, max(r["val_ba"] for r in grid_rows)))

    # 5 bootstrap heads -> ensemble mean / std
    rng = np.random.RandomState(args.seed)
    probs = []
    for h in range(args.n_heads):
        ii = stratified_bootstrap(ytr, rng)
        clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced")
        clf.fit(Xtr[ii], ytr[ii])
        probs.append(clf.predict_proba(Xte))
        if h == 0:
            main_clf = clf
    P = np.stack(probs)                       # (H, n, 5)
    p_mean = P.mean(0)
    pred = p_mean.argmax(1)
    rows = np.arange(len(yte))
    u_ens = P[:, rows, pred].std(0)           # cross-head std of predicted-class prob
    sp = np.sort(p_mean, 1)
    margin = sp[:, -1] - sp[:, -2]
    err = (pred != yte).astype(int)

    acc = float((pred == yte).mean())
    ba = balanced_acc(yte, pred)
    main_pred = main_clf.predict(Xte)
    print("[probe] test acc=%.3f  BA=%.3f   (single head acc=%.3f BA=%.3f)"
          % (acc, ba, float((main_pred == yte).mean()), balanced_acc(yte, main_pred)))
    print("[probe] U: mean=%.4f sd=%.4f  quantiles=%s"
          % (u_ens.mean(), u_ens.std(), np.round(np.percentile(u_ens, [5, 50, 95]), 4).tolist()))

    a_u = float(auroc(u_ens, err))
    a_m = float(auroc(-margin, err))
    a_both = float(logreg_auroc(np.column_stack([margin, u_ens]), err))
    rho_u_m = float(spearman(u_ens, margin))

    # subject-cluster bootstrap: the test set is only two subjects, so the
    # frame-level CI would be far too narrow to be honest.
    rng2 = np.random.RandomState(args.seed + 1)
    d_u, d_gain = [], []
    for k in range(400):
        ii = boot_indices(ste, rng2)
        e2 = err[ii]
        if not (0 < e2.sum() < len(ii)):
            continue
        d_u.append(float(auroc(u_ens[ii], e2) - auroc(-margin[ii], e2)))
        if k < 200:
            d_gain.append(float(logreg_auroc(np.column_stack([margin[ii], u_ens[ii]]), e2)
                                - auroc(-margin[ii], e2)))
    ci_u = ([float(np.percentile(d_u, 2.5)), float(np.percentile(d_u, 97.5))]
            if d_u else [None, None])
    ci_g = ([float(np.percentile(d_gain, 2.5)), float(np.percentile(d_gain, 97.5))]
            if d_gain else [None, None])
    print("[probe] AUROC  U=%.3f  margin=%.3f  both=%.3f  (U-margin %+.3f, CI [%.3f, %.3f])"
          % (a_u, a_m, a_both, a_u - a_m, ci_u[0], ci_u[1]))
    print("[probe] gain over margin = %+.4f  CI [%+.4f, %+.4f]"
          % (a_both - a_m, ci_g[0], ci_g[1]))
    print("[probe] Spearman(U,margin)=%+.3f  (U,err)=%+.3f  (margin,err)=%+.3f"
          % (rho_u_m, spearman(u_ens, err), spearman(margin, err)))

    # same quantile bins as the CNN analysis
    qs = np.quantile(margin, [0, .2, .4, .6, .8, 1.0])
    edges = np.unique(np.round(qs, 4))
    bidx = np.clip(np.digitize(margin, edges[1:-1]), 0, len(edges) - 2)
    bins = []
    for b in range(len(edges) - 1):
        m = bidx == b
        rec = dict(bin=b, lo=float(edges[b]), hi=float(edges[b + 1]), n=int(m.sum()),
                   n_err=int(err[m].sum()), err_rate=float(err[m].mean()))
        rec["reliable"] = bool(m.sum() >= 30 and 15 <= err[m].sum() < m.sum() - 15)
        if rec["reliable"]:
            rec["auroc_u"] = float(auroc(u_ens[m], err[m]))
            rec["auroc_margin"] = float(auroc(-margin[m], err[m]))
        rec["u_std"] = float(u_ens[m].std())
        rec["margin_std"] = float(margin[m].std())
        bins.append(rec)
        print("  bin %.2f-%.2f n=%4d err=%.3f  U=%s marg=%s  u_std=%.5f"
              % (rec["lo"], rec["hi"], rec["n"], rec["err_rate"],
                 "%.3f" % rec["auroc_u"] if rec["reliable"] else "  -  ",
                 "%.3f" % rec["auroc_margin"] if rec["reliable"] else "  -  ",
                 rec["u_std"]))

    # per-class recall, to see whether W/N1 is the weak spot
    per_class = {}
    for c in range(5):
        m = yte == c
        if m.sum():
            per_class[LABEL_NAMES[c]] = dict(n=int(m.sum()),
                                             recall=float((pred[m] == c).mean()))

    cnn = ensemble(load_runs(args.res))
    cnn_ref = dict(test_acc=float((cnn["pred"] == cnn["y"]).mean()),
                   test_ba=balanced_acc(cnn["y"], cnn["pred"]),
                   auroc_u=float(auroc(cnn["u_ens"], (cnn["pred"] != cnn["y"]).astype(int))),
                   auroc_margin=float(auroc(-cnn["margin"], (cnn["pred"] != cnn["y"]).astype(int))))

    summary = dict(
        cnn_reference=cnn_ref,
        features=dict(file=os.path.basename(args.feats),
                      chan_name=str(d["chan_name"]) if "chan_name" in d.files else None,
                      dim=int(F.shape[1]), encoder="LaBraM (braindecode/labram-pretrained, 5.82M)",
                      fusion="mean of two 15 s half-window embeddings",
                      n_times=int(d["n_times"])),
        probe=dict(C=C, grid=grid_rows, n_heads=args.n_heads,
                   test_acc=acc, test_ba=ba,
                   single_head_acc=float((main_pred == yte).mean()),
                   single_head_ba=balanced_acc(yte, main_pred)),
        uncertainty=dict(u_mean=float(u_ens.mean()), u_sd=float(u_ens.std()),
                         u_q05=float(np.percentile(u_ens, 5)),
                         u_q50=float(np.percentile(u_ens, 50)),
                         u_q95=float(np.percentile(u_ens, 95)),
                         auroc_u=a_u, auroc_margin=a_m, auroc_both=a_both,
                         delta_u_minus_margin=a_u - a_m,
                         delta_ci95=ci_u, gain_over_margin=a_both - a_m,
                         gain_ci95=ci_g,
                         spearman_u_margin=rho_u_m,
                         spearman_u_err=float(spearman(u_ens, err)),
                         spearman_margin_err=float(spearman(margin, err)),
                         n_test=int(len(yte)), n_err=int(err.sum())),
        bins=bins, per_class=per_class,
        note=("U = cross-head std of the predicted-class probability over "
              "%d bootstrap linear heads. A frozen encoder has no seed noise, "
              "so this is the linear-probe analogue of the CNN's seed std, "
              "not the same quantity." % args.n_heads),
    )
    out = os.path.join(args.res, "summary_labram%s.json" % args.tag)
    json.dump(summary, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    np.savez(os.path.join(args.res, "labram_preds%s.npz" % args.tag), p_mean=p_mean, pred=pred,
             y=yte, subj=ste, margin=margin, u_ens=u_ens, err=err, probs=P)
    print("[probe] wrote %s" % out)


if __name__ == "__main__":
    main()

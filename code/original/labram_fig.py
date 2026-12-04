"""Side-by-side comparison: CNN (from scratch) vs frozen LaBraM + linear probe.

Answers one question only: in a much larger pretrained feature space, does
the ensemble-std uncertainty proxy overtake the margin?  Panels:
  (a) AUROC(U), AUROC(margin), AUROC(both) for the three spaces, with the
      pairwise gain printed as a delta rather than eyeballed.
  (b) within-margin-bin AUROC for U and margin in each space -- if the
      ordering is a global-collinearity artefact, the bins should agree.
  (c) U vs margin scatter for LaBraM(FPZ), coloured by error, to show how
      much of U is already contained in the margin.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import auroc, ensemble, load_runs  # noqa: E402

RES = "results"


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def main():
    cnn = load("summary.json")["h1"]
    lf = load("summary_labram.json")
    lc = load("summary_labram_cz.json")

    spaces = [
        ("CNN from scratch", cnn["global_auroc_u"], cnn["global_auroc_margin"],
         cnn["global_auroc_both"], cnn.get("delta_ci95"), "#4C72B0"),
        ("LaBraM + linear probe (FPZ)", lf["uncertainty"]["auroc_u"],
         lf["uncertainty"]["auroc_margin"], lf["uncertainty"]["auroc_both"],
         lf["uncertainty"].get("delta_ci95"), "#C44E52"),
        ("LaBraM + linear probe (CZ)", lc["uncertainty"]["auroc_u"],
         lc["uncertainty"]["auroc_margin"], lc["uncertainty"]["auroc_both"],
         lc["uncertainty"].get("delta_ci95"), "#55A868"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.35))

    # ---------------------------------------------------------------- (a)
    ax = axes[0]
    x = np.arange(len(spaces))
    w = 0.26
    cols = ["#8C8C8C", "#333333", "#B08A2E"]
    for j, (lab, key) in enumerate([("U (ensemble std)", 1), ("margin", 2), ("U + margin", 3)]):
        vals = [s[key] for s in spaces]
        bars = ax.bar(x + (j - 1) * w, vals, w, label=lab, color=cols[j])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, "%.3f" % v,
                    ha="center", fontsize=6.5)
    ax.axhline(0.5, ls=":", c="gray", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["CNN from scratch\nΔ(U−margin)=%+.3f" % (spaces[0][1] - spaces[0][2]),
                        "LaBraM FPZ\nΔ=%+.3f" % (spaces[1][1] - spaces[1][2]),
                        "LaBraM CZ\nΔ=%+.3f" % (spaces[2][1] - spaces[2][2])],
                       fontsize=7)
    ax.set_ylim(0.45, 0.95)
    ax.set_ylabel("AUROC(signal ; error) on test")
    ax.set_title("(a) U never overtakes margin in any feature space")
    ax.legend(frameon=False, fontsize=6.6, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, 1.005), columnspacing=1.0, handlelength=1.2)

    # ---------------------------------------------------------------- (b)
    ax = axes[1]
    # CNN bins stored only AUROC(U); recompute the margin curve from the
    # saved predictions so both spaces are on exactly the same footing.
    d = ensemble(load_runs(RES))
    cy, cp, cm = d["y"], d["pred"], d["margin"]
    cerr = (cp != cy).astype(int)
    cedges = np.array(cnn["edges"])
    cidx = np.clip(np.digitize(cm, cedges[1:-1]), 0, len(cedges) - 2)
    cnn_m, cnn_u = [], []
    for b in range(len(cedges) - 1):
        m = cidx == b
        ok = m.sum() >= 30 and 15 <= cerr[m].sum() < m.sum() - 15
        cnn_m.append(float(auroc(-cm[m], cerr[m])) if ok else np.nan)
        cnn_u.append(float(auroc(d["u_ens"][m], cerr[m])) if ok else np.nan)

    xs = [0.5 * (b["lo"] + b["hi"]) for b in cnn["bins"]]
    ax.plot(xs, cnn_u, "--", color="#4C72B0",
            lw=1.6, marker="o", ms=3, label="CNN — U")
    ax.plot(xs, cnn_m, "--", color="#4C72B0", lw=1.1, marker="s", ms=3,
            alpha=0.55, label="CNN — margin")
    xs2 = [0.5 * (b["lo"] + b["hi"]) for b in lf["bins"]]
    ax.plot(xs2, [b.get("auroc_u", np.nan) for b in lf["bins"]], "-", color="#C44E52",
            lw=1.6, marker="o", ms=3, label="LaBraM — U")
    ax.plot(xs2, [b.get("auroc_margin", np.nan) for b in lf["bins"]], "-",
            color="#C44E52", lw=1.1, marker="s", ms=3, alpha=0.55,
            label="LaBraM — margin")
    ax.axhline(0.5, ls=":", c="gray", lw=0.9)
    ax.set_xlabel("margin (bin centre)")
    ax.set_ylabel("AUROC within bin")
    ax.set_title("(b) the ordering also holds inside margin bins")
    ax.legend(frameon=False, fontsize=6.2, loc="upper left", ncol=1)
    ax.set_ylim(0.30, 1.00)

    # ---------------------------------------------------------------- (c)
    ax = axes[2]
    d = np.load(os.path.join(RES, "labram_preds.npz"), allow_pickle=True)
    u, m, e = d["u_ens"], d["margin"], d["err"].astype(bool)
    ax.scatter(m[~e], u[~e], s=3, c="#B0B0B0", alpha=0.5, label="correct")
    ax.scatter(m[e], u[e], s=4, c="#C44E52", alpha=0.8, label="error")
    ax.set_xlabel("margin")
    ax.set_ylabel("U (cross-head std)")
    ax.set_title("(c) LaBraM(FPZ): U mirrors margin")
    ax.legend(frameon=False, fontsize=7, loc="upper right", markerscale=2.5)
    rho = lf["uncertainty"]["spearman_u_margin"]
    ax.text(0.30, 0.96, "Spearman ρ = %+.3f" % rho, transform=ax.transAxes,
            fontsize=7.5, va="top", color="#333")

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.21)
    out = os.path.join(RES, "fig6_labram.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

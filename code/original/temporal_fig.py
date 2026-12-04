"""fig13：时序冲突（局部切换率）作为独立于 margin 的第二信息源。"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RES = "results"
NAMES = ["W", "N1", "N2", "N3", "REM"]
C_T, C_A, C_R, C_G, C_P = "#c0392b", "#2c6fbb", "#95a5a6", "#1e8449", "#8e44ad"

plt.rcParams.update({
    "font.size": 7, "axes.linewidth": 0.7, "axes.edgecolor": "0.3",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "axes.labelsize": 7.0, "axes.titlesize": 7.4,
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "DejaVu Sans", "axes.unicode_minus": False,
})


def cap(a, s):
    a.set_title(s, loc="left", fontsize=7.2, pad=4, color="0.12")


S = json.load(open(os.path.join(RES, "summary_temporal.json"), encoding="utf-8"))
TR, TE = S["train"], S["test"]
D = np.load(os.path.join(RES, "temporal_data.npz"), allow_pickle=True)

fig = plt.figure(figsize=(7.4, 5.0))
gs = fig.add_gridspec(2, 3, hspace=0.58, wspace=0.34,
                      left=0.075, right=0.985, top=0.93, bottom=0.11)

# ---------------- (a) sw 的类构成：它就是「被判成 W/N1」的代理
a = fig.add_subplot(gs[0, 0])
sw_tr, pred_tr, y_tr = D["train_sw"], D["train_pred"], D["train_y"]
order = [0, 1, 2, 3, 4]
data = [sw_tr[pred_tr == c] for c in order]
bp = a.boxplot(data, widths=0.62, patch_artist=True, showfliers=False,
               medianprops=dict(color="w", lw=1.1),
               whiskerprops=dict(color="0.45", lw=0.7),
               capprops=dict(color="0.45", lw=0.7),
               boxprops=dict(lw=0.5, edgecolor="0.35"))
for i, c in enumerate([C_T, C_T, C_A, C_A, C_P]):
    bp["boxes"][i].set_facecolor(c)
    bp["boxes"][i].set_alpha(0.72)
for i in range(5):
    a.text(i + 1, 1.07, "n=%d" % len(data[i]), ha="center", fontsize=5.5, color="0.35")
for i in range(5):
    a.text(i + 1, 0.5, "err %.2f" % TR["sw_by_pred"][NAMES[i]]["err"], ha="center",
           fontsize=5.5, color="0.25")
a.set_xticklabels(NAMES, fontsize=6.3)
a.set_ylim(-0.05, 1.18)
a.set_yticks([0, 0.33, 0.67, 1.0])
a.set_xlabel("predicted stage (train, n=%d)" % len(sw_tr), fontsize=6.6)
a.set_ylabel("switch rate $s_3$ (±3 frames)", fontsize=6.6)
cap(a, "(a) Raw $s_3$ tracks W/N1, not error")

# ---------------- (b) FCE 率 = margin × sw 的二维面
a = fig.add_subplot(gs[0, 1])
G = np.full((5, 5), np.nan)
for r in TR["grid"]:
    G[r["mb"], r["sb"]] = r["fce_rate"]
cols = plt.cm.YlOrRd(np.linspace(0.22, 0.92, 5))
for i in range(5):
    x = [j for j in range(5) if not np.isnan(G[i, j])]
    yv = [G[i, j] for j in x]
    a.plot(x, yv, "-o", color=cols[i], ms=2.6, lw=1.2,
           label="margin Q%d" % (i + 1))
a.set_xticks(range(5))
a.set_xticklabels(["1\n(low)", "2", "3", "4", "5\n(high)"], fontsize=6.0)
a.set_xlabel("$s_3$ quintile (among errors)", fontsize=6.6)
a.set_ylabel("P(FCE | error)", fontsize=6.6)
a.set_ylim(0, 0.58)
a.legend(fontsize=5.0, frameon=False, ncol=2, loc="upper left",
         handletextpad=0.3, columnspacing=0.6, labelspacing=0.18)
a.text(0.97, 0.03, "every row rises → additive", transform=a.transAxes,
       ha="right", fontsize=5.6, color="0.35")
cap(a, "(b) Both axes carry information (train)")

# ---------------- (c) margin 分层前后的 AUROC(sw, FCE)
a = fig.add_subplot(gs[0, 2])
groups = ["un-\nstratified", "margin-\nstratified", "class×\nmargin"]
xs = np.arange(3)
for tag, col, off in (("train", C_T, -0.19), ("test", C_A, 0.19)):
    d = TR if tag == "train" else TE
    vals = [d["global"]["a_sw_fce"], d["margin_strat"]["auroc"], d["cell_match"]["auroc"]]
    a.bar(xs + off, vals, 0.34, color=col, alpha=0.85, label=tag,
          yerr=[0.0, d["shift_null"]["sd_strat"], 0.0], capsize=2.0,
          error_kw=dict(lw=0.6, ecolor="0.3"))
    for x, v in zip(xs + off, vals):
        a.text(x, v + 0.014, "%.2f" % v, ha="center", fontsize=5.4, color="0.2")
a.axhline(0.5, color="0.2", ls="--", lw=0.9)
a.axhline(TE["global"]["a_margin_fce"], color=C_G, ls=":", lw=1.0,
          label="margin alone (test)")
a.set_xticks(xs)
a.set_xticklabels(groups, fontsize=5.8)
a.set_ylim(0.42, 0.86)
a.set_ylabel("AUROC($s_3$, FCE | error)", fontsize=6.6)
a.legend(fontsize=5.0, frameon=False, loc="upper right", handletextpad=0.4,
         labelspacing=0.2)
cap(a, "(c) Half the signal is margin-mediated")

# ---------------- (d) 移位零假设
a = fig.add_subplot(gs[1, 0])
nul = np.array(TR["shift_null"]["vals"])
a.hist(nul, bins=22, color="0.62", alpha=0.75, lw=0, label="shifted labels (null)")
a.axvline(TR["shift_null"]["obs"], color=C_T, lw=1.3)
a.axvline(TR["shift_null"]["obs_strat"], color=C_P, lw=1.3, ls="--")
a.text(TR["shift_null"]["obs"], a.get_ylim()[1] * 0.96, " observed\n %.3f" % TR["shift_null"]["obs"],
       fontsize=5.5, color=C_T, va="top", ha="right")
a.text(TR["shift_null"]["obs_strat"], a.get_ylim()[1] * 0.62,
       " stratified\n %.3f" % TR["shift_null"]["obs_strat"],
       fontsize=5.5, color=C_P, va="top", ha="right")
a.set_xlim(0.42, 0.75)
a.set_xlabel("AUROC($s_3$, FCE | error), train", fontsize=6.6)
a.set_ylabel("count over shifts", fontsize=6.6)
a.legend(fontsize=5.4, frameon=False, loc="upper left", handletextpad=0.35)
cap(a, "(d) Alignment, not label mix, carries it")

# ---------------- (e) 风险-覆盖率：单用 sw 不如 margin，合用更好
a = fig.add_subplot(gs[1, 1])
rows = S["risk_coverage"]["test"]
cov = [r["cov"] for r in rows]
for key, col, lab in (("risk_margin", "0.35", "margin only"),
                      ("risk_sw", C_P, "$s_3$ only"),
                      ("risk_both", C_T, "margin + $s_3$")):
    a.plot(cov, [r[key] for r in rows], "-o", color=col, lw=1.3, ms=2.6,
           label=lab, mfc="w", mew=0.7)
r85 = [r for r in rows if abs(r["cov"] - 0.85) < 1e-6][0]
tr85 = [r for r in S["risk_coverage"]["train"] if abs(r["cov"] - 0.85) < 1e-6][0]
a.annotate("", xy=(0.85, r85["risk_both"]), xytext=(0.85, r85["risk_margin"]),
           arrowprops=dict(arrowstyle="<->", lw=0.7, color="0.25"))
a.text(0.858, (r85["risk_both"] + r85["risk_margin"]) / 2, "−%.3f" %
       (r85["risk_margin"] - r85["risk_both"]), fontsize=5.2, ha="left",
       va="center", color="0.25")
a.text(0.03, 0.035, "cov 0.85: %.3f → %.3f" % (r85["risk_margin"], r85["risk_both"]),
       transform=a.transAxes, fontsize=5.3, color="0.35", va="bottom")
a.set_ylim(0.028, 0.215)
a.set_xlabel("coverage kept", fontsize=6.6)
a.set_ylabel("error rate on kept frames", fontsize=6.6)
a.legend(fontsize=5.2, frameon=False, loc="upper left", handletextpad=0.35)
cap(a, "(e) The pair wins at every coverage")

# ---------------- (f) 一段真实序列
a = fig.add_subplot(gs[1, 2])
sub_ = D["test_subj"]
W = 45
best = (-1, None, None)
for cand_ in np.unique(sub_):
    idx_ = np.where(sub_ == cand_)[0]
    yv_ = D["test_y"][idx_]
    fv_ = D["test_fce"][idx_]
    for s0 in range(0, len(idx_) - W):
        if len(set(yv_[s0:s0 + W].tolist())) != 1:
            continue
        if fv_[s0:s0 + W].sum() > best[0]:
            best = (int(fv_[s0:s0 + W].sum()), cand_, s0)
cand, best = best[1], best[2]
idx = np.where(sub_ == cand)[0]
yv, pv = D["test_y"][idx], D["test_pred"][idx]
fv, rv, sv = D["test_fce"][idx], D["test_rce"][idx], D["test_sw"][idx]
swT = D["test_swT"][idx]
w = slice(best, best + W)
t = np.arange(W)
a.step(t, yv[w], where="mid", color="0.12", lw=1.6, label="true stage")
a.step(t, pv[w], where="mid", color=C_A, lw=1.0, alpha=0.95, label="predicted")
a.fill_between(t, -0.6, 4.6, where=fv[w], color=C_T, alpha=0.18, lw=0, step="mid",
               label="FCE frame")
a.fill_between(t, -0.6, 4.6, where=rv[w], color=C_G, alpha=0.16, lw=0, step="mid",
               label="RCE frame")
a.set_yticks(range(5))
a.set_yticklabels(NAMES, fontsize=5.8)
a.set_ylim(-0.6, 4.6)
a.set_xlim(0, W - 1)
a.set_xlabel("epoch index (%s)" % cand, fontsize=6.6)
a.legend(fontsize=4.8, frameon=False, loc="upper left", ncol=2,
         handletextpad=0.3, columnspacing=0.55, labelspacing=0.15)
cap(a, "(f) FCE = invented switch in a stable stage")

fig.savefig(os.path.join(RES, "fig13_temporal.png"), bbox_inches="tight", facecolor="white")
print("[fig] results/fig13_temporal.png")
print("panel f: %s epochs %d-%d, FCE %d, RCE %d" % (cand, best, best + 54,
                                                    fv[w].sum(), rv[w].sum()))

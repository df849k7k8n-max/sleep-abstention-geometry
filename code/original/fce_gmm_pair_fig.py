"""fig19：只给 W/N1 两类做 GMM 多中心、保持 τ 规则重算逐对 FCE 率（H1o）。

核心信息：用户假设「W 的 FCE 率会显著下降、N1/REM 不变」被实测否证。
(a) 用户预期 vs 实测：整体 FCE 占比 base/gmm2/gmm3/shuf/all
(b) 逐对 FCE 率 base -> gmm2 -> gmm3（重点 N1→W / W→N1 / REM→N1）
(c) 反向对照：只给 W / N1 / N2 / REM 各自加 GMM2 的整体 ΔFCE（证明与 W 形状无关）
(d) s_pred/s_true vs ΔFCE（§14.11 机制复现，ρ≈+0.69）
(e) τ 投影失真 RMS vs 方案（「保持 τ 投影规则不变」在多中心下做不到）
(f) 端到端 BA：固定 CNN 预测下 acc 不变，argmin 重分类 BA 也无改善
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = ["W", "N1", "N2", "N3", "REM"]
C = {"W": "#D99A2B", "N1": "#C4574D", "N2": "#4C7EA8", "N3": "#5E8C61", "REM": "#8C6BA8"}
GRAY, RED, BLUE, GREEN = "#B9B3A6", "#C4574D", "#4C7EA8", "#5E8C61"

S = json.load(open("results/summary_fce_gmm_pair.json", encoding="utf-8"))["per_seed"]

plt.rcParams.update({"font.size": 7.2, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def cap(ax, t):
    ax.set_title(t, loc="left", fontsize=7.0, pad=3.5)


def mf(key, field="fce_frac"):
    return np.array([float(s["res"][key][field]) for s in S])


def pair(k, name):
    out = []
    for s in S:
        r = s["res"][k]
        if "pairs" in r:
            h = [p["rate"] for p in r["pairs"] if "%s>%s" % (p["src"], p["tgt"]) == name]
            if h:
                out.append(h[0])
        elif "pairs_median" in r and name in r["pairs_median"]:
            out.append(r["pairs_median"][name])
    return np.array(out)


fig = plt.figure(figsize=(7.4, 5.25))
gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42,
                      left=0.070, right=0.982, top=0.915, bottom=0.100)

# ---------------- (a) 整体 FCE 占比：预期下降 vs 实测上升
a = fig.add_subplot(gs[0, 0])
keys = ["base", "W_N1_shuf2", "W_N1_gmm2", "W_N1_gmm3", "all_gmm2"]
labs = ["single\ncenter", "random\nsplit", "W,N1\nGMM2", "W,N1\nGMM3", "all\nGMM2"]
vals = [mf(k).mean() for k in keys]
errs = [mf(k).std(ddof=1) for k in keys]
cols = [GRAY, GRAY, RED, RED, "#8A3F38"]
a.bar(range(5), vals, 0.62, yerr=errs, color=cols, edgecolor="white", lw=0.5,
      error_kw=dict(lw=0.5, capsize=1.2))
a.axhline(vals[0], color="#555", ls="--", lw=0.7)
a.text(0.03, 0.055, "hypothesis predicted a drop\nbelow the dashed line;\nevery GMM bar rises above it",
       transform=a.transAxes, fontsize=5.9, va="bottom", color="#555")
a.set_xticks(range(5))
a.set_xticklabels(labs, fontsize=5.9)
a.set_ylim(0, 0.24)
a.set_ylabel("FCE share among errors")
cap(a, "(a) aggregate FCE rate rises, not falls")

# ---------------- (b) 逐对 FCE 率
b = fig.add_subplot(gs[0, 1])
pairs = ["N1>W", "W>N1", "REM>N1", "N1>N2"]
x = np.arange(len(pairs))
w = 0.27
for off, k, col, lb in [(-w, "base", GRAY, "single"),
                       (0, "W_N1_gmm2", RED, "GMM2"),
                       (w, "W_N1_gmm3", "#8A3F38", "GMM3")]:
    v = [pair(k, p).mean() if len(pair(k, p)) else np.nan for p in pairs]
    b.bar(x + off, v, w, color=col, edgecolor="white", lw=0.5, label=lb)
b.set_xticks(x)
b.set_xticklabels([p.replace(">", "→") for p in pairs], fontsize=6.0)
b.set_ylim(0, 0.72)
b.set_ylabel("pairwise FCE rate")
b.legend(fontsize=5.6, frameon=False, ncol=3, loc="upper right",
         handlelength=0.9, handletextpad=0.3, columnspacing=0.8)
cap(b, "(b) N1→W doubles; not the predicted drop")

# ---------------- (c) 反向对照
c = fig.add_subplot(gs[0, 2])
base = mf("base")
ctrl = ["onlyW_gmm2", "onlyN1_gmm2", "onlyN2_gmm2", "onlyREM_gmm2", "all_gmm2"]
clabs = ["only W", "only N1", "only N2", "only REM", "all"]
dv = [(mf(k) - base).mean() for k in ctrl]
de = [(mf(k) - base).std(ddof=1) for k in ctrl]
cc = [C["W"], C["N1"], C["N2"], C["REM"], "#8A3F38"]
c.bar(range(5), dv, 0.62, yerr=de, color=cc, edgecolor="white", lw=0.5,
      error_kw=dict(lw=0.5, capsize=1.2))
c.axhline(0, color="#555", lw=0.7)
c.set_xticks(range(5))
c.set_xticklabels(["only\nW", "only\nN1", "only\nN2", "only\nREM", "all"], fontsize=6.0)
c.set_ylabel("Δ FCE share")
c.set_ylim(-0.02, 0.095)
cap(c, "(c) adding reps to ANY class moves FCE;\n     W alone ≈ 0")

# ---------------- (d) s_pred/s_true vs ΔFCE
d = fig.add_subplot(gs[1, 0])
xs, ys = [], []
for s in S:
    bm = {p["src"] + ">" + p["tgt"]: p["rate"] for p in s["res"]["base"]["pairs"]}
    for p in s["res"]["W_N1_gmm2"]["pairs"]:
        k = p["src"] + ">" + p["tgt"]
        if k in bm and p["s_true"] > 1e-9:
            xs.append(np.log(p["s_pred"] / p["s_true"]))
            ys.append(p["rate"] - bm[k])
xs, ys = np.array(xs), np.array(ys)
d.scatter(xs, ys, s=13, c=BLUE, alpha=0.6, edgecolors="white", lw=0.3)
if len(xs) > 2:
    z = np.polyfit(xs, ys, 1)
    xx = np.linspace(xs.min(), xs.max(), 30)
    d.plot(xx, np.polyval(z, xx), color=RED, lw=1.1)
rho = float(np.corrcoef(xs, ys)[0, 1])
d.axhline(0, color="#888", ls=":", lw=0.6)
d.axvline(0, color="#888", ls=":", lw=0.6)
d.set_xlabel("log($s_{pred}/s_{true}$)")
d.set_ylabel("Δ pairwise FCE rate")
d.text(0.03, 0.92, "ρ = %+.2f, sign %d/%d" % (rho, int(((xs > 0) == (ys > 0)).sum()), len(xs)),
       transform=d.transAxes, fontsize=6.0, va="top")
cap(d, "(d) FCE is a reading of the distance\n     scale, not of class shape")

# ---------------- (e) τ 投影失真
e = fig.add_subplot(gs[1, 1])
tk = ["base", "W_N1_gmm2", "W_N1_gmm3", "all_gmm2"]
tl = ["single", "W,N1 G2", "W,N1 G3", "all G2"]
tv = [np.mean([s["res"][k]["tau_proj_gap_rms"] for s in S]) for k in tk]
te = [np.std([s["res"][k]["tau_proj_gap_rms"] for s in S], ddof=1) for k in tk]
e.bar(range(4), tv, 0.55, yerr=te, color=[GRAY, RED, RED, "#8A3F38"],
      edgecolor="white", lw=0.5, error_kw=dict(lw=0.5, capsize=1.2))
e.set_xticks(range(4))
e.set_xticklabels(tl, fontsize=6.0)
e.set_ylabel("τ projection gap (RMS)")
e.set_ylim(0, 0.62)
e.text(0.03, 0.92, "τ<0.5 ⟺ FCE still holds (algebra);\nbut τ is no longer an axis projection",
       transform=e.transAxes, fontsize=5.6, va="top", color="#555")
cap(e, "(e) keeping τ projection unchanged\n     is geometrically impossible")

# ---------------- (f) 端到端 BA
f = fig.add_subplot(gs[1, 2])
fk = ["base", "W_N1_gmm2", "W_N1_gmm3", "all_gmm2"]
fl = ["single", "W,N1 G2", "W,N1 G3", "all G2"]
bv = [mf(k, "ba").mean() for k in fk]
be = [mf(k, "ba").std(ddof=1) for k in fk]
f.bar(range(4), bv, 0.55, yerr=be, color=[GRAY, RED, RED, "#8A3F38"],
      edgecolor="white", lw=0.5, error_kw=dict(lw=0.5, capsize=1.2))
f.axhline(bv[0], color="#555", ls="--", lw=0.7)
f.set_xticks(range(4))
f.set_xticklabels(fl, fontsize=6.0)
f.set_ylim(0.54, 0.72)
f.set_ylabel("balanced accuracy (argmin-d)")
f.text(0.03, 0.92, "fixed CNN preds ⇒ acc unchanged;\nno end-to-end gain",
       transform=f.transAxes, fontsize=5.8, va="top", color="#555")
cap(f, "(f) no classification improvement")

fig.suptitle("H1o  ·  W/N1 GMM re-parameterisation does NOT lower W's FCE rate",
             fontsize=8.2, y=0.985, fontweight="bold")
fig.savefig("results/fig19_fce_gmm_pair.png", dpi=600, facecolor="white")
fig.savefig("results/fig19_fce_gmm_pair.pdf", facecolor="white")
fig.savefig("paper/figs/Fig6_fce_gmm.png", dpi=600, facecolor="white")
fig.savefig("paper/figs/Fig6_fce_gmm.pdf", facecolor="white")
print("wrote fig19 / Fig6 (png+pdf)")

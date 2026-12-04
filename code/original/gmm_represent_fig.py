"""fig18：只改类代表参数化（单中心 -> GMM 多成分均值）的干预结果。

(a) 收缩比 GMM vs 随机分组：结构真实存在，但 W 最弱
(b) ΔBA vs 该类 precision：收益方向由「中心纯度」决定，不由「是否双峰」决定
(c) Δacc vs ΔBA：两个指标在这类干预下系统性背离
(d) 逐类 recall：base -> 加第二代表
(e) FCE 率 vs 收缩幅度：FCE 是判据尺度的读数
(f) 逐对：s_pred/s_true vs ΔFCE 率，方向一致但不精确
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = ["W", "N1", "N2", "N3", "REM"]
C = {"W": "#D99A2B", "N1": "#C4574D", "N2": "#4C7EA8", "N3": "#5E8C61", "REM": "#8C6BA8"}
GRAY = "#B9B3A6"
RED, BLUE = "#C4574D", "#4C7EA8"

S = json.load(open("results/summary_gmm_represent.json", encoding="utf-8"))["per_seed"]

plt.rcParams.update({"font.size": 7.2, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def cap(ax, t):
    ax.set_title(t, loc="left", fontsize=7.0, pad=3.5)


def mean_of(key, field):
    return float(np.mean([s["res"][key][field] for s in S]))


def delta(key, field="ba"):
    return np.array([s["res"][key][field] - s["res"]["base"][field] for s in S])


fig = plt.figure(figsize=(7.4, 5.15))
gs = fig.add_gridspec(2, 3, hspace=0.56, wspace=0.40,
                      left=0.072, right=0.982, top=0.925, bottom=0.105)

# ---------------- (a) 收缩比
a = fig.add_subplot(gs[0, 0])
x = np.arange(5)
g = np.array([s["res"]["gmm2"]["shrink"] for s in S])
gb, ge = g.mean(0), g.std(0, ddof=1)
sh = np.array([s["res"]["shuf2"]["shrink"] for s in S]).mean(0)
a.bar(x - 0.19, gb, 0.36, yerr=ge, color=[C[n] for n in NAMES], edgecolor="white",
      lw=0.5, error_kw=dict(lw=0.5, capsize=1.1), label="GMM(2)")
a.bar(x + 0.19, sh, 0.36, color=GRAY, edgecolor="white", lw=0.5, label="random split")
a.axhline(1.0, color="#555", ls="--", lw=0.6)
a.set_xticks(x)
a.set_xticklabels(NAMES, fontsize=6.6)
a.set_ylim(0.70, 1.135)
a.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
a.set_ylabel("shrinkage   $\\min_k d\\,/\\,d_\\mu$")
a.legend(fontsize=5.7, frameon=False, loc="upper left", ncol=2, handlelength=1.0,
         handletextpad=0.35, borderaxespad=0.15, columnspacing=1.2)
cap(a, "(a) Structure is real, but uneven")
a.annotate("W %.2f   N3 %.2f" % (gb[0], gb[3]), xy=(4.42, 1.085), fontsize=5.6,
           color="#555", ha="right", va="center")

# ---------------- (b) ΔBA vs precision
b = fig.add_subplot(gs[0, 1])
P = np.array([np.mean([s["res"]["base"]["pr"][i]["precision"] for s in S]) for i in range(5)])
dB = np.array([delta("only%s2" % NAMES[i]).mean() for i in range(5)])
b.axhline(0, color="#555", lw=0.6)
b.axvline(0.9, color="#ccc", ls=":", lw=0.7)
b.scatter(P, dB, s=40, c=[C[n] for n in NAMES], edgecolor="white", lw=0.6, zorder=3)
off = {"W": (-7, -3), "N1": (0, 8), "N2": (7, 3), "N3": (-2, 8), "REM": (6, -8)}
for i, n in enumerate(NAMES):
    b.annotate(n, (P[i], dB[i]), xytext=off[n], textcoords="offset points",
               ha="center", fontsize=6.1, color=C[n], fontweight="bold")
b.set_xlim(0.16, 1.12)
b.set_ylim(-0.094, 0.032)
b.set_xlabel("precision of the class (one centre)")
b.set_ylabel("$\\Delta$BA after a 2nd centre")
cap(b, "(b) Purity decides the sign")
b.text(0.035, 0.055, "only classes that do\nnot invade others gain",
       transform=b.transAxes, ha="left", va="bottom", fontsize=5.5,
       color="#555", linespacing=1.4)

# ---------------- (c) Δacc vs ΔBA
c = fig.add_subplot(gs[0, 2])
dA = np.array([delta("only%s2" % NAMES[i], "acc").mean() for i in range(5)])
lim = np.array([-0.045, 0.032])
c.plot(lim, lim, ls="--", lw=0.6, color="#999")
c.axhline(0, color="#555", lw=0.6)
c.axvline(0, color="#555", lw=0.6)
c.scatter(dA, dB, s=40, c=[C[n] for n in NAMES], edgecolor="white", lw=0.6, zorder=3)
off2 = {"W": (-9, 1), "N1": (0, 8), "N2": (7, 1), "N3": (0, 8), "REM": (9, -2)}
for i, n in enumerate(NAMES):
    c.annotate(n, (dA[i], dB[i]), xytext=off2[n], textcoords="offset points",
               fontsize=6.1, color=C[n], fontweight="bold",
               ha="center" if n not in ("W", "REM") else "center")
c.set_xlim(-0.042, 0.032)
c.set_ylim(-0.094, 0.032)
c.set_xlabel("$\\Delta$accuracy")
c.set_ylabel("$\\Delta$BA")
cap(c, "(c) The two metrics disagree")
c.text(0.03, 0.965, "equal gain", transform=c.transAxes, fontsize=5.4,
       color="#888", rotation=44, ha="left", va="top")

# ---------------- (d) recall 斜坡
d = fig.add_subplot(gs[1, 0])
for i, n in enumerate(NAMES):
    r0 = np.mean([s["res"]["base"]["pr"][i]["recall"] for s in S])
    r1 = np.mean([s["res"]["only%s2" % n]["pr"][i]["recall"] for s in S])
    d.plot([0, 1], [r0, r1], marker="o", ms=3.0, lw=1.15, color=C[n], zorder=3)
    dy = {"N2": 4, "REM": -8}.get(n, 0)
    d.annotate("%s %+.2f" % (n, r1 - r0), (1, r1), xytext=(5, dy),
               textcoords="offset points", fontsize=5.5, color=C[n],
               va="center", ha="left")
d.set_xlim(-0.12, 1.46)
d.set_xticks([0, 1])
d.set_xticklabels(["one centre", "+ 2nd centre"], fontsize=6.2)
d.set_ylabel("recall of that class")
d.set_ylim(0.36, 1.06)
cap(d, "(d) Every class gains recall")

# ---------------- (e) FCE 率 vs 收缩幅度
e = fig.add_subplot(gs[1, 1])
plans = [("base", "base"), ("shuf2", "shuffle 2"), ("shuf3", "shuffle 3"),
         ("gmm2", "GMM 2"), ("gmm3", "GMM 3"), ("gmm4", "GMM 4"),
         ("onlyW2", "W only"), ("onlyN22", "N2 only"), ("onlyN32", "N3 only")]
px, py, lab = [], [], []
for k, nm in plans:
    px.append(1 - np.mean([np.mean(s["res"][k]["shrink"]) for s in S]))
    py.append(mean_of(k, "fce_frac"))
    lab.append(nm)
e.scatter(px, py, s=26, c=[GRAY if ("shuffle" in n or n == "base") else BLUE for n in lab],
          edgecolor="white", lw=0.5, zorder=3)
pos = {"base": (1, 8, "left"), "GMM 2": (-5, -1, "right"), "GMM 3": (-5, 1, "right"),
       "GMM 4": (-5, -1, "right"), "N3 only": (7, -5, "left"), "N2 only": (6, 2, "left")}
for i, n in enumerate(lab):
    if n in pos:
        dx, dy, ha = pos[n]
        e.annotate(n, (px[i], py[i]), xytext=(dx, dy), textcoords="offset points",
                   fontsize=5.5, color="#444", ha=ha, va="center")
e.set_xlim(-0.008, 0.235)
e.set_ylim(0.108, 0.245)
e.set_xlabel("shrinkage magnitude  $1-\\langle s\\rangle$")
e.set_ylabel("FCE fraction of errors")
cap(e, "(e) FCE tracks the scale")
e.text(0.035, 0.955, "$\\rho_{seed}=0.67$", transform=e.transAxes, fontsize=5.8,
       color="#444", ha="left", va="top")

# ---------------- (f) 逐对：s_pred/s_true vs ΔFCE
f = fig.add_subplot(gs[1, 2])


def pair_table(key):
    out = {}
    for s in S:
        for p in s["res"][key]["pairs"]:
            out.setdefault("%s>%s" % (p["src"], p["tgt"]), []).append(p)
    return out


B0, G2 = pair_table("base"), pair_table("gmm2")
rows = []
for k in sorted(set(B0) & set(G2)):
    r = float(np.mean([q["s_pred"] for q in G2[k]]) / np.mean([q["s_true"] for q in G2[k]]))
    d0 = float(np.mean([q["rate"] for q in B0[k]]))
    d1 = float(np.mean([q["rate"] for q in G2[k]]))
    rows.append((k, r, d1 - d0, d0, d1))
f.axhline(0, color="#555", lw=0.6)
f.axvline(1.0, color="#555", lw=0.6)
fp = {"N2>REM": (-5, -1, "right"), "REM>N1": (-5, -1, "right"),
      "N1>W": (-5, 2, "right"), "W>N1": (5, -5, "left"),
      "N3>N2": (5, 1, "left"), "N2>N1": (-5, 2, "right"),
      "REM>N2": (5, 2, "left"), "N1>N2": (5, -4, "left")}
for k, r, dd, d0, d1 in rows:
    col = RED if dd > 0.02 else (BLUE if dd < -0.02 else "#8A8A8A")
    f.scatter([r], [dd], s=30, c=col, edgecolor="white", lw=0.5, zorder=3)
    dx, dy, ha = fp.get(k, (4, 3, "left"))
    f.annotate(k.replace(">", "$\\to$"), (r, dd), xytext=(dx, dy),
               textcoords="offset points", fontsize=5.3, color=col, ha=ha, va="center")
f.set_xlim(0.70, 1.46)
f.set_ylim(-0.78, 0.80)
f.set_xlabel("$s_{pred}\\,/\\,s_{true}$  (errors of that pair)")
f.set_ylabel("$\\Delta$FCE fraction")
cap(f, "(f) FCE moves mechanically")
f.text(0.035, 0.955, "$\\rho=0.85$,  6/8 sign-correct", transform=f.transAxes,
       fontsize=5.6, color="#444", ha="left", va="top")

for ax in (a, b, c, d, e, f):
    ax.tick_params(length=2.0)
fig.savefig("results/fig18_gmm_represent.png", dpi=560, facecolor="white")
fig.savefig("paper/figs/Fig5_gmm.pdf", facecolor="white")
print("saved results/fig18_gmm_represent.png")

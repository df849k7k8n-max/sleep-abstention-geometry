# -*- coding: utf-8 -*-
"""Insert the four new main figures into PAPER_DRAFT.md and renumber the old ones."""
import re
import os

p = os.path.join("paper", "PAPER_DRAFT.md")
s = open(p, encoding="utf-8").read()
orig_len = len(s)

# ---------- 1. renumber existing figures (descending, no chaining) ----------
for a, b in ((6, 10), (5, 8), (4, 5), (3, 4)):
    s = re.sub(r"图 ?%d(?![0-9])" % a, "图 %d" % b, s)

# ---------- 2. Fig4_loso -> 图 3, before the SC411 paragraph ----------
F3 = """[![图 3](figs/Fig4_loso.png)](figs/Fig4_loso.png)

**图 3**　跨被试失败的两个层面。(a) 20 名被试的 LOSO 准确率，按高低排序；8:1:1 划分所用的 SC406 与 SC414 位于前五（0.853、0.827），而全样本均值仅 0.741 ± 0.108——单划分的高准确率，首先来自抽到了较容易的被试。(b) SC411 的 margin 分桶准确率：margin 低于 0.6 的三个桶全部停在 0.20（五类随机水平），直到最高桶才恢复到 0.95；其余 19 人在同一组桶内为 0.44–0.95。上方面板是两组的 margin 密度，SC411 整体左移（中位 0.453 vs 0.676，KS D = 0.289，p < 1e-4）。模型对该被试探不确定，但这份不确定性没有转化为可用的排序。

"""
key = "SC411 的 acc 为 0.369"
assert s.count(key) == 1, s.count(key)
s = s.replace(key, F3 + key, 1)

# ---------- 3. Fig1_concept -> 图 6, before section 6.3 body ----------
F6 = """[![图 6](figs/Fig1_concept.png)](figs/Fig1_concept.png)

**图 6**　概念图：同一条 $C_{\\mathrm{True}}\\to C_{\\mathrm{Pred}}$ 轴，两种判据的两种妥协。上：以 W 为目标类时判据极宽，从 $\\tau=0.11$ 起就开火，N1→W 的误判有 44.3% 落在中点之前（斜纹区）。下：以 N1 为目标类时判据极窄，要到 $\\tau=0.66$ 之后才开火，N2→N1 的误判只有 2.8% 落在中点之前。16 倍的差异来自判据在轴上的位置，不来自两类的相似程度。

"""
key = "设真类 A、预测类 B，同一折内两中心距"
assert s.count(key) == 1, s.count(key)
s = s.replace(key, F6 + key, 1)

# ---------- 4. Fig2_tau -> 图 7, after the closing sentence of 6.3 ----------
F7 = """[![图 7](figs/Fig2_tau_identity.png)](figs/Fig2_tau_identity.png)

**图 7**　恒等式与逐对差异。(a) 4 926 个错误帧（LOSO，seed 0）的 $\\tau$ 与归一化距离差：FCE（橙）全部落在 $\\tau<0.5$，RCE（蓝）全部落在 $\\tau>0.5$，无一例外——判据与投影位置严格等价。(b) 5-seed 集成下 14 个混淆对的 FCE 率（每对 n ≥ 40），从 46.8%（REM→N2）到 2.0%（W→REM）；柱色为目标类，目标类为 W 或 N2 的对整体偏高，目标类为 N1 的对整体偏低。

"""
key = "是把判据的属性误读成了数据的属性。"
assert s.count(key) == 1, s.count(key)
s = s.replace(key, key + "\n\n" + F7.rstrip("\n"), 1)

# ---------- 5. Fig3_shape -> 图 9, after table 9 ----------
F9 = """[![图 9](figs/Fig3_shape_vs_info.png)](figs/Fig3_shape_vs_info.png)

**图 9**　形状问题与信息问题。(a) W 类（921 个训练帧）：在 128 维空间做 K=2 聚类后投影到前两个主成分，两个亚群清晰分离（silhouette 0.46，5 seed 均值）；用单个中心代表整类，必然两边都不像。(b) N1（1 001 帧）与 REM（3 016 帧）：两类在前两个主成分上大面积重叠，归一化中心距仅 0.49——任何单帧判决都只能二选一。前者可在模型内修（混合模型、按类归一化），后者需要额外生理信号。

"""
key = "**W 是双簇。**"
assert s.count(key) == 1, s.count(key)
s = s.replace(key, F9 + key, 1)

open(p, "w", encoding="utf-8").write(s)
print("chars:", orig_len, "->", len(s))
print("new figs:", re.findall(r"figs/Fig\w+\.png", s))
print("caption numbers:", re.findall(r"\*\*图 (\d+)\*\*", s))

# -*- coding: utf-8 -*-
"""README + MEMORY updates for the four paper figures."""
import os

# ---------------- README ----------------
p = "README.md"
s = open(p, encoding="utf-8").read()

s = s.replace(
    "src/fce_shape_fig.py  fig17",
    "src/fce_shape_fig.py  fig17\n"
    "src/pfig1_concept.py  论文图 6：概念示意（同一条轴，两种判据妥协）\n"
    "src/pfig2_tau.py      论文图 7：tau 恒等式散点 + 逐对 FCE 率柱状\n"
    "src/pfig3_shape.py    论文图 9：W 的双簇 vs N1/REM 的共团（KMeans + PCA）\n"
    "src/pfig4_loso.py     论文图 4：20 人准确率排序 + SC411 的 margin 曲线"
)

s = s.replace(
    "PYTHONPATH= $PY src/fce_shape_fig.py                      # fig17",
    "PYTHONPATH= $PY src/fce_shape_fig.py                      # fig17\n"
    "PYTHONPATH= $PY src/pfig1_concept.py                      # paper/figs/Fig1_concept.png（瞬时）\n"
    "PYTHONPATH= $PY src/pfig2_tau.py                          # Fig2_tau_identity.png（约 5 s）\n"
    "PYTHONPATH= $PY src/pfig3_shape.py                        # Fig3_shape_vs_info.png（约 10 s）\n"
    "PYTHONPATH= $PY src/pfig4_loso.py                         # Fig4_loso.png（约 5 s）"
)

s = s.replace(
    "先读 `results/REPORT.md`，十七张图在 `results/`。",
    "先读 `results/REPORT.md`，十七张图在 `results/`；论文主图（4 张，600 dpi PNG + 矢量 PDF）在 `paper/figs/`。"
)

anchor = "## LaBraM 接入的四个坑"
new = """26. **图号不能按设计稿编号，必须按"插入后的文档顺序"生成**。四张主图按设计稿叫 Fig1–4，
   插进正文时旧图已占 3–6。先做降序替换（6→10、5→8、4→5）再插入，结果新图落在 §5.11、
   而 §5.10 的旧图已经变成"图 3"，于是图注序列成了 1,2,**4,3**,5…。手工对调一次才修好。
   **先插、后编号**，插完打印一遍 `\\*\\*图 (\\d+)\\*\\*` 序列核对，比事后找错便宜。

27. **"静默失效"是个很容易写、但必须检验的词**。原稿写"SC411 的 margin 分布并不异常，
   模型给不出提示"。实测：中位 0.453 vs 其余 0.676，KS D=0.289、p<1e-4，分布明显左移
   ——模型并非毫无察觉。真实现象是**低 margin 区准确率贴随机线**（0.250 / 0.205 / 0.199），
   即不确定性存在、但不含排序信息。**"模型不知道"与"模型知道但用不上"是两句不同的话**，
   后者更难处理：任何基于 margin 的弃权会弃掉几乎全部样本，而剩下的并不更对。

""" + anchor
s = s.replace(anchor, new, 1)
open(p, "w", encoding="utf-8").write(s)
print("readme ok")

# ---------------- MEMORY ----------------
mp = os.path.join("..", ".workbuddy", "memory", "MEMORY.md")
m = open(mp, encoding="utf-8").read()
old = "**SC411 acc 0.369**（N2 262 帧 / REM 115 帧判成 N1，N3 召回 0.86），排除后结论一条不变。"
new_m = ("**SC411 acc 0.369**（N2 262 帧 / REM 115 帧判成 N1，N3 召回 0.86），排除后结论一条不变。"
         "**该被试不是静默失效**：margin 中位 0.453 vs 其余 0.676（KS D=0.289, p<1e-4），"
         "但 margin<0.6 的三桶准确率 0.250/0.205/0.199 贴随机线，直到最高桶才 0.951"
         "——「察觉到了却用不上」，不能直接拿 margin 弃权。")
assert old in m
m = m.replace(old, new_m, 1)
open(mp, "w", encoding="utf-8").write(m)
print("memory ok")

import io

# ---- 1) CSS：表题不与表体分离，图注不早于图
p = "paper/build_paper_html.py"
s = open(p, encoding="utf-8").read()
old = '.imath{font-family:"Times New Roman",Georgia,serif; font-style:italic; white-space:nowrap;}'
assert old in s, "css anchor missing"
add = "\np.tblcap{break-after:avoid; page-break-after:avoid;}\np.figcap{break-before:avoid; page-break-before:avoid;}"
if "p.tblcap{break-after:avoid" not in s:
    s = s.replace(old, old + add)
open(p, "w", encoding="utf-8").write(s)
print("css ok")

# ---- 2) 图 11 移到表 11 之前
p = "paper/PAPER_DRAFT.md"
t = open(p, encoding="utf-8").read()
FIG = (
    "[![图 11](figs/Fig5_gmm.png)](figs/Fig5_gmm.png)\n\n"
    "**图 11**　只改代表参数化的干预。(a) GMM(2) 与随机分组的收缩比，结构真实但 W 最弱；"
    "(b) ΔBA 与该类单中心 precision 的关系，纯度决定收益符号；(c) Δacc 与 ΔBA，"
    "两个指标在这类干预下系统性背离；(d) 逐类 recall 在加第二个代表后的变化；"
    "(e) 全类 FCE 率随收缩幅度上升，FCE 是尺度的读数；(f) 逐对 FCE 变化由 s_pred/s_true 决定，"
    "方向一致但不精确。\n\n"
)
assert t.count(FIG) == 1, t.count(FIG)
t = t.replace(FIG, "")
anchor = "**表 11　端到端（8:1:1，5 seed 均值；Δ 相对单中心）**"
assert t.count(anchor) == 1
t = t.replace(anchor, FIG + anchor)
open(p, "w", encoding="utf-8").write(t)
print("moved")

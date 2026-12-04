p = "paper/PAPER_DRAFT.md"
s = open(p, encoding="utf-8").read()
a = r"$$\Delta\mathrm{BA}\approx\frac{1}{2}\left[\Delta R-\alpha(1-P)\right]$$"
b = r"$$2\,\Delta\mathrm{BA}\approx\Delta R-\alpha(1-P),\qquad \alpha>0$$"
assert a in s, "eq not found"
s = s.replace(a, b)
# 紧跟的解释句补一句等价形式
a2 = "收益的符号由 $P$ 决定，不由类内结构的复杂程度决定。"
b2 = "收益的符号由 $P$ 决定，不由类内结构的复杂程度决定——类内结构再复杂，只要 $P$ 不高，加容量就是把误报挪给邻居。"
assert a2 in s
s = s.replace(a2, b2)
open(p, "w", encoding="utf-8").write(s)
print("ok")

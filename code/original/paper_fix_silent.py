# -*- coding: utf-8 -*-
"""Correct the "silent failure" claim in §5.11: SC411's margin IS shifted."""
import os

NEW_PARA = (
    "这件事对部署的意义大于对 U 的意义：**20 人里有 1 人完全失效、5 人 acc < 0.7**。"
    "模型并非毫无察觉——SC411 的 margin 整体左移（中位 0.453 vs 其余 0.676，KS D = 0.289，"
    "p < 1e-4），说明它对这批帧确实更不确定；A(−margin) 也仍有 0.747。但这 0.747 全部来自"
    "「高 margin 桶判对、低 margin 桶判错」这条粗分界：一旦落进 margin < 0.6 的三个桶，"
    "准确率分别是 0.250、0.205、0.199，全贴在五类随机线上（图 4b），直到最高桶才回到 0.951。"
    "**所以失效不是「静默」的，是「察觉到了却没有用」**——这比完全无预警更难处理，因为任何"
    "基于 margin 的弃权规则在这里只会弃掉几乎全部样本，而剩下的样本并不更正确。"
    "排除他之后所有结论不变（acc 0.758、BA 0.717、A(U) 0.703），所以主口径保留全部 20 人，"
    "此处只作敏感性说明。"
)

p = os.path.join("paper", "PAPER_DRAFT.md")
s = open(p, encoding="utf-8").read()

old_title = "### 5.11 一个比" + "\u201cU 有没有用\u201d" + "更硬的限制：跨被试失败是静默的"
new_title = "### 5.11 一个比" + "\u201cU 有没有用\u201d" + "更硬的限制：跨被试失败不是静默的"
if old_title not in s:
    old_title = '### 5.11 一个比"U 有没有用"更硬的限制：跨被试失败是静默的'
    new_title = '### 5.11 一个比"U 有没有用"更硬的限制：跨被试失败不是静默的'
assert old_title in s, "title not found"
s = s.replace(old_title, new_title, 1)

old_p = ("这件事对部署的意义大于对 U 的意义：**20 人里有 1 人完全失效、5 人 acc < 0.7，"
         "而模型自己给不出任何提示**——SC411 的 margin 分布并不异常（A(−margin) 仍有 0.747）。"
         "排除他之后所有结论不变（acc 0.758、BA 0.717、A(U) 0.703），所以主口径保留全部 20 人，"
         "此处只作敏感性说明。")
assert old_p in s, "para not found"
s = s.replace(old_p, NEW_PARA, 1)

old_c = ("7. **SC411 式的静默失败未被解决。** 20 人中 1 人完全失效、5 人低于 0.7，而模型自身不报警。"
         "这是比" + "\u201cU 有没有用\u201d" + "更硬的部署限制，本文只做了敏感性说明，没有提出检测方法。")
new_c = ("7. **SC411 式的跨被试失效未被解决。** 20 人中 1 人完全失效、5 人低于 0.7。"
         "模型并非没有察觉（margin 分布显著左移，KS D = 0.289），但这份不确定性在低 margin 区"
         "不含可用的排序信息，因此不能直接拿来做弃权。本文只做了敏感性说明，没有提出检测方法。")
if old_c not in s:
    old_c = ('7. **SC411 式的静默失败未被解决。** 20 人中 1 人完全失效、5 人低于 0.7，而模型自身不报警。'
             '这是比"U 有没有用"更硬的部署限制，本文只做了敏感性说明，没有提出检测方法。')
assert old_c in s, "conclusion item not found"
s = s.replace(old_c, new_c, 1)

open(p, "w", encoding="utf-8").write(s)
print("paper patched")

# ---------------- REPORT.md ----------------
rp = os.path.join("results", "REPORT.md")
r = open(rp, encoding="utf-8").read()
old_r = ("这件事对论文的意义不在 U，在**部署**：20 个人里有 1 个人会完全失效、5 个人 acc < 0.7，"
         "而单靠模型自己给不出任何提示（他的 margin 分布并不异常，A(−margin) 仍有 0.747）。"
         "**跨被试失败是静默的**，这是比" + "\u300cU 有没有用\u300d" + "更硬的限制。")
new_r = ("这件事对论文的意义不在 U，在**部署**：20 个人里有 1 个人会完全失效、5 个人 acc < 0.7。"
         "但**跨被试失败不是静默的**：SC411 的 margin 整体左移（中位 0.453 vs 其余 0.676，KS D = 0.289，"
         "p < 1e-4），A(−margin) 仍有 0.747。这 0.747 只来自「高 margin 判对、低 margin 判错」的粗分界；"
         "在 margin < 0.6 的三个桶里准确率 0.250 / 0.205 / 0.199，全贴在随机线上，直到最高桶才回到 0.951。"
         "**模型察觉到了，却用不上**，这比完全无预警更难处理。")
if old_r not in r:
    old_r = ("这件事对论文的意义不在 U，在**部署**：20 个人里有 1 个人会完全失效、5 个人 acc < 0.7，"
             "而单靠模型自己给不出任何提示（他的 margin 分布并不异常，A(−margin) 仍有 0.747）。"
             "**跨被试失败是静默的**，这是比" + "\u300cU 有没有用\u300d" + "更硬的限制。")
assert old_r in r, "report para not found"
r = r.replace(old_r, new_r, 1)

old_t = "| —                | 新增：1/20 被试跨被试失效，且失败是静默的                   |"
new_t = "| —                | 新增：1/20 被试跨被试失效；失败并非静默（margin 显著左移），但这份不确定性不可用于弃权 |"
assert old_t in r, "report row not found"
r = r.replace(old_t, new_t, 1)

open(rp, "w", encoding="utf-8").write(r)
print("report patched")

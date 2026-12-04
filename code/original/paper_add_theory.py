# -*- coding: utf-8 -*-
"""把引理 1 的严格推导、适用边界与附录 C 写入 PAPER_DRAFT.md。"""
import json

P = "paper/PAPER_DRAFT.md"
s = open(P, encoding="utf-8").read()

# ============================================================ 1. 重写 6.3 主体
start = "设真类 A、预测类 B，同一折内两中心距"
end = "[![图 7](figs/Fig2_tau_identity.png)]"
i, j = s.find(start), s.find(end)
assert i > 0 and j > i, (i, j)

BODY = r"""设真类 $A$、预测类 $B$。一折内两类的训练集均值为 $\mu_A,\mu_B\in\mathbb{R}^{D}$，$\mu_A\ne\mu_B$；记中心距 $L=\lVert\mu_B-\mu_A\rVert$、单位轴 $u=(\mu_B-\mu_A)/L$、轴中点 $m=(\mu_A+\mu_B)/2$。样本 $x$ 到两中心的欧氏距离为 $d_t=\lVert x-\mu_A\rVert$、$d_p=\lVert x-\mu_B\rVert$。

**定义 1（相对投影）**

$$\tau(x)=\frac{d_t^{2}+L^{2}-d_p^{2}}{2L^{2}}$$

**引理 1（中垂面恒等式）**　对任意 $x\in\mathbb{R}^{D}$，

$$d_t<d_p\quad\iff\quad\tau(x)<\frac{1}{2}\quad\iff\quad(x-m)^{\top}u<0 .$$

*证明.*　在三角形 $(\mu_A,x,\mu_B)$ 中记 $\theta=\angle(x-\mu_A,\mu_B-\mu_A)$。由余弦定理

$$d_p^{2}=d_t^{2}+L^{2}-2L\,d_t\cos\theta ,$$

移项得 $d_t^{2}+L^{2}-d_p^{2}=2L\,d_t\cos\theta$，代入定义 1：

$$\tau(x)=\frac{d_t\cos\theta}{L}=\frac{(x-\mu_A)^{\top}u}{L} .$$

即 $\tau$ 是向量 $x-\mu_A$ 在单位轴 $u$ 上的**有符号投影长度**除以 $L$：$\tau=0$ 对应 $x=\mu_A$，$\tau=1$ 对应 $x=\mu_B$，$\tau<0$ 表示样本落在源类中心背后。另一方面

$$d_t^{2}-d_p^{2}=2L\,d_t\cos\theta-L^{2}=L^{2}\left(2\tau-1\right),$$

故 $d_t<d_p\iff d_t^{2}-d_p^{2}<0\iff\tau<\frac{1}{2}$。再由 $\tau=\frac{1}{2}+\frac{(x-m)^{\top}u}{L}$ 得第三个等价式；其零集 $\{x:(x-m)^{\top}u=0\}$ 是线段 $\mu_A\mu_B$ 的垂直平分面。∎

**推论 1（$\tau$ 是坐标，不是相似度）**　$\tau$ 只取决于 $x$ 沿轴的投影，与 $x$ 到轴的垂直距离无关；等 $\tau$ 面是一族与中垂面平行的超平面。因此"两类有多像"（$L$ 的大小、分布的重叠程度）不能单独决定 FCE 率——决定它的是误判样本停在哪一条等 $\tau$ 面上。这就是 6.4 的出发点。

**必须说清的一点：引理 1 是恒等式，不是经验发现。** 证明只用到 FCE 的定义 $d_t<d_p$，对任意 $x$、任意分类器、任意数据都成立，与模型是否真的"按中垂面判决"无关。逐样本核对（LOSO，seed 0，4 926 个错误帧，其中 953 个 FCE）得到 **0 例外**：FCE 的最大 $\tau$ 为 0.4998，RCE 的最小 $\tau$ 为 0.5008；5-seed 集成口径下为 4 717/4 717。这组数字的作用是**实现正确性检查**，不能当作"模型遵循最近中心规则"的证据——后者只能由判决一致率来量：本文模型的 argmax 与最近中心判决的一致率为 0.904（单划分）与 0.800（LOSO 汇总），即它**不是**最近中心分类器。

真正有经验内容的是 $\tau$ 的**分布**：逐对中位数 0.52–1.00、同一对两个方向的不对称（6.4）、以及 $\tau$ 与目标类、中心距的关系（6.5）。恒等式的作用是把"每对 FCE 率"翻译成一个可读的位置量：

> **每对的 FCE 率 = 该对误判样本"还没走到两中心中点"的比例。**

$\tau$ 中位 0.5 表示边界正压几何中点（一半误判在源类半空间里就开火）；$\tau$ 中位趋近 1 表示要等样本走到预测类中心所在的平面才改判。实测从 **0.52**（REM→N2）一直到 **1.00**（N2→N1）——整整一段的差距。

"""
s = s[:i] + BODY + s[j:]

# ======================================================== 2. 插入 6.3.1 适用边界
SEC631 = r"""### 6.3.1 适用边界：恒等式在什么条件下失效

引理 1 只依赖两个前提。逐一放松它们，就得到它的适用边界——每一条放松都能被实测。

**(F1) 度量同源。** $d_t$ 与 $d_p$ 必须是**同一个与类别无关的可逆线性映射**下的欧氏范数：$d_c=\lVert T(x-\mu_c)\rVert$。欧氏对应 $T=I$；共享协方差 $\Sigma$ 的马氏距离对应 $T=\Sigma^{-1/2}$。此时 $T$ 把问题整体搬到白化空间，引理逐字成立（命题 3），对应的 $\tau_\Sigma$ 仍满足 $d_t<d_p\iff\tau_\Sigma<\frac{1}{2}$——实测 0/4 926 例外。一旦 $T$ 随类别变化（按类标准化、QDA），$d_t^{2}-d_p^{2}$ 就成为一般二次型，判决面从超平面变成二次曲面，$\{\tau<\frac{1}{2}\}$ 不再是半空间。

**(F2) 锚点一致。** 式中的 $\mu_A,\mu_B$ 必须就是决定判决的那一对锚点。最近中心判据按定义满足；线性 softmax 只保证"存在有效锚点"——任一超平面都是某对点的中垂面（命题 2）——但有效锚点一般**不等于**类均值。本文的分类头是单层线性层（$5\times128$），边界在 embedding 空间里确实是超平面（用该层重算 softmax，与记录值的最大偏差 $3\times10^{-7}$），但其法向与 $\mu_B-\mu_A$ 的夹角余弦只有 0.699–0.904（10 对，中位 0.821），沿法向最多偏离均值中垂面 0.44 个半间距（W–N1，恰是方向性 FCE 率最高的那一对）。**故 $\tau$ 对"FCE 这个标签"精确，对"模型为什么判错"只是近似**——这两件事在写作时必须分开说。

四条具体路径，实测幅度如下（单划分，seed 0，1 607 个测试帧，其中 243 个错误）：

| 判据 | 边界类型 | 与 $\tau<1/2$ 不一致（全样本） | 不一致（错误帧内） |
|---|---|---|---|
| 欧氏 + 类均值 | 超平面（中垂面） | 0 / 1 607 | 0 / 243 |
| 共享 $\Sigma$ 马氏 + 类均值 | 超平面（白化后中垂面） | 0 / 1 607 | 0 / 243 |
| 类内 $\Sigma$ 各自（QDA 判别） | 二次曲面 | 52 / 1 607（3.2%） | 52 / 243（21.4%） |
| kNN（$k=25$，到每类第 25 近邻） | 分段非线性 | 76 / 1 607（4.7%） | 76 / 243（31.3%） |

QDA 一行为完整判别函数（含 $-\frac{1}{2}\log\lvert\Sigma_c\rvert$ 与经验先验，协方差向对角收缩 10%）；kNN 一行以"到该类第 $k$ 近邻的距离"代替到中心的距离。两者的失效率都**集中在错误帧上**（3.2%→21.4%、4.7%→31.3%），因为只有靠近边界时二次项与曲率才起作用；远离边界处恒等式几乎总是对的。这解释了为什么把 $\tau$ 当作"错误集合的描述"几乎不出错，而当作"错误类型的解释"会在边界附近出错。

**(退化与估计误差)**　$L\to0$ 时 $\tau$ 病态，本文过滤 $L>10^{-9}$（实测最小 $L$ 见附录 C 表 C.2，远大于该阈值）；若 $x-\mu_A$ 几乎与轴正交，则 $\cos\theta\approx0$，$\tau$ 的符号由噪声决定。中心由有限训练集估计，引理对 $(\hat\mu_A,\hat\mu_B)$ 精确成立、对总体中心只在期望意义下成立；跨折或跨种子的中心与 embedding 不可混用——这是本文 $\tau$ 只在 seed 0 上计算、而 FCE 率用 5-seed 集成报告的原因。

**最后一条，也是最容易被忽略的一条：恒等式的稳健性不等于口径的稳健性。** 换成共享 $\Sigma$ 马氏后，恒等式仍是 0/4 926 例外，但 FCE 集合从 953 帧变成 1 109 帧，两者只重合 561 帧（Jaccard 0.374）。也就是说，**「$d_t<d_p\iff\tau<\frac{1}{2}$」这个几何事实对度量稳健，而「哪些帧算 FCE」对度量完全不稳健**。把前者当作后者的证据，正是 6.7 那条路径必然失败的原因，也是 5.5 中"马氏距离解耦成功、增量仍为零"能同时成立的原因。

"""
key = "### 6.4 方向不对称"
k = s.find(key)
assert k > 0
s = s[:k] + SEC631 + s[k:]

# ============================================================ 3. 附录 C
th = json.load(open("results/summary_paper_theory.json", encoding="utf-8"))
rows = []
for r in sorted(th["pairs"], key=lambda r: -abs(r["cos"])):
    rows.append("| %s–%s | %+.3f | %.3f | %.2f |" % (r["a"], r["b"], r["cos"],
                                                    r["rel_offset"], r["L"]))
TABLE_C2 = "\n".join(rows)

APP = r"""## 附录 C　引理 1 的证明补完与适用边界

### C.1 代数形式

将 $d_t^{2}-d_p^{2}$ 直接展开：

$$d_t^{2}-d_p^{2}=2x^{\top}(\mu_B-\mu_A)-\left(\lVert\mu_B\rVert^{2}-\lVert\mu_A\rVert^{2}\right)=2L\,(x-m)^{\top}u ,$$

其中用到 $\lVert\mu_B\rVert^{2}-\lVert\mu_A\rVert^{2}=(\mu_B-\mu_A)^{\top}(\mu_B+\mu_A)=2L\,u^{\top}m$。代回定义 1：

$$\tau(x)=\frac{2L(x-m)^{\top}u+L^{2}}{2L^{2}}=\frac{1}{2}+\frac{(x-m)^{\top}u}{L} .$$

$\tau$ 是 $x$ 的**仿射函数**：等 $\tau$ 面是法向为 $u$ 的平行超平面族，$\tau=\frac{1}{2}$ 即中垂面。这与 6.3 的余弦定理证明互为验证（两条路径给出的表达式恒等，可当作对推导的独立校验）。

### C.2 命题 2（线性 softmax 的有效锚点）

设 $A,B$ 的成对边界由 logits 给出：$z_c=w_c^{\top}x+b_c$，边界 $z_A=z_B$ 即

$$n^{\top}x=\kappa,\qquad n=w_A-w_B,\quad\kappa=b_B-b_A .$$

对任意 $\rho>0$，取

$$a=m_H-\frac{\rho}{2}\hat n,\quad b=m_H+\frac{\rho}{2}\hat n,\quad m_H=\frac{\kappa}{\lVert n\rVert^{2}}n,\quad \hat n=\frac{n}{\lVert n\rVert} .$$

则 $a,b$ 的中垂面恰为 $n^{\top}x=\kappa$（因 $b-a=\rho\hat n$ 且中点为 $m_H$），且

$$\lVert x-a\rVert^{2}-\lVert x-b\rVert^{2}=2\rho\,(x-m_H)^{\top}\hat n=\frac{2\rho}{\lVert n\rVert}\left(n^{\top}x-\kappa\right),$$

故 $\lVert x-a\rVert<\lVert x-b\rVert\iff n^{\top}x<\kappa\iff$ 模型更偏向 $B$。**任一线性 softmax 的成对边界都是某对锚点的中垂面**，引理 1 因此对线性 softmax 精确成立——只是要用 $(a,b)$ 而不是 $(\mu_A,\mu_B)$。

**何时锚点等于类均值。** 需同时满足 $n\parallel(\mu_B-\mu_A)$ 与 $n^{\top}m=\kappa$（边界过中点）。两个条件一般都不成立：本文实测 $\cos$ 为 0.699–0.904、偏移 0.05–0.44 个半间距（表 C.2）。这一偏离看似不大（判决一致率 0.80–0.90），但它改判的恰好是**贴近边界的样本**——而 FCE 就是这批样本。

**局部化。** 对任何光滑边界 $g(x)=0$，在 $x_0$ 附近用 $\nabla g(x_0)$ 代替 $n$，引理在局部成立；曲率越大，成立的范围越小。这就是表 C.1 中 QDA 与 kNN 只在错误帧失效、而在全样本上失效率只有 3%–5% 的原因。

### C.3 命题 3（线性度量不变性）

设 $T\in\mathbb{R}^{D\times D}$ 可逆，$d_c=\lVert T(x-\mu_c)\rVert$。令 $y=Tx$、$\nu_c=T\mu_c$，则 $y$ 空间是标准欧氏问题，由引理 1 直接得

$$d_t<d_p\iff \tau_T(x)<\frac{1}{2},\qquad \tau_T(x)=\frac{1}{2}+\frac{(x-m)^{\top}T^{\top}T\,(\mu_B-\mu_A)}{L_T^{2}},\quad L_T=\lVert T(\mu_B-\mu_A)\rVert .$$

取 $T=\Sigma^{-1/2}$ 即得共享协方差的马氏版本：

$$\tau_\Sigma(x)=\frac{1}{2}+\frac{(x-m)^{\top}\Sigma^{-1}(\mu_B-\mu_A)}{(\mu_B-\mu_A)^{\top}\Sigma^{-1}(\mu_B-\mu_A)} .$$

实用含义：**标准化、PCA 白化、LDA 投影等任何可逆线性预处理都不破坏恒等式**（实测 0/4 926）；只有随类别变化的度量才破坏它。这也说明 5.5 里"马氏距离解耦成功、增量仍为零"与 6.3 的恒等式并不矛盾——前者换了度量，后者换了锚点。

### C.4 表 C.1 的构造细节

QDA 一行：每类协方差由训练集该类样本估计，向对角收缩 10%、加 $10^{-6}$ 岭；判别函数含 $-\frac{1}{2}\log\lvert\Sigma_c\rvert$ 与经验类别先验，是真正用于判决的量，而非仅比较二次距离。kNN 一行：$k=25$，以测试样本到该类第 25 近邻的欧氏距离代替到中心的距离，构成分段边界。两者的"不一致"定义为：判据自身的偏好方向与 $\tau<1/2$ 的符号不同。

本文 CNN 一行单独说明：恒等式对它**仍精确**（因为 FCE 由 $d_t<d_p$ 定义，与判决函数无关），但它与最近中心判决的一致率只有 0.904（单划分）/ 0.800（LOSO），说明有效锚点偏离类均值。行内不给"不一致率"，因为两种量的分母不同，混在一起会误导。

### C.5 表 C.2　线性头与类均值中垂面的偏离（10 对）

| 对 | $\cos(n,\Delta\mu)$ | 偏移（半间距） | 中心距 $L$ |
|---|---|---|---|
__TABLE_C2__

偏移定义为 $\lvert n^{\top}m-\kappa\rvert/(\lVert n\rVert\,L/2)$：判决面在自身法向上偏离均值中垂面的距离，以半个中心距为单位。10 对中位 $\cos$ 0.821、中位偏移 0.17；偏移最大的是 W–N1（0.44），恰是方向性 FCE 率最高的一对（N1→W 44.3%）。只有 10 个点，此处不作显著性推断，仅作为"锚点偏离与 FCE 率同向"的线索记录。

### C.6 复现

`PYTHONPATH= $PY src/paper_theory_check.py`，输出 `results/summary_paper_theory.json`（约 2 min）。

""".replace("__TABLE_C2__", TABLE_C2)

k = s.find("## 参考文献")
assert k > 0
s = s[:k] + APP + s[k:]

# ============================================================ 4. 摘要与其它改动
rep = [
    ("我们给出一个恒等式：以 τ 记误判样本在\"真类中心→预测类中心\"轴上的相对投影，则 FCE ⟺ τ < 0.5，逐样本 4 717/4 717 成立。",
     "我们证明（附录 C）一个恒等式：以 τ 记误判样本在\"真类中心→预测类中心\"轴上的相对投影，则只要两个距离同源于一个与类别无关的线性度量，FCE ⟺ τ < 0.5——这是代数恒等式而非经验规律，实测 4 717/4 717 成立，换成类各自度量或非线性边界时 3%–5% 的样本不再满足。"),
    ("We prove an identity: with τ the relative projection of a misclassified sample onto the true-centroid→predicted-centroid axis, FCE ⟺ τ < 0.5, holding for 4,717/4,717 samples.",
     "We prove (Appendix C) that, with τ the relative projection of a misclassified sample onto the true-centroid→predicted-centroid axis, FCE ⟺ τ < 0.5 whenever both distances share one class-independent linear metric. This is an algebraic identity, not an empirical regularity: it holds for 4,717/4,717 samples and fails for 3–5% of samples under class-specific or nonlinear boundaries."),
    ("8. **FCE 的判据依赖欧氏距离。** 换成马氏距离或分类器决策函数，分界线会移动。6.3 的恒等式在任意中心式判据下成立（只需把 $d$ 换成对应度量），但\"谁算 FCE\"会变。",
     "8. **引理 1 依赖\"度量同源\"，而 FCE 的口径比引理更脆弱。** 恒等式对任何与类别无关的线性度量精确成立（欧氏、共享协方差马氏、任意可逆线性预处理；命题 3，实测 0/4 926），对类各自度量（QDA）与非线性边界不成立（全样本 3.2%–4.7%、错误帧内 21%–31% 与 $\\tau<\\frac{1}{2}$ 不一致）。同时，恒等式稳健不等于口径稳健：换成马氏后 FCE 集合从 953 帧变 1 109 帧，只重合 561 帧。本文因此固定\"欧氏 + 训练集全量均值\"这一口径，并在 6.3.1 写明其解释力边界。"),
    ("τ 恒等式（4 717/4 717）说明每对的 FCE 率就是判据开火的位置",
     "引理 1（附录 C；4 717/4 717 成立，且在共享线性度量下形式不变）说明每对的 FCE 率就是判据开火的位置"),
]
for a, b in rep:
    assert s.count(a) == 1, a[:40]
    s = s.replace(a, b)

# 符号表
old = "| $\\tau$ | 样本在\"真类中心→预测类中心\"轴上的相对投影，FCE ⟺ τ<0.5 |"
new = ("| $\\tau$ | 样本在\"真类中心→预测类中心\"轴上的相对投影，FCE ⟺ τ<0.5（引理 1） |\n"
       "| $u,\\,m$ | 轴单位向量 $u=(\\mu_B-\\mu_A)/L$、轴中点 $m=(\\mu_A+\\mu_B)/2$ |\n"
       "| $\\theta$ | $x-\\mu_A$ 与轴的夹角；$\\tau=d_t\\cos\\theta/L$ |\n"
       "| $T,\\,\\Sigma$ | 度量映射 $d=\\lVert T(\\cdot)\\rVert$；共享协方差 $\\Sigma$，$T=\\Sigma^{-1/2}$ 时为马氏 |")
assert s.count(old) == 1
s = s.replace(old, new)

open(P, "w", encoding="utf-8").write(s)
print("written, chars:", len(s))
print("6.3.1:", "### 6.3.1" in s, "| 附录 C:", "## 附录 C" in s)
print("图号:", __import__("re").findall(r"\*\*图 (\d+)\*\*", s))

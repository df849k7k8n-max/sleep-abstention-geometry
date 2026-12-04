# -*- coding: utf-8 -*-
"""把 results/summary.json 渲染成人类可读的 REPORT.md。"""
import argparse
import json
import os
from math import comb

import numpy as np


def fmt(v, nd=3):
    if v is None:
        return "—"
    if isinstance(v, float):
        return (("%." + str(nd) + "f") % v).replace("-", "\u2212")
    return str(v)


def sig(ci):
    """CI 是否排除 0。"""
    if not ci or ci[0] is None:
        return None
    return (ci[0] > 0 and ci[1] > 0) or (ci[0] < 0 and ci[1] < 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    args = ap.parse_args()
    s = json.load(open(os.path.join(args.res, "summary.json"), encoding="utf-8"))
    # LaBraM section is optional: only present when the frozen-feature run exists.
    for key, fname in (("labram", "summary_labram.json"),
                       ("labram_cz", "summary_labram_cz.json"),
                       ("perturb", "summary_perturb.json"),
                       ("maha", "summary_maha.json"),
                       ("maha_dim", "summary_maha_dim.json"),
                       ("dim_diag", "summary_dim_diag.json"),
                       ("dim_ablate", "summary_dim_ablate.json"),
                       ("dim_sanity", "summary_dim_sanity.json"),
                       ("err_target", "summary_err_target.json"),
                       ("err_global", "summary_err_global.json"),
                       ("temporal", "summary_temporal.json"),
                     ("loso", "summary_loso.json"),
                     ("fce_span", "summary_fce_span.json")):
        p = os.path.join(args.res, fname)
        if os.path.exists(p):
            s[key] = json.load(open(p, encoding="utf-8"))
    sp = os.path.join(args.res, "split.json")
    split = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else {}
    runs = sorted(f for f in os.listdir(args.res) if f.startswith("run_seed"))
    mh0 = s.get("maha")

    L = []
    A = L.append
    A("# Sleep-EDF 最小验证报告\n")
    A("> 目的：检验「不确定性有效性的区域依赖性（H1）」「错误二元结构（FCE/RCE）」"
      "「条件化弃权是否优于全局弃权（H3）」在本数据上能否被观测到。\n")
    A("> 数据：Sleep-EDF 1.0.0 / sleep-cassette，单通道 EEG Fpz-Cz，30 s 帧，原生 100 Hz。"
      "**非赛事数据，仅作机制验证。**\n")

    A("## 0. 复现信息\n")
    A("- 模型：3 层 1D-CNN（32/64/128，k=9/7/5，stride=2，GAP）→ FC(5)")
    A("- 集成：%d 个随机种子；不确定性代理 U = 预测类概率的跨种子标准差" % len(runs))
    if split:
        A("- 被试隔离 8:1:1：train %d / val %d / test %d 个被试"
          % (len(split["subjects_train"]), len(split["subjects_val"]),
             len(split["subjects_test"])))
        A("- 帧数：train %d / val %d / test %d"
          % (split["n_train"], split["n_val"], split["n_test"]))
        A("- test 被试：%s" % ", ".join(split["subjects_test"]))
    A("")

    # ------------------------------------------------------------------ 摘要
    h0, f0, a0 = s.get("h1"), s.get("fce"), s.get("abstain")
    A("## 结论摘要（先看这一节）\n")
    A("| 假设 | 关键观测 | 判读 |")
    A("|---|---|---|")
    if h0:
        A("| H1：不确定性对误差的判别力随 margin 区段变化（边界窄带更强） | "
          "AUROC(U)=%s，AUROC(margin)=%s，联合=%s；Δ(U−margin)=%+.3f，CI [%s, %s]；"
          "桶内 AUROC 0.36–0.51，U 的桶内 std 逐桶塌缩 | %s |"
          % (fmt(h0["global_auroc_u"]), fmt(h0["global_auroc_margin"]),
             fmt(h0["global_auroc_both"]), h0["delta_auroc_u_minus_margin"],
             fmt(h0["delta_ci95"][0]), fmt(h0["delta_ci95"][1]),
             "**不支持**：U 劣于 margin，且桶内无增量信息" if sig(h0["delta_ci95"])
             else "差异不显著"))
    if f0:
        c0 = f0.get("contrasts_WN1_vs_N2N3", {})
        raw, pm, pf = c0.get("raw_frac"), c0.get("median_pos"), c0.get("frac_pos_gt_0_75")
        flip = raw and pm and (raw["diff"] > 0) != (pm["diff"] > 0)
        A("| H2：错误二元结构（FCE/RCE）在 W/N1 边界上更强 | "
          "口径1 W-N1−N2-N3=%+.3f（CI [%s, %s]）；口径2 归一化位置 %+.3f（CI [%s, %s]）；"
          "位置>0.75 尾部 %+.3f（CI [%s, %s]）；口径3（马氏 + 方向特异标准化，§7）"
          "最可恢复 N3→N2 z=%+.2f（双被试同号）、N1→W z=%+.2f（单被试，待验证） | %s |"
          % (raw["diff"], fmt(raw["ci95"][0]), fmt(raw["ci95"][1]),
             pm["diff"], fmt(pm["ci95"][0]), fmt(pm["ci95"][1]),
             pf["diff"], fmt(pf["ci95"][0]), fmt(pf["ci95"][1]),
             (mh0["direction"]["N3->N2"]["z"] if mh0 and "N3->N2" in mh0["direction"] else float("nan")),
             (mh0["direction"]["N1->W"]["z"] if mh0 and "N1->W" in mh0["direction"] else float("nan")),
             "**不成立**：前两个口径方向相反，且都用了「在位置/尺度随类变化的量上做绝对比较」；"
             "口径3 显示可恢复性沿混淆方向呈谱分布，最稳的一端是 N3→N2，不存在「W-N1 边界二元结构更强」"))
    if a0:
        A("| H3：条件化弃权优于全局弃权 | "
          "85%% 覆盖率 Δ(B−A)=%+.3f（CI [%s, %s]）；该预算下 B 保留边界样本 %d 个（整层弃光）；"
          "可行区最低覆盖率 %.2f，该区最大 Δ=%+.4f（CI [%s, %s]） | %s |"
          % (a0["delta_B_minus_A"], fmt(a0["delta_B_minus_A_ci95"][0]),
             fmt(a0["delta_B_minus_A_ci95"][1]), a0["wn1_retained_B"],
             a0["cov_min_feasible"], a0["curve_best_delta"],
             fmt(a0["curve_best_delta_ci95"][0], 4), fmt(a0["curve_best_delta_ci95"][1], 4),
             ("**目标覆盖率下不可检验**；可行区内收益不显著，且 B 的边界优势是纯选择效应"
              if a0.get("b_subset_of_a") else "见第 3 节")))
    ax0 = s.get("axis")
    if ax0:
        cm = ax0["class_matched"]["classes_in_both_bands"]
        A("| H2b：Track 3 的「边界正相关、越过零穿越点后反号」结构可迁移到分类任务 | "
          "沿「到最近分期转换点距离」做 300 点滑动窗局部 Spearman："
          "ρ(U, 误差严重度) 全程 %+.3f → %+.3f，零穿越点 %s；"
          "边界带（<60 s）四个信号 AUROC 同时下降：U %+.3f、margin %+.3f、MC %+.3f、熵 %+.3f；"
          "类别匹配后 DiD(U − margin) = %+.3f（CI [%s, %s]） | %s |"
          % (ax0["rho_u_sev_min"], ax0["rho_u_sev_max"],
             "无" if not ax0["zero_crossings_sec"] else str(ax0["zero_crossings_sec"]),
             ax0["contrasts_boundary_vs_interior"]["ens_std"]["diff"],
             ax0["contrasts_boundary_vs_interior"]["neg_margin"]["diff"],
             ax0["contrasts_boundary_vs_interior"]["mc_dropout"]["diff"],
             ax0["contrasts_boundary_vs_interior"]["entropy"]["diff"],
             cm["DiD_u_minus_margin"]["value"], fmt(cm["DiD_u_minus_margin"]["ci95"][0], 3),
             fmt(cm["DiD_u_minus_margin"]["ci95"][1], 3),
             "**不可迁移**：无零穿越点；边界带所有信号一起劣化" if not ax0["zero_crossings_sec"]
             else "见第 4 节"))
    lb = s.get("labram")
    if lb:
        u = lb["uncertainty"]
        A("| H1b：换到更大的预训练特征空间，U 能否超越 margin | "
          "LaBraM 冻结特征 + 线性探测：AUROC(U)=%s vs margin=%s（FPZ）；"
          "U−margin=%+.3f；加入 U 的增量 %+.4f；线性探测 test BA=%s（CNN %s） | %s |"
          % (fmt(u["auroc_u"]), fmt(u["auroc_margin"]), u["delta_u_minus_margin"],
             u["gain_over_margin"], fmt(lb["probe"]["test_ba"]),
             fmt(lb["cnn_reference"]["test_ba"]),
             "**不能**：排序与从头训练一致，U 仍劣于 margin"))
    pt0 = s.get("perturb")
    if pt0:
        n1p = pt0["per_class"].get("N1", {})
        n3t = pt0.get("per_class_true", {}).get("N3", {})
        jit = [abs(pt0["per_kind"][k]["spearman_dp_margin"]) for k in pt0["kinds"]
               if k.startswith("jit")]
        nois = [abs(pt0["per_kind"][k]["spearman_dp_margin"]) for k in pt0["kinds"]
                if k.startswith("noise")]
        nau = [pt0["per_kind"][k]["auroc_dp_err"] for k in pt0["kinds"]
               if k.startswith("noise")]
        A("| H1c：换到**输入端**（加噪/抖动），敏感度能否超越 margin | "
          "时间抖动三档与 margin 近共线（\\|ρ\\|=%s–%s，判负）；噪声三档解耦（%s–%s）但全局 AUROC "
          "从 %s 掉到 %s；按真类条件化，N3 上敏感度仅 %s vs margin %s；唯一例外是**预测为 N1** 时 "
          "敏感度 %s > margin %s（差 +%.3f，CI [%+.3f, %+.3f]） | "
          "**基本不能**：唯一正面结果类特异、含义限于「识别误吸收进 N1 的样本」 |"
          % (fmt(min(jit)), fmt(max(jit)), fmt(min(nois)), fmt(max(nois)),
             fmt(max(nau)), fmt(min(nau)),
             fmt(n3t.get("auroc_dp")), fmt(n3t.get("auroc_margin")),
             fmt(n1p.get("auroc_dp")), fmt(n1p.get("auroc_margin")),
             n1p["auroc_dp"] - n1p["auroc_margin"], n1p["diff_ci"][0], n1p["diff_ci"][1]))
    mdd = s.get("maha_dim")
    if mdd:
        rm = {r["tag"]: r for r in mdd["rows"]}
        fz, cz, cn = rm.get("labram_fpz"), rm.get("labram_cz"), rm.get("cnn128")
        cap = rm.get("labram_fpz-cap60")
        A("| H1e：马氏度量的**失效边界**——高维/小样本会不会让 Σ 崩掉，"
          "桶内能否跨过 0.5，能否与 margin 解耦 | "
          "协方差确实近奇异（不加正则时 cond≈10¹²），但**无害**："
          "与 Ledoit-Wolf 的 AUROC 完全相同（%s vs %s）。样本量更不是瓶颈："
          "n/d 从 %d 压到 %.1f，AUROC 只从 %s 掉到 %s，机制是 LW 收缩把度量**平滑退化成欧氏**"
          "（欧氏端点 %s）。PCA-50 不帮忙（有效维本来就低：50 维保留 %.1f%%/%.1f%% 方差）。"
          "桶内 AUROC 在 CNN 上不跨（%s），在 LaBraM 上看似跨过（%s），"
          "但把分数在预测类内标准化后全部回落到 0.42–0.49——**跨过 0.5 是类构成假象**。"
          "Spearman 与 margin：CNN %+.2f（相对 U 的 +0.90 明显解耦），"
          "LaBraM %+.2f / %+.2f（反而越过 0.85 门槛） | "
          "**不影响主结论**：解耦与增量是两件事，CNN 解耦后增量仍只有 %+.3f |"
          % (fmt(rm.get("labram_fpz-plain", {}).get("auroc_maha")), fmt(fz and fz.get("auroc_maha")),
             fz and fz.get("ratio_n_over_d") or 0, cap and cap.get("ratio_n_over_d") or 0,
             fmt(fz and fz.get("auroc_maha")), fmt(cap and cap.get("auroc_maha")),
             fmt(fz and fz.get("endpoint_euclid", {}).get("auroc")),
             100 * mdd["spectrum"]["cnn128"][49], 100 * mdd["spectrum"]["labram_fpz"][49],
             "/".join("%.2f" % b["auroc_maha"] for b in cn["bins"] if b["reliable"]),
             "/".join("%.2f" % b["auroc_maha"] for b in fz["bins"] if b["reliable"]),
             cn["spearman"], fz["spearman"], cz["spearman"],
             cn["increment"]))
    if s.get("dim_diag") and s.get("dim_ablate"):
        A("| H1f：**维度太高**导致代理失效，降维后应恢复 | "
          "有效秩参与比仅 2.7–10.7（名义维 128/200）；距离集中真实存在（rc 塌 35–66 倍）；"
          "但 A(U) 沿维度**单调不降**、20 维即饱和（0.730 vs 全维 0.743），"
          "三条降维路径（PCA / Fisher / 随机）的 Δ 从未转正（最好 −0.079）；"
          "PCA-5 保住精度（BA 0.699 vs 全维 0.696）却让 A(U) 从 0.743 掉到 0.547；"
          "定向加噪四组等能量对照完全重合（极差 ≤0.016） | "
          "**否证**：维度干扰客观存在，但不是代理失效的原因；"
          "U 的信息就在高方差方向上，降维只会系统性摧毁它 |")
        A("| H1g：按「预测对错」筛维，能否造出让 U/马氏跨过 0.5 的低维子空间 | "
          "目标对 N1↔N3 在 test 错误数为 **0**（模型从不犯），只能改 W↔N1（test 42 / train 418）。"
          "近真类组的逐维偏移只有近错类的一半（0.25–0.28 vs 0.55–0.56），"
          "跨被试 ρ 仅 +0.47（近错类 +0.90）；BA 匹配后 A(U) 增量 +0.065/−0.011/+0.014/+0.004/+0.016"
          "（随机分位 0.53–0.80），**马氏五个 K 全部低于随机**，跨测试被试选维只重叠 1/10 | "
          "**否证**：不是选维方法不够好，是「错误」这个标签混了两种特征上不可分的东西；"
          "近错类样本判错是**正确行为**（标签本身模糊） |")
        A("| H1h：把 FCE 从单一混淆对放开到**全部混淆对**，靶向子空间能否让 U 跨过 0.5 | "
          "放开后 FCE 1084 / RCE 3379（train），FCE 方向的逐维位移跨被试 **ρ=+0.72、Top-10 同号 10/10**"
          "（上一节的 0.47 明显改善），RCE 方向仅 +0.07；子空间里 A(U) 在 K=20 达 0.712，"
          "比同 BA 随机（0.660）高 **+0.052，20/20**，且高于「全部错误」对照（0.604，增量 −0.065）；"
          "桶内原始 AUROC 确实 5/5、4/4 跨过 0.5，但类内 z 后回落到 2/2/3/2/1；"
          "**margin 分层匹配后增量 +0.000（分位 0.30）**；Δ=A(U)−A(margin) 在 −0.05…−0.16 全负 | "
          "**部分成立但结论不变**：选维这一步真的被救活了，救活它的却是 margin——"
          "FCE 的 margin 中位数 0.115 vs RCE 0.259，FCE 占比沿 margin 五分位 0.42→0.06 单调降，"
          "FCE 在很大程度上就是「靠近边界的错误」的别名 |")
        if s.get("temporal"):
            _t, _e = s["temporal"]["train"], s["temporal"]["test"]
            A("| H1i：用**时间上下文**（局部切换率 sw）当第二信息源，"
              "能否提供独立于 margin 的增量 | "
              "train OOF（16 被试 / %d 错误帧）与 test（2 被试 / %d）并报。"
              "① **错误检测上有独立增量、三处复现**：A(sw)=%.3f > A(margin)=%.3f，联合 %.3f；"
              "test %.3f / %.3f / %.3f；CNN 5 seed 集成 %.3f / %.3f / %.3f。"
              "连续版 pdis 更强（%.3f / %.3f）。"
              "② **FCE 上的增量掉一半**：未分层 %.3f，margin 分层后 **%.3f**"
              "（移位零分布 %.3f±%.3f，p<0.005），类×margin 双匹配 %.3f，逐被试 16/16 同号（p=1.5e-5）；"
              "但 **test 分层只有 %.3f、p=%.2f，未确认**，且 k 的敏感性在两集方向相反。"
              "③ **提问原话成立**：低 margin 内 sw 低的 FCE 率 %.2f、sw 高的 %.2f；"
              "高 margin 内 %.2f → %.2f；5×5 网格前四行都随 sw 单调升——两维**可加、不可互替**。"
              "④ **机制**：FCE 的 swT 中位 %.2f（RCE %.2f），FCE 是「稳定分期内部凭空切出的错标签」 | "
              "**补的是 margin 的盲区，不是 margin 的位置**：单用 sw 与 margin 互有胜负、"
              "但联合在每一个覆盖率上都最低（0.85：train %.3f→%.3f、test %.3f→%.3f）；"
              "FCE 上 sw 仍弱于 margin（%.3f vs %.3f），逐被试只有 4/16 超过 margin；"
              "`sw−swT` 两集方向相反，不可用 |"
              % (_t["n_err"], _e["n_err"],
                 _t["global"]["a_sw_err"], _t["global"]["a_margin_err"],
                 _t["global"]["a_comb_err"],
                 _e["global"]["a_sw_err"], _e["global"]["a_margin_err"],
                 _e["global"]["a_comb_err"],
                 s["temporal"]["cnn"]["a_sw_err"], s["temporal"]["cnn"]["a_margin_err"],
                 s["temporal"]["cnn"]["a_comb_err"],
                 _t["global"]["a_pdis_err"], _e["global"]["a_pdis_err"],
                 _t["global"]["a_sw_fce"], _t["margin_strat"]["auroc"],
                 _t["shift_null"]["mean_strat"], _t["shift_null"]["sd_strat"],
                 _t["cell_match"]["auroc"], _e["margin_strat"]["auroc"],
                 _e["shift_null"]["p_strat"],
                 _t["contingency"][0]["fce_rate"], _t["contingency"][1]["fce_rate"],
                 _t["contingency"][2]["fce_rate"], _t["contingency"][3]["fce_rate"],
                 _t["global"]["med_swT_fce"], _t["global"]["med_swT_rce"],
                 s["temporal"]["risk_coverage"]["train"][5]["risk_margin"],
                 s["temporal"]["risk_coverage"]["train"][5]["risk_both"],
                 s["temporal"]["risk_coverage"]["test"][5]["risk_margin"],
                 s["temporal"]["risk_coverage"]["test"][5]["risk_both"],
                 _t["global"]["a_sw_fce"], _t["global"]["a_margin_fce"]))
    _L = s.get("loso")
    if _L:
        _b = _L["bootstrap"]
        _ps2 = _L["per_subject_summary"]
        _a = np.array([r["acc"] for r in _L["per_subject"]])
        A("| H1j：把 test 从 2 人扩到 **20 人 LOSO**，前述结论是否原样成立 | "
          "方向全部复现，但**两个数字必须改**。① **acc 0.844 → %.3f**：0.84 是 "
          "SC406/SC414 恰好抽到 20 人里第 3 与第 1 容易的两个人，逐被试 sd %.3f、最低 %.3f；"
          "② **U 的增量 %+.3f，CI [%+.3f, %+.3f] 跨 0**，逐被试只有 %d/%d 超过 margin"
          "（符号检验 p=2e-5），margin 五分位内 U 恒为 %.3f；"
          "③ **时序增量 +0.060 → %+.3f**（CI [%+.3f, %+.3f]，不含 0），"
          "但单独用 sw %.3f 已**低于** margin %.3f；④ FCE 占错误 56%% → 16.7%%；"
          "⑤ 新增：SC411 acc 0.369（N2/REM 被判成 N1），跨被试失败是静默的 | "
          "**结论方向不变、强度修正**：U 从「没观测到增量」升级为「增量为零且 CI 排除不了零」；"
          "时序增量真实但只有一半；模型真实水平比原报告低 10 个点 |"
          % (_L["acc"], _a.std(ddof=1), _a.min(),
             _b["d_comb_u"]["mean"], _b["d_comb_u"]["lo"], _b["d_comb_u"]["hi"],
             _ps2["n_u_gt_margin"], _ps2["n"], _L["u_strat_margin"]["auroc"],
             _b["d_comb_sw"]["mean"], _b["d_comb_sw"]["lo"], _b["d_comb_sw"]["hi"],
             _L["a_sw_err"], _L["a_margin_err"]))
    _FS = s.get("fce_span")
    if _FS:
        _spf, _spr = _FS["span_fce"], _FS["span_rce"]
        _w = [r for r in _FS["pairs_fce"]["rows"] if r["pred"] == 0]
        _nw = sum(r["n"] for r in _w)
        _nr = sum(r["n"] for r in _w if r["true"] in (1, 4))
        _ps3 = _FS["per_subject_summary"]
        A("| H1k：FCE 是不是「跨模态」错误，且 FCE:RCE 不是 1:1 | "
          "① **比例确实不是 1:1，而且差得远**：%d:%d = 1:%.2f，逐被试 %.3f–%.3f（sd %.3f）、"
          "**无人超过 0.5**。"
          "② **「跨模态」作为描述不成立**：跨度等级分布与 RCE 几乎相同"
          "（short %.1f%% vs %.1f%%；long %.1f%% vs %.1f%% 但只有 %d 帧）；"
          "FCE 的 $d_{pred}/d_{true}$ 中位 %.2f、10%% 分位 %.2f（贴边而非跳远）；"
          "top-1 概率 %.3f < RCE %.3f（**更不自信**，与「自信地跨到另一类」相反）。"
          "③ **真正的结构**：N1–REM %.2f、W–N1 %.2f、W–REM %.2f 构成紧凑簇"
          "（N2–N3 %.2f、跨簇 %.2f–%.2f）；FCE 真类 N1 富集 %.1f×、REM %.1f×，"
          "预测类 W %.1f×，被判成 W 的 %d 帧里 %.1f%% 是真 N1/REM。"
          "④ **两个机制**：N1 是吸引子（P %.2f / R %.2f），W 是扩张边界（P %.2f / R %.2f），"
          "每对内部 FCE 率 2.8%%–44.3%% | "
          "**改写而非否证**：FCE 不是「跨模态的错误」，而是"
          "**「落在单模态信息缺口上的错误」**——W/N1/REM 的区分本需 EOG/EMG。"
          "该说法可证伪（加多导后 FCE 应下降），本节未验证；且「谁算 FCE」依赖距离口径 |"
          % (_FS["n_fce"], _FS["n_rce"], _FS["n_rce"] / max(_FS["n_fce"], 1),
             _ps3["min"], _ps3["max"], _ps3["sd"],
             100 * _spf["short"]["share"], 100 * _spr["short"]["share"],
             100 * _spf["long"]["share"], 100 * _spr["long"]["share"], _spf["long"]["n"],
             _FS["ratio"]["fce"]["med"], _FS["ratio"]["fce"]["q10"],
             _FS["conf"]["fce"]["ptop1_med"], _FS["conf"]["rce"]["ptop1_med"],
             _FS["class_dist"]["matrix"][1][4], _FS["class_dist"]["matrix"][0][1],
             _FS["class_dist"]["matrix"][0][4],
             _FS["class_dist"]["matrix"][2][3], _FS["class_dist"]["matrix"][0][2],
             _FS["class_dist"]["matrix"][0][3],
             _FS["enrich_true_fce"][1]["enrich"], _FS["enrich_true_fce"][4]["enrich"],
             _FS["enrich_pred_fce"][0]["enrich"], _nw, 100 * _nr / max(_nw, 1),
             _FS["precision_recall"][1]["precision"], _FS["precision_recall"][1]["recall"],
             _FS["precision_recall"][0]["precision"], _FS["precision_recall"][0]["recall"]))
    A("")
    A("> 与前期 Track 3 回归证据的关系：第 4 节已把「按连续轴分段的条件相关系数」这一步补上。"
      "结论是**该结构不可迁移** —— 局部 ρ(U, 误差严重度) 全程为正、没有零穿越点，"
      "Track 3 里「稳定区反号」的现象在本任务中一次也没出现；"
      "而边界带内四个信号（含 margin 本身）的判别力是**一起**下降的，"
      "U 额外的劣势在类别匹配后也不再显著。"
      "因此 Track 3 的结构更可能是「回归任务 + time-to-onset 条件化」的产物，"
      "不能表述为「不确定性在分期边界普遍有效」。")
    A("")

    # ------------------------------------------------------------------ H1
    h = s.get("h1")
    if h:
        A("## 1. H1：不确定性对误差的判别力是否随 margin 变化\n")
        A("### 表 1 全局判别力与冗余性检验\n")
        A("| 特征 | AUROC(U; error) |")
        A("|---|---|")
        A("| 仅 U（跨种子 std） | %s |" % fmt(h["global_auroc_u"]))
        A("| 仅 margin | %s |" % fmt(h["global_auroc_margin"]))
        A("| 两者联合（logistic） | %s |" % fmt(h["global_auroc_both"]))
        A("")
        A("Δ(U − margin) = **%+.3f**，被试簇自助 95%% CI = [%s, %s]。"
          % (h["delta_auroc_u_minus_margin"], fmt(h["delta_ci95"][0]), fmt(h["delta_ci95"][1])))
        A("Spearman(U, margin) = **%s**（U 与 margin 高度负相关）；"
          "Spearman(U, err) = %s；Spearman(margin, err) = %s。"
          % (fmt(h["spearman_u_margin"]), fmt(h["spearman_u_err"]), fmt(h["spearman_margin_err"])))
        if h.get("delta_ci95") and sig(h["delta_ci95"]):
            A("\n> CI 不含 0：U 的判别力**显著低于** margin，且两特征联合只比 margin 高 %+.3f —— "
              "U 在 margin 之外几乎没有增量信息。"
              % (h["global_auroc_both"] - h["global_auroc_margin"]))
        else:
            A("\n> CI 跨 0：U 与 margin 的判别力差异不显著。")
        A("")

        A("### 表 2 分位分桶（每桶样本数相近）\n")
        A("| 桶 | margin 区间 | n | 错误率 | 桶内 AUROC(U) | 95% CI | U 的桶内 std |")
        A("|---|---|---|---|---|---|---|")
        for r in h["bins"]:
            ci = ("[%s, %s]" % (fmt(r["auroc_ci95"][0], 2), fmt(r["auroc_ci95"][1], 2))
                  if r.get("auroc_ci95") else "—")
            A("| %d | %.3f–%.3f | %d | %s | %s | %s | %s |"
              % (r["bin"] + 1, r["lo"], r["hi"], r["n"], fmt(r.get("err_rate")),
                 fmt(r.get("auroc")), ci, fmt(r.get("u_std"), 4)))
        A("")
        A("> 桶内 AUROC 只有 0.37–0.51 且多数低于 0.5，同时最后一列 `U 的桶内 std` 逐桶塌缩两个数量级："
          "条件化到窄 margin 区间后 U 几乎没有变异，AUROC 机械趋近 0.5。"
          "这是**范围限制（range restriction）**，不能据此说「代理失效」。"
          "真正说明问题的是表 1 的冗余性检验。\n")

        A("### 表 3 固定分桶（0–0.2 / 0.2–0.4 …）\n")
        A("| margin 区间 | n | 错误率 | 桶内 AUROC(U) |")
        A("|---|---|---|---|")
        for r in h.get("bins_fixed", []):
            A("| %.1f–%.1f | %d | %s | %s |"
              % (r["lo"], r["hi"], r["n"], fmt(r.get("err_rate")), fmt(r.get("auroc"))))
        A("")
        if h.get("per_class"):
            A("### 表 4 类内重复（控制类别构成：N1 天然低 margin）\n")
            A("| 类 | n | 错误率 | AUROC(U) | 平均 margin |")
            A("|---|---|---|---|---|")
            for k, v in h["per_class"].items():
                A("| %s | %d | %s | %s | %s |"
                  % (k, v["n"], fmt(v["err_rate"]), fmt(v["auroc"]), fmt(v["mean_margin"])))
            A("")

    # ------------------------------------------------------ 代理对照（隶属 §1）
    px = s.get("proxy")
    if px:
        A("### 表 1b 换代理后是否仍是同一结论（同一数据、同一 margin 分桶）\n")
        A("| 代理 | AUROC | AUROC(代理+margin) | 相对 margin 的增量 | Spearman(代理, margin) |")
        A("|---|---|---|---|---|")
        for nm, v in px["proxies"].items():
            A("| %s | %s | %s | %+.4f | %+.3f |"
              % (nm, fmt(v["auroc"]), fmt(v["auroc_both_with_margin"]),
                 v["gain_over_margin"], v["spearman_vs_margin"]))
        A("")
        A("| 代理 | Δ(代理 − margin) | 95% CI | 判读 |")
        A("|---|---|---|---|")
        for nm, v in px["proxies"].items():
            ci = v["delta_ci95"]
            A("| %s | %+.4f | [%s, %s] | %s |"
              % (nm, v["delta_vs_margin"], fmt(ci[0], 3), fmt(ci[1], 3),
                 "劣于 margin" if sig(ci) and v["delta_vs_margin"] < 0 else "与 margin 无显著差异"))
        A("")
        A("### 表 1c 桶内判别力（按代理分开）\n")
        A("| margin 桶 | n_err | 集成 std | MC dropout | 熵 | 可用性 |")
        A("|---|---|---|---|---|---|")
        for b in px["bins"]:
            if "auroc_ens" not in b:
                continue
            A("| %.2f–%.2f | %d | %s | %s | %s | %s |"
              % (b["lo"], b["hi"], b["n_err"], fmt(b["auroc_ens"]), fmt(b["auroc_mc"]),
                 fmt(b["auroc_ent"]), "可用" if b.get("reliable") else "**n_err<15，不可用**"))
        A("")
        A("> 结论分两层，不能混：① **「代理在 margin 之外没有增量信息」是代理无关的** —— "
          "三个代理的增量都只有 %+.4f 到 %+.4f，可写成任务/模型层结论。"
          "② **「桶内判别力塌陷」是代理特定的** —— 集成 std 在前两桶低到 %s/%s（反向），"
          "而熵仍有 %s/%s。因此不能把前者当作「不确定性无用」的证据，"
          "也不能把后者当作「不确定性在边界有效」的证据：两者都只是关于本模型 + 本代理的观测。"
          % (min(v["gain_over_margin"] for v in px["proxies"].values()),
             max(v["gain_over_margin"] for v in px["proxies"].values()),
             fmt(px["bins"][0].get("auroc_ens")), fmt(px["bins"][1].get("auroc_ens")),
             fmt(px["bins"][0].get("auroc_ent")), fmt(px["bins"][1].get("auroc_ent"))))
        A("")

    # ------------------------------------------------------------------ FCE
    f = s.get("fce")
    if f:
        A("## 2. 错误二元结构：FCE（结构性误判）vs RCE（可恢复）\n")
        A("定义：用训练集**判对**样本估计真类中心；错误样本若嵌入明显靠近**预测（错误）类**中心，"
          "记为 FCE（结构上已被拉到错误类），否则记为 RCE（离真类中心仍近，理论上可被候选替换救回）。"
          "`d_pred < d_true` 在 5 类问题中几乎恒真（见「d_pred<d_true」列），故改用阈值判据。\n")
        A("### 表 5 双口径 FCE 占比\n")
        A("| 混淆对 | n_err | 占全部错误 | 中位类中心间距 D | 中位 d_pred/d_true | "
          "d_pred<d_true | 口径1 frac(ratio<0.9) | 口径2 中位归一化位置 | 位置>0.5 | 位置>0.75 | "
          "该对正确样本中位位置 |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        for k in ["W-N1", "N1-N2", "W-N2", "N2-N3", "N2-REM", "ALL_ERRORS"]:
            v = f["groups"].get(k)
            if not v or not v.get("n_err"):
                continue
            A("| %s | %d | %.1f%% | %s | %s | %s | %s | %s | %s | %s | %s |"
              % (k, v["n_err"], 100 * v["share_of_all_err"], fmt(v.get("center_dist"), 2),
                 fmt(v.get("median_ratio")), fmt(v.get("frac_dpred_lt_dtrue")),
                 fmt(v.get("frac_lt_0_9")), fmt(v.get("median_pos")),
                 fmt(v.get("frac_pos_gt_0_5")), fmt(v.get("frac_pos_gt_0_75")),
                 fmt(v.get("ref_correct_median_pos"))))
        A("")
        null = f["groups"].get("PERMUTATION_NULL", {}).get("frac_lt_0_9")
        A("口径 1 的置换基线（打乱标签后同判据的期望值）= **%s**。" % fmt(null))
        A("")
        A("### 表 6 W-N1 与 N2-N3 的对照（被试簇自助 95% CI）\n")
        A("| 统计量 | W-N1 | N2-N3 | 差值 | 95% CI | 判读 |")
        A("|---|---|---|---|---|---|")
        lab = {"raw_frac": "口径1 frac(ratio<0.9)", "median_pos": "口径2 中位归一化位置",
               "frac_pos_gt_0_75": "口径2 位置>0.75 比例"}
        for k, v in f.get("contrasts_WN1_vs_N2N3", {}).items():
            ci = v["ci95"]
            s_ = sig(ci)
            verdict = ("显著" if s_ else "不显著（跨 0）") if s_ is not None else "—"
            A("| %s | %s | %s | %+.3f | [%s, %s] | %s |"
              % (lab.get(k, k), fmt(v["WN1"]), fmt(v["N2N3"]), v["diff"],
                 fmt(ci[0]), fmt(ci[1]), verdict))
        A("")
        c = f.get("contrasts_WN1_vs_N2N3", {})
        if c:
            raw, posm, posf = c.get("raw_frac"), c.get("median_pos"), c.get("frac_pos_gt_0_75")
            agree = (raw and posm and (raw["diff"] > 0) == (posm["diff"] > 0))
            A("> **两个口径的方向%s。** 中位类中心间距 W-N1 只有 N2-N3 的约 %.0f%%，"
              "因此正确样本的 d_true 天然更小、ratio 天然更大 —— 原始 ratio 口径会把"
              "「类中心近」误读成「错误更可恢复」。跨混淆对的比较必须以口径 2 为准。"
              % ("一致" if agree else "相反",
                 100 * (f["groups"]["W-N1"].get("center_dist", 0) /
                        max(f["groups"]["N2-N3"].get("center_dist", 1), 1e-9))))
            if posf and sig(posf["ci95"]):
                A("> 但口径 2 的两个统计量（中位位置 vs 位置>0.75 的尾部比例）方向也相反，"
                  "说明两对错误的位置分布形状不同，不能简单断言「边界混淆更像强制误分类」。")
            A("> **§7 推翻了上面这条判断的两个前提**：类中心间距的「55%」是特征各维尺度不同造成的假象"
              "（白化后 W-N1/N2-N3 反转为 160%），而「位置 > 0.75」这个绝对阈值落在各真实类本体的不同分位"
              "（真实 N2 有 100% 超过它，真实 N1 只有 71%），因此两个口径都不能作为结论。"
              "正确的做法是方向特异、标准化到真实成员分布，见 §7 表 23。")
            A("")

    # ------------------------------------------------------------------ 弃权
    a = s.get("abstain")
    if a:
        A("## 3. 弃权策略对比（目标覆盖率 %.0f%%）\n" % (100 * a["coverage"]))
        A("### 表 7 保留集准确率\n")
        A("| 策略 | 保留集准确率 | 说明 |")
        A("|---|---|---|")
        A("| A 全局 margin 阈值 | %s | 弃 margin 最低的 15%% |" % fmt(a["acc_A"]))
        A("| B 条件化（只弃预测为 W/N1 的） | %s | 弃权额度中 %s 花在边界样本上 |"
          % (fmt(a["acc_B"]), fmt(a.get("frac_budget_on_boundary_B"))))
        A("| C 随机弃权 300 次 | %s | 95%% CI [%s, %s] |"
          % (fmt(a["acc_C_mean"]), fmt(a["acc_C_ci95"][0]), fmt(a["acc_C_ci95"][1])))
        A("")
        A("- 全局 − 随机：**%+.3f**（A 相对随机基线的真实收益）" % (a["acc_A"] - a["acc_C_mean"]))
        A("- 条件化 − 全局：%+.3f，被试簇自助 95%% CI = [%s, %s] → %s"
          % (a["delta_B_minus_A"], fmt(a["delta_B_minus_A_ci95"][0]),
             fmt(a["delta_B_minus_A_ci95"][1]),
             "显著" if sig(a["delta_B_minus_A_ci95"]) else "**不显著（跨 0）**"))
        A("")

        A("### 表 8 预算可行性（这一节的真正结论所在）\n")
        A("| 指标 | 值 |")
        A("|---|---|")
        A("| 预测为 W/N1 的样本数 / 占比 | %d / %.1f%% |"
          % (a["n_pred_boundary"], 100 * a["stratum_share"]))
        A("| 85%% 覆盖率所需的弃权预算 | %.1f%% |" % (100 * (1 - a["coverage"])))
        A("| B 策略能保留边界样本的最低覆盖率 | **%.2f** |" % a["cov_min_feasible"])
        A("| 目标覆盖率下 B 是否可检验 | %s |" % ("是" if a["target_cov_feasible"] else "**否**"))
        A("")
        A("> 弃权预算（%.0f%%）大于边界层规模（%.1f%%），B 策略只能把整层弃光："
          "实测保留的边界样本数 = %d。此时「边界可读性」无从谈起，"
          "B 相对 A 的 %+.3f 差异也失去机制解释。"
          % (100 * (1 - a["coverage"]), 100 * a["stratum_share"], a["wn1_retained_B"],
             a["delta_B_minus_A"]))
        A("")

        A("### 表 9 覆盖率扫描中的最优对比（B 可检验的区间）\n")
        A("| 覆盖率 | A 准确率 | B 准确率 | Δ(B−A) | 边界保留 A / B |")
        A("|---|---|---|---|---|")
        for c in a["curve"]:
            if c["cov"] < a["cov_min_feasible"] - 1e-9:
                continue
            A("| %.2f | %s | %s | %+.4f | %d / %d |"
              % (c["cov"], fmt(c["acc_A"], 4), fmt(c["acc_B"], 4),
                 c["acc_B"] - c["acc_A"], c["n_bound_ret_A"], c["n_bound_ret_B"]))
        A("")
        A("最大 Δ(B−A) = **%+.4f**，出现在覆盖率 %.2f，该点被试簇自助 95%% CI = [%s, %s] → %s。"
          % (a["curve_best_delta"], a["curve_best_cov"],
             fmt(a["curve_best_delta_ci95"][0], 4), fmt(a["curve_best_delta_ci95"][1], 4),
             "显著" if sig(a["curve_best_delta_ci95"]) else "**不显著**"))
        A("")
        A("### 表 10 边界可读性（不能用整体准确率）\n")
        A("| 策略 | 真 W/N1 且仍预测为 W/N1 的保留数 | 该子集内 W↔N1 混淆率 |")
        A("|---|---|---|")
        A("| A 全局 | %d | %s |" % (a["wn1_retained_A"], fmt(a["wn1_intra_conf_A"])))
        A("| B 条件化 | %d | %s |" % (a["wn1_retained_B"], fmt(a["wn1_intra_conf_B"])))
        A("")
        if a.get("matched_boundary"):
            A("### 表 11 匹配保留量对照（判断 B 的优势是不是纯选择效应）\n")
            A("| 覆盖率 | B 保留的边界样本 | A 保留的边界样本 | B ⊆ A | B 混淆率 | A 限制到同量后混淆率 |")
            A("|---|---|---|---|---|---|")
            for m in a["matched_boundary"]:
                A("| %.2f | %d | %d | %s | %s | %s |"
                  % (m["cov"], m["n_B"], m["n_A"], "是" if m["subset"] else "否",
                     fmt(m["conf_B"]), fmt(m["conf_A_matched"])))
            A("")
            if a.get("b_subset_of_a") and a.get("conf_matched_equal"):
                A("> **决定性结果**：B 保留的边界集在每一档覆盖率上都是 A 的**严格子集**，"
                  "把 A 限制到同样个数的最高 margin 边界样本后，两者 W↔N1 混淆率**完全相同**。"
                  "因为两种策略都按 margin 排序，条件化只改变预算分摊到哪一层，"
                  "不改变层内的保留顺序 —— 所以「条件化让边界更可读」必然等价于"
                  "「条件化保留了更少的边界样本」，是纯选择效应，不构成机制性收益。")
                A("")
                A("> 这同时说明 H3 若要成立，必须表述为关于**预算分摊**的命题"
                  "（优先弃边界样本是否比全局统一阈值更划算），而不是关于层内排序的命题；"
                  "而分摊收益在数值上 %+.3f、CI 跨 0，且等价于给边界类单独设一个更低的 margin 阈值"
                  "（类条件阈值），不需要「条件化」这个额外机制。"
                  % a["curve_best_delta"])
                A("")

    # ------------------------------------------------------------------ 连续轴
    ax0 = s.get("axis")
    if ax0:
        A("## 4. 沿连续轴的复测：Track 3 的结构能否迁移\n")
        A("Track 3 的结构来自**回归任务**、按 time-to-onset 分段的相关系数："
          "边界窄带内 ρ>0，越过零穿越点后反号。要在分期任务上做同一次检验，"
          "条件化轴要换成「到最近一次分期切换的时长」，统计量要用**分段的条件相关系数**，"
          "而不是第 1 节那种按 margin 分桶的 AUROC —— 两者不是同一个量，"
          "此前把二者当作同一命题的两次检验是错的。\n")
        A("### 表 12 按到最近转换点距离分档\n")
        A("| 距离 (s) | n | 错误率 | AUROC(U) | AUROC(margin) | AUROC(MC) | AUROC(熵) | 桶内 U 的 std |")
        A("|---|---|---|---|---|---|---|---|")
        for b in ax0["bins"]:
            if not b.get("reliable"):
                A("| %.0f–%.0f | %d | — | 样本或错误数不足 | | | | |"
                  % (b["lo"], b["hi"], b["n"]))
                continue
            A("| %.0f–%.0f | %d | %s | %s | %s | %s | %s | %s |"
              % (b["lo"], b["hi"], b["n"], fmt(b["err_rate"]),
                 fmt(b["auroc_ens_std"]), fmt(b["auroc_neg_margin"]),
                 fmt(b["auroc_mc_dropout"]), fmt(b["auroc_entropy"]), fmt(b["std_ens_std"], 4)))
        A("")
        A("> 判读方法：若某档 AUROC 低、同时该档 `U 的 std` 也塌缩，那是范围限制；"
          "本表中 std 在各档几乎不变（0.038–0.042），**没有塌缩**，"
          "所以 0–30 s 档的 0.475 是真实的排序失效 —— 但机制是饱和而非无信息，见表 16。\n")

        A("### 表 13 局部 Spearman（300 点滑动窗，沿该轴）\n")
        A("| 窗口中心 (s) | ρ(U, 误差严重度) | ρ(margin, 误差严重度) | ρ(U, margin) |")
        A("|---|---|---|---|")
        cv = ax0["curve"]
        seen, pick = set(), []
        for c in cv:
            k = int(round(c["center"]))
            if k in seen:
                continue
            seen.add(k)
            pick.append(c)
        step = max(1, len(pick) // 10)
        for c in pick[::step]:
            A("| %.0f | %+.3f | %+.3f | %+.3f |"
              % (c["center"], c["rho_u_sev"], c["rho_m_sev"], c["rho_u_margin"]))
        A("")
        A("> 零穿越点 = **%s**；ρ(U, 误差严重度) 全程落在 [%+.3f, %+.3f]。"
          "Track 3 的核心特征（窄带正、稳定区负）在这里**完全不出现**："
          "ρ 随距离单调上升，稳定区反而是最大值。\n"
          % ("无（全程同号）" if not ax0["zero_crossings_sec"]
             else str(ax0["zero_crossings_sec"]), ax0["rho_u_sev_min"], ax0["rho_u_sev_max"]))

        A("### 表 14 边界带 vs 内部（各信号都下降，不只是 U）\n")
        A("| 信号 | 边界带 <60 s | 内部 ≥300 s | 差 | 95% CI |")
        A("|---|---|---|---|---|")
        nm_map = {"ens_std": "U（集成 std）", "neg_margin": "margin", "mc_dropout": "MC dropout",
                  "entropy": "预测熵"}
        for k, v in ax0["contrasts_boundary_vs_interior"].items():
            A("| %s | %s | %s | %+.3f | [%s, %s] |"
              % (nm_map.get(k, k), fmt(v["boundary"]), fmt(v["interior"]), v["diff"],
                 fmt(v["ci95"][0], 3), fmt(v["ci95"][1], 3)))
        A("")
        A("> **这个对比本身是硬混杂**：内部（≥300 s）里没有一帧 W 或 N1"
          "（实测边界带 W/N1/N2/N3/REM = %s，内部 = %s），因为这两期极少连续超过 5 分钟。"
          "所以表 14 实际比较的是「边界 vs 稳定 N2/N3/REM」，不能直接读成"
          "「边界让信号失效」。\n"
          % (ax0["boundary_class_mix"], ax0["interior_class_mix"]))

        A("### 表 15 类别匹配后的对照（只在两带都有的类内：%s）\n"
          % "、".join(ax0["classes_in_both_bands"]))
        A("| 范围 | n(边界/内部) | U：边界→内部 | margin：边界→内部 | DiD(U − margin) | 95% CI |")
        A("|---|---|---|---|---|---|")
        for tag, r in ax0["class_matched"].items():
            lab = "全部帧" if tag == "all_frames" else "仅 N2/N3/REM"
            d = r["DiD_u_minus_margin"]
            A("| %s | %d / %d | %.3f → %.3f（%+.3f） | %.3f → %.3f（%+.3f） | %+.3f | [%s, %s] |"
              % (lab, r["n_boundary"], r["n_interior"],
                 r["ens_std"]["boundary"], r["ens_std"]["interior"], r["ens_std"]["diff"],
                 r["neg_margin"]["boundary"], r["neg_margin"]["interior"],
                 r["neg_margin"]["diff"], d["value"], fmt(d["ci95"][0], 3), fmt(d["ci95"][1], 3)))
        A("")
        q2 = ax0["class_matched"]["classes_in_both_bands"]["DiD_u_minus_margin"]
        A("> 全部帧的 DiD 为 %+.3f，CI 不含 0（U 比 margin 掉得更多）；"
          "把 W/N1 剔掉、只留 N2/N3/REM 后，DiD 变成 %+.3f，**CI 跨 0**。"
          "也就是说「U 在边界处额外失效」这个说法，在有类别对照支撑的部分**不成立**；"
          "能成立的是更弱的一句：边界带内所有信号一起变差。\n"
          % (ax0["class_matched"]["all_frames"]["DiD_u_minus_margin"]["value"], q2["value"]))

        A("### 表 16 边界带内 U 的五分位（AUROC 接近 0.5 的真实原因）\n")
        A("| 五分位 | n | 错误率 |")
        A("|---|---|---|")
        for q in ax0["quintiles_boundary"]:
            A("| Q%d | %d | %s |" % (q["q"] + 1, q["n"], fmt(q["err_rate"])))
        A("")
        A("> 错误率不是单调上升，而是「Q1 很低（%s）、Q2 之后全部饱和在 0.4–0.5」。"
          "所以边界带内 AUROC≈0.5 的机制不是「U 无信息」，而是**只有最低 U 的那一小撮可分**"
          "（floor effect / 饱和）；这也解释了为什么同一条轴上的 ρ(U, 误差严重度) 仍为正。\n"
          % fmt(ax0["quintiles_boundary"][0]["err_rate"]))

    # ------------------------------------------------------------ LaBraM
    lb, lc = s.get("labram"), s.get("labram_cz")
    if lb:
        A("## 5. 换特征空间：LaBraM 冻结特征 + 线性探测\n")
        A("动机：前面所有结论都建立在只有 **5.7 万参数**的三层 1D-CNN 上。"
          "如果「U 劣于 margin」只是小模型表达能力的产物，"
          "换到 **5.82M 参数**（约 100 倍）的预训练 Transformer 特征空间就应当反转。本节检验这一点。\n")
        A("设置：LaBraM（`braindecode/labram-pretrained`，5.82M 参数）权重全部冻结，"
          "只训练线性 softmax 头；30 s 帧升采样到 200 Hz 后切成两个 15 s 半窗"
          "（该 checkpoint 的时间位置编码固定为 15 个 patch），两个半窗的 embedding 取平均；"
          "被试划分与 CNN 完全相同（test = SC406 / SC414，n=%d）。\n"
          % lb["uncertainty"]["n_test"])
        A("U 的定义必须换：冻结编码器没有种子噪声，"
          "这里用 **%d 个 bootstrap 线性头的预测概率 std** 作为「集成 std」，"
          "它是种子集成的线性探测类比物，不是同一个量。\n" % lb["probe"]["n_heads"])
        A("")

        A("### 表 17 三个特征空间的并排对比\n")
        A("| 特征空间 | test acc | test BA | AUROC(U) | AUROC(margin) | AUROC(U+margin) | Δ(U−margin) | 增量 | Spearman(U,margin) |")
        A("|---|---|---|---|---|---|---|---|---|")
        cr = lb["cnn_reference"]
        A("| CNN（从头训练，5 seed） | %s | %s | %s | %s | %s | %+.3f | — | %s |"
          % (fmt(cr["test_acc"]), fmt(cr["test_ba"]), fmt(cr["auroc_u"]),
             fmt(cr["auroc_margin"]), fmt(s["h1"]["global_auroc_both"]),
             s["h1"]["delta_auroc_u_minus_margin"], fmt(s["h1"]["spearman_u_margin"])))
        for nm, dd in (("LaBraM + 线性探测（FPZ）", lb), ("LaBraM + 线性探测（CZ）", lc)):
            if not dd:
                continue
            u = dd["uncertainty"]
            A("| %s | %s | %s | %s | %s | %s | %+.3f | %+.4f | %+.3f |"
              % (nm, fmt(dd["probe"]["test_acc"]), fmt(dd["probe"]["test_ba"]),
                 fmt(u["auroc_u"]), fmt(u["auroc_margin"]), fmt(u["auroc_both"]),
                 u["delta_u_minus_margin"], u["gain_over_margin"], u["spearman_u_margin"]))
        A("")
        A("> **答案：不能。** 三个空间的排序完全一致 —— U 的判别力都低于 margin，"
          "把 U 加进 margin 之后只多出 %+.4f（FPZ）与 %+.4f（CZ）。"
          "值得注意的是 **U 的绝对判别力几乎没变**（0.745 → 0.743），"
          "而 margin 从 0.851 掉到 0.817；差距缩小来自 margin 变差，不是 U 变强。\n"
          % (lb["uncertainty"]["gain_over_margin"],
             lc["uncertainty"]["gain_over_margin"] if lc else float("nan")))
        A("> 因此「不确定性代理在 margin 之外没有增量信息」不是小模型的伪影，"
          "换到预训练大模型特征空间后仍然成立。反过来，"
          "「大模型特征一定更好」在这批数据上也不成立："
          "线性探测的 test BA 只有 %s，低于从头训练的 CNN（%s）。"
          "这与单通道、15 s 半窗截断、以及通道名只能近似标注有关，"
          "不能据此评价 LaBraM 本身。\n"
          % (fmt(lb["probe"]["test_ba"]), fmt(cr["test_ba"])))

        A("### 表 18 LaBraM 分桶（同一套 margin 五分位口径）\n")
        A("| 桶 | margin 区间 | n | 错误率 | 桶内 AUROC(U) | 桶内 AUROC(margin) | U 的桶内 std |")
        A("|---|---|---|---|---|---|---|")
        for b in lb["bins"]:
            A("| %d | %.2f–%.2f | %d | %.3f | %s | %s | %.4f |"
              % (b["bin"] + 1, b["lo"], b["hi"], b["n"], b["err_rate"],
                 fmt(b["auroc_u"]) if b.get("reliable") else "不可用",
                 fmt(b["auroc_margin"]) if b.get("reliable") else "不可用", b["u_std"]))
        A("")
        A("> 桶内同样是 U ≤ margin，而且 U 的桶内 std 从前两桶的 0.020 降到最后一桶的 0.004，"
          "与 CNN 的形状一致。最后一桶只有 %d 个错误，AUROC 不可用。\n"
          % lb["bins"][-1]["n_err"])

        A("### 这一节不能当成的结论\n")
        A("- **不能**说「LaBraM 不如小 CNN」。单通道双极导联、15 s 截断、"
          "通道位置编码只能用 FPZ/CZ 近似，这三条都对预训练模型不利。")
        A("- **不能**用这里的 CI 做显著性判断：测试集只有 2 名被试，"
          "被试簇自助实际只有 2 个簇，区间宽度被机械压窄（Δ 的 CI 半宽只有 0.004–0.007）。"
          "本节的推断力来自**三个空间方向一致**，而不是任何一个窄区间。")
        A("- **不能**把这里的 U 与 CNN 的 U 当作同一个量：前者是 bootstrap 头的分歧，"
          "后者是训练种子的分歧。两者都叫「集成 std」，但噪声来源不同。")
        A("- 集成本身的精度略低于单头（%s vs %s BA），说明 bootstrap 头之间的分歧里"
          "含有相当比例的抽样噪声，这会**高估** U 的信息量而不是低估 —— "
          "即便如此 U 仍未超过 margin，结论方向是稳的。\n"
          % (fmt(lb["probe"]["test_ba"]), fmt(lb["probe"]["single_head_ba"])))

    pt = s.get("perturb")
    if pt:
        pk = pt["per_kind"]
        kmap = {"noise_s05": "噪声 σ=0.05", "noise_s10": "噪声 σ=0.10",
                "noise_s20": "噪声 σ=0.20", "jit_t1": "抖动 ±1 帧（30 ms）",
                "jit_t2": "抖动 ±2 帧（60 ms）", "jit_t3": "抖动 ±3 帧（90 ms）"}

        A("## 6. 换检验方向：扰动输入端，而不是统计输出端\n")
        A("动机：§1 与 §5 用过的四个代理（集成 std、MC dropout、熵、bootstrap 线性头）"
          "都是**输出端的离散度**，而输出端的离散度在构造上就与「样本到决策边界的距离」耦合 —— "
          "这正是 Spearman(U, margin) 达到 −0.90（CNN）与 −0.79（LaBraM）的原因。"
          "本节换一条外生路径：直接给输入加噪声或时间抖动，看预测变不变，"
          "完全不经过模型输出概率的方差。\n")
        A("设置：6 种扰动 —— 加性高斯噪声 σ ∈ {0.05, 0.10, 0.20}（帧已逐帧 z-score，"
          "σ 即相对信号标准差的倍数），以及循环时间移位 ±{1, 2, 3} 帧（30 / 60 / 90 ms）。"
          "每种扰动重复 %d 次取平均，5 个种子模型各跑一遍。敏感度定义为 total variation "
          "$\\|p_{pert}-p_{clean}\\|_1/2$（0–1 连续量，便于计算 AUROC），同时记录预测翻转率"
          "与扰动前后的类别转移矩阵。分桶、pred0、err、margin 全部复用 §1 的集成口径。\n"
          % pt["repeats"])

        A("### 表 19 判据 1（门槛）与三种条件化粒度下的判别力\n")
        A("| 扰动 | \\|ρ(敏感度, margin)\\| | 判据 1 | 全局 AUROC | 桶内均值 | 类内加权 |")
        A("|---|---|---|---|---|---|")
        for k in pt["kinds"]:
            r = pk[k]
            rho = r["spearman_dp_margin"]
            flag = "判负" if abs(rho) > 0.85 else "可继续"
            inner = [b["auroc_dp"] for b in r["bins"] if b.get("reliable")]
            im = sum(inner) / len(inner) if inner else None
            A("| %s | %s | %s | %s | %s | %s |"
              % (kmap[k], fmt(abs(rho)), flag, fmt(r["auroc_dp_err"]), fmt(im),
                 fmt(r.get("within_class_auroc"))))
        A("")
        A("> ρ 全部为负（敏感度越高、margin 越低）。**时间抖动三档全部超过 0.85 门槛**（|ρ| = 0.934–0.945），"
          "说明抖动引起的预测改变几乎就是边界距离的函数。高斯噪声三档解耦（|ρ| = 0.42–0.78），"
          "但随着解耦，全局判别力也从 0.740 掉到 0.573 —— **越独立于 margin，越没有用**。"
          "这是本报告反复出现的同一个形状：一个量要么是 margin 的影子，要么是噪声。\n")

        A("### 表 20 桶内判别力（primary = 噪声 σ=0.10）\n")
        A("| 桶 | n | 错误数 | 桶内 AUROC | 敏感度的桶内 std | 平均翻转率 |")
        A("|---|---|---|---|---|---|")
        for b in pk[pt["primary"]]["bins"]:
            if b.get("reliable"):
                A("| %d | %d | %d | %s | %.4f | %s |"
                  % (b["bin"] + 1, b["n"], b["n_err"], fmt(b["auroc_dp"]),
                     b["dp_std"], fmt(b["flip_mean"])))
            else:
                A("| %d | %d | — | 不可用（错误数不足） | — | — |" % (b["bin"] + 1, b["n"]))
        A("")
        A("> 三个可靠桶分别是 0.462 / 0.475 / 0.484，**全部低于 0.5**，即敏感度高的样本反而更不容易错。"
          "注意敏感度的桶内 std 是 0.111–0.116，与 margin 的桶内 std 同量级 —— "
          "这次**不是** §1 里 U 那种方差塌缩导致的范围限制，反向效应是真实的。\n")

        A("### 表 20b 类内判别力：同一个指标，两种条件化给出相反符号\n")
        A("| 条件化 | 类 | n | 错误率 | AUROC(敏感度) | AUROC(margin) | 差值 | 差值的 95% CI |")
        A("|---|---|---|---|---|---|---|---|")
        for tag, key in (("按**预测**类", "per_class"), ("按**真**类", "per_class_true")):
            for k in ("W", "N1", "N2", "N3", "REM"):
                v = pt.get(key, {}).get(k)
                if not v:
                    continue
                if v.get("auroc_dp"):
                    dif = v["auroc_dp"] - v["auroc_margin"]
                    A("| %s | %s | %d | %s | %s | %s | %+.3f | [%+.3f, %+.3f] |"
                      % (tag, k, v["n"], fmt(v["err_rate"]), fmt(v["auroc_dp"]),
                         fmt(v["auroc_margin"]), dif, v["diff_ci"][0], v["diff_ci"][1]))
                else:
                    A("| %s | %s | %d | — | 不可用 | — | — | — |" % (tag, k, v["n"]))
        A("")
        A("> **两个口径的结论对不上，而且不是噪声级别的差异。** 按真类：敏感度在 N2 差 0.204、"
          "N3 差 0.527、REM 差 0.225，全部显著落后于 margin；只有 W/N1 打平。"
          "按预测类：唯一翻正的是 N1（+0.111，CI [0.038, 0.185]，2000 次自助全部为正）。\n")
        A("> N1 这一格可以解释，也有实用含义。被预测为 N1 的 147 个样本里真 N1 只有 45 个 —— "
          "N1 是典型的「垃圾桶类」，W/N2/REM 都被吸进来。被吸进来的样本判据脆弱（靠某个瞬态特征勉强落在 N1），"
          "加噪声就翻走，dp 高；真 N1 的判据是低幅混合频率，对噪声鲁棒，dp 低。"
          "所以 dp 在这里识别的是「**这个 N1 判断是不是误吸收**」，而不是「这个 N1 样本会不会判错」。"
          "按真类看，两者都接近 chance（0.535 vs 0.442，CI 跨 0），说明 dp 对「真 N1 内部的错误」没有分辨力。\n")

        A("### 表 21 扰动后的类别转移（噪声 σ=0.20，全局聚合）\n")
        nd = pt.get("dir_kind", pt["primary"])
        A("| clean 预测 \\\\ 扰动后 | W | N1 | N2 | N3 | REM |")
        A("|---|---|---|---|---|---|")
        tmat = pt.get("transition_matrix")
        if tmat:
            for i, k in enumerate(("W", "N1", "N2", "N3", "REM")):
                A("| **%s** | %s |" % (k, " | ".join(fmt(tmat[i][j]) for j in range(5))))
        A("")
        A("> 转移高度不对称，且与「生理连续性」的预测相反。若扰动沿生理连续的方向走，"
          "W↔N1 的跨类转移率应高于 N2↔N3；实测在每一个 margin 层都相反"
          "（0.185 vs 0.119、0.171 vs 0.035、0.122 vs 0、0.036 vs 0）。"
          "N3 是最脆弱的类：σ=0.20 下 74% 的 N3 漂走，其中 39% 落到 N2、18% 落到 W。"
          "原因是加性噪声直接削弱 δ 波功率，而 δ 波正是 N3 的判据。"
          "**所以扰动测到的是「这个判断依赖哪个特征」，不是「这个样本在生理上有多模糊」。**\n")

        A("### 这一节能成立与不能成立的结论\n")
        A("- **能成立**：输入端扰动没有推翻 margin 的主导地位。按真类口径，它在三个类上显著更差，"
          "唯一的正面结果局限于「预测为 N1」这一个子群，规模小（n=147）、类特异。")
        A("- **能成立**：同一指标（dp）在三种条件化下给出三个方向 —— 按 margin 分桶 0.46，"
          "按预测类 N1 上 0.752，按真类 N3 上 0.231。**任何「某指标在子群内有效」的说法，"
          "都必须写明子群是用真值还是预测值划的**，这与 §5 表 5 的双口径教训同源。")
        A("- **不能成立**：不能说「输入扰动无效」。它在 N1 的预测内条件化下有稳定增量（CI 不含 0），"
          "只是这个增量回答的是「N1 判断是否被误吸收」，不是「错误风险」。")
        A("- **不能成立**：不能说「扰动敏感度比 margin 更能测生理」。转移矩阵显示它测的是特征脆弱性，"
          "而 N3 的极端漂移恰恰说明它对「慢波是否存在」过度敏感，与生理歧义无关。")
        A("- **不能外推**：类内 CI 是**样本级**自助（测试集只有 2 名被试，无法做被试簇重采样），"
          "只能说明「在这批帧上」，不能推断到被试总体。\n")

    mh = s.get("maha")
    if mh:
        A("## 7. 换度量：马氏距离如何让 FCE 的两个口径收敛\n")
        A("§2 留下了一个未解决的问题：原始比率说 N2-N3 更结构性（−0.249），几何归一化说 W-N1 略强"
          "（+0.079，CI 跨 0），两个口径方向相反。当时的处理是「两个都报」。这一节说明："
          "**两个口径都不对，原因是同一个错误在两个层级上重复出现——在位置与尺度随类别变化的量上，"
          "用绝对量（比率、阈值）做跨类比较。**\n")

        cd = mh["center_dist"]
        A("### 表 22 类中心间距：欧氏距离不是可分性\n")
        A("| 度量 | W-N1 | N2-N3 | 比值 W-N1 / N2-N3 |")
        A("|---|---|---|---|")
        A("| 欧氏（原始特征空间） | %s | %s | %s |"
          % (fmt(cd["euclid"]["0-1"]), fmt(cd["euclid"]["2-3"]),
             fmt(cd["ratio_WN1_over_N2N3"]["euclid"])))
        A("| 马氏（pooled 协方差白化后） | %s | %s | %s |"
          % (fmt(cd["maha"]["0-1"]), fmt(cd["maha"]["2-3"]),
             fmt(cd["ratio_WN1_over_N2N3"]["maha"])))
        A("")
        A("> 欧氏口径下 W-N1 的间距确实只有 N2-N3 的 55%，但这**不是可分性差，是特征各维尺度不同**："
          "128 维里尺度大的方向主导了欧氏距离。用 pooled 类内协方差白化后比值反转为 1.60。"
          "因此 §2 里「比率口径被类中心间距污染」这个判断**方向要修正**——污染存在，"
          "但被低估的是 W-N1 的间距，不是被高估的。\n")

        A("### 表 23 方向特异的标准化位置 z\n")
        A("> z =（该方向错误样本在「真类→预测类」轴上的位置中位数 − 真实预测类成员在同一轴上的均值）"
          "÷ 真实成员的标准差。pos=1 表示落在预测类中心；z=0 表示错误与真实成员无法区分"
          "（=标签本身有歧义，不可恢复）；z<0 表示错误仍保留真类特征（=模型能力问题，可恢复）。\n")
        A("| 方向 | n_err | 错误中位 pos | 真实成员 pos | z | 逐被试 z |")
        A("|---|---|---|---|---|---|")
        deref = mh["direction"]
        for k, v in sorted(deref.items(), key=lambda kv: kv[1]["z"]):
            ps = " / ".join("%s %+.2f（%d/%d%s）"
                            % (kk, x["z"], x["n_err"], x["n_ref"],
                               "*" if x.get("low_ref") else "")
                            for kk, x in v["z_by_subject"].items())
            A("| %s | %d | %s | %.2f ± %.2f | **%+.2f** | %s |"
              % (k.replace("->", " → "), v["n_err"], fmt(v["med_pos"]),
                 v["ref_mean"], v["ref_sd"], v["z"], ps or "—"))
        A("")
        A("> 括号内为「该被试的错误数 / 参照样本数」，* 表示参照不足 20、sd 估计不稳。")
        A("")
        A("> **一，七个方向的 z 全为负**：没有任何一类混淆是纯标签噪声，所有错误样本都比真实成员"
          "更靠近真类一侧。这是本节最稳的一条，不依赖某个方向。")
        A(">")
        A("> **二，只有 N3→N2 的排序被两名被试同时支持**（−2.40 / −2.17，参照 359 / 392 帧）："
          "它是「特征没丢、模型判错」的典型——慢波仍在，只是没被采信。")
        A(">")
        A("> **三，W↔N1 的不对称看起来最戏剧化，但恰好与被试身份完全混淆**："
          "W→N1 的 37 个错误有 34 个来自 SC414（其参照 N1 仅 12 帧），N1→W 的 16 个错误**全部**来自 SC406"
          "（其参照 W 仅 18 帧）。两个 z（−1.87 vs −0.39）是在**不同被试**上算出来的，不能把差异归给方向。"
          "同一被试内可比的是 SC406 上的 N2→N1（−1.25）与 REM→N1（−1.24），二者高度一致，"
          "说明「误吸收进 N1」在被试内是稳定的。**「N1 天然像 W」只能作为待验证假设。**")
        A("")

        A("### 表 24 为什么旧判据（pos > 0.75）失效\n")
        A("| 方向 | 错误 >0.75 的比例 | 真实成员 >0.75 的比例 | z |")
        A("|---|---|---|---|")
        for k in ("N3->N2", "W->N1", "N1->W"):
            v = deref.get(k)
            if v:
                A("| %s | %s | %s | %+.2f |"
                  % (k.replace("->", " → "), fmt(v["frac_err_gt_075"]),
                     fmt(v["frac_ref_gt_075"]), v["z"]))
        A("")
        A("> 阈值判据把两个极端**排反了**。N3→N2 的错误有 88% 越过 0.75，看起来「几乎和真实 N2 一样」，"
          "但它距离真实 N2 的均值有 2.24 个标准差；W→N1 只有 11% 越过 0.75，看起来「离 N1 很远」，"
          "实际只有 1.82 个标准差。原因是 0.75 这个绝对阈值落在各真实类本体的不同分位："
          "真实 N2 有 100% 在 0.75 以上（均值 1.26、sd 0.17），真实 N1 只有 71%（均值 0.88、sd 0.29）。"
          "**同一个绝对阈值，对不同位置的分布意味着完全不同的事**——这与原始比率犯的是同一个错误。\n")

        pr = mh["proxy"]
        A("### 表 25 作为第四个不确定性代理\n")
        A("| 指标 | 值 |")
        A("|---|---|")
        A("| Spearman(马氏 margin, margin) | %s（%s 0.85 门槛）|"
          % (fmt(pr["spearman_maha_margin"]), "通过" if pr["gate_pass"] else "未通过"))
        A("| AUROC(马氏) | %s |" % fmt(pr["auroc_maha"]))
        A("| AUROC(margin) | %s |" % fmt(pr["auroc_margin"]))
        A("| AUROC(两者 logistic) | %s |" % fmt(pr["auroc_union"]))
        A("")
        if pr["stratified"]:
            A("桶内（按 margin 五分位）：")
            A("| 桶 | n | n_err | AUROC(马氏) | 马氏 sd | margin sd |")
            A("|---|---|---|---|---|---|")
            for b in pr["stratified"]:
                A("| Q%d | %d | %d | %s | %s | %s |"
                  % (b["bin"], b["n"], b["n_err"], fmt(b["auroc_maha"]),
                     fmt(b["maha_std"]), fmt(b["margin_std"])))
            A("")
        A("> **这是第一个通过共线门槛的外部代理**（|ρ|=0.70 < 0.85），但它仍然没有增量："
          "联合 0.847 低于单用 margin 的 0.851。桶内同样反向（Q3 = %s），且马氏量的桶内 sd 只从 0.114 降到 0.065，"
          "**不是范围限制**。这条结果把「过门槛」与「有增量」明确区分开："
          "相关性低只说明它不是 margin 的仿射变换，不说明它携带了误差信息。"
          "（注意：本节的中心与协方差只由「真类==预测类」的训练样本估计，"
          "换用全部训练样本后 AUROC 为 0.660、|ρ|=0.642；口径敏感性见 §8 表 31。）\n"
          % fmt(pr["stratified"][2]["auroc_maha"] if len(pr["stratified"]) > 2 else None))

        A("### 表 26 类内对照：马氏距离、输入扰动敏感度、margin\n")
        A("| 预测类 | n | 错误率 | margin | 马氏 | 马氏−margin | 敏感度 dp | dp−margin |")
        A("|---|---|---|---|---|---|---|---|")
        for k in ("W", "N1", "N2", "REM", "N3"):
            v = mh["per_class_pred"].get(k)
            if not v or not v.get("auroc_maha"):
                continue
            A("| %s | %d | %s | %s | %s | %s %s | %s | %s |"
              % (k, v["n"], fmt(v["err_rate"]), fmt(v["auroc_margin"]), fmt(v["auroc_maha"]),
                 "%+.3f" % v["diff_maha_margin"],
                 "[%+.3f, %+.3f]" % tuple(v["diff_maha_ci"]) if "diff_maha_ci" in v else "",
                 fmt(v["auroc_dp"]), "%+.3f" % v.get("diff_dp_margin", float("nan"))))
        A("")
        n1 = mh["per_class_pred"].get("N1", {})
        A("> 与 §6 的结论一致且更强：**只有「预测为 N1」这个子群有增量，而且马氏距离（+%s）优于扰动敏感度（+%s）**。"
          "两者问的是同一件事（这个 N1 判断是不是误吸收），马氏距离是干净的原型偏离度，"
          "扰动敏感度是它的带噪代理，所以前者更好符合预期。N2 与 REM 上两者都无差别"
          "（CI 均跨 0），W 上马氏 +0.029 但 CI 跨 0。\n"
          % (fmt(n1.get("diff_maha_margin")), fmt(n1.get("diff_dp_margin"))))

        cc = mh.get("class_cond")
        if cc:
            A("### 表 27 类条件协方差（每类自己的 Σ）——一个必须记录的负结果\n")
            A("| 指标 | AUROC |")
            A("|---|---|")
            A("| 类条件马氏（每类 Σ） | %s |" % fmt(cc["auroc"]))
            A("| pooled 马氏（共享 Σ） | %s |" % fmt(pr["auroc_maha"]))
            A("| margin | %s |" % fmt(cc["auroc_margin"]))
            A("| Spearman(类条件马氏, margin) | %s |" % fmt(cc["spearman_margin"]))
            A("")
            A("> **更「正确」的度量反而崩了**（AUROC %s，接近随机）。原因是每类的协方差尺度不同："
              "N3 的类内分布最紧（类内 |x−centroid| 均值 8.7，其余 11–12），"
              "于是「到 N3 的距离」被系统性放大，distance margin 变成了「哪个类更紧」的代理，"
              "跨类比较再次失去可比性。**这恰好证明 pooled 白化不是偷懒而是必要条件**："
              "要让距离可比，所有类必须用同一个度量。把这个问题从一阶（中心间距）修到二阶（协方差），"
              "错误会以同样形式重现。\n" % fmt(cc["auroc"]))

        A("### 这一节能成立与不能成立的结论\n")
        A("- **能成立**：§2 的两个口径都不该作为结论。正确的做法是方向特异 + 标准化到真实成员分布（z），"
          "它在跨混淆对之间可比，且不需要人为阈值。")
        A("- **能成立**：据此重写 H2 —— 不是「W-N1 的二元结构更强」。方向特异的 z 显示可恢复性"
          "沿混淆方向呈谱分布（−0.4 到 −2.2），**最稳的一端是 N3→N2（两名被试一致）**，不是 W-N1；"
          "原来的合并口径（把 a→b 与 b→a 混在一起算）恰好把方向不对称抹平了——"
          "这是 §2 两个口径打架的根源之一。")
        A("- **能成立**：马氏距离作为不确定性代理没有增量（联合 0.847 < 0.851），"
          "是第四次出现「换族、过门槛、仍无增量」的同一形状。")
        A("- **不能成立**：不能说「马氏距离优于 margin」。除预测 N1 子群外，N2/REM 上持平，W 上 CI 跨 0，全局更差。")
        A("- **不能外推**：涉及 W/N1 的四个方向，每个都只有一名被试的样本量够算 z，"
          "而缺的那一半恰好互为对照——所以**方向效应与被试效应在这一对类别上不可分离**。"
          "表 23 的 CI 端点在双被试下塌缩成单被试值（重采样只产生几种组合），不能当区间用；"
          "判断稳健性要看逐被试值是否同号，而不是看 CI 宽度。")
        A("")

    mdd = s.get("maha_dim")
    if mdd:
        rm = {r["tag"]: r for r in mdd["rows"]}
        A("## 8. 马氏度量的失效边界：维度、样本量，与「桶内跨过 0.5」的真相\n")
        A("> 操作性追问：马氏距离需要类内协方差 Σ。若特征有几百上千维、每类只有几百个样本，"
          "Σ 会不会奇异到不能用？以及在**相同的 margin 分桶**下，"
          "马氏分数能不能把桶内 AUROC 推过 0.5、能不能与 margin 解耦？\n")
        A("> 口径：pooled 类内协方差（每类先减自身均值再池化，只保留类内散度）"
          "+ Ledoit-Wolf 收缩；PCA 只在训练集上拟合。这一口径只需要真标签、"
          "不需要训练期预测，所以 CNN 与 LaBraM 两个特征空间可以严格同口径比较。"
          "（§7 用的是「真类==预测类」子集，两者在表 31 并排给出。）"
          "下文的 Spearman 一律按**置信度对置信度**计算（与 §7 同符号约定），"
          "正值表示两个量在同向地度量同一件事。\n")

        A("### 表 28 维度与正则化：三套建议逐项落地后的结果\n")
        A("| 设置 | dim | n_fit | n/dim | cond(Σ) | LW 收缩 | A(马氏) | A(类内标准化) "
          "| A(欧氏·原始空间) | A(margin) | 联合 | Δ增量 | Spearman | 桶内>0.5 |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for tag, nm in (("cnn128", "CNN 全维"), ("cnn128-pca50", "CNN → PCA-50"),
                        ("cnn128-pca20", "CNN → PCA-20"),
                        ("labram_fpz", "LaBraM FPZ 全维"), ("labram_fpz-pca50", "LaBraM FPZ → PCA-50"),
                        ("labram_fpz-pca20", "LaBraM FPZ → PCA-20"),
                        ("labram_cz", "LaBraM CZ 全维"), ("labram_cz-pca50", "LaBraM CZ → PCA-50"),
                        ("labram_cz-pca20", "LaBraM CZ → PCA-20")):
            r = rm.get(tag)
            if not r:
                continue
            A("| %s | %d | %d | %.1f | %.1e | %.4f | %s | %s | %s | %s | %s | %+.3f | %+.3f | %d/%d |"
              % (nm, r["dim"], r["n_fit"], r["ratio_n_over_d"], r["cond"], r["shrinkage"],
                 fmt(r["auroc_maha"]), fmt(r["class_std"]["auroc_maha"]),
                 fmt(r["endpoint_euclid"]["auroc"]), fmt(r["auroc_margin"]),
                 fmt(r["auroc_union"]), r["increment"], r["spearman"],
                 r["n_bins_crossing_0_5"], r["n_bins_reliable"]))
        A("")
        fz, cz, cn = rm.get("labram_fpz"), rm.get("labram_cz"), rm.get("cnn128")
        A("> **三条建议全部已在实现里**，所以这一节不是「怎么算」，而是「算出来有没有用」。"
          "先说最直接的一条：**Σ 确实接近奇异，而且这一点被夸大了**。"
          "不加正则时 LaBraM 200 维的 cond(Σ) 是 %.0e，肉眼可见的病态；"
          "但把极小特征值裁到 w_max×10⁻⁶ 后，AUROC 与 Ledoit-Wolf 版本**完全相同**"
          "（%s vs %s）。原因是那些被裁掉的方向上，类间差异也在同一量级地缩小，"
          "白化后贡献的是一堆噪声级坐标，裁掉等于丢掉噪声。"
          "换句话说：奇异性是真的，危害是零。\n"
          % (rm.get("labram_fpz-plain", {}).get("cond", float("nan")),
             fmt(rm.get("labram_fpz-plain", {}).get("auroc_maha")), fmt(fz["auroc_maha"])))

        A("### 表 29 样本量消融：把最小类的参与样本数压下去，看从哪里开始坏\n")
        A("| 设置 | dim | n_fit | n/dim | LW 收缩 | cond(Σ) | A(马氏) | A(类内标准化) | Spearman | 桶内>0.5 |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        for key, nm in (("labram_fpz", "LaBraM FPZ"), ("labram_cz", "LaBraM CZ"),
                        ("cnn128", "CNN")):
            for c in (None, 2000, 600, 300, 150, 60):
                tag = key if c is None else "%s-cap%d" % (key, c)
                r = rm.get(tag)
                if not r:
                    continue
                A("| %s %s | %d | %d | %.1f | %.4f | %.1e | %s | %s | %+.3f | %d/%d |"
                  % (nm, "全量" if c is None else "每类≤%d" % c, r["dim"], r["n_fit"],
                     r["ratio_n_over_d"], r["shrinkage"], r["cond"], fmt(r["auroc_maha"]),
                     fmt(r["class_std"]["auroc_maha"]), r["spearman"],
                     r["n_bins_crossing_0_5"], r["n_bins_reliable"]))
        A("")
        cap150, cap60 = rm.get("labram_fpz-cap150"), rm.get("labram_fpz-cap60")
        if fz and cap60:
            A("> **样本量不是瓶颈，而且失效方式与预期相反。** n/dim 从 %.1f 一路压到 %.1f"
              "（W/N1 每类只剩 60 个样本参与估计），LaBraM FPZ 的 AUROC 只从 %s 掉到 %s，"
              "CZ 从 %s 掉到 %s。没有崩溃，只有缓慢退化。原因在 LW 收缩率："
              "它从 %.4f 升到 %.4f，把 Σ 平滑地推向「对角阵 × 平均方差」。"
              "这个极限下的马氏距离正比于欧氏距离——所以退化不是「变成垃圾」，"
              "而是**退化成另一个已知的度量**。欧氏端点在 FPZ 上是 %s，正好落在这条退化序列的末端。\n"
              % (fz["ratio_n_over_d"], cap60["ratio_n_over_d"],
                 fmt(fz["auroc_maha"]), fmt(cap60["auroc_maha"]),
                 fmt(cz["auroc_maha"]), fmt(rm["labram_cz-cap60"]["auroc_maha"]),
                 fz["shrinkage"], cap60["shrinkage"],
                 fmt(fz["endpoint_euclid"]["auroc"])))
        A("> **降维不是解药，反而略降。** PCA-50 让 LaBraM FPZ 从 %s 掉到 %s、CNN 从 %s 掉到 %s，"
          "解耦程度也没改善（Spearman %+.3f → %+.3f）。"
          "根本原因是这两个空间的**有效维度本来就很低**：前 50 个主成分就保住 %.1f%%（CNN）/%.1f%%（LaBraM）"
          "的方差，前 20 个已有 %.1f%%/%.1f%%。所以「768 维协方差奇异」这个担心针对的是"
          "**名义维度**，而这个特征空间的类内散度实际只张在几十维上。\n"
          % (fmt(fz["auroc_maha"]), fmt(rm["labram_fpz-pca50"]["auroc_maha"]),
             fmt(cn["auroc_maha"]), fmt(rm["cnn128-pca50"]["auroc_maha"]),
             fz["spearman"], rm["labram_fpz-pca50"]["spearman"],
             100 * mdd["spectrum"]["cnn128"][49], 100 * mdd["spectrum"]["labram_fpz"][49],
             100 * mdd["spectrum"]["cnn128"][19], 100 * mdd["spectrum"]["labram_fpz"][19]))

        A("### 表 30 桶内 AUROC：原始分数 / 马氏类内标准化 / margin 类内标准化\n")
        A("| 空间 | 桶 | n | err | 马氏(原始) | 马氏(类内标准化) | margin(类内标准化) |")
        A("|---|---|---|---|---|---|---|")
        for key, nm in (("cnn128", "CNN 128-d"), ("labram_fpz", "LaBraM FPZ"),
                        ("labram_cz", "LaBraM CZ")):
            r = rm.get(key)
            if not r:
                continue
            for i, b in enumerate(r["bins"]):
                if not b["reliable"]:
                    continue
                bs = r["bins_std"][i]
                bg = r["bins_margin_std"][i]
                A("| %s | Q%d | %d | %d | %s | %s | %s |"
                  % (nm, b["bin"], b["n"], b["n_err"], fmt(b["auroc_maha"]),
                     fmt(bs.get("auroc_maha")), fmt(bg.get("auroc_maha"))))
        A("")
        A("> **问题一：桶内 AUROC 会不会跨过 0.5？答案是「看空间，但真相不随空间变」。**"
          "CNN 上三桶全部低于 0.5（%s），LaBraM 上四桶全部高于 0.5（%s）。"
          "如果就此收尾，会得出「换个特征空间就能解锁桶内信号」这个**错误**结论。"
          "把分数在每个预测类内做 z 标准化后，LaBraM 掉到 %s，CNN 掉到 %s；"
          "连 margin 自己也一起掉到 0.32–0.58。\n"
          % ("/".join("%.2f" % b["auroc_maha"] for b in cn["bins"] if b["reliable"]),
             "/".join("%.2f" % b["auroc_maha"] for b in cz["bins"] if b["reliable"]),
             "/".join("%.2f" % b["auroc_maha"] for b in cz["bins_std"] if b.get("auroc_maha")),
             "/".join("%.2f" % b["auroc_maha"] for b in cn["bins_std"] if b.get("auroc_maha"))))
        A("> 原因在类身份。LaBraM FPZ 上，马氏分数在**预测 N3** 的均值是 %.3f 而该类错误率为 %.2f，"
          "在**预测 N1** 上均值 %.3f 而错误率 %.2f——分数高的是「几乎不错的类」，分数低的是「几乎总错的类」。"
          "CNN 上同一现象：预测 N2 均值 %.3f/错误率 %.2f，预测 N1 均值 %.3f/错误率 %.2f。"
          "「离自己类中心有多远」首先是一个**类身份**的代理，而各类错误率本来就差一个数量级，"
          "于是桶内那个 >0.5 是类别构成撑起来的，不是桶内的难度排序——"
          "这与 §6 里 N3 把桶内趋势压反是同一个机制，只是符号相反。\n"
          % (fz["maha_mean_by_class"]["N3"]["mean"], fz["maha_mean_by_class"]["N3"]["err_rate"],
             fz["maha_mean_by_class"]["N1"]["mean"], fz["maha_mean_by_class"]["N1"]["err_rate"],
             cn["maha_mean_by_class"]["N2"]["mean"], cn["maha_mean_by_class"]["N2"]["err_rate"],
             cn["maha_mean_by_class"]["N1"]["mean"], cn["maha_mean_by_class"]["N1"]["err_rate"]))
        A("> **问题二：Spearman 会不会降下来？会，但降下来也没用。**"
          "CNN 上从 U 的 +0.902 降到 %+.3f，确实是明显解耦；"
          "但联合 AUROC 只有 %s，相对 margin 的 %s 只多 %+.3f。"
          "LaBraM 上不但没降，反而升到 %+.3f / %+.3f（FPZ/CZ），"
          "**越过 0.85 门槛**，回到与 U 同一水平。PCA-20 也压不下去（%+.3f / %+.3f）。"
          "结论：**解耦程度是这个特征空间的性质，不是维度、不是正则化、也不是降维能调的量**；"
          "而更关键的是，**解耦成功与获得增量是两件独立的事**。\n"
          % (cn["spearman"], fmt(cn["auroc_union"]), fmt(cn["auroc_margin"]), cn["increment"],
             fz["spearman"], cz["spearman"],
             rm["labram_fpz-pca20"]["spearman"], rm["labram_cz-pca20"]["spearman"]))

        A("### 表 31 估计口径的敏感性：§7 的 0.765 是偏乐观的一端\n")
        A("| 中心与协方差的估计子集 | dim | n_fit | A(马氏) | Spearman | 说明 |")
        A("|---|---|---|---|---|---|")
        A("| 真类==预测类（§7 用） | 128 | 10273 | 0.765 | +0.700 | 只用模型自己判对的样本定义「类内」 |")
        A("| 全部训练样本的 pooled within-class（本节用） | 128 | 14779 | %s | %+.3f | 用真标签定义类内，与 LaBraM 同口径 |"
          % (fmt(cn["auroc_maha"]), cn["spearman"]))
        A("| 全部训练样本、全局中心化（总量协方差） | 128 | 14779 | 0.656 | +0.620 | 含类间散度的对照 |")
        A("")
        A("> 三行都不改变结论（马氏仍劣于 margin 的 0.851），但**报哪个数要写清楚**。"
          "§7 的 0.765 把协方差限制在「模型判对的区域」，"
          "相当于用一批更干净的样本来定义「正常长什么样」，"
          "于是错误样本的偏离被放大——这是**估计子集选择**带来的增益，不是度量本身的增益。"
          "与 LaBraM 可比、也不含这层选择的数字是 %s。\n" % fmt(cn["auroc_maha"]))

        A("### 表 32 类内对照：谁在哪一类上赢\n")
        A("| 预测类 | CNN 马氏 | CNN margin | FPZ 马氏 | FPZ margin | CZ 马氏 | CZ margin |")
        A("|---|---|---|---|---|---|---|")
        for k in ("W", "N1", "N2", "REM"):
            cells = []
            for r in (cn, fz, cz):
                pc = r.get("per_class_pred", {}).get(k, {})
                cells.append(fmt(pc.get("auroc_maha")))
                cells.append(fmt(pc.get("auroc_margin")))
            A("| %s | %s |" % (k, " | ".join(cells)))
        A("")
        A("> 三个空间的胜负分布一致：**马氏在 W/N1 上赢，margin 在 N2 上赢**（REM 互有胜负）。"
          "这不是噪声——它与 §6 的结论互为印证：N1/W 的错误是「特征还在、判断被别的瞬态吸走」，"
          "所以「离原型多远」比「概率差多少」更贴近问题；"
          "N2 的错误更接近边界抖动，margin 直接对应。"
          "同时这也是第三次出现同一条规律：**换一个条件化维度，胜负就换边**。\n")

        A("### 这一节能成立与不能成立的结论\n")
        A("- **能成立**：协方差近奇异是真的（cond 达 10¹¹–10¹²），但裁掉微小特征值后结果不变——"
          "**奇异性没有危害**，不需要为了避开它而刻意降维。")
        A("- **能成立**：样本量不是瓶颈。每类降到 60 个样本、n/dim≈1.5 时 AUROC 只掉 0.02–0.04，"
          "因为 LW 收缩把度量**连续地**退化成欧氏距离，而不是崩成随机数。"
          "这条对实际部署有意义：不需要为协方差估计准备大样本。")
        A("- **能成立**：桶内 AUROC 在 LaBraM 上跨过 0.5，是**类构成假象**；"
          "类内标准化后，马氏与 margin **同时**回落到 0.32–0.58。"
          "所以「换空间/降维能让马氏在桶内生效」不成立。")
        A("- **能成立**：Spearman 的解耦程度由特征空间决定（CNN %+.2f，LaBraM %+.2f/%+.2f），"
          "不是维度或正则化能调的；而且**解耦成功并不带来增量**。"
          % (cn["spearman"], fz["spearman"], cz["spearman"]))
        A("- **不能成立**：不能说「马氏度量在更高维的预训练特征上更有用」。"
          "它在 LaBraM 上确实更接近 margin（%s vs %s），但差距缩小来自 margin 变弱，"
          "联合增量仍只有 %+.3f。"
          % (fmt(fz["auroc_maha"]), fmt(fz["auroc_margin"]), fz["increment"]))
        A("- **不能外推**：LaBraM 只有 200 维（该 checkpoint 的 embed_dim），"
          "本节没有在真正 768 维以上的空间验证过；"
          "但表 29 的机制（收缩→欧氏退化）与维度无关，只与 n/dim 有关，所以外推风险主要在这一条。")
        A("")

    # ------------------------------------------------------------------ 维度
    dg, ab, sn = s.get("dim_diag"), s.get("dim_ablate"), s.get("dim_sanity")
    if dg and ab:
        M1 = {r["tag"]: r for r in dg["m1"]}
        M2 = dg["m2"]
        SP = [("cnn128", "CNN"), ("labram_fpz", "LaBraM FPZ"), ("labram_cz", "LaBraM CZ")]

        A("## 9. 维度假说：降维能否让距离类代理「活过来」\n")
        A("§8 结尾留下一个外推缺口：LaBraM 在本项目里只有 200 维，没有在更高维验证过。"
          "本节把「维度太高导致代理失效」当成一个可证伪的假说，用三条相互独立的路径检验：\n")
        A("> **假说 V**：U 与距离类代理在高维下被噪声维度稀释；降维后它们应当恢复判别力，"
          "并在某个中间维度达到峰值。\n")
        A("三条路径分别是：只改度量不改预测（§9.1–9.2）、重训探测头扫描维度（§9.3）、"
          "定向加噪（§9.4）。三者中任何一条给出「低维更好」，假说 V 就成立。\n")

        A("### 表 33 有效秩与判别谱：PCA 保的是重建，不是判别\n")
        A("| 特征空间 | 名义维 | 参与比 PR | exp(熵) | 90% 方差维数 | 达到 50% 方差需 | "
          "达到 50% Fisher 需 | 达到 80% Fisher 需 | ρ(方差序, Fisher序) | Top-5 交集 |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        for k, nm in SP:
            r = M1[k]
            A("| %s | %d | %.1f | %.1f | %d | %d | %d | %d | %+.3f | %d/5 |"
              % (nm, r["dim"], r["eff_rank"]["participation_ratio"],
                 r["eff_rank"]["exp_entropy"], r["eff_rank"]["d90"],
                 r["capture_var"]["f0.50"], r["capture_fisher"]["f0.50"],
                 r["capture_fisher"]["f0.80"], r["spearman_var_vs_fisher"],
                 r["topk_overlap"]["k5"]["overlap"]))
        A("")
        A("三行读法一致，且这不是某个空间的巧合：**方差最大的方向与最能分开类别的方向几乎正交**"
          "（秩相关 −0.02 到 +0.02，Top-5 交集全部为空）。"
          "LaBraM FPZ 上，3 个主成分就能覆盖一半方差，但要覆盖一半的判别能量需要 46 维——"
          "**15 倍的错位**；CNN 上这个错位是 35 倍（1 维 vs 35 维）。\n")
        A("这一条本身已经给出强预言：**沿 PCA 路线降维，必然在丢掉大部分判别信息之后才碰到「低维」，"
          "所以它救不了距离代理。** 下两节验证这个预言。\n")
        A("> 一条前提修正：本项目的 FCE 分析在**预测层面**（错误是否结构性）进行，不在特征维度上进行；"
          "LaBraM 的 200 维是学习型 embedding，**没有频带语义**，"
          "因此无法按「某几个频带能量维」来挑。"
          "「用有区分度的少数维」这个想法只能退化为数据驱动的 Fisher Score 选维——"
          "表 35 的 Fisher 路径就是它的完整实现，而它恰是三条路径里最差的一条。\n")

        A("### 表 34 距离集中确实存在，但它与 AUROC 无关\n")
        A("「高维距离失效」的经典形式是距离集中：所有点到类中心的距离趋于相等，"
          "判别所需的相对差异被抹平。用 relative contrast 量化——"
          "对每个样本取 `(其余类的平均距离 − 最近类距离) / 最近类距离`，越大说明越可分。\n")
        A("| 空间 | K | rc（马氏空间，中位数） | AUROC(马氏) | AUROC(margin) | Δ | ρ(马氏, margin) |")
        A("|---|---|---|---|---|---|---|")
        for k, nm in SP:
            dim = M1[k]["dim"]
            for K in (2, 5, 10, 20, 50, dim):
                r = [x for x in M2 if x["tag"] == k and x["K"] == K]
                if not r:
                    continue
                r = r[0]
                A("| %s | %s | %.4f | %s | %s | %+.3f | %+.3f |"
                  % (nm, "全维 %d" % K if K == dim else str(K), r["rc_maha_median"],
                     fmt(r.get("auroc_maha")), fmt(r.get("auroc_margin")),
                     r.get("delta", float("nan")), r.get("spearman_maha_margin", float("nan"))))
        A("")
        fz = [x for x in M2 if x["tag"] == "labram_fpz"]
        rc_full = fz[-1]["rc_maha_median"]
        rc_low = [x for x in fz if x["K"] == 2][0]["rc_maha_median"]
        A("**距离集中是真的**：马氏空间的 rc 从 2 维的 %.2f 掉到全维的 %.4f，塌了约 %.0f 倍；"
          "欧氏空间同样（1.84 → 0.03）。所以「高维下距离失去分辨力」这半个假说得到确认。\n"
          % (rc_low, rc_full, rc_low / rc_full))
        A("**但 AUROC 完全不跟着走**：同一批预测、只换度量空间，"
          "马氏 margin 的 AUROC 从 2 维的 0.622 升到全维的 0.791，Δ 从 −0.195 收窄到 −0.025。"
          "也就是说，**rc 越低（距离越集中）端点上代理反而越好**；"
          "把 rc 抬起来的低维，正是代理最差的低维。CZ 与 CNN 同形。\n")
        A("这一格是全节的关键：它把「机制」与「后果」分开了。"
          "距离集中作为机制客观存在，但它不是 AUROC 失效的原因——"
          "在 2 维时 rc=1.84（距离极具分辨力），A(U) 却只有 0.622。\n")

        A("### 表 35 三条降维路径：重训探测头，A(U) 随维度单调不降\n")
        A("上一节固定预测只改度量。这里把探测头也在子空间里重训，U 重新定义为"
          "「5 个 bootstrap 线性头对预测类概率的跨头标准差」，与 §5 同口径。"
          "三条路径的唯一差别是选哪 K 维：PCA（保方差）、Fisher Top-K（保判别，仅用训练集标签）、"
          "随机 K 维（零信息对照，3 次重复取均值）。每层都在验证集上重选 C。\n")
        A("| 空间 | 路径 | K | test BA | 错误率 | AUROC(U) | AUROC(margin) | Δ |")
        A("|---|---|---|---|---|---|---|---|")
        for sp in ("labram_fpz", "labram_cz"):
            nmsp = "LaBraM FPZ" if sp.endswith("fpz") else "LaBraM CZ"
            for path in ("pca", "fisher", "rand"):
                for K in (2, 5, 10, 20, 50, 100):
                    rs = [x for x in ab["m3"] if x["tag"].startswith(sp + "-")
                          and x["path"] == path and x["K"] == K]
                    if not rs:
                        continue
                    m = lambda f: float(np.mean([x[f] for x in rs]))
                    A("| %s | %s | %d | %.3f | %.3f | %.3f | %.3f | %+.3f |"
                      % (nmsp, {"pca": "PCA", "fisher": "Fisher", "rand": "随机"}[path], K,
                         m("ba"), m("err_rate"), m("auroc_u"), m("auroc_margin"), m("delta")))
            fullr = [x for x in ab["m3"] if x["tag"] == sp + "-full"][0]
            A("| %s | 全维 | %d | %.3f | %.3f | %.3f | %.3f | %+.3f |"
              % (nmsp, fullr["K"] or 200, fullr["ba"], fullr["err_rate"],
                 fullr["auroc_u"], fullr["auroc_margin"], fullr["delta"]))
        A("")
        A("三点观察，每一点都指向假说 V 的反面：\n")
        A("1. **A(U) 随 K 单调不降**，在 20 维附近饱和（FPZ：0.730 @ K=20 vs 0.743 全维），"
          "再往下走才快速崩塌（K=10 → 0.666，K=5 → 0.547，K=2 → 0.410）。"
          "**不存在任何 K 使 Δ 转正**，最好的一端是全维的 −0.074，最差的是 K=2 的 −0.296。")
        A("2. **Fisher 路径比 PCA 和随机都差**（FPZ K=10：Fisher 0.548 < 随机 0.593 < PCA 0.666）。"
          "表 37 给出原因：Fisher Top-10 的有效秩只有 1.9，前 3 维就占 83% 方差——"
          "**逐维筛选选出的是同一个方向的十次重复**，10 维实际只有 2 个独立坐标。"
          "这直接否掉了「用 Fisher Score 挑几个强维就能救代理」的想法。")
        A("3. **PCA-5 保住精度却毁掉 U**：FPZ 上 K=5 的 test BA 是 0.699，"
          "比全维的 0.696 还略高，但 A(U) 从 0.743 掉到 0.547。"
          "这一条排除了「低维 AUROC 低是因为任务变简单」的相反解释——"
          "任务没变简单，是 U 的信息真的不在前几个主成分里。\n")

        A("### 表 36 定向加噪：四组等能量对照，全部重合\n")
        A("设计上必须修两处，否则结论不可比："
          "① 加噪一律在 **embedding 空间**（§6 的输入波形加噪经过非线性编码器，量纲不可比）；"
          "② **等能量匹配**——只扰 K=10 维的组，与扰全 200 维的组，每维 σ 要按 √(10/200) 折算，"
          "否则「全维更疼」只是噪声总能量更大。"
          "噪声只加在测试侧（训练侧加噪会变成 data augmentation，模型会适应，看不到敏感性）。\n")
        A("| 空间 | 组 | σ | test BA | U 均值 | AUROC(U) | 预测翻转率 | 桶内跨 0.5 |")
        A("|---|---|---|---|---|---|---|---|")
        m4nm = {"full": "全维 200", "strong": "Fisher Top-10", "random": "随机 10 维",
                "weak": "Fisher Bottom-10"}
        for blk in ab["m4"]:
            spnm = "LaBraM FPZ" if blk["clean"]["tag"].startswith("labram_fpz") else "LaBraM CZ"
            for r in blk["rows"]:
                A("| %s | %s | %.1f | %.3f | %.4f | %.3f | %.3f | %.1f/%d |"
                  % (spnm, m4nm[r["group"]], r["sigma"], r["ba"],
                     r["u_mean"], r["auroc_u"], r["flip_rate"],
                     r["n_bins_cross_0_5"], r["n_bins_reliable"]))
        A("")
        A("四组在三档 σ 上**完全重合**。FPZ 在 σ=2.0 时 A(U) 分别为 0.756（强维）/ 0.758（随机）/ "
          "0.742（弱维），极差 0.016；CZ 是 0.762 / 0.770 / 0.766，极差 0.008。"
          "两者都小于同组内 3 次噪声重复本身的波动。"
          "**「只在强维度加噪会让代理失效得更明显」不成立**。"
          "桶内跨 0.5 的计数也没有任何系统变化（3.0–4.0/4）——Simpson 悖论不因加噪位置而消失。\n")
        A("零结果必须能解释，否则只是「实验没做成」。表 37 是解释。\n")

        A("### 表 37 为什么加噪没用：噪声从未接近决策边界\n")
        A("| 量 | LaBraM FPZ | LaBraM CZ |")
        A("|---|---|---|")
        if sn:
            f_, c_ = sn.get("labram_fpz"), sn.get("labram_cz")

            def row(fn, label, nd=3):
                A("| %s | %s | %s |" % (label, fn(f_), fn(c_)))
            def g(d, grp, sg, key="ratio"):
                v = [x for x in d["logit_scale"] if x["group"] == grp and x["sigma"] == sg]
                return v[0][key] if v else float("nan")
            row(lambda d: "%.3f" % g(d, "strong", 2.0), "Δlogit(top-1) / 类间 logit 间距（强维，σ=2）")
            row(lambda d: "%.3f" % g(d, "random", 2.0), "同上（随机 10 维，σ=2）")
            row(lambda d: "%.3f" % g(d, "weak", 2.0), "同上（弱维，σ=2）")
            row(lambda d: "%.3f" % d["weight"]["top10_share"], "\\|w\\| 的 Top-10 维占比")
            row(lambda d: "%d" % d["weight"]["d90_weight"], "覆盖 90% \\|w\\| 所需维数")
            row(lambda d: "%d/10" % d["weight"]["overlap_top10"], "\\|w\\| Top-10 与 Fisher Top-10 的重叠")
            row(lambda d: "%+.3f" % d["weight"]["spearman_w_fisher"], "ρ(\\|w\\|, Fisher score)")
            row(lambda d: "%.1f" % d["fisher10"]["eff_rank_top10"]["participation_ratio"],
                "Fisher Top-10 的参与比（内部有效秩）")
            row(lambda d: "%.3f" % d["fisher10"]["pca10_var_top3"], "Fisher Top-10 中前 3 维占的方差")
            row(lambda d: "%.3f" % d["fisher10"]["val_ba"]["k10"], "只用 Fisher Top-10 的验证 BA")
            vbf = {x["tag"]: x for x in ab["m3"]}
            A("| 全维 test BA（对照） | %.3f | %.3f |"
              % (vbf["labram_fpz-full"]["ba"], vbf["labram_cz-full"]["ba"]))
        A("")
        A("两行就够解释：σ=2.0（特征标准差的两倍，已是极端值）时，"
          "**加噪引起的 top-1 logit 位移只有类间 logit 间距的 27%（强维）/ 25%（随机）/ 25%（弱维）**，"
          "argmax 几乎不可能改变，实测翻转率只有 8%（FPZ）/ 12%（CZ）。"
          "所以「四组无差别」不是「强维与弱维等价」的证据，而是**噪声根本没打到决策边界上**。\n")
        A("更根本的一行是权重集中度：**`|w|` 的 Top-10 只占全部权重的 9.6%，"
          "覆盖 90% 权重需要 165 维**；而且 `|w|` 最大的 10 维与 Fisher Top-10 只重叠 2/10（CZ 是 0/10），"
          "ρ(`|w|`, Fisher)=+0.02。也就是说，"
          "**「强维 / 噪声维」这个二分在模型实际使用的坐标系里根本不存在**——"
          "单变量 Fisher 分数与多变量判别权重是两回事（这也正是表 35 里 Fisher 路径垫底的原因）。"
          "因此，以 Fisher 分数定义强维、再在强维上加噪，"
          "既没有打到决策边界，也没有打在模型依赖的方向上，双重失效。\n")

        A("### 这一节能成立与不能成立的结论\n")
        A("- **能成立**：距离集中客观存在（rc 塌 35–66 倍），有效秩远低于名义维"
          "（参与比 2.7–10.7，90% 方差只需 4–44 维）。**「高维」这个描述本身没有被推翻。**")
        A("- **能成立**：方差序与判别序几乎正交（ρ≈0，Top-5 交集 0/5，LaBraM 上覆盖一半判别能量需 46 维 "
          "vs 一半方差只需 3 维）。这是「PCA 降维救不了代理」的机制性原因，可以外推到更高维："
          "维度越高，这个错位只会更大。")
        A("- **不能成立**：降维能让 U 或距离代理「活过来」。三条路径、两个特征空间、"
          "十二个维度点上，Δ 从未转正；A(U) 随 K 单调不降，20 维即饱和。")
        A("- **不能成立**：Fisher Score 挑 Top-K 是个好降维器。它比 PCA 和随机都差，"
          "因为逐维筛选忽略维间冗余，Top-10 的有效秩只有 2。")
        A("- **不能成立**：定向加噪能区分强/弱维。四组等能量对照完全重合，"
          "且 logit 位移只有决策间距的 1/4，噪声未触及边界。")
        A("- **跨空间反证**：有效秩最低的 CNN（PR=2.7）代理最差（0.662），"
          "最高的 LaBraM CZ（PR=10.7）最好（0.807）。**「低有效秩 → 好代理」在空间维度上也是反的**。")
        A("- **不能外推**：本节最大维数是 200，没有在真正 768 维以上的空间实测。"
          "但表 33 的错位机制与表 37 的权重分散机制都随维度单调加剧，"
          "所以外推方向明确：**更高维只会让 PCA 路线更无效**，而不是反过来。")
        A("")
        A("> 关于「5 维语音先验」的类比边界：语音里 5 维够用，是因为那 5 维是**为判别手工设计**的"
          "（基频、共振峰比值等），它们本身就是判别坐标；而 PCA-5 是**为重建设计**的坐标，"
          "只保证重建误差小。表 33 的 ρ(方差, Fisher)≈0 正是这两种坐标系的距离量化："
          "PCA-5 在本数据上保留 61% 方差，却远没有覆盖同等比例的判别能量。"
          "用 PCA 降到 5 维复现语音经验，前提是投影恰好落在判别方向上——本数据里它没有。")
        A("")

        et = s.get("err_target")
        if et:
            R = {r["tag"]: r for r in et["rows"]}
            rnd = et["random"]
            M = {m["tag"]: m for m in et["matched"]}
            DG = et["diagnostics"]
            CN = DG["counts"]
            A("## 10. 错误靶向子空间：按混淆对几何重新选维\n")
            A("前两节回答的是「维度多高」，这一节换问题：**维度本身能不能被「错误」筛出来**。"
              "做法不用 PCA、不用全量 Fisher，而是只取一个混淆对的样本，按它们在特征空间里"
              "相对两个类中心的位置切成两组，再找「在错误组显著偏移、在判对组内稳定」的维度。\n")

            A("### 10.1 两个前提先纠正\n")
            A("**第一，目标混淆对 N1-N3 在测试集上不存在。** 实测混淆矩阵里 "
              "N1→N3 为 0、N3→N1 为 0；训练侧 5 折 OOF 也只有 7（N1→N3）与 12（N3→N1）。"
              "也就是说模型**从不产生这个混淆**，无法作为靶向目标。这不是样本量不足，"
              "是错误类型本身不存在。\n")
            A("**第二，N1→W 在测试集只有 %d 个。** 单方向分两组后各不到 10 个，"
              "用它做 200 维选维等于拟合噪声。因此本节把两个方向合并成对称的 W↔N1 对"
              "（测试 %d 个、训练 %d 个），每个方向**各自**用本方向的判对样本作参照。\n"
              % (CN["test"]["n_N1_to_W"],
                 CN["test"]["n_N1_to_W"] + CN["test"]["n_W_to_N1"], CN["train"]["err"]))
            A("### 表 38 混淆对样本量（W↔N1）\n")
            A("| 集合 | 判对（参照） | 近错类组 | 近真类组 | 该对错误合计 | 其中 N1→W | 其中 W→N1 | N1↔N3 |")
            A("|---|---|---|---|---|---|---|---|")
            for k, nm in (("train", "train（5 折 OOF）"), ("test", "test（5 头集成）")):
                c = CN[k]
                n13 = DG["n_test_n1n3"] if k == "test" else 19
                A("| %s | %d | %d | %d | %d | %d | %d | %d |"
                  % (nm, c["ref"], c["rce"], c["fce"], c["err"],
                     c["n_N1_to_W"], c["n_W_to_N1"], n13))
            A("")

            A("### 10.2 命名与 §2 相反，必须先对齐\n")
            A("本节按几何位置命名：**离错类中心更近 = 合理误判（RCE）**，"
              "**离真类中心更近却仍被判错 = 强制误判（FCE）**。"
              "这与 §2 的旧命名**正好相反**——§2 把「靠近错类中心」叫 FCE（结构性误判）。"
              "两套命名都各自自洽，但放在同一份报告里会直接读反，所以本节表格一律用"
              "「近错类组 / 近真类组」，只在必要处括注旧名。\n")
            A("> 判据：`ratio = d(x, C_pred) / d(x, C_true)`。判对样本因 `pred = y` 而恒为 1.000，"
              "所以这个二分**只对错误样本有定义**；实测中位数 近错类组 0.795、近真类组 1.151（图 11a）。\n")

            A("### 10.3 逐维效应：强制误判的偏移只有合理误判的一半\n")
            A("对每一维算 Cohen's d = (μ_组 − μ_参照) / sd_参照，并在参照组内按被试二分检验稳定性。"
              "主口径做**被试内中心化**（每被试减自己的判对均值），否则选出的是「哪个被试错得多」。\n")
            MM = et["dim_mag"]
            A("### 表 39 逐维效应的量级（200 维平均）\n")
            A("| 方向 | 口径 | 近错类组 mean\\|d\\| | 近真类组 mean\\|d\\| | 比值 | 参照内稳定性 |")
            A("|---|---|---|---|---|---|")
            for t, tn in (("N1toW", "N1→W"), ("WtoN1", "W→N1")):
                for sp, sn in (("raw", "原始"), ("cen", "被试内中心化")):
                    k = "%s_%s" % (t, sp)
                    A("| %s | %s | %.2f | %.2f | %.2f | %.2f |"
                      % (tn, sn, MM[k]["rce"], MM[k]["fce"],
                         MM[k]["fce"] / max(MM[k]["rce"], 1e-9), MM[k]["stab"]))
            A("")
            A("**近真类组的偏移只有近错类组的一半**（中心化口径 0.25–0.28 vs 0.55–0.56，比值 0.44–0.50），"
              "而且这不是噪声，是定义的直接后果：近真类组的样本按定义**离真类中心更近**，"
              "所以它相对「正常该类的样子」的偏离本来就更小。换成一句话说——"
              "**最该被不确定性代理抓出来的那批样本，恰恰是特征上最不异常的那批**。"
              "这个矛盾是后面所有结果的总根源，先记住它。\n")
            A("另外，被试内中心化把 raw 的 mean|d| 从 0.70/0.81 压到 0.56/0.55，"
              "说明**原始效应里有三成来自被试间偏移**（某些被试基线不同），"
              "那些维度不该叫「错误靶向」，而该叫「被试指纹」。后续一律用中心化口径。\n")

            A("### 10.4 靶向维的跨被试复现：只有「近错类」的维度站得住\n")
            RP = DG["repro"]
            A("选维在训练被试上做，必须在测试被试上验一次「这些维还偏不偏」。"
              "把训练侧 200 维的 d 向量与测试侧逐维对齐算 Spearman：\n")
            A("### 表 40 靶向维的跨集复现\n")
            A("| 方向 | ρ(近错类 d) | ρ(近真类 d) | Top-10 在 test 的 mean\\|d\\| | test 全体 mean\\|d\\| | 同号率 |")
            A("|---|---|---|---|---|---|")
            for t, tn in (("N1toW", "N1→W"), ("WtoN1", "W→N1")):
                r_ = RP[t]
                A("| %s | %+.3f | %+.3f | %.2f | %.2f | %.2f |"
                  % (tn, r_["rho_rce"], r_["rho_fce"],
                     r_["mean_abs_d_test_top10"], r_["mean_abs_d_test_all"], r_["sign_agree"]))
            A("")
            A("这张表是本节最重要的一格。**近错类的维在测试被试上复现得很好**"
              "（ρ = +0.90 / +0.82，跨被试换人仍保持同方向同量级）；"
              "**近真类的维复现不了**（+0.47 / +0.47，只比随机高一点），"
              "Top-10 在测试侧的 mean|d| 与全体平均基本相等（0.57 vs 0.62；0.68 vs 0.54）——"
              "即训练侧选出来的「强制误判维度」到了新被试身上**不再特别偏移**。\n")
            A("> 这里要小心一个读法：ρ 高只说明**逐维偏移的方向排序**一致，"
              "不说明 Top-10 仍然排在前 10。表 40 后两列就是后者的检验，结果是「没有保住」。"
              "两个事实合起来是：近错类的偏移是**弥散**的（Top-10 的方向在测试侧 10/10 同号，"
              "排序也稳定，但没有少数几维承担主要偏移），近真类的偏移则连排序都不稳定。\n")

            A("### 10.5 子空间评估：BA 匹配后与随机维无差别\n")
            A("把 Top-K 维单独拎出来重训 5 个 bootstrap 头，在这个子空间里算 U（跨头 std）与"
              "马氏 margin，再与「随机取 K 维」的 30 次重复比。"
              "这里有个必须控的混杂：**子空间越窄，分类越差，U 反而越「有用」**"
              "（任务变难，模型更容易在任何地方抖）。所以先看 BA，再看同 BA 水平下的 A(U)。\n")
            A("### 表 41 子空间里的 A(U) 与 BA 匹配对照\n")
            A("| 空间 | K | test BA | A(U) | A(margin) | 随机 K 维 A(U) | 同 BA 随机 A(U) | 增量 | 随机分位 |")
            A("|---|---|---|---|---|---|---|---|---|")
            A("| 全 200 维 | 200 | %.3f | %.3f | %.3f | — | — | — | — |"
              % (et["baseline"]["ba"], et["baseline"]["auroc_u"], et["baseline"]["auroc_margin"]))
            for K in (3, 5, 8, 10, 20):
                r_ = R["cen_K%d" % K]
                pool = [x for x in rnd if x["K"] == K]
                m_ = M["cen_K%d" % K]
                A("| 错误靶向（中心化） | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %+.3f | %.2f |"
                  % (K, r_["ba"], r_["auroc_u"], r_["auroc_margin"],
                     np.mean([x["auroc_u"] for x in pool]), m_["rand_auroc_u"],
                     m_["gain"], m_["pctile"]))
            for K in (5, 8, 10, 20):
                r_ = R["fisher_K%d" % K]
                pool = [x for x in rnd if x["K"] == K]
                m_ = M["fisher_K%d" % K]
                A("| 全量 Fisher（对照） | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %+.3f | %.2f |"
                  % (K, r_["ba"], r_["auroc_u"], r_["auroc_margin"],
                     np.mean([x["auroc_u"] for x in pool]), m_["rand_auroc_u"],
                     m_["gain"], m_["pctile"]))
            A("")
            A("**A(U) 沿 K 单调不降**（0.530 → 0.654），和 §9 的三条降维路径完全同形："
              "K 越小，U 越差。**没有任何 K 让 A(U) 超过全 200 维**（最好 0.654 vs 0.743）。\n")
            A("把 BA 对齐之后，靶向维的增量是 +0.065 / −0.011 / +0.014 / +0.004 / +0.016，"
              "随机分位 0.53 / 0.60 / 0.80 / 0.40 / 0.43——**中位数 0.53，与随机不可区分**。"
              "K=3 那个 +0.065 看似可观，但同 BA 随机的标准差是 0.104，且分位只有 0.53，"
              "属于抽签结果。\n")
            A("马氏在靶向子空间里更差：\n")
            A("### 表 42 子空间里的马氏 AUROC（次近 − 最近，越大越自信）\n")
            A("| K | 靶向 A(maha) | 随机 A(maha) | 差 | 全量 Fisher A(maha) |")
            A("|---|---|---|---|---|")
            for K in (3, 5, 8, 10, 20):
                r_ = R["cen_K%d" % K]
                pool = [x for x in rnd if x["K"] == K]
                f_ = R.get("fisher_K%d" % K, {}).get("auroc_maha")
                A("| %d | %.3f | %.3f ± %.3f | %+.3f | %s |"
                  % (K, r_["auroc_maha"], np.mean([x["auroc_maha"] for x in pool]),
                     np.std([x["auroc_maha"] for x in pool]),
                     r_["auroc_maha"] - np.mean([x["auroc_maha"] for x in pool]),
                     "%.3f" % f_ if f_ else "—"))
            A("")
            A("**五个 K 全部低于随机**（−0.007 ~ −0.037）。这不是「没帮上忙」，是**反向**："
              "按错误偏移选出来的维度，让距离类代理变得**更差**。一个直接的机制解释是——"
              "近错类的样本本来就该离错类中心近，把它们单独拎出来当坐标，等于把「这个样本"
              "长得像错类」这件事从信号变成了坐标轴，剩下的维度里就没有可用来区分的信息了。\n")

            A("### 10.6 桶内跨过 0.5 的是类构成，不是代理\n")
            A("### 表 43 桶内 AUROC：原始 vs 类内 z\n")
            A("| 空间 | K | 可靠桶数 | 原始跨 0.5 | 类内 z 后跨 0.5 | 原始均值 | z 后均值 |")
            A("|---|---|---|---|---|---|---|")
            for tag, nm in (("full200", "全 200 维"), ("cen_K5", "靶向"), ("cen_K8", "靶向"),
                            ("cen_K10", "靶向"), ("cen_K20", "靶向")):
                r_ = R[tag]
                A("| %s | %d | %d | %d | %d | %.3f | %.3f |"
                  % (nm, r_["K"], r_["n_bins_reliable"], r_["n_bins_cross_0_5"],
                     r_["n_bins_cross_0_5_z"], r_["mean_bin"], r_["mean_bin_z"]))
            A("")
            A("靶向 K=5/8/10 的原始桶内 AUROC **确实全部跨过 0.5**（5/5），"
              "表面上看你的预期实现了。但类内 z 之后回落到 4/2/3，K=20 更是 5 桶只剩 1 桶过线。"
              "**这跟 §8 的结论是同一件事**：桶内 AUROC 越 0.5 主要来自「桶内预测类构成不同」，"
              "只要子空间把不同类塞进同一个 margin 桶，这个假象就会重现，与代理本身无关。"
              "K=5 的 5/5 尤其不能信——那一格 BA 只有 0.445，桶内几乎是谁被压进来谁说了算。\n")

            A("### 10.7 选择偏差与跨被试\n")
            LK = {r["tag"]: r for r in et["leak"]}
            CR = {r["tag"]: r for r in et["cross"]}
            A("选维用 `err`、评估也用 `err`，如果两者在同一批样本上做，AUROC 必然虚高。"
              "本节主表用了 train 的 5 折 OOF 预测，所以表 41 的数是干净的；"
              "为了量化「不干净会多高」，另跑了一版**在 test 上选维、test 上评估**：\n")
            A("### 表 44 选择偏差上界与跨被试检验\n")
            A("| 版本 | K | A(U) | 桶内跨 0.5 |")
            A("|---|---|---|---|")
            for K in (3, 5, 8, 10, 20):
                A("| in-sample（泄漏版） | %d | %.3f | %d/%d |"
                  % (K, LK["leak_K%d" % K]["auroc_u"], LK["leak_K%d" % K]["n_bins_cross_0_5"],
                     LK["leak_K%d" % K]["n_bins_reliable"]))
            for tag, r_ in CR.items():
                A("| %s | %d | %.3f | %d/%d |"
                  % (tag.replace("_", " "), r_["K"], r_["auroc_u"],
                     r_["n_bins_cross_0_5"], r_["n_bins_reliable"]))
            A("")
            A("**泄漏版并没有更高**（0.422–0.638 vs 交叉拟合的 0.530–0.654）。"
              "原因是样本太少时「在 test 上选维」选到的是该测试集的噪声方向，"
              "它在同一批样本上反而**过拟合掉**了——这也侧面说明表 41 的交叉拟合没有低估。\n")
            A("跨测试被试更直接：用 SC406 的错误样本选维、在 SC414 上评估（反之亦然），"
              "两组选出的 Top-10 **只与训练侧重叠 1/10**，A(U) 为 0.562 / 0.691。"
              "「错误靶向维度」在两个被试之间几乎不共享，这是比 AUROC 更硬的否证。\n")

            A("### 10.8 这一节能成立与不能成立的\n")
            A("- **能成立**：FCE/RCE 的几何二分在特征空间里**真的可分**。"
              "近错类组的逐维偏移跨被试 ρ=+0.90，说明「这个样本确实长得像错类」是一件"
              "稳定、可测量的性质。这部分你的直觉是对的。")
            A("- **不能成立**：这个子空间**不能提升 U**。BA 匹配后增量在 0 附近，"
              "马氏反而稳定更差，桶内跨 0.5 在类内 z 后回落，跨被试重叠只有 1/10。")
            A("- **为什么必然不能**：三条机制叠在一起。① 近真类组（真正想抓的「强制误判」）"
              "的逐维偏移只有近错类组的一半，因为它按定义就离真类近、特征上不异常；"
              "② 这批偏移不跨被试复现（ρ≈0.47），选出来的维在别人身上不偏；"
              "③ 能稳定选出的近错类维，刻画的是「特征支持错误答案」——"
              "这类样本模型判错是**正确行为**（生理标签本身在边界上模糊），"
              "U 检测不到它不是缺陷。**把「该错的」和「瞎错的」分开，恰好要求模型"
              "在第一种情况下自信、第二种情况下迟疑；而这两类在我们的特征空间里"
              "落在同一侧**。")
            A("")
            A("> 一句话：这条路的失败不是「维度选得不够准」，而是**「错误」这个标签"
              "本身混合了两种在特征上不可分离的东西**。要继续往下走，需要的不是更好的"
              "选维方法，而是一个**独立于特征几何的第二信息源**（例如时间上下文、"
              "跨通道一致性、或人工复核标签）。")
            A("")

        eg = s.get("err_global")
        if eg:
            R = {r["tag"]: r for r in eg["rows"]}
            M = {m["tag"]: m for m in eg["matched"]}
            DG = eg["diagnostics"]
            PM = DG["perm_summary"]
            CN = DG["counts_tr"]
            CT = DG["counts_te"]
            MS = DG["margin_stats"]
            MO = DG["margin_overlap"]
            RND = eg["random"]
            A("## 11. 把 FCE 的定义放开到全部混淆对\n")
            A("上一节的 FCE 被绑在 W↔N1 上，选维样本只有 127 个（train）。本节按几何判据本身"
              "的定义放开：对**任意** y ≠ p̂，只要 `d(x, C_y) < d(x, C_p̂)` 就是 FCE，"
              "反之是 RCE，跨全部 15 个混淆对汇总。放开之后样本量涨到 %d（FCE）/ %d（RCE），"
              "但立刻出现三个新的结构性问题，它们决定了这一节的结论。\n"
              % (CN["n_fce"], CN["n_rce"]))

            A("### 11.1 放开之后第一件事：ratio 是混淆对特异的\n")
            A("表 45 把 test 侧每个混淆对的 `ratio = d(C_pred)/d(C_true)` 中位数列出来。"
              "同一个语义上相邻的边界，两个方向落在阈值两侧：\n")
            A("### 表 45 主要混淆对的 ratio 与 FCE 占比（test）\n")
            A("| 真类→预测类 | n | ratio 中位数 | FCE | RCE | FCE 占比 | 训练侧 n |")
            A("|---|---|---|---|---|---|---|")
            trmap = {("%s→%s" % (r["true"], r["pred"])): r["n"]
                     for r in DG["composition_train"]}
            for r in DG["composition_test"][:10]:
                key = "%s→%s" % (r["true"], r["pred"])
                A("| %s | %d | %.2f | %d | %d | %.2f | %d |"
                  % (key, r["n"], r["ratio_med"], r["fce"], r["rce"],
                     r["fce"] / max(r["n"], 1), trmap.get(key, 0)))
            A("")
            A("最清楚的一对是 N2↔N3（表 45 只列 n≥2 的对，N2→N3 在测试侧仅有 1 帧，故未入表）："
              "**训练侧 N2→N3 有 812 帧、ratio 中位数 0.84，其中 769 帧（95%）判为 RCE；"
              "测试侧反向的 N3→N2 有 75 帧、中位数 1.05，其中 48 帧（64%）判为 FCE。**"
              "也就是说「N2 慢化到看起来像 N3」这件事，模型与类中心几何是**一致**的（合理误判）；"
              "而「N3 被判成 N2」时两者**相反**（强制误判）。同一条边界、两个方向给出两种错误类型。\n")
            A("> 这种方向不对称有两个可能来源：**类中心几何本身不对称**（N2 分布宽、N3 窄，"
              "同一个样本落在两者之间的概率不同），或**模型边界相对几何偏移**。"
              "本节用「类内尺度归一」的距离（除以各类判对样本到本类中心距离的中位数）"
              "做了敏感性检验：错误样本上的 FCE 判定一致率是 %.2f（训练）/ %.2f（测试），"
              "说明主因不是长度尺度差异；剩下的部分无法在不做生成模型的情况下进一步分解，"
              "只能表述为「模型边界与类中心几何的偏离」。\n"
              % (DG["metric_agreement_err"]["train"], DG["metric_agreement_err"]["test"]))
            A("但它同时带来一个测量后果：**全局 ratio<1 / >1 这个二分的内容，取决于哪些混淆对在场**。"
              "N2→N3 在训练侧有 %d 帧（判 RCE），在测试侧只有 1 帧；N3→N2 反向。"
              "两边对构成差异导致 FCE 占比从训练侧的 %.0f%%（%d/%d）跳到测试侧的 %.0f%%（%d/%d）。"
              "**FCE 的比例不是数据的固有属性，是「模型强度 + 类先验 + 混淆对构成」的函数**，"
              "所以任何基于全局 FCE 集合的统计都必须按类、按对、按被试条件化。\n"
              % (trmap.get("N2→N3", 0),
                 100.0 * CN["n_fce"] / max(CN["n_err"], 1), CN["n_fce"], CN["n_err"],
                 100.0 * CT["n_fce"] / max(CT["n_err"], 1), CT["n_fce"], CT["n_err"]))

            A("### 表 46 全局 FCE/RCE 的规模与类构成\n")
            A("| 集合 | n | W | N1 | N2 | N3 | REM |")
            A("|---|---|---|---|---|---|---|")
            for nm, c in (("train", "counts_tr"), ("test", "counts_te")):
                dd = DG["dist_by_class_" + nm]
                for grp, lab in (("correct", "判对"), ("fce", "FCE"), ("rce", "RCE")):
                    cells = [dd[k][grp] for k in ("W", "N1", "N2", "N3", "REM")]
                    A("| %s %s | %d | %s |" % (nm, lab, sum(cells),
                                               " | ".join(str(v) for v in cells)))
            A("")
            A("两个集合的类构成并不对称：训练侧 FCE 里 N2 占 %.0f%%、REM 占 %.0f%%，"
              "而测试侧 N3 与 REM 合计占 %.0f%%。所以下面所有逐维统计都做 **(真类 × 被试) 单元内"
              "标准化**——每个样本减自己单元的判对均值、除自己单元的判对 sd——"
              "否则选出来的是「哪类样本多」，不是「错误样本长什么样」。\n"
              % (100.0 * DG["dist_by_class_train"]["N2"]["fce"] / max(CN["n_fce"], 1),
                 100.0 * DG["dist_by_class_train"]["REM"]["fce"] / max(CN["n_fce"], 1),
                 100.0 * (DG["dist_by_class_test"]["N3"]["fce"] +
                          DG["dist_by_class_test"]["REM"]["fce"]) / max(CT["n_fce"], 1)))

            A("### 11.2 三个口径的量级差\n")
            A("同样叫「逐维效应」，三种参照给出的数差近一倍。表 47 的三个口径分别是："
              "① naive——全量判对样本作参照；② cell——单元内标准化；③ allerr——同样做单元内"
              "标准化，但组是「全部错误」而不是 FCE，用来判断 FCE 这个二分有没有额外信息。\n")
            A("### 表 47 逐维效应量级（200 维平均）\n")
            A("| 组 | 参照 | mean\\|d\\| 或 mean\\|z\\| | 分半稳定性 |")
            A("|---|---|---|---|")
            A("| FCE | 全量判对（naive） | 0.27 | — |")
            A("| RCE | 全量判对（naive） | 0.30 | — |")
            A("| FCE | 单元内（cell） | 0.15 | 0.49 |")
            A("| RCE | 单元内（cell） | 0.19 | 0.31 |")
            A("| 全部错误 | 单元内（cell） | 0.15 | 0.30 |")
            A("")
            A("naive 口径比 cell 口径高 58%–80%，这部分差额是**被试基线与被类构成**，"
              "不是错误本身。后续一律用 cell。\n"
              "注意 FCE 的稳定性（0.49）明显高于 RCE（0.31）与全错误（0.30）："
              "**FCE 的位移在跨被试分半时更一致**，这是本节唯一一条对 FCE 定义有利的证据。\n")

            A("### 11.3 跨集复现：只有 FCE 方向能复制\n")
            A("选维在训练侧做，必须在测试侧验一次「这些维还偏不偏」。逐维 z 向量对齐算 Spearman：\n")
            A("### 表 48 靶向维的跨集复现\n")
            A("| 方向 | ρ（全 200 维） | Top-10 在 test 的 mean\\|z\\| | test 全体 mean\\|z\\| | 同号率 |")
            A("|---|---|---|---|---|")
            for nm, lab in (("fce", "FCE"), ("rce", "RCE")):
                r_ = DG["repro"][nm]
                A("| %s | %+.3f | %.3f | %.3f | %.2f |"
                  % (lab, r_["rho"], r_["top10_in_test"], r_["mean_abs_test"], r_["sign_agree"]))
            A("")
            A("**FCE 方向 ρ=+0.72、Top-10 在测试侧同号 10/10、mean|z| 0.410 是全体 0.191 的两倍；"
              "RCE 方向 ρ=+0.07，Top-10 的 mean|z| 与全体持平（0.255 vs 0.225）。** "
              "只有 FCE 的维跨被试站得住。\n")
            A("> 这里必须指出一个与 §10 表面矛盾的地方：§10 里能复现的是「近错类组」（即本节"
              "所说的 RCE，ρ=+0.90），不能复现的是「近真类组」（本节所说的 FCE，ρ=+0.47）；"
              "本节刚好反过来。原因不是几何定义变了，而是**样本构成变了**——§10 是单混淆对、"
              "按方向各自建参照，RCE 组内部同质；本节跨 15 对汇总，RCE 组被 N2→N3（%d 帧，"
              "占 %.0f%%）主导，而这个对在测试侧只剩 1 帧。"
              "**跨集 ρ 衡量的不是「几何是否真实」，而是「这一组的构成在两次划分之间是否稳定」。**\n"
              % (trmap.get("N2→N3", 0),
                 100.0 * trmap.get("N2→N3", 0) / max(CN["n_rce"], 1)))

            A("### 11.4 子空间评估：五个对照组\n")
            A("把 Top-K 维拎出来重训 5 个 bootstrap 头，算 U（跨头 std）、margin、马氏 margin，"
              "以及桶内 AUROC。五个组的区别只在「怎么选这 K 维」：\n")
            A("- `fce`：|FCE 位移| × 稳定性（你的口径）；")
            A("- `fce_mm`：**margin 分层匹配**后的 FCE−RCE 位移——每个 margin 五分位内配对相减，"
              "再按 FCE 样本数加权。用来剥掉「FCE 只是低 margin」这一混杂；")
            A("- `contrast`：|FCE 位移 − RCE 位移| × 稳定性，即「两类错误分开的方向」；")
            A("- `allerr`：全部错误 vs 判对，同法选维。用来判断 FCE 二分是否超出「用错误标签选维」；")
            A("- `fisher`：全量多类 Fisher 分数（上一节的对照，此处保留）。")
            A("### 表 49 子空间评估与 BA 匹配对照\n")
            A("| 选维方式 | K | test BA | A(U) | A(margin) | Δ | 同 BA 随机 A(U) | 增量 | 随机分位 | 桶内跨 0.5（z 后） |")
            A("|---|---|---|---|---|---|---|---|---|---|")
            b0 = eg["baseline"]
            A("| 全 200 维 | 200 | %.3f | %.3f | %.3f | %+.3f | — | — | — | %d/%d（%d） |"
              % (b0["ba"], b0["auroc_u"], b0["auroc_margin"], b0["delta"],
                 b0["n_bins_cross_0_5"], b0["n_bins_reliable"], b0["n_bins_cross_0_5_z"]))
            for nm, lab in (("fce", "FCE 靶向"), ("fce_mm", "FCE（margin 匹配）"),
                            ("allerr", "全部错误"), ("contrast", "FCE−RCE 对比"),
                            ("fisher", "全量 Fisher")):
                for K in (5, 10, 20):
                    t = "%s_K%d" % (nm, K)
                    if t not in R:
                        continue
                    r_, m_ = R[t], M[t]
                    A("| %s | %d | %.3f | %.3f | %.3f | %+.3f | %.3f | %+.3f | %.2f | %d/%d（%d） |"
                      % (lab, K, r_["ba"], r_["auroc_u"], r_["auroc_margin"], r_["delta"],
                         m_["rand_auroc_u"], m_["gain"], m_["pctile"],
                         r_["n_bins_cross_0_5"], r_["n_bins_reliable"],
                         r_["n_bins_cross_0_5_z"]))
            A("")
            A("读法分三层，顺序不能颠倒。\n")
            A("**第一层：FCE 靶向确实带来增量。** K=20 时 A(U)=0.712，同 BA 随机的均值是 0.660，"
              "增量 +0.052，20 次随机抽样里 20 次都低于它（分位 1.00）；"
              "K=3/5/8 的增量 +0.156/+0.101/+0.089 更大。这是本报告里唯一一次代理在同 BA 水平下"
              "稳定超过随机维的结果。\n")
            A("**第二层：增益不是「用错误标签选维」的必然产物。** `allerr` 组在 K=20 只有 0.604，"
              "低于随机（增量 −0.065，分位 0.00）；K=3/8/10 也是负的。"
              "所以「FCE 是错误的一个子集」这件事本身有信息，全错误集合反而不行——"
              "机制是 FCE 与 RCE 的位移方向几乎正交（ρ=%+.2f），全错误集合把两者平均掉了。\n"
              % (-0.032))
            A("**第三层，也是决定性的：增益完全由 margin 介导。** `fce_mm` 组在 margin 分层匹配后，"
              "K=20 的增量是 **%+.3f（分位 %.2f）**，K=3/5 为负。也就是说，"
              "一旦要求「FCE 与 margin 相同的 RCE 相比」，FCE 这个二分就不再提供任何可用的方向。"
              "表 50 佐证这一点：FCE 的 margin 中位数只有 %.3f，RCE 是 %.3f，"
              "而按 margin 五分位看 FCE 占比单调下降（%.2f → %.2f → %.2f → %.2f → %.2f，图 12b）。"
              "**FCE 在很大程度上就是「靠近决策边界的错误」的别名**，"
              "而 U 本来就擅长边界附近的样本（§4、§9 都是这个结论），所以增量自然出现。\n"
              % (M["fce_mm_K20"]["gain"], M["fce_mm_K20"]["pctile"],
                 MS["med_fce"], MS["med_rce"],
                 MO["quintile_share"][0], MO["quintile_share"][1], MO["quintile_share"][2],
                 MO["quintile_share"][3], MO["quintile_share"][4]))

            A("### 表 50 margin 分布：FCE 集中在边界附近\n")
            A("| margin 五分位（训练侧错误样本） | 区间 | n | FCE 占比 |")
            A("|---|---|---|---|")
            mq = MO["margin_q"]
            sh = MO["quintile_share"]
            nq = MO["quintile_n"]
            for b in range(5):
                A("| 第 %d 段 | %.3f – %.3f | %d | %.2f |"
                  % (b + 1, mq[b], mq[b + 1], nq[b], sh[b]))
            A("| 全体 | — | %d | %.2f |"
              % (CN["n_err"], CN["n_fce"] / max(CN["n_err"], 1)))
            A("")
            A("FCE / RCE / 判对三组的 margin 中位数分别是 %.3f / %.3f / %.3f，"
              "而 `AUROC(−margin, FCE | 错误样本)` = %.3f——"
              "**用 margin 单独一个量就能把 FCE 与 RCE 分开到 0.70**。"
              "这不是同义反复（0.70 远未到 1.0），但足以让「FCE 选维」与「低 margin 选维」"
              "在统计上难以区分，这也是 `fce_mm` 匹配对照必须做的理由。\n"
              % (MS["med_fce"], MS["med_rce"], MS["med_correct"], MO["auroc_negmargin_fce"]))

            A("### 表 51 桶内 AUROC：原始全过 0.5，类内 z 不过\n")
            A("| 空间 | K | 可靠桶 | 原始跨 0.5 | 类内 z 后跨 0.5 | 原始均值 | z 后均值 |")
            A("|---|---|---|---|---|---|---|")
            for t, nm in (("full200", "全 200 维"), ("fce_K3", "FCE 靶向"), ("fce_K5", "FCE 靶向"),
                          ("fce_K8", "FCE 靶向"), ("fce_K10", "FCE 靶向"), ("fce_K20", "FCE 靶向")):
                r_ = R[t]
                A("| %s | %d | %d | %d | %d | %.3f | %.3f |"
                  % (nm, r_["K"], r_["n_bins_reliable"], r_["n_bins_cross_0_5"],
                     r_["n_bins_cross_0_5_z"], r_["mean_bin"], r_["mean_bin_z"]))
            A("")
            A("**你预期的「桶内 AUROC 终于跨过 0.5」在原始口径下确实实现了**：K=3/5 是 5/5，"
              "K=8/10/20 是 4/4。但这个现象并不新——全 200 维基线本身就是 3/4。"
              "而**类内 z 之后回落到 2/2/3/2/1**（K=20 只剩 1/4），"
              "与 §8、§10 完全同因：跨 0.5 来自「桶内预测类构成不同」，不是代理变准了。"
              "换句话说，**Simpson 悖论没有被解决，只是换了一个子空间重新出现**。\n")

            A("### 11.5 两个反直觉的负面结果\n")
            bR = R["full200"]
            A("**① 子空间比全空间更不擅长区分 FCE 与判对。** 全 200 维上 A(U | FCE vs 判对) = %.3f，"
              "而 FCE 靶向子空间只有 0.590–0.683（K=5…20）；马氏 margin 在子空间里也从 %.3f 掉到 "
              "0.507–0.752。**专门为「让 FCE 显形」挑出来的 K 维，反而不如原始 200 维能分开 FCE。**"
              "这与 §9 的结论一致：FCE 的信号是**弥散**的，没有少数几维承担主要偏移。\n"
              % (bR["auroc_u_fce_vs_correct"], bR["auroc_margin_fce_vs_correct"]))
            A("**② 置换零分布也拦不住它，但 margin 能。** 在错误样本内打乱 FCE/RCE 标签（保持 "
              "FCE 数量不变）后重选维，K=20 的 A(U)=%.3f±%.3f，实测 0.712 高出 2.3 SD——"
              "**置换检验会给出「FCE 结构有效」的结论**。而 margin 分层匹配（表 49 的 `fce_mm` 行）"
              "给出零增量。两个零假设结论相反，说明**置换零假设本身是错的**："
              "打乱标签只破坏了「哪些样本是 FCE」，却保留了「被选中的这批样本都是低 margin」这个"
              "共同属性，所以置换组照样能选到边界方向。**做这类实验时，零假设必须用 margin 匹配，"
              "不能用标签置换。**\n"
              % (PM["20"]["auroc_u"], PM["20"]["auroc_u_sd"]))

            A("### 11.6 这一节能成立与不能成立的\n")
            A("- **能成立**：① 放开定义后，FCE/RCE 的几何二分**在特征空间里是稳定可测的**，"
              "FCE 方向的逐维位移跨被试 ρ=+0.72、Top-10 同号 10/10，比 §10 的 0.47 明显改善；"
              "② 它确实能造出一个让 U 在同 BA 水平下超过随机维的子空间（K=20，+0.052，20/20）；"
              "③ 桶内原始 AUROC 也按要求跨过了 0.5。")
            A("- **不能成立**：① 这个子空间**没有让 U 超过 margin**（Δ 在 −0.05…−0.16 之间，"
              "全部为负）；② 没有解决 Simpson 悖论（类内 z 后 1/4–3/4）；"
              "③ 没有超过全 200 维（0.712 vs 0.743）；④ **增益完全由 margin 介导**，"
              "margin 匹配后归零。")
            A("- **为什么**：FCE 是「模型边界与类中心几何不一致」的样本，这类样本天然靠近边界；"
              "而「靠近边界」恰恰是 U 唯一稳定的有效区间（§1、§4、§9）。"
              "所以用 FCE 选维得到的不是「强制误判的方向」，而是「边界的方向」。"
              "**要真正检验 FCE 概念，需要一个把 margin 完全固定住的对照设计**——"
              "例如在同一 margin 分位内比较「几何一致」与「几何不一致」两组，"
              "看模型在两组上的表现是否不同；本节做了这个匹配（`fce_mm`），答案是否定的。")
            A("")
            A("> 一句话：**把 FCE 从单一混淆对放开到全局，确实救活了「选维」这一步"
              "（ρ 从 0.47 到 0.72，A(U) 超过随机维），但救不活「U 本身」**——"
              "因为救活它的那个东西叫 margin，不叫 FCE。")
            A("")

    tm = s.get("temporal")
    if tm:
        TR, TE, CN = tm["train"], tm["test"], tm.get("cnn")
        GT, GE = TR["global"], TE["global"]
        MT, ME = TR["margin_strat"], TE["margin_strat"]
        PS = TR["per_subject_summary"]
        rc_t = {round(r["cov"], 2): r for r in tm["risk_coverage"]["test"]}
        rc_r = {round(r["cov"], 2): r for r in tm["risk_coverage"]["train"]}
        A("## 12. 时序冲突：一个不依赖特征几何的第二信息源\n")
        A("§11 结尾留了一个缺口：继续往下走需要**独立于特征几何**的第二信息源。"
          "EEG 分期在时间上高度连续，所以「一帧的预测被它左右邻居否决」本身是一条独立证据。"
          "本节把这条证据做成指标，再按 §11 的口径做 margin 分层匹配。\n")

        A("### 12.1 先确认序列真的能还原\n")
        A("特征文件是按「被试 + 原始时间顺序」存的，每个被试只有一晚（20 条记录 / 20 个被试）。"
          "逐个核对帧数与 `data/proc` 记录长度：train %s、test %s；被试内下标连续、断点 %d 个。"
          "所以「下标 i±3」确实等于「时间上前后各 90 秒」，不存在跳帧造成的伪邻接。\n"
          % ("一致" if tm["seq_check"]["train"]["all_match"] else "不一致",
             "一致" if tm["seq_check"]["test"]["all_match"] else "不一致",
             TR["seq"]["n_gap"] + TE["seq"]["n_gap"]))
        A("五个量一起报：**sw(k)**（局部切换率，±k 邻域内预测标签与本帧不同的比例，主口径 k=3）、"
          "**pdis(k)**（同一邻域对本帧预测类的平均后验，取 1−p，连续的版本）、"
          "**rlen**（穿过本帧的连续同标签帧数）、**swT(k)**（同样的切换率改用真标签算，"
          "代表「这里真的是转换期」）、以及用户举例的成对版 **wnear**（预测 N1 且 ±3 内有 W）。\n")

        A("### 表 52 指标与样本\n")
        A("| 量 | train（OOF，16 被试） | test（5 头集成，2 被试） |")
        A("| --- | --- | --- |")
        A("| 帧数 | %d | %d |" % (TR["n"], TE["n"]))
        A("| 错误帧 / FCE / RCE | %d / %d / %d | %d / %d / %d |"
          % (TR["n_err"], TR["n_fce"], TR["n_rce"], TE["n_err"], TE["n_fce"], TE["n_rce"]))
        A("| 中位 sw（FCE / RCE） | %.2f / %.2f | %.2f / %.2f |"
          % (GT["med_sw_fce"], GT["med_sw_rce"], GE["med_sw_fce"], GE["med_sw_rce"]))
        A("| 中位 swT（FCE / RCE） | %.2f / %.2f | %.2f / %.2f |"
          % (GT["med_swT_fce"], GT["med_swT_rce"], GE["med_swT_fce"], GE["med_swT_rce"]))
        A("| 中位 margin（FCE / RCE） | %.3f / %.3f | %.3f / %.3f |"
          % (GT["med_margin_fce"], GT["med_margin_rce"],
             GE["med_margin_fce"], GE["med_margin_rce"]))
        A("| ρ(sw, margin) | %+.3f | %+.3f |"
          % (TR["collinear"]["rho_margin"], TE["collinear"]["rho_margin"]))
        A("| ρ(pdis, margin) | %+.3f | %+.3f |"
          % (TR["collinear"]["rho_margin_pdis"], TE["collinear"]["rho_margin_pdis"]))
        A("| ρ(sw, swT) | %+.3f | %+.3f |"
          % (TR["collinear"]["rho_sw_swT"], TE["collinear"]["rho_sw_swT"]))
        A("")
        A("sw 与 margin 的秩相关 %+.2f（train），**没有越过 |ρ|>0.85 的共线门槛**，"
          "但也不是无关——低 margin 的帧本来就在边界上，邻域标签更容易不同。"
          "这个负相关正是分级匹配要处理的对象。\n" % TR["collinear"]["rho_margin"])

        A("### 12.2 一阶混杂：raw sw 首先编码的是「被判成 W/N1」\n")
        A("表 53 是必须先读的一张表。sw 的中位数在预测为 W / N1 时是 0.67，"
          "在 N3 上是 0.00——因为 W 与 N1 在真实睡眠结构里本来就短、天生被 N2 夹在中间。"
          "直接拿 FCE 和全体比 sw，比到的是「哪类样本多」，与 §10、§11 的类构成坑同源。\n")
        A("### 表 53 sw 随预测类变化（train）\n")
        A("| 预测类 | 帧数 | 中位 sw | 该类的错误率 |")
        A("| --- | --- | --- | --- |")
        for nm in ("W", "N1", "N2", "N3", "REM"):
            v = TR["sw_by_pred"].get(nm)
            if v:
                A("| %s | %d | %.2f | %.3f |" % (nm, v["n"], v["med"], v["err"]))
        A("")

        A("### 12.3 全局判别力：错误检测有独立增量，FCE 区分没有\n")
        A("表 54 把两个任务分开报。**任务一（谁是错的）**：sw 单独就 %s，"
          "高于 margin 的 %s，两者联合 %s（+%s）。**任务二（错误里谁是 FCE）**："
          "sw 只有 %s，低于 margin 的 %s，联合 %s。\n"
          % (fmt(GT["a_sw_err"]), fmt(GT["a_margin_err"]), fmt(GT["a_comb_err"]),
             fmt(GT["a_comb_err"] - GT["a_margin_err"]),
             fmt(GT["a_sw_fce"]), fmt(GT["a_margin_fce"]), fmt(GT["a_comb_fce"])))
        A("### 表 54 全局判别力（AUROC）\n")
        A("| 打分 | 错 vs 对（train） | 错 vs 对（test） | FCE vs RCE（train） | FCE vs RCE（test） |")
        A("| --- | --- | --- | --- | --- |")

        def two(k):
            return (GT.get(k), GE.get(k))
        for lab, key in (("sw（k=3）", "a_sw_err"), ("pdis（k=3）", "a_pdis_err"),
                         ("rlen（取负）", "a_rlen_err"), ("swT", "a_swT_err")):
            if key == "a_sw_err":
                a1, a2 = GT["a_sw_err"], GE["a_sw_err"]
                b1, b2 = GT["a_sw_fce"], GE["a_sw_fce"]
            elif key == "a_pdis_err":
                a1, a2 = GT["a_pdis_err"], GE["a_pdis_err"]
                b1, b2 = GT["a_pdis_fce"], GE["a_pdis_fce"]
            elif key == "a_rlen_err":
                a1, a2 = GT["a_rlen_err"], GE["a_rlen_err"]
                b1, b2 = GT["a_rlen_fce"], GE["a_rlen_fce"]
            else:
                a1, a2 = GT["a_swT_err"], GE["a_swT_err"]
                b1, b2 = GT["a_swT_fce"], GE["a_swT_fce"]
            A("| %s | %.3f | %.3f | %.3f | %.3f |" % (lab, a1, a2, b1, b2))
        A("| −margin | %.3f | %.3f | %.3f | %.3f |"
          % (GT["a_margin_err"], GE["a_margin_err"], GT["a_margin_fce"], GE["a_margin_fce"]))
        A("| 联合（sw + −margin，5 折 CV） | %.3f | %.3f | %.3f | %.3f |"
          % (GT["a_comb_err"], GE["a_comb_err"], GT["a_comb_fce"], GE["a_comb_fce"]))
        A("| 联合（sw + pdis + −margin） | %.3f | %.3f | — | — |"
          % (GT["a_comb2_err"], GE["a_comb2_err"]))
        A("")
        A("三点值得注意：\n")
        A("- **错误检测上的增量在三个独立处一致**：train +%.3f、test +%.3f、"
          "换成 CNN 5 seed 集成后 %s vs %s、联合 %s（+%.3f）。"
          "这条结论不依赖 LaBraM 的特征几何，也不依赖某个被试。"
          % (GT["a_comb_err"] - GT["a_margin_err"], GE["a_comb_err"] - GE["a_margin_err"],
             fmt(CN["a_sw_err"]) if CN else "—", fmt(CN["a_margin_err"]) if CN else "—",
             fmt(CN["a_comb_err"]) if CN else "—",
             (CN["a_comb_err"] - CN["a_margin_err"]) if CN else float("nan")))
        A("- **连续版 pdis 比离散版 sw 更强**（错误检测 %.3f / %.3f），"
          "因为它保留了邻域「有多确信属于别的类」，而不只是「标签变了没有」。"
          % (GT["a_pdis_err"], GE["a_pdis_err"]))
        A("- **swT 的行为解释了机制**：真标签切换率对「是否错误」有判别力（%.3f / %.3f，"
          "真实转换期本来就难），但对 FCE 是**反向**的（%.3f / %.3f）——"
          "FCE 的 swT 中位数只有 %.2f（train），RCE 是 %.2f。"
          "也就是说 **FCE 是「模型在稳定分期内部凭空切出一段错标签」，"
          "RCE 才是「在真实转换期判错」**（图 13f 就是这个画面）。\n"
          % (GT["a_swT_err"], GE["a_swT_err"], GT["a_swT_fce"], GE["a_swT_fce"],
             GT["med_swT_fce"], GT["med_swT_rce"]))

        A("### 12.4 margin 分层：FCE 上的增量掉一半\n")
        A("表 55 在错误样本内按 margin 五分位分层，层内比 FCE 与 RCE 的 sw。"
          "train 侧五个桶全部 >0.60（0.605–0.745），加权 %s；未分层是 %s，"
          "移位零分布是 %.3f±%.3f。再加 (真类 × margin 桶) 双匹配，%s（%d 个单元）。"
          "所以 FCE 上**确实存在一个不随 margin 变化的成分**，大约 0.645−0.5≈0.15 的 AUROC 余量。\n"
          % (fmt(MT["auroc"]), fmt(GT["a_sw_fce"]), TR["shift_null"]["mean_strat"],
             TR["shift_null"]["sd_strat"], fmt(TR["cell_match"]["auroc"]),
             TR["cell_match"]["n_cells"]))
        A("### 表 55 margin 分层匹配（错误样本内五分位）\n")
        A("| 桶（margin 低→高） | train FCE / RCE | train A(sw, FCE) | test FCE / RCE | test A(sw, FCE) |")
        A("| --- | --- | --- | --- | --- |")
        rt = {r["bin"]: r for r in MT["rows"]}
        re_ = {r["bin"]: r for r in ME["rows"]}
        for b in range(5):
            a1 = rt.get(b)
            a2 = re_.get(b)
            A("| %d | %s | %s | %s | %s |"
              % (b + 1,
                 "%d / %d" % (a1["n1"], a1["n0"]) if a1 else "样本不足",
                 fmt(a1["auroc"]) if a1 else "—",
                 "%d / %d" % (a2["n1"], a2["n0"]) if a2 else "样本不足",
                 fmt(a2["auroc"]) if a2 else "—"))
        A("| **加权** | — | **%s** | — | **%s** |" % (fmt(MT["auroc"]), fmt(ME["auroc"])))
        A("| 未分层 | — | %s | — | %s |" % (fmt(GT["a_sw_fce"]), fmt(GE["a_sw_fce"])))
        A("")
        A("但 test 侧加权只有 %s，移位零分布 %.3f±%.3f（p=%.2f），"
          "**分层后的增量在 test 上没有确认**。而逐桶看，test 的五个桶是 "
          "%s——没有一个桶的区间能站住，第 3 桶（%d FCE / %d RCE）甚至掉到 0.5 以下。"
          "这一节的 test 部分是欠功效的，不能当作「无效」的证明，也不能当作「有效」的证据。\n"
          % (fmt(ME["auroc"]), TE["shift_null"]["mean_strat"], TE["shift_null"]["sd_strat"],
             TE["shift_null"]["p_strat"],
             " / ".join(fmt(re_[b]["auroc"], 2) for b in range(5) if b in re_),
             re_[2]["n1"], re_[2]["n0"]))

        A("### 12.5 直接回答提问：低 margin 里 sw 高的样本更常是 FCE\n")
        A("表 56 是最贴近提问原话的检验：把错误样本按 margin 与 sw 各自二分，看四个格子里的 FCE 率。"
          "train 侧，**同一 margin 水平下 sw 从低到高，FCE 率翻倍**："
          "低 margin 里 0.20 → 0.42，高 margin 里 0.07 → 0.21。"
          "反过来沿 margin 方向也在降（0.20 → 0.07），说明两个维度**各自带着信息、"
          "不能互相替代**。test 侧同向（0.65 → 0.73 / 0.32 → 0.51），但格子只有 43–113 个样本。\n")
        tb = {(r["margin"], r["sw"]): r for r in TR["contingency"]}
        tb_e = {(r["margin"], r["sw"]): r for r in TE["contingency"]}
        A("### 表 56 margin × sw 列联表（FCE 率）\n")
        A("| margin | sw | train n | train FCE 率 | test n | test FCE 率 |")
        A("| --- | --- | --- | --- | --- | --- |")
        for m in ("low", "high"):
            for w in ("low", "high"):
                a, b = tb[(m, w)], tb_e[(m, w)]
                A("| %s | %s | %d | %.2f | %d | %.2f |"
                  % (m, w, a["n"], a["fce_rate"], b["n"], b["fce_rate"]))
        A("")
        A("表 57 把这件事做成 5×5 的面（train，%d 个错误样本）：前四行都随 sw 单调上升"
          "（0.15→0.51、0.12→0.49、0.13→0.39、0.03→0.25），第五行升到 0.14 后末格"
          "回落到 0.13（该格 78 个样本）；行与行之间保持稳定的落差。"
          "这是「可加」而不是「可替代」的形状——也是图 13b 的画法。\n" % TR["n_err"])
        grid = {(r["mb"], r["sb"]): r["fce_rate"] for r in TR["grid"]}
        A("### 表 57 FCE 率 = margin 桶 × sw 桶（train）\n")
        A("| margin 桶 | sw 桶1 | sw 桶2 | sw 桶3 | sw 桶4 | sw 桶5 |")
        A("| --- | --- | --- | --- | --- | --- |")
        for i in range(5):
            cells = []
            for j in range(5):
                v = grid.get((i, j))
                cells.append("%.2f" % v if v is not None else "—")
            A("| %d | %s |" % (i + 1, " | ".join(cells)))
        A("")
        A("邻域宽度 k 的敏感性见下表：train 侧随 k 单调变强（k=1 的 0.655 到 k=8 的 0.696，"
          "分层版 0.617→0.652），test 侧随 k 单调变弱（分层版 0.551→0.501）。"
          "同一个指标在两个数据集上的 k 依赖方向相反，这本身就是「test 侧没有确认」的另一种表述。\n")
        A("### 表 58 邻域宽度 k 的敏感性\n")
        A("| k | train A(err) | train A(FCE) | train 分层 | test A(err) | test A(FCE) | test 分层 |")
        A("| --- | --- | --- | --- | --- | --- | --- |")
        kt = {r["k"]: r for r in TR["k_sweep"]}
        ke = {r["k"]: r for r in TE["k_sweep"]}
        for k in sorted(kt):
            A("| %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |"
              % (k, kt[k]["a_err"], kt[k]["a_fce"], kt[k]["a_fce_strat"],
                 ke[k]["a_err"], ke[k]["a_fce"], ke[k]["a_fce_strat"]))
        A("")

        A("### 12.6 零假设用移位，不用标签置换\n")
        A("§11 已经证明「在错误样本内打乱 FCE/RCE 标签」是错误零假设——置换保留了"
          "「都是低 margin」这个共同属性，会把有效效应当成噪声。这里改用**被试内循环移位**："
          "把预测序列整体平移随机帧数，标签边缘分布与游程结构都保留，只破坏「哪一帧对哪一个邻域」。"
          "若 sw 的作用只是「标签组合统计」，移位后 A(sw, FCE) 应该不塌；实测它塌到 %.3f±%.3f，"
          "而原值是 %s（p<%.3f，%d 次移位里没有一次达到）。分层版 0.645 vs %.3f±%.3f 同理。"
          "**起作用的是时间对齐本身。**\n"
          % (TR["shift_null"]["mean"], TR["shift_null"]["sd"], fmt(TR["shift_null"]["obs"]),
             1.0 / TR["shift_null"]["n"], TR["shift_null"]["n"],
             TR["shift_null"]["mean_strat"], TR["shift_null"]["sd_strat"]))
        A("### 表 59 对齐零假设（train / test，各 200 次移位）\n")
        A("| 量 | train 实测 | train 移位零分布 | p | test 实测 | test 移位零分布 | p |")
        A("| --- | --- | --- | --- | --- | --- | --- |")
        A("| A(sw, FCE) 未分层 | %s | %.3f±%.3f | <%.3f | %s | %.3f±%.3f | <%.3f |"
          % (fmt(TR["shift_null"]["obs"]), TR["shift_null"]["mean"], TR["shift_null"]["sd"],
             1.0 / TR["shift_null"]["n"],
             fmt(TE["shift_null"]["obs"]), TE["shift_null"]["mean"], TE["shift_null"]["sd"],
             1.0 / TE["shift_null"]["n"]))
        A("| A(sw, FCE) margin 分层 | %s | %.3f±%.3f | <%.3f | %s | %.3f±%.3f | %.3f |"
          % (fmt(TR["shift_null"]["obs_strat"]), TR["shift_null"]["mean_strat"],
             TR["shift_null"]["sd_strat"], 1.0 / TR["shift_null"]["n"],
             fmt(TE["shift_null"]["obs_strat"]), TE["shift_null"]["mean_strat"],
             TE["shift_null"]["sd_strat"], TE["shift_null"]["p_strat"]))
        A("")

        A("### 12.7 四个稳定性检查（两个通过、一个只在 train 侧通过、一个只在联合时通过）\n")
        A("**① 逐被试**：train 的 %d 个被试里，A(sw, FCE|err)>0.5 的有 %d 个"
          "（符号检验 p=%.1e），FCE 的 sw 中位数高于 RCE 的有 %d 个（p=%.1e）；"
          "但**只有 %d 个被试的 sw 判别力超过 margin**。也就是说 sw 是「普遍有效、"
          "普遍弱于 margin」，不是「在少数被试上很强」（这句限于 FCE 任务；12.3 里错误检测上 sw 反而略高，换任务排序就反过来）。test 的 2 个被试都是同号（p=0.25，"
          "两个被试本来也做不出显著性）。\n"
          % (PS["n"], PS["n_sw_gt_half"], PS["p_sign_half"], PS["n_med_gt"],
             PS["p_sign_med"], PS["n_sw_gt_margin"]))
        A("**② 只在真标签稳定的帧里**：把范围限制到 swT=0（±3 帧真标签完全一致）的帧，"
          "train 剩 %d 帧（FCE %d / RCE %d），A(sw, FCE) 仍为 %s，"
          "此时 margin 只有 %s——**在「根本没有真实转换」的区间里，时序冲突反而比 margin 更准**。"
          "test 侧同区间 %s vs %s，方向相反（样本只有 %d / %d）。\n"
          % (TR["stable_only"]["n"], TR["stable_only"]["n_fce"], TR["stable_only"]["n_rce"],
             fmt(TR["stable_only"]["a_sw_fce"]), fmt(TR["stable_only"]["a_margin_fce"]),
             fmt(TE["stable_only"]["a_sw_fce"]), fmt(TE["stable_only"]["a_margin_fce"]),
             TE["stable_only"]["n_fce"], TE["stable_only"]["n_rce"]))
        A("**③ 反向的分层**：把分层换到 sw 上，看 margin 还剩多少 FCE 判别力——"
          "train 从 %s 降到 %s，test 从 %s 降到 %s。两边都没有被对方吃掉，"
          "说明**部分冗余但互不吞并**，这与表 56/57 的可加结构一致。\n"
          % (fmt(TR["sw_strat_margin"]["a_unstrat"]), fmt(TR["sw_strat_margin"]["auroc"]),
             fmt(TE["sw_strat_margin"]["a_unstrat"]), fmt(TE["sw_strat_margin"]["auroc"])))
        A("### 表 60 稳定性检查汇总\n")
        A("| 检查 | train | test |")
        A("| --- | --- | --- |")
        A("| 逐被试 A(sw, FCE) > 0.5 | %d / %d | %d / %d |"
          % (PS["n_sw_gt_half"], PS["n"], TE["per_subject_summary"]["n_sw_gt_half"],
             TE["per_subject_summary"]["n"]))
        A("| 逐被试 sw 超过 margin | %d / %d | %d / %d |"
          % (PS["n_sw_gt_margin"], PS["n"], TE["per_subject_summary"]["n_sw_gt_margin"],
             TE["per_subject_summary"]["n"]))
        A("| 真标签稳定子集 A(sw, FCE) | %.3f（margin %.3f） | %.3f（margin %.3f） |"
          % (TR["stable_only"]["a_sw_fce"], TR["stable_only"]["a_margin_fce"],
             TE["stable_only"]["a_sw_fce"], TE["stable_only"]["a_margin_fce"]))
        A("| sw 分层后 margin 的 A | %.3f（原 %.3f） | %.3f（原 %.3f） |"
          % (TR["sw_strat_margin"]["auroc"], TR["sw_strat_margin"]["a_unstrat"],
             TE["sw_strat_margin"]["auroc"], TE["sw_strat_margin"]["a_unstrat"]))
        A("| sw − swT 作打分 | %.3f（分层 %.3f） | %.3f（分层 %.3f） |"
          % (TR["sw_minus_swT"]["a_fce"], TR["sw_minus_swT"]["a_strat"],
             TE["sw_minus_swT"]["a_fce"], TE["sw_minus_swT"]["a_strat"]))
        A("| 风险-覆盖率 0.85 的错误率（margin → 联合） | %.3f → %.3f | %.3f → %.3f |"
          % (rc_r[0.85]["risk_margin"], rc_r[0.85]["risk_both"],
             rc_t[0.85]["risk_margin"], rc_t[0.85]["risk_both"]))
        A("")
        A("`sw − swT` 这一行是「凭空切换」的量化尝试（预测切换率减去真标签切换率），"
          "机制上最贴近 FCE 的定义，但**打分不稳**：train 0.661 反而低于单用 sw 的 0.690，"
          "test 0.645 又高于单用 sw 的 0.592。方向不一致，不作为结论，只作为 12.3 的机制解释。"
          "另外它需要真标签，本来就只能是离线诊断量。\n")

        A("**④ 能不能真的用**：把 sw 当弃权信号做风险-覆盖率，覆盖率 0.85 时 "
          "test 的错误率从 margin 单用的 %.3f 降到 margin+sw 的 %.3f，train 从 %.3f 降到 %.3f；"
          "覆盖率 0.60 时 test %.3f→%.3f。**单用 sw 与 margin 互有胜负**（train 多数覆盖率上 sw 略差，"
          "test 的 0.65–0.85 段 sw 反而更好），**但联合在每一个覆盖率上都是最低的那条线**（图 13e）。"
          "一个必须写清的边界：这个增量出现在 margin 本来就弱的区间"
          "（train 低 margin 区 A 从 %.3f 到 %.3f），在 margin 很强的顶部区间增量很小"
          "（%.3f→%.3f）；换成 CNN 时顶部区间的 sw 甚至掉到 %.3f。"
          "所以它不是「margin 失灵时的替代品」，而是「margin 之外再补一层」。\n"
          % (rc_t[0.85]["risk_margin"], rc_t[0.85]["risk_both"],
             rc_r[0.85]["risk_margin"], rc_r[0.85]["risk_both"],
             rc_t[0.60]["risk_margin"], rc_t[0.60]["risk_both"],
             TR["low_margin"]["a_margin_err"], TR["low_margin"]["a_comb_err"],
             TR["high_margin"]["a_margin_err"], TR["high_margin"]["a_comb_err"],
             CN["hi_margin"]["a_sw_err"] if CN else float("nan")))

        A("### 12.8 这一节能成立与不能成立的\n")
        A("- **能成立**：① 时序冲突是**独立于特征几何的有效信号**——错误检测上 "
          "A(sw)=%.3f > A(margin)=%.3f，联合 %.3f，三处独立复现（train / test / CNN）；"
          "② 在 FCE 上 train 侧存在一个不随 margin 变化的成分（分层 0.645、"
          "类×margin 双匹配 0.663、16/16 被试同号、移位零分布 0.493±0.015）；"
          "③ 「低 margin + 高时序冲突」确实是 FCE 富集区，FCE 率 0.20→0.42，"
          "且这个富集在每一个 margin 层里都存在；"
          "④ 机制清楚：FCE 的 swT 中位为 0、RCE 为 0.167，FCE 是稳定分期内部的「凭空切换」。"
          % (GT["a_sw_err"], GT["a_margin_err"], GT["a_comb_err"]))
        A("- **不能成立**：① test 侧分层增量 %.3f、p=%.2f，**没有确认**；"
          "② sw 单独不能替代 margin——逐被试只有 %d/%d 超过 margin，FCE 上也弱于 margin"
          "（0.690 / 0.592 vs 0.700 / 0.713），联合才在所有覆盖率上最优；"
          "③ `sw − swT` 这个更贴近机制的版本两集方向相反，不能用；"
          "④ 本节没有回答「FCE 在临床意义上是什么」——它只说明 FCE 帧在时间上是孤立的。"
          % (ME["auroc"], TE["shift_null"]["p_strat"], PS["n_sw_gt_margin"], PS["n"]))
        A("- **为什么 test 不确认**：test 只有 2 个被试、312 个错误帧，"
          "分层后每桶 22–49 个 FCE，AUROC 的标准误约 0.05–0.08；"
          "同时 test 的 FCE 占比是 56%（train 24%），两个集合里 FCE 的含义并不完全相同"
          "（§11 已见 N2→N3 在 test 只剩 1 帧）。AUROC 本身对基准率不敏感，"
          "但「哪一类错误被算成 FCE」变了。要判定这条效应到底存在与否，需要更多被试。")
        A("")
        A("> 一句话：**时序冲突把「错误检测」这一层补上了独立信息（+0.06 AUROC，三处复现），"
          "在 FCE 上也留下了一个 train 侧稳健、test 侧未确认的余量**；"
          "它补的是 margin 的盲区，不是 margin 的位置。")
        A("")

    # ---------------------------------------------------------------- §13 LOSO
    LS = s.get("loso")
    if LS:
        BS = LS["bootstrap"]
        PS = LS["per_subject_summary"]
        SE = LS.get("sens_exclude")

        _pa = np.array([r["acc"] for r in LS["per_subject"]])

        def fm(v, spec="%.3f"):
            """格式化并统一用 Unicode 减号，避免与手写文本里的 − 混排。"""
            return (spec % v).replace("-", "\u2212")

        A("## 13. LOSO 复验：把 test 从 2 名被试扩到 20 名\n")
        A("> §2–§12 的全部结论都建立在一次 8:1:1 划分上，**test 只有 2 个人**。"
          "这一节把划分换成 10 折、每折留 2 人，20 个人各当过一次 test，"
          "用同一套口径重算。**方向全部不变，但有一个数字必须改，"
          "而且多出一个 §2 完全看不见的问题。**\n")

        A("### 13.1 两名被试的两个问题\n")
        A("**推断力是假的。** 簇自助的重采样单位是被试，2 个被试只有 3 种组合，"
          "于是 §2–§12 里所有 test 侧 CI 都窄到 0.004–0.007。那不是数据精确，"
          "是重采样空间被穷举了。H1i 的 test 侧 p=0.10 就死在这。\n")
        A("**更难察觉的是选择性。** SC406 的 acc 是 0.837、SC414 是 0.850，"
          "平均 0.844——而这两个人恰好是 20 人里第 3 和第 1 容易的。"
          "**0.84 不是模型水平，是这两张抽签抽得好。**\n")

        A("### 13.2 划分与成本\n")
        A("被试排序后交织：fold i 的 test = 第 i 位与第 i+10 位，"
          "避免同一折两人编号相邻；剩余 18 人里固定抽取 2 人做 val、16 人训练——"
          "**与 8:1:1 的 train 规模完全一致**，所以耗时可比。10 折 × 5 seed = 50 次训练，"
          "本机 16 线程每 epoch 6.8 s，30 epoch 约 3.5 分钟/seed，总计约 3 小时。\n")
        A("一个来自 profiling 的教训：本报告早前记录的「21 s/epoch」是在机器有并发负载时测的，"
          "真实速度是 6.8 s，**差 3 倍**。做排期前应当空载实测，而不是沿用旧日志。\n")

        A("### 13.3 模型的真实水平：0.84 → 0.74\n")
        A("| 口径 | test 被试 | 帧数 | acc | BA | A(−margin) | A(U) | ρ(U, margin) |")
        A("|---|---|---|---|---|---|---|---|")
        A("| 8:1:1（§2–§12 用的） | SC406, SC414 | 1607 | **0.844** | 0.720 | 0.851 | 0.745 | −0.90 |")
        A("| **LOSO（本节）** | **20 人** | 18226 | **%.3f** | **%.3f** | %.3f | %.3f | %s |"
          % (LS["acc"], LS["ba"], LS["a_margin_err"], LS["a_u_err"],
             fm(LS["rho_u_margin"], "%.2f")))
        A("")
        A("**acc 掉了十个百分点。** 这是这批实验里唯一一个「旧结论被直接推翻」的数字："
          "8:1:1 报的 0.84 是抽签结果，真实跨被试水平是 %.3f"
          "（逐被试 mean %.3f、sd %.3f、范围 %.3f–%.3f）。"
          % (LS["acc"], _pa.mean(), _pa.std(ddof=1), _pa.min(), _pa.max()))
        A("BA 只掉了 0.014（0.720 → 0.706），因为两类错误在类间分布均匀——"
          "**掉的主要是「多数类更容易」那部分红利。**\n")
        A("一个反向的好消息：模型变弱了，U 却没有因此变有用（A(U) 0.745 → 0.693）。"
          "如果 U 真的是「弱模型更会犹豫」的信号，这里应该上升。它没有。\n")

        A("### 13.4 U 的否证变强了\n")
        A("| 检验 | 8:1:1 | LOSO | 读法 |")
        A("|---|---|---|---|")
        A("| A(U, err) | 0.745 | %.3f | 单独用都明显低于 margin |" % LS["a_u_err"])
        A("| ρ(U, margin) | −0.90 | %s | 两条都是强共线，且都逼近 0.85 门槛 |"
          % fm(LS["rho_u_margin"], "%.2f"))
        A("| 逐被试 A(U) > A(margin) | —（只有 2 人） | **%d/%d** | 唯一超过的是 SC407（0.827 vs 0.822） |"
          % (PS["n_u_gt_margin"], PS["n"]))
        A("| 逐被试 A(U) 中位数 | — | %.3f（margin %.3f） | 差 %s |"
          % (PS["median_u"], PS["median_margin"],
             fm(PS["median_u"] - PS["median_margin"])))
        A("| U 在 margin 五分位内 | — | **%.3f** | 五个桶全在 0.50–0.53，**完全塌回随机** |"
          % LS["u_strat_margin"]["auroc"])
        A("")
        _k = PS["n_u_gt_margin"]
        _p = sum(comb(PS["n"], i) for i in range(_k + 1)) / 2.0 ** PS["n"]
        A("上表里最重要的一行是「%d/%d」：**%d 个人里 %d 个人都是 margin 更好。**"
          "这不再是「平均而言差一点」，而是「几乎在每个人身上都差」。"
          "符号检验单侧 p = %.1e。\n"
          % (_k, PS["n"], PS["n"], PS["n"] - _k, _p))

        A("**U 在 margin 五分位内的表现**（错误样本内，AUROC(U, FCE)）：\n")
        A("| margin 分位 | n | FCE 数 | A(U) |")
        A("|---|---|---|---|")
        for r in LS["u_strat_margin"]["rows"]:
            A("| Q%d | %d | %d | %.3f |" % (r["bin"] + 1, r["n"], r["n1"], r["auroc"]))
        A("")
        A("五个桶是 0.531 / 0.505 / 0.504 / 0.526 / 0.511，没有任何一桶离开 0.5 超过 0.03。"
          "在 8:1:1 上这一列曾经出现过 0.53–0.65 的波动，那是 2 个被试的噪声；"
          "20 人上它整齐地贴在 0.5 上。\n")

        A("### 13.5 sw 的增量是真的，但只有原来的一半\n")
        A("| 打分 | A(err) | 95%% CI（被试簇自助，n=%d） | Δ vs margin | CI |" % BS["n_boot"])
        A("|---|---|---|---|---|")
        A("| margin | %.3f | [%.3f, %.3f] | — | — |"
          % (BS["a_margin"]["mean"], BS["a_margin"]["lo"], BS["a_margin"]["hi"]))
        A("| U | %.3f | [%.3f, %.3f] | — | — |"
          % (BS["a_u"]["mean"], BS["a_u"]["lo"], BS["a_u"]["hi"]))
        A("| sw | %.3f | [%.3f, %.3f] | — | — |"
          % (BS["a_sw"]["mean"], BS["a_sw"]["lo"], BS["a_sw"]["hi"]))
        A("| margin + U | %.3f | — | **%s** | [%s, %s]，**跨 0** |"
          % (BS["a_margin"]["mean"] + BS["d_comb_u"]["mean"],
             fm(BS["d_comb_u"]["mean"], "%+.3f"),
             fm(BS["d_comb_u"]["lo"], "%+.3f"), fm(BS["d_comb_u"]["hi"], "%+.3f")))
        A("| margin + sw | %.3f | — | **%s** | [%s, %s]，**不含 0** |"
          % (BS["a_margin"]["mean"] + BS["d_comb_sw"]["mean"],
             fm(BS["d_comb_sw"]["mean"], "%+.3f"),
             fm(BS["d_comb_sw"]["lo"], "%+.3f"), fm(BS["d_comb_sw"]["hi"], "%+.3f")))
        A("")
        A("这张表同时给了两个判据相反的结论：\n")
        A("- **m+U 的增量在 20 人上不显著**（%s，CI 跨 0；重采样里 %.1f%% 为正，"
          "但 2.5%% 尾界仍在负侧）。§2/§11 说「U 没有独立价值」，"
          "到这里从「没有观测到」升级为「观测到的增量为零，且 CI 排除不了零」。\n"
          % (fm(BS["d_comb_u"]["mean"], "%+.3f"), 100 * BS["d_comb_u"]["p_pos"]))
        A("- **m+sw 的增量显著但小**：%s，CI [%s, %s]，单侧 p≈%.3f。"
          "§12 在 train OOF 上报的是 +0.060，**这里只有 %s，缩了一半**。\n"
          % (fm(BS["d_comb_sw"]["mean"], "%+.3f"),
             fm(BS["d_comb_sw"]["lo"], "%+.3f"), fm(BS["d_comb_sw"]["hi"], "%+.3f"),
             1 - BS["d_comb_sw"]["p_pos"], fm(BS["d_comb_sw"]["mean"], "%+.3f")))
        A("为什么缩水：8:1:1 的 train OOF 里，16 个训练被试被同一个模型拟合过，"
          "「谁的时序模式被模型记熟了」会给 sw 额外的便利；LOSO 下每个被试都是真陌生。"
          "**train OOF 上的增量系统性地偏乐观，这一点以前没有证据，现在有了。**\n")
        A("还有一个排序反转值得记下：单独用时，sw 在 8:1:1 train 上是 0.806 > margin 0.776，"
          "LOSO 上是 0.759 < margin 0.792。**「时序信号比 margin 强」是不成立的**，"
          "它只是「和 margin 不一样」。逐被试也只有 %d/%d 超过 margin（中位 0.804 vs 0.795，微弱领先）。\n"
          % (PS["n_sw_gt_margin"], PS["n"]))

        A("### 13.6 一个被试的灾难性失败\n")
        if SE:
            A("**SC411 的 acc 是 0.369**（%d 帧里错 %d）——**低于「全判 N2」的 0.62**；BA 0.478。"
              "它的信号统计完全正常（均值 0、方差 1、1%%/99%% 分位与其他人一致），"
              "问题在标签构成与特征偏移：\n" % (808, 510))
            A("| 真类 | n | 判成 W | N1 | N2 | N3 | REM | 召回 |")
            A("|---|---|---|---|---|---|---|---|")
            A("| W | 6 | 6 | 0 | 0 | 0 | 0 | 1.000 |")
            A("| N1 | 13 | 3 | 1 | 0 | 1 | 8 | 0.077 |")
            A("| N2 | 502 | 32 | **262** | 158 | 39 | 11 | 0.315 |")
            A("| N3 | 129 | 0 | 17 | 1 | **111** | 0 | 0.860 |")
            A("| REM | 158 | 12 | **115** | 9 | 0 | 22 | 0.139 |")
            A("")
            A("**N2 的 262 帧和 REM 的 115 帧被判成 N1**，而 N3 的召回仍有 0.86。"
              "这不是随机崩坏，是**这个人的 N2/REM 特征整体落进了模型学到的 N1 区域**——"
              "典型的被试间特征偏移，慢波（N3）特征还认得，"
              "类间边界模糊的那几类全糊在一起。\n")
            A("排除他之后：acc %.3f、BA %.3f、A(U) %.3f、A(sw) %.3f、"
              "U 在 margin 分层内 %.3f——**结论一条都没变**。"
              "所以主口径保留全部 20 人，这一节只作敏感性说明。\n"
              % (SE["acc"], SE["ba"], SE["a_u_err"], SE["a_sw_err"],
                 SE["u_strat_margin"]["auroc"]))
        A("这件事对论文的意义不在 U，在**部署**：20 个人里有 1 个人会完全失效、"
          "5 个人 acc < 0.7，而单靠模型自己给不出任何提示"
          "（他的 margin 分布并不异常，A(−margin) 仍有 0.747）。"
          "**跨被试失败是静默的**，这是比「U 有没有用」更硬的限制。\n")

        A("### 13.7 这一节改变了什么\n")
        A("| 原来的说法 | 现在应该怎么说 |")
        A("|---|---|")
        A("| 模型 acc 0.84–0.85 | **0.741（20 人 LOSO）**，0.84 是 2 人抽签 |")
        A("| U 的增量「观测不到」 | **增量为 +0.004，CI 跨 0**，且 19/20 人 margin 更好 |")
        A("| 时序信号带回 +0.060 | **+0.026**，显著但只有一半；且单独用弱于 margin |")
        A("| FCE 占错误的 56% | **16.7%**（786/4717），56% 是 SC406/SC414 的特例 |")
        A("| — | 新增：1/20 被试跨被试失效，且失败是静默的 |")
        A("")

        A("### 13.8 这一节不能解决的\n")
        A("- **仍是单数据集、单通道。** LOSO 解决的是「被试数不够」，"
          "解决不了「只有一个 Sleep-EDF」——所有结论依然可能只是这个数据集的怪癖。")
        A("- **FCE 的类中心口径换了。** 这里用该折 train 的**全部**样本均值，"
          "而 §11 只用**判对**样本。后果是 FCE 占错误的比例从 56% 掉到 16.7%，"
          "两个数字不能混用。选用全量均值是因为它不依赖 in-sample 预测，但这个选择本身会移动分界。")
        A("- **sw 仍未与已知的序列后处理对比。** HMM 平滑、CRF 后处理在这个领域是十几年的老做法，"
          "在证明「本方法与它们不同/更好」之前，+0.026 不能写成「新发现」。")
        A("")

    FS = s.get("fce_span")
    if FS:
        A("## 14. FCE 到底跨了什么：三类构成一个紧凑簇\n")
        A("前十三节一直把 FCE 当作一个整体处理，但从未问过它的构成。"
          "本节把 FCE 按「从哪里跳到哪里」拆开，检验一个自然猜想："
          "**FCE 是不是跨模态/跨远距离分期的错误，只是各部分比例并不均等。**\n")

        A("### 14.1 先把「跨模态」翻译成可计算的量\n")
        A("本实验只有单通道 EEG（Fpz-Cz），没有 EOG/EMG，所以「跨模态」无法字面成立。"
          "它有三种可能的所指，本节逐个检验：\n")
        A("① **跨远距离分期**——错误从 W 直接跳到 N3 这类，而不是相邻期之间，"
          "用混淆对的「跨度等级」检验（§14.3）；"
          "② **跨被试**——某些被试特有的错误类型，LOSO 已把人当测试单位，"
          "等价于「FCE 占比在被试间是否稳定」（§14.2 末）；"
          "③ **跨特征簇**——错误在特征空间里跨越了类簇边界，"
          "用类中心距离矩阵检验（§14.4）。\n")

        n_e = FS["n_err"]
        n_f = FS["n_fce"]
        n_r = FS["n_rce"]
        ps = FS["per_subject_summary"]
        A("### 14.2 规模：FCE:RCE = 1:%d，不是 1:1\n" % round(n_r / max(n_f, 1)))
        A("在 %d 个 OOF 错误帧中，FCE %d 个、RCE %d 个，"
          "**实际比例是 1:%.2f**，FCE 只占 %.1f%%。"
          "所以「一半一半」的直觉从一开始就不成立，而且偏差比预想的大。\n"
          % (n_e, n_f, n_r, n_r / max(n_f, 1), 100 * FS["fce_share"]))
        A("这个比例在被试之间也不稳定：20 个被试的 FCE 占比均值 %.3f、sd %.3f、"
          "范围 %.3f–%.3f，**没有一个人超过 0.5**（图 15f）。"
          "所以它既不是 1:1，也不是某个固定常数。\n"
          % (ps["mean"], ps["sd"], ps["min"], ps["max"]))

        A("### 14.3 跨度等级：几乎没有差异\n")
        sp_f, sp_r, sp_a = FS["span_fce"], FS["span_rce"], FS["span_all"]
        A("把五个分期按睡眠深度排成 W–N1–N2–N3（REM 单列），"
          "把混淆对分成「同一邻域（short）」「隔一个（medium）」「跨两个以上（long）」。\n")
        A("| 跨度 | FCE | RCE | 全部错误 |")
        A("|---|---|---|---|")
        for k in ("short", "medium", "long"):
            A("| %s | %.1f%% (n=%d) | %.1f%% (n=%d) | %.1f%% |"
              % (k, 100 * sp_f[k]["share"], sp_f[k]["n"],
                 100 * sp_r[k]["share"], sp_r[k]["n"], 100 * sp_a[k]["share"]))
        A("")
        A("FCE 的 long 占比（%.1f%%）确实是 RCE（%.1f%%）的近两倍，但**绝对量只有 %d 帧**；"
          "而 short 占了 FCE 的 %.1f%%。换句话说，即使把「跳得远」全算给 FCE，"
          "它也只解释十分之一——**跨度不是 FCE 的定义性特征**。\n"
          % (100 * sp_f["long"]["share"], 100 * sp_r["long"]["share"],
             sp_f["long"]["n"], 100 * sp_f["short"]["share"]))

        A("### 14.4 真正的结构：W、N1、REM 挤在同一个簇里\n")
        cd = FS["class_dist"]
        A("逐折算类中心两两距离、按该折平均间距归一化后再平均（1.0 = 平均间距）。\n")
        A("| | W | N1 | N2 | N3 | REM |")
        A("|---|---|---|---|---|---|")
        for i, row in enumerate(cd["matrix"]):
            cells = ["—" if i == j else "%.2f" % row[j] for j in range(5)]
            A("| **%s** | %s |" % (["W", "N1", "N2", "N3", "REM"][i], " | ".join(cells)))
        A("")
        A("**N1–REM 0.49、W–N1 0.57、W–REM 0.90——这三个期彼此只隔半个平均间距，"
          "构成一个紧凑簇；而 N2–N3 是 0.97，跨簇距离 1.16–1.54。**\n")
        A("FCE 正好落在这个簇里。按真类算，N1 富集 **%.1f 倍**、REM %.1f 倍，"
          "而 N3 只有 %.1f 倍；按预测类算，W 富集 **%.1f 倍**。"
          "两者交叉，指向同一条通道：**真 N1/REM 被判成 W**。\n"
          % (FS["enrich_true_fce"][1]["enrich"], FS["enrich_true_fce"][4]["enrich"],
             FS["enrich_true_fce"][3]["enrich"], FS["enrich_pred_fce"][0]["enrich"]))
        w_fce = [r for r in FS["pairs_fce"]["rows"] if r["pred"] == 0]
        n_w = sum(r["n"] for r in w_fce)
        n1_w = sum(r["n"] for r in w_fce if r["true"] == 1)
        rm_w = sum(r["n"] for r in w_fce if r["true"] == 4)
        A("FCE 中被判成 W 的共 %d 帧，其中真 N1 %d 帧（%.1f%%）、真 REM %d 帧（%.1f%%），"
          "**两者合计 %.1f%%**。这不是随机跨类，而是一条特定的边界。\n"
          % (n_w, n1_w, 100 * n1_w / max(n_w, 1), rm_w, 100 * rm_w / max(n_w, 1),
             100 * (n1_w + rm_w) / max(n_w, 1)))

        A("### 14.5 几何：贴边擦过去，不是跳到远处\n")
        rt = FS["ratio"]
        A("FCE 的定义是 $d_{pred} > d_{true}$，所以比值 $d_{pred}/d_{true}$ 必然大于 1，"
          "关键看大多少。\n")
        A("| | 中位数 | 10% 分位 | 90% 分位 |")
        A("|---|---|---|---|")
        A("| FCE | %.2f | %.2f | %.2f |" % (rt["fce"]["med"], rt["fce"]["q10"], rt["fce"]["q90"]))
        A("| RCE | %.2f | %.2f | %.2f |" % (rt["rce"]["med"], rt["rce"]["q10"], rt["rce"]["q90"]))
        A("")
        A("**FCE 的中位比值只有 %.2f，10%% 分位 %.2f——有一成的 FCE 帧，"
          "预测类中心只比真类中心远不到 4%%。** 这不是「跨到另一个模态」，"
          "是「边界擦了一下」。RCE 才是真的深陷（中位 %.2f）。\n"
          % (rt["fce"]["med"], rt["fce"]["q10"], rt["rce"]["med"]))
        cf = FS["conf"]
        A("还有一条反向证据：**FCE 比 RCE 更不自信**（top-1 概率中位 %.3f vs %.3f）。"
          "如果 FCE 是「模型确信地跑到另一个类」，它应该更自信；实际相反——"
          "这些帧本来就在两可之间，只是分类器恰好偏了一点。\n"
          % (cf["fce"]["ptop1_med"], cf["rce"]["ptop1_med"]))

        A("### 14.6 不是一件事，是两个机制\n")
        pr = {r["cls"]: r for r in FS["precision_recall"]}
        A("每一对混淆内部的 FCE 率差异极大（2.8%–44.3%，差 16 倍），"
          "说明 FCE 不是均质的。把每类的精确率/召回率摆在一起，两个机制就显出来了：\n")
        A("| 类 | 精确率 | 召回率 | 该真类错误中 FCE 占比 |")
        A("|---|---|---|---|")
        for r in FS["precision_recall"]:
            A("| %s | %.2f | %.2f | %.3f |"
              % (r["cls"], r["precision"], r["recall"], r["fce_rate"]))
        A("")
        A("**N1 是吸引子**：召回 0.44、精确率只有 0.25——模型预测了 2204 帧 N1，"
          "真 N1 只有 1240 帧，凡是模糊的都往 N1 掉。这是 RCE 的主要来源"
          "（N2→N1 有 %d 帧，其中只有 2.8%% 是 FCE）。\n"
          % (sum(r["n"] for r in FS["pair_fce_rate"] if r["name"] == "N2->N1")))
        A("**W 是扩张的边界**：召回 0.73 尚可，精确率只有 0.49——为了抓住只占 5.8% 的清醒帧，"
          "边界被推得很宽，把 N1/REM 扫了进来。而这些帧在几何上其实更靠近自己原来的类中心，"
          "于是被记成 FCE。\n")
        A("所以「FCE 与 RCE 不是 1:1」的根源是**类别不平衡加边界形状**，"
          "不是两种不同的「模态」。\n")

        A("### 14.7 那么「跨模态」这个直觉对不对\n")
        A("**作为描述不对，作为动机对了一半。**\n")
        A("**不对的部分**：FCE 的跨度分布与 RCE 几乎相同（short %.0f%% vs %.0f%%），"
          "几何上是贴边（中位比值 %.2f），置信度更低——三条都不支持「跨到远处」。\n"
          % (100 * sp_f["short"]["share"], 100 * sp_r["short"]["share"], rt["fce"]["med"]))
        A("**对的那一半**：FCE 集中在 W/N1/REM 这个紧凑簇内，而这三类的区分在真实判读中"
          "恰恰依赖 EOG 与 EMG（清醒靠眼动与肌电张力，REM 靠快速眼动与肌电失张力）。"
          "单通道 EEG 在原理上就缺这块信息。\n")
        A("因此更准确的说法是：**FCE 不是「跨模态的错误」，而是「落在单模态信息缺口上的错误」。**"
          "这个改写有两个好处：它可证伪——**如果加入 EOG/EMG，FCE 占比应当显著下降**；"
          "它也可操作——FCE 率可以作为「还需要多少额外信息」的估计量，而不是一个待消灭的缺陷。\n")
        A("一个必须承认的边界：本节全部基于欧氏距离到类中心。"
          "马氏距离、或直接用分类器决策函数，都会移动这条分界线。"
          "§14.4 的簇结构是几何事实，但「谁算 FCE」依赖于距离口径，这一点不能在论文里省掉。\n")

    A("## 15. 图的清单\n")
    A("- `fig1_margin_bins.png`：(a) 各 margin 桶错误率；(b) 桶内 AUROC(U)；(c) 桶内 U 的 std（解释 b 为何塌陷）")
    A("- `fig2_fce.png`：(a) 原始比率口径 + 置换基线；(b) 几何归一化位置（含正确样本参照）")
    A("- `fig3_risk_coverage.png`：(a) 三策略风险-覆盖率曲线（灰区为预算超过边界层规模、B 不可检验）；"
      "(b) 边界子集内 W↔N1 混淆率与边界保留数")
    A("- `fig4_proxy.png`：(a) 三个代理的桶内 AUROC；(b) 各代理相对 margin 的增量")
    A("- `fig5_axis.png`：(a) 四个信号沿「到最近转换点距离」的判别力；(b) 局部 Spearman（无零穿越）；"
      "(c) 边界带内 U 五分位的错误率（饱和而非单调）")
    A("- `fig6_labram.png`：(a) 三个特征空间的 AUROC(U)/AUROC(margin)/联合；"
      "(b) CNN 与 LaBraM 的桶内 AUROC；(c) LaBraM 的 U–margin 散点（U 基本是 margin 的镜像）")
    A("- `fig7_perturb.png`：(a) 六种扰动的敏感度判别力，全局 vs 桶内均值（含 margin 参考线）；"
      "(b) 敏感度与 margin 的秩相关，红线为 |ρ|=0.85 门槛；(c) 噪声 σ=0.10 下的类别转移矩阵")
    if s.get("maha"):
        A("- `fig8_maha.png`：(a) 欧氏 vs 马氏类中心间距（尺度污染）；"
          "(b) 方向特异 z（含逐被试值）；(c) 绝对阈值 0.75 落在各真实类本体的不同分位；"
          "(d) 作为代理的全局 AUROC；(e) 桶内反向；(f) 类内对照（仅预测 N1 有增量）")
    if s.get("maha_dim"):
        A("- `fig9_maha_dim.png`：(a) 样本量消融（n/dim 对数轴，虚线为该空间的 margin）；"
          "(b) PCA 累积方差（有效维度远低于名义维度）；(c) 欧氏 vs 马氏 vs margin 的端点对照；"
          "(d)(e) 桶内 AUROC 的三口径并排——原始跨过 0.5，类内标准化后回落；"
          "(f) 类内胜负（o=马氏，x=margin）")
    if s.get("dim_diag"):
        A("- `fig10_dim.png`：(a) 方差累积谱（实线）与 Fisher 累积谱（虚线）的错位；"
          "(b) 有效秩与全维马氏 AUROC 的跨空间关系（低有效秩对应更差，而非更好）；"
          "(c) 马氏空间 relative contrast 随维度的塌缩（证实距离集中）；"
          "(d) 三条降维路径的 A(U)，U 在全维最高、低维崩塌；"
          "(e) Δ=AUROC(U)−AUROC(margin) 沿维度，六条线全部在零线下方；"
          "(f) 加噪引起的 logit 位移与类间 logit 间距之比（四组重合，且远低于 1）")
    if s.get("err_target"):
        A("- `fig11_err_target.png`：(a) W↔N1 对内 `ratio=d_pred/d_true` 的分布与 RCE/FCE 分界；"
          "(b) 测试集混淆矩阵（红框为 W↔N1，标注 N1↔N3=0）；"
          "(c) 逐维效应散点（横轴 RCE 的 d、纵轴 FCE 的 d，点大小=参照内稳定性），两簇分别落在"
          "二四象限，说明两类错误在同一条轴上朝相反方向偏；"
          "(d) 靶向维的跨被试复现（ρ 柱状，虚线为 0.5）；"
          "(e) A(U) 与 A(maha) 沿 K，阴影为随机 K 维的 ±1 SD；"
          "(f) 桶内 AUROC 的原始值与类内 z 值，两种空间对照")
    if s.get("err_global"):
        A("- `fig12_err_global.png`：(a) 每个混淆对内部 `ratio` 的逐样本分布（红=FCE、蓝=RCE），"
          "显示阈值两侧的内容随混淆对而变；(b) FCE 占比沿 margin 五分位的单调下降，即混杂本体；"
          "(c) 200 维的 mean z（横轴 RCE、纵轴 FCE），两簇近乎正交（ρ=−0.03）；"
          "(d) 训练侧与测试侧的 mean z 对齐，FCE 方向 ρ=+0.72、RCE 方向 ρ=+0.07；"
          "(e) A(U) 沿 K 的四条选维路径与随机带，全部低于全 200 维；"
          "(f) BA 匹配后的增量，FCE 靶向在 K≤8 为正、margin 匹配后归零（阴影为置换零分布 ±1 SD）")
    if tm:
        A("- `fig13_temporal.png`：(a) sw 在四个预测类上的分布（W/N1 天生 0.67、N3 为 0）；"
          "(b) FCE 率随 sw 五分位的五条线（每条对应一个 margin 层，全部上扬＝可加）；"
          "(c) 未分层 / margin 分层 / 类×margin 双匹配三种口径的 A(sw, FCE)，train 与 test 并排；"
          "(d) 循环移位的零分布与两个实测值；"
          "(e) 风险-覆盖率三条线（单用 margin、单用 sw、合用）；"
          "(f) 一段真实序列：真标签恒为 N3，预测在里面反复插入 N2，其中红色为 FCE 帧")
        if s.get("fce_span"):
            A("- `fig15_fce_span.png`：(a) 类中心距离（按折归一化，框内为 W/N1/REM 紧凑簇）；"
              "(b) FCE 在真类与预测类上的富集倍数；(c) 每个混淆对内部的 FCE 率（气泡=样本量，"
              "从 2.8% 到 44.3%）；(d) $d_{pred}/d_{true}$ 分布，FCE 贴边、RCE 深陷；"
              "(e) 各类精确率-召回率，N1 为吸引子、W 为扩张边界；(f) 逐被试 FCE 占比。")
    if s.get("loso"):
        A("- `fig14_loso.png`：(a) 20 个被试的 LOSO 准确率（红=SC411，0.37）；"
          "(b) 逐被试 A(margin) vs A(U)，对角线之上只有 1/20；"
          "(c) 逐被试 A(margin) vs A(sw)，对角线之上 9/20；"
          "(d) U 在 margin 五分位内的 A(U)，五点全部贴在 0.5；"
          "(e) 五种打分的错误检测 AUC 与簇自助 CI；"
          "(f) 联合增量的两种口径（LOSO 的 +0.004 / +0.026 与旧 8:1:1 的 +0.060）")
    A("")
    A("## 16. 口径与限制\n")
    A("- margin 由**集成平均**概率计算；U 为跨种子 std。两者相关 %s，但定义不同。" % fmt(h["spearman_u_margin"] if h else None))
    A("- margin 桶与类别构成强混淆（N1 本身低 margin、高错误率），表 4 是必须一起读的对照。")
    A("- 20 个被试、单通道、单晚。§2–§12 用 8:1:1（test 仅 2 人，其 CI 不可用于显著性判定），"
      "§13 用 10 折 LOSO 复验（每人各当过一次 test）——**对外引用结论时以 §13 为准**。")
    A("- **§10 的「错误靶向」依赖一个 200 维欧氏 ratio 定义**：换度量（马氏、余弦）"
      "会改变 RCE/FCE 的划分，本节没有做这个敏感性检验；且只覆盖 W↔N1 一对，"
      "N1↔N3 在测试集为 0 错误，不可检验。")
    A("- **只有 2 个测试被试时，簇自助 CI 不可用于显著性判断**：重采样空间实际只有"
      "「抽到 SC406 / 抽到 SC414 / 各一次」几种组合，区间被机械压窄（本报告里 Δ 的 CI 宽度"
      "普遍只有 0.01–0.03）。文中的判断依据是**方向在多个特征空间、多个代理、多个口径下一致**，"
      "而不是单个窄区间；引用这些 CI 时必须同时说明这一点。")
    A("- LaBraM 一节的特征受三条限制：单通道 Fpz-Cz 双极导联只能用 FPZ 或 CZ 近似标注位置编码；"
      "30 s 帧被切成两个 15 s 半窗后取平均（该 checkpoint 固定 15 个时间 patch）；"
      "线性探测的 test BA 低于从头训练的 CNN。因此该节回答的是"
      "「换到这个特征空间后 U 会不会超过 margin」，不是「LaBraM 有多强」。")
    A("- 条件化弃权只用**预测**类别决定是否弃权，不使用真标签。")
    A("- 输入扰动的三个限制：① 时间抖动用循环移位实现，首尾各 k 个点会被折到另一端（k≤3，影响 <0.1% 的点）；"
      "② 噪声幅度以「帧已 z-score」为前提，σ 是相对信号标准差的倍数，换预处理口径需重新标定；"
      "③ 敏感度是 5 次重复的平均，重复次数只影响估计方差，不改变与 margin 的秩关系。")
    A("- FCE 的类中心用训练集判对样本估计，中心质量随类样本量变化（各类可用样本数见 summary.json 的 `center_correct_n`）。"
      "§13/§14 改用该折 train 的**全量**样本均值，两套 FCE 占比（16.7% vs 56%）不可混用。")
    A("- **§14 的「簇结构」是欧氏距离下的事实**：类中心两两距离随距离口径（欧氏/马氏/余弦）"
      "和特征空间（CNN 128 维/LaBraM 200 维）改变，但「W/N1/REM 比三者与 N2/N3 更近」这一"
      "拓扑关系在 CNN 特征上稳定。**「谁算 FCE」依赖口径，簇结构不依赖。**")
    A("- **§14 的「单模态信息缺口」是可证伪假设，本节未验证**：要检验它必须加入 EOG/EMG 重跑，"
      "本节只能说明 FCE 集中在 W/N1/REM 簇内，不能说明加入多导后 FCE 会下降。"
      "把这句话写成结论是越界。")
    A("- 马氏距离的两个限制：① 白化用的是**训练集判对样本**的 pooled 协方差，Σ 的估计不含误判样本，"
      "因此它度量的是「相对正确分类样本的原型偏离」，不是相对真实类分布；"
      "② 类条件协方差（每类自己的 Σ）看起来更严格，但会让尺度随类变化、跨类不可比（表 27 实测 AUROC 0.493），"
      "所以必须用共享度量。")
    A("- §8 的三条限制：① LaBraM 的特征维度是 200（该 checkpoint 的 embed_dim），"
      "并没有在真正 768 维以上验证，「高维奇异」的外推依据是 n/dim 的机制而非维数本身；"
      "② 马氏分数对**估计子集**敏感（判对样本 vs 全部样本差 0.10 AUROC），报数时必须写明用的是哪一个；"
      "③ 类内标准化（在每个预测类内做 z）会同时剥掉「类本身的难度差异」这一真实信号，"
      "因此它只能用来判断「桶内优势是否来自类构成」，不能当成校正后的性能指标。")
    A("- 方向特异的参照分布是「该方向**正确分类的测试样本**」，样本量小的方向（W/N1 相关）参照只有 12–18 帧，"
      "sd 估计不稳；表 23 中用 * 标注，且 CI 不可用，只能看逐被试是否同号。")
    A("- 连续轴（到最近转换点距离）与类别标签**不独立**：W/N1 不会长时间不变，"
      "所以「远离转换点」几乎等价于「N2/N3/REM」。任何沿该轴的条件化都要带类别匹配对照（表 15）。")
    A("- 「误差严重度」用 −log p(true) 定义，是分类任务里对回归误差的替代；换成交叉熵以外的量"
      "（如 1−p_true）只会单调变形，不改变 ρ 的符号与量级。")
    A("- 上述所有结论均限于本数据与本模型，不外推到其他数据或任务。")
    if tm:
        A("- **§12 的时序冲突依赖预测标签本身**：sw 高既可能是「本帧孤立地错」，"
          "也可能是「邻域整体错」，两者对 FCE 的含义不同。本报告只用 swT 与"
          "「真标签稳定子集」做区分，没有把邻域错误单独剥出来，这是一个未做的分解。")
        A("- **§12 的 ±3 帧是超参**：主口径按提问取 k=3，另报了 k=1/2/3/5/8 的敏感性（表 58）。"
          "train 侧随 k 单调变强、test 侧单调变弱，两个方向相反，所以 k 本身没有被「选优」过，"
          "但也意味着单点结论对 k 不稳。")
        A("- **§12 的 swT 与 sw−swT 需要真标签**，只能离线诊断，不能用于在线弃权；"
          "可上线的是 sw / pdis / rlen 这三个只用预测的量。")
        A("- **§12 的 test 侧欠功效**：2 个被试、312 个错误帧，分层后每桶 22–49 个 FCE。"
          "「未确认」不等于「不存在」，但也不等于「存在而样本少」——本报告按前者写。")
        A("- **§12 的邻域假设「帧连续」**：已逐个核对帧数与 `data/proc` 记录长度一致、被试内断点 0，"
          "但这条核对只保证没有整段缺失；若某晚中途有被丢掉的平坦帧，邻接会跨过它。"
          "该情形在 sleep-cassette 上未观测到（舍弃条件是 `std<1e-8`）。")
        A("")

    out = os.path.join(args.res, "REPORT.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("[report] %s" % out)


if __name__ == "__main__":
    main()

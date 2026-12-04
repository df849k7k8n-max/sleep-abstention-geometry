# -*- coding: utf-8 -*-
"""构建投稿/交付包 submission_pack/ 与 submission_pack.zip。

设计：
- 包内自洽：manuscript_source.md 的 figs/ -> figures/，build_html.py 的
  paper/PAPER_DRAFT.md -> manuscript_source.md，paper/paper_draft.html ->
  manuscript.html。收件人在包根目录直接跑 python build_html.py 即可重建 HTML。
- 主件是 PDF；JSON 是论文数字出处；code 可复现；MANIFEST 带实测校验。
- 不打包数据/权重/折级 npz（体积大且审稿不看）。
"""
import os
import re
import shutil
import zipfile
from datetime import datetime

from pypdf import PdfReader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACK = os.path.join(ROOT, "submission_pack")
ZIP = os.path.join(ROOT, "submission_pack.zip")

CORE_JSON = [
    "within_bin_err", "hmc_table2", "hmc_tau", "hmc_purity", "hmc_tau_multi",
    "hmc_fce_span", "align_purity", "loso", "paper_theory", "gmm_represent",
    "fce_gmm_pair", "fce_rate_why",
]
KEY_FIGS = [
    "fig20_intervention.png", "fig21_hmc_table2.png", "fig22_hmc_purity.png",
]
BANNED = ["待补充", "待定", "待填", "基线代码版本", "提交日期", "参赛提案", "初赛阶段", "v0.1"]
MUST = ["表17", "6.10", "6.11", "Cross-cohortvalidation", "桶内AUROC(U,err)",
        "0.450", "0.524", "0.727", "图A1", "B7",
        "6.12", "跨任务核验", "表18", "表19", "58.4%", "18.4%", "79.4%", "Cross-taskcheck"]


def cp(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if os.path.isdir(PACK):
        shutil.rmtree(PACK)
    os.makedirs(PACK)

    # 1) 主件
    pdf_src = os.path.join(ROOT, "paper", "paper_draft.pdf")
    cp(pdf_src, os.path.join(PACK, "manuscript.pdf"))

    # 2) 源 markdown：包内路径自洽
    with open(os.path.join(ROOT, "paper", "PAPER_DRAFT.md"), encoding="utf-8") as f:
        md = f.read()
    md_pkg = md.replace("figs/", "figures/")
    with open(os.path.join(PACK, "manuscript_source.md"), "w", encoding="utf-8") as f:
        f.write(md_pkg)
    # 同 PDF 源、保留原项目 figs/ 路径的通用版，供单独取用
    with open(os.path.join(PACK, "manuscript.md"), "w", encoding="utf-8") as f:
        f.write(md)

    # 3) 构建脚本：包内路径自洽
    with open(os.path.join(ROOT, "paper", "build_paper_html.py"), encoding="utf-8") as f:
        bld = f.read()
    bld = bld.replace('SRC = "paper/PAPER_DRAFT.md"', 'SRC = "manuscript_source.md"')
    bld = bld.replace('DST = "paper/paper_draft.html"', 'DST = "manuscript.html"')
    with open(os.path.join(PACK, "build_html.py"), "w", encoding="utf-8") as f:
        f.write(bld)

    # 4) 图（全部 9 张的 PNG + PDF）
    figdir = os.path.join(ROOT, "paper", "figs")
    n_fig = 0
    for fn in sorted(os.listdir(figdir)):
        cp(os.path.join(figdir, fn), os.path.join(PACK, "figures", fn))
        n_fig += 1

    # 5) 核心结果 JSON + 关键结果图
    for name in CORE_JSON:
        cp(os.path.join(ROOT, "results", "summary_%s.json" % name),
           os.path.join(PACK, "results", "summary_%s.json" % name))
    for fn in KEY_FIGS:
        cp(os.path.join(ROOT, "results", fn), os.path.join(PACK, "results", fn))

    # 6) 代码（打包脚本自身不进包）
    n_code = 0
    for fn in sorted(os.listdir(os.path.join(ROOT, "src"))):
        if not fn.endswith(".py") or fn == "make_submission_pack.py":
            continue
        cp(os.path.join(ROOT, "src", fn), os.path.join(PACK, "code", fn))
        n_code += 1

    # 7) 文档
    cp(os.path.join(ROOT, "README.md"), os.path.join(PACK, "README.md"))
    cp(os.path.join(ROOT, "results", "REPORT.md"), os.path.join(PACK, "REPORT.md"))

    # 8) 实测校验（写进 MANIFEST，而不是凭空写断言）
    r = PdfReader(pdf_src)
    n_pages = len(r.pages)
    flat = re.sub(r"\s+", "", "".join(p.extract_text() or "" for p in r.pages))
    bad = [b for b in BANNED if b in flat]
    miss = [m for m in MUST if m not in flat]

    manifest = [
        "SUBMISSION PACK",
        "Generated: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "",
        "CONTENTS",
        "  manuscript.pdf          final paper, %d pages (from paper/paper_draft.pdf)" % n_pages,
        "  manuscript.md            markdown source with original figs/ paths (PDF-exact source)",
        "  manuscript_source.md     same source with figure paths rewritten figs/ -> figures/ for rebuild",
        "  build_html.py           offline HTML builder, paths rewritten for this pack",
        "  figures/                %d files (9 figures, PNG + vector PDF)" % n_fig,
        "  results/                %d core summary JSON + %d key result figures" % (len(CORE_JSON), len(KEY_FIGS)),
        "  code/                   %d python scripts (full analysis pipeline)" % n_code,
        "  REPORT.md               full experiment report (sections 14-17 = this round)",
        "  README.md               experiment index + methodology pitfalls",
        "",
        "VERIFIED AT PACK TIME",
        "  PDF pages: %d" % n_pages,
        "  banned strings present: %s" % (bad if bad else "none"),
        "  required-content assertions: %d/%d hit%s" % (
            len(MUST) - len(miss), len(MUST), (" (missing: %s)" % miss) if miss else ""),
        "  within-bin AUROC target = err (not FCE); FCE-vs-RCE moved to section 6.10",
        "  cross-task KWS audit in section 6.12; tau identity transfers, FCE fractions do not",
        "",
        "REBUILD",
        "  cd submission_pack && python build_html.py   ->  manuscript.html",
        "  Then print manuscript.html to PDF with a headless browser.",
        "",
        "NOT INCLUDED (intentionally)",
        "  data/proc (209 MB), data/proc_hmc (132 MB), results/loso (94 MB),",
        "  results/hmc (99 MB), model weights, __pycache__, _edge_pdf_profile, smoke JSON.",
    ]
    with open(os.path.join(PACK, "MANIFEST.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(manifest) + "\n")

    # 8b) 在包内实跑一次构建脚本，保证 zip 与目录一致且证明可重建
    import subprocess
    import sys
    rb = subprocess.run([sys.executable, "build_html.py"], cwd=PACK,
                        capture_output=True, text=True)
    if rb.returncode != 0:
        raise SystemExit("REBUILD FAILED: %s" % rb.stderr[-500:])
    print("REBUILD:", rb.stdout.strip())

    # 9) 打 zip（解压后一层 submission_pack/）
    if os.path.exists(ZIP):
        os.remove(ZIP)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for root, dirs, files in os.walk(PACK):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", "_edge_pdf_profile")]
            for fn in files:
                if fn.endswith("_smoke.json"):
                    continue
                p = os.path.join(root, fn)
                arc = os.path.join("submission_pack", os.path.relpath(p, PACK))
                z.write(p, arc)

    # 10) 汇总
    n_zip = len(zipfile.ZipFile(ZIP).namelist())
    zip_mb = os.path.getsize(ZIP) / 1024 / 1024
    print("PACK  :", PACK)
    print("ZIP   :", ZIP, "(%.2f MB, %d files)" % (zip_mb, n_zip))
    print("PDF   : %d pages; banned=%s; assertions=%d/%d" % (n_pages, bad, len(MUST) - len(miss), len(MUST)))
    print("FIGURES=%d  CODE=%d  JSON=%d" % (n_fig, n_code, len(CORE_JSON)))
    if bad or miss:
        raise SystemExit("PACK FAILED: verification did not pass")


if __name__ == "__main__":
    main()

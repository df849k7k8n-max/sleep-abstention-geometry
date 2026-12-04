# -*- coding: utf-8 -*-
"""构建工作备份 work_backup.zip（约 350 MB）。

只包含"丢了就得重训数小时"或"投稿包未覆盖"的部分：
- submission_pack/    投稿包整体（已自洽）
- results/loso/main   Sleep-EDF 20 折 LOSO npz
- results/hmc/        HMC main + main_emb（含 train_emb）
- results/labram_feats*.npz  冻结特征缓存
- models/             CNN + LaBraM 权重

排除：data/（原始可重下/重解压）、折级 smoke、__pycache__、临时缓存。
npz 本身已压缩，用较低 compresslevel 以平衡体积与耗时。
"""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP = os.path.join(ROOT, "work_backup.zip")

# (磁盘上的源路径, zip 内的前缀路径, 是否递归目录)
ENTRIES = [
    ("submission_pack", "submission_pack", True),
    (os.path.join("results", "loso", "main"), os.path.join("results", "loso", "main"), True),
    (os.path.join("results", "hmc", "main"), os.path.join("results", "hmc", "main"), True),
    (os.path.join("results", "hmc", "main_emb"), os.path.join("results", "hmc", "main_emb"), True),
    ("results/labram_feats.npz", "results/labram_feats.npz", False),
    ("results/labram_feats_cz.npz", "results/labram_feats_cz.npz", False),
    ("models", "models", True),
]
SKIP_DIRS = {"__pycache__", "_edge_pdf_profile", "smoke", "_chunktmp"}
SKIP_FILES = lambda fn: fn.endswith("_smoke.json") or fn.startswith("._")


def main():
    if os.path.exists(ZIP):
        os.remove(ZIP)
    n = 0
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for src_rel, arc_prefix, recursive in ENTRIES:
            src = os.path.join(ROOT, src_rel)
            if not os.path.exists(src):
                raise SystemExit("MISSING SOURCE: %s" % src)
            if not recursive:
                z.write(src, arc_prefix)
                n += 1
                print("  file  %-42s %6.1f MB" % (arc_prefix, os.path.getsize(src) / 1024 / 1024))
                continue
            cnt = 0
            for root, dirs, files in os.walk(src):
                dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
                for fn in files:
                    if SKIP_FILES(fn):
                        continue
                    p = os.path.join(root, fn)
                    rel = os.path.relpath(p, src)
                    z.write(p, os.path.join(arc_prefix, rel))
                    cnt += 1
            n += cnt
            print("  dir   %-42s %5d files" % (src_rel, cnt))

    mb = os.path.getsize(ZIP) / 1024 / 1024
    print("ZIP:", ZIP, "(%.1f MB, %d files)" % (mb, n))

    # 校验： zip 完整、无排除项、关键文件在
    z = zipfile.ZipFile(ZIP)
    bad = z.testzip()
    names = z.namelist()
    junk = [x for x in names if any(s in x.split("/") for s in SKIP_DIRS) or SKIP_FILES(os.path.basename(x))]
    must = ["submission_pack/manuscript.pdf", "submission_pack/MANIFEST.txt",
            "results/labram_feats.npz", "results/labram_feats_cz.npz",
            "models/labram/model.safetensors"]
    miss = [m for m in must if m not in names]
    n_fold = sum(1 for x in names if x.startswith("results/loso/main/fold") and x.endswith(".npz"))
    n_hmc = sum(1 for x in names if x.startswith("results/hmc/") and x.endswith(".npz"))
    print("CHECK: testzip=%s  junk=%d  missing=%s  loso_npz=%d  hmc_npz=%d"
          % (bad, len(junk), miss, n_fold, n_hmc))
    if bad or junk or miss or n_fold < 20 or n_hmc < 20:
        raise SystemExit("BACKUP FAILED CHECK")


if __name__ == "__main__":
    main()

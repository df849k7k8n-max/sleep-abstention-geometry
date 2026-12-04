# -*- coding: utf-8 -*-
"""Build the two distribution tiers.

    python code/make_dist.py

  dist/public/   code, reference, docs, metadata. No cache: the gate runs and
                 exits 3 with the sleep_edf and hmc blocks skipped. This is the
                 tier that goes to a public repository.
  dist/full/     public + cache/loso (Sleep-EDF). The gate runs and exits 3 with
                 only hmc skipped. Private channel only.

`cache/hmc` is never copied: the HMC terms do not allow redistribution.

Each tier gets a SHA256SUMS and a ZIP next to it. Sizes and file counts go to
dist/SUMMARY.txt.
"""
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, "dist")
TOP_FILES = ["README.md", "MANIFEST.md", "LICENSE", "environment.json", ".gitignore"]
DIRS = ["code", "reference", "docs"]


def copy_tree(src, dst, skip_names=()):
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(src)):
        if name in skip_names or name == "__pycache__":
            continue
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)


def build(name, with_cache):
    target = os.path.join(DIST, name)
    if os.path.exists(target):
        shutil.rmtree(target)
    os.makedirs(target)
    for f in TOP_FILES:
        src = os.path.join(ROOT, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(target, f))
    for d in DIRS:
        copy_tree(os.path.join(ROOT, d), os.path.join(target, d))
    if with_cache:
        copy_tree(os.path.join(ROOT, "cache", "loso"), os.path.join(target, "cache", "loso"))
    cmd = [sys.executable, os.path.join(target, "code", "make_checksums.py")]
    if with_cache:
        cmd.append("--include-cache")
    subprocess.run(cmd, check=True, cwd=target, stdout=subprocess.DEVNULL)
    n_files = sum(len(files) for _, _, files in os.walk(target))
    size = sum(os.path.getsize(os.path.join(dp, f))
               for dp, _, fs in os.walk(target) for f in fs)
    zpath = os.path.join(DIST, name + ".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for dp, _, fs in os.walk(target):
            for f in fs:
                full = os.path.join(dp, f)
                rel = os.path.relpath(full, target)
                z.write(full, os.path.join(name, rel))
    zsize = os.path.getsize(zpath)
    return dict(name=name, files=n_files, size=size, zip=zsize,
                zip_path=zpath)


def main():
    os.makedirs(DIST, exist_ok=True)
    rows = [build("public", with_cache=False), build("full", with_cache=True)]
    lines = ["tier      files        bytes        zip"]
    for r in rows:
        lines.append("%-9s %5d %12d %10.1f MB" % (r["name"], r["files"], r["size"],
                                                  r["zip"] / 1048576))
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(DIST, "SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())

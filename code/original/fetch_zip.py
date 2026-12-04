# -*- coding: utf-8 -*-
"""从 hf-mirror 拉 Sleep-EDF 压缩包（实测 ~850 KB/s，比 PhysioNet 直连快约 8 倍）。

策略：把 1 GB 切成 N 段并行 curl，落盘后按序拼接，再解出所需 EDF。
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

URL = ("https://hf-mirror.com/datasets/ronaldvandenbroek/physionet-sleep-data/"
       "resolve/main/physionet-sleep-data.zip")
SIZE = 1044035855
NPART = 8
OUT = "data/physionet-sleep-data.zip"


def grab(i, a, b, dest):
    r = subprocess.run(["curl", "-sSL", "-m", "3600", "-r", "%d-%d" % (a, b),
                        "-o", dest, URL], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("part %d failed: %s" % (i, r.stderr[:200]))
    got = os.path.getsize(dest)
    want = b - a + 1
    if got != want:
        raise RuntimeError("part %d size %d != %d" % (i, got, want))


def main():
    os.makedirs("data/_zparts", exist_ok=True)
    parts = []
    step = SIZE // NPART
    for i in range(NPART):
        a = i * step
        b = SIZE - 1 if i == NPART - 1 else (i + 1) * step - 1
        parts.append((i, a, b, "data/_zparts/p%d" % i))
    todo = [p for p in parts if not (os.path.exists(p[3]) and
                                     os.path.getsize(p[3]) == p[2] - p[1] + 1)]
    print("[zip] %d parts, %d to fetch" % (NPART, len(todo)), flush=True)
    if todo:
        with ThreadPoolExecutor(max_workers=len(todo)) as ex:
            futs = [ex.submit(grab, *p) for p in todo]
            for f in futs:
                f.result()
    print("[zip] assembling", flush=True)
    with open(OUT, "wb") as out:
        for _, _, _, p in parts:
            with open(p, "rb") as src:
                while True:
                    buf = src.read(1 << 22)
                    if not buf:
                        break
                    out.write(buf)
    print("[zip] %s %.0f MB" % (OUT, os.path.getsize(OUT) / 1e6), flush=True)


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""一键跑通：下载 -> 分段 -> 训练 -> 三阶段分析 -> 出图 -> 写报告。"""
import os
import subprocess
import sys

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run(cmd, **kw):
    print("\n$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, **kw)
    if r.returncode != 0:
        raise SystemExit("step failed: %s" % cmd)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    env = dict(os.environ, PYTHONPATH="")

    if not args.skip_download:
        run([PY, "src/download_curl.py", "--plan", "plan_e0.json",
             "--out", "data/raw", "--workers", "24"], env=env)
    run([PY, "src/data.py", "data/raw", "data/proc"], env=env)
    run([PY, "src/train.py", "--epochs", str(args.epochs),
         "--seeds"] + [str(s) for s in args.seeds], env=env)
    run([PY, "src/analyze.py", "--res", "results"], env=env)
    run([PY, "src/make_report.py", "--res", "results"], env=env)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""HMC 外部复现：LOSO 训练（15 名被试 → 5 折×3 人 test，每人恰好当一次 test）。

复用 train_loso.py 的 run_fold 与 train.py 的 load_all/infer，模型同规模 SmallEEGNet。
为控制投入用 20 epoch（主数据集是 30 epoch），论文须标注"精简复现"。

产物：results/hmc/main/fold{k}/run_seed{s}.npz + meta.json
（与 Sleep-EDF LOSO 完全同构，可直接用 loso_analyze.py 分析）。

用法：
  PYTHONPATH= python src/hmc_train.py --epochs 20 --seeds 0 1 2 3 4
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load_all                    # noqa: E402
from train_loso import run_fold               # noqa: E402

N_CLASS = 5


def make_folds(subs, per_fold=3):
    """交织切分：fold i 的 test = subs[i], subs[i+n_fold], subs[i+2*n_fold]..."""
    subs = sorted(subs)
    n_fold = len(subs) // per_fold
    if n_fold * per_fold != len(subs):
        raise SystemExit("被试数 %d 不能被 per_fold=%d 整除" % (len(subs), per_fold))
    folds = []
    for i in range(n_fold):
        te = [subs[i + j * n_fold] for j in range(per_fold)]
        rest = [s for s in subs if s not in te]
        rng = np.random.RandomState(1000 + i)
        rng.shuffle(rest)
        folds.append(dict(fold=i, test=sorted(te), val=sorted(rest[:per_fold]),
                          train=sorted(rest[per_fold:])))
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/proc_hmc")
    ap.add_argument("--root", default="results/hmc")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds", nargs="+", default=["all"],
                    help="fold indices to train; existing npz are skipped")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--save-train-emb", action="store_true",
                    help="write train_emb into each npz (for GMM purity diagnostics)")
    args = ap.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 4))
    X, y, subj = load_all(args.proc)
    subs = sorted(set(subj.tolist()))
    folds = make_folds(subs, per_fold=3)
    print("[hmc] n=%d subjects=%d folds=%d threads=%d" %
          (len(y), len(subs), len(folds), torch.get_num_threads()), flush=True)
    for f in folds:
        print("  fold%d test=%s" % (f["fold"], f["test"]), flush=True)

    want = (list(range(len(folds))) if args.folds[0] == "all"
            else [int(v) for v in args.folds])
    out_root = os.path.join(args.root, args.tag)
    os.makedirs(out_root, exist_ok=True)
    for f in folds:
        if f["fold"] not in want:
            continue
        fd = os.path.join(out_root, "fold%02d" % f["fold"])
        os.makedirs(fd, exist_ok=True)
        with open(os.path.join(fd, "split.json"), "w", encoding="utf-8") as fh:
            json.dump(f, fh, ensure_ascii=False, indent=1)
        run_fold(f, X, y, subj, args.seeds, args.epochs, args.batch, args.lr, args.mc,
                 fd, save_train_emb=args.save_train_emb)

    meta = dict(subjects=subs, folds=folds, seeds=args.seeds, epochs=args.epochs,
                batch=args.batch, lr=args.lr, mc=args.mc,
                n_frames=int(len(y)), threads=int(torch.get_num_threads()),
                dataset="HMC (dronefreak mirror, F4-M1 100Hz)",
                per_fold=3,
                note="15 subjects, 5 folds x 3 test subjects (each subject tested once)")
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print("[done]", out_root, flush=True)


if __name__ == "__main__":
    main()

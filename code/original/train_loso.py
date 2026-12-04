# -*- coding: utf-8 -*-
"""LOSO 十折训练：每折留 2 名被试做 test，10 折轮转覆盖全部 20 人。

与 train.py 的唯一差别是**划分方式**。train.py 一次性 8:1:1，test 只有 2 人，
任何 test 侧结论都没有推断力（CI 半宽被压到 0.004–0.007）。这里让每个被试
都当过一次 test，逐被试统计才有意义。

折的构造：被试排序后交织 —— fold i 的 test = (subs[i], subs[i+10])，
保证同一折的两名被试不来自相邻编号（避免偶然聚集）。剩下 18 人里用固定
rng 抽 2 人做 val，其余 16 人训练（与 8:1:1 的 train 规模一致，耗时可比）。

用法
  python src/train_loso.py --folds 0 --seeds 0 --epochs 5 --tag smoke   # 冒烟
  python src/train_loso.py --folds all --seeds 0 1 2 3 4                 # 全量
  python src/train_loso.py --folds 3 4 --seeds 0                         # 补跑

产物（存在即跳过，可断点续跑）
  results/loso/<tag>/fold{k:02d}/run_seed{s}.npz
  results/loso/<tag>/meta.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SmallEEGNet            # noqa: E402
from train import load_all, infer        # noqa: E402

N_CLASS = 5


# ---------------------------------------------------------------- 划分
def make_folds(subs, per_fold=2):
    """交织切分：fold i 的 test = (subs[i], subs[i + n_fold])。"""
    subs = sorted(subs)
    n_fold = len(subs) // per_fold
    folds = []
    for i in range(n_fold):
        te = [subs[i], subs[i + n_fold]]
        rest = [s for s in subs if s not in te]
        rng = np.random.RandomState(1000 + i)
        rng.shuffle(rest)
        folds.append(dict(fold=i, test=sorted(te), val=sorted(rest[:per_fold]),
                          train=sorted(rest[per_fold:])))
    return folds


# ---------------------------------------------------------------- 类统计
def class_stats(emb, y, n_class=5):
    """pooled 类均值与共享协方差的逆（马氏距离用），避免存全量 train 嵌入。"""
    d = emb.shape[1]
    mu = np.zeros((n_class, d), np.float32)
    cnt = np.zeros(n_class, np.int64)
    for c in range(n_class):
        m = y == c
        cnt[c] = int(m.sum())
        if cnt[c]:
            mu[c] = emb[m].mean(0)
    Z = emb - mu[y]
    cov = (Z.T @ Z) / max(1, len(Z) - n_class) + np.eye(d, dtype=np.float32) * 1e-3
    return mu, np.linalg.inv(cov).astype(np.float32), cnt


# ---------------------------------------------------------------- 单折
def run_fold(fold, X, y, subj, seeds, epochs, batch, lr, mc, out_dir,
             save_train_emb=False):
    m_tr = np.isin(subj, fold["train"])
    m_va = np.isin(subj, fold["val"])
    m_te = np.isin(subj, fold["test"])
    if min(m_tr.sum(), m_va.sum(), m_te.sum()) == 0:
        raise SystemExit("fold %d 有空划分" % fold["fold"])

    cnt = np.bincount(y[m_tr], minlength=N_CLASS).astype(np.float64)
    cnt[cnt == 0] = 1.0
    class_w = torch.tensor(cnt.sum() / (N_CLASS * cnt), dtype=torch.float32)

    Xtr = torch.from_numpy(X[m_tr])
    ytr = torch.from_numpy(y[m_tr])
    n = len(ytr)

    print("[fold %02d] train=%d val=%d test=%d frames  te=%s"
          % (fold["fold"], len(fold["train"]), len(fold["val"]), len(fold["test"]),
             ",".join(fold["test"])), flush=True)

    for seed in seeds:
        path = os.path.join(out_dir, "run_seed%d.npz" % seed)
        if os.path.exists(path):
            print("  [skip] %s" % path, flush=True)
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = SmallEEGNet(N_CLASS)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, epochs=epochs, steps_per_epoch=max(1, n // batch))
        lossf = nn.CrossEntropyLoss(weight=class_w)

        best_ba, best_state = -1.0, None
        t0 = time.time()
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n)
            tot = 0.0
            for i in range(0, n - batch + 1, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                logit, _ = model(Xtr[idx].unsqueeze(1))
                loss = lossf(logit, ytr[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                tot += float(loss) * len(idx)
            vp, _, _ = infer(model, X[m_va])
            va = balanced_accuracy_score(y[m_va], vp.argmax(1))
            if va > best_ba:
                best_ba = va
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print("  seed%d ep%02d loss %.3f val_BA %.3f (%.0fs)"
                  % (seed, ep + 1, tot / n, va, time.time() - t0), flush=True)

        if best_state is not None:
            model.load_state_dict(best_state)
        vp, ve, _ = infer(model, X[m_va])
        tp, te, tmc = infer(model, X[m_te], mc_passes=mc)
        trp, tre, _ = infer(model, X[m_tr])
        mu, cov_inv, cnt_tr = class_stats(tre, y[m_tr])

        extra = dict(train_emb=tre) if save_train_emb else {}
        np.savez_compressed(
            path,
            test_probs=tp, test_emb=te, test_mc_probs=tmc,
            test_y=y[m_te], test_subj=subj[m_te],
            val_probs=vp, val_y=y[m_va], val_subj=subj[m_va],
            train_class_mean=mu, train_class_cov_inv=cov_inv, train_class_n=cnt_tr,
            train_probs=trp, train_y=y[m_tr], train_subj=subj[m_tr],
            best_val_ba=np.float32(best_ba), **extra,
        )
        print("  [saved] seed%d  val_BA=%.3f  test_acc=%.3f test_BA=%.3f  (%.0fs)"
              % (seed, best_ba, accuracy_score(y[m_te], tp.argmax(1)),
                 balanced_accuracy_score(y[m_te], tp.argmax(1)), time.time() - t0),
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--root", default="results/loso")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--folds", nargs="+", default=["all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--save-train-emb", action="store_true",
                    help="write train_emb into each npz (for GMM purity diagnostics)")
    args = ap.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 4))
    X, y, subj = load_all(args.proc)   # X 是 (n, 3000) 二维，infer 内部自己升维
    subs = sorted(set(subj.tolist()))
    folds = make_folds(subs)
    print("[data] n=%d  subjects=%d  folds=%d  threads=%d"
          % (len(y), len(subs), len(folds), torch.get_num_threads()), flush=True)

    out_root = os.path.join(args.root, args.tag)
    os.makedirs(out_root, exist_ok=True)

    want = list(range(len(folds))) if args.folds[0] == "all" else [int(v) for v in args.folds]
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
                per_fold=2, note="fold i 的 test=(subs[i], subs[i+n_fold])，交织切分")
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print("[done] %s" % out_root, flush=True)


if __name__ == "__main__":
    main()

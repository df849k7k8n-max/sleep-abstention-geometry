# -*- coding: utf-8 -*-
"""重训 5 个 seed 并落盘权重。

train.py 只导出预测/嵌入，不保存 state_dict，而输入扰动分析需要对任意
新输入做前向，必须拿到模型本体。本脚本复用 train.py 的划分与训练循环，
保证与既有 run_seed{S}.npz 完全同源，并逐 seed 校验 test_probs 是否复现。

产物：models/cnn/seed{S}.pt  +  models/cnn/clean_seed{S}.npz
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SmallEEGNet          # noqa: E402
from train import N_CLASS, infer, load_all, split_subjects  # noqa: E402


def train_one(X, y, m_tr, m_va, m_te, seed, epochs, batch, lr):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cnt = np.bincount(y[m_tr], minlength=N_CLASS).astype(np.float64)
    cnt[cnt == 0] = 1.0
    class_w = torch.tensor(cnt.sum() / (N_CLASS * cnt), dtype=torch.float32)

    model = SmallEEGNet(N_CLASS)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs,
        steps_per_epoch=max(1, int(m_tr.sum()) // batch))
    lossf = nn.CrossEntropyLoss(weight=class_w)

    Xtr = torch.from_numpy(X[m_tr])
    ytr = torch.from_numpy(y[m_tr])
    n = len(ytr)
    best_ba, best_state = -1.0, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n - batch + 1, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            logit, _ = model(Xtr[idx].unsqueeze(1))
            loss = lossf(logit, ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
        vp, _, _ = infer(model, X[m_va])
        va = balanced_accuracy_score(y[m_va], vp.argmax(1))
        if va > best_ba:
            best_ba = va
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print("  seed%d ep%02d val_BA %.3f (%.0fs)"
              % (seed, ep + 1, va, time.time() - t0), flush=True)
    model.load_state_dict(best_state)
    vp, _, _ = infer(model, X[m_va])
    tp, te, _ = infer(model, X[m_te])
    return model, vp, tp, te, best_ba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="models/cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads or max(1, os.cpu_count() or 4))

    X, y, subj = load_all(args.proc)
    tr_s, va_s, te_s = split_subjects(subj, 42)
    m_tr = np.isin(subj, list(tr_s))
    m_va = np.isin(subj, list(va_s))
    m_te = np.isin(subj, list(te_s))
    print("[data] n=%d  train/val/test=%d/%d/%d"
          % (len(y), m_tr.sum(), m_va.sum(), m_te.sum()), flush=True)

    for seed in args.seeds:
        ck = os.path.join(args.out, "seed%d.pt" % seed)
        if os.path.exists(ck) and not args.force:
            print("[skip] %s exists" % ck)
            continue
        model, vp, tp, te, best_ba = train_one(
            X, y, m_tr, m_va, m_te, seed, args.epochs, args.batch, args.lr)
        torch.save(model.state_dict(), ck)

        # 与既有 npz 校验：若完全复现，max|Δp| 应 ~1e-7 量级
        ref_path = os.path.join(args.res, "run_seed%d.npz" % seed)
        msg = ""
        if os.path.exists(ref_path):
            ref = np.load(ref_path)
            if ref["test_probs"].shape == tp.shape:
                d = float(np.abs(ref["test_probs"] - tp).max())
                same = int((ref["test_probs"].argmax(1) == tp.argmax(1)).mean() * 100)
                msg = "  vs ref: max|dp|=%.2e  pred_agree=%d%%" % (d, same)
        np.savez_compressed(
            os.path.join(args.out, "clean_seed%d.npz" % seed),
            test_probs=tp, test_emb=te, val_probs=vp,
            test_y=y[m_te], test_subj=subj[m_te], best_val_ba=np.float32(best_ba))
        print("[saved] %s  test_acc=%.3f BA=%.3f%s"
              % (ck, accuracy_score(y[m_te], tp.argmax(1)),
                 balanced_accuracy_score(y[m_te], tp.argmax(1)), msg), flush=True)


if __name__ == "__main__":
    main()

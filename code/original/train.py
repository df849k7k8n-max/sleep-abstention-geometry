# -*- coding: utf-8 -*-
"""训练 1D-CNN 集成（多随机种子），导出概率/嵌入供后续三类分析使用。

被试隔离划分 8:1:1（按 subject，不按记录、不拆窗）。
产物：results/run_seed{S}.npz
  val_probs/test_probs (n,5)  test_emb (n,128)  test_mc_probs (T,n,5)
  train_emb/train_y/train_pred（用于 FCE 类中心估计）
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SmallEEGNet  # noqa: E402

N_CLASS = 5


def load_all(proc_dir):
    Xs, ys, ss = [], [], []
    for p in sorted(glob.glob(os.path.join(proc_dir, "*.npz"))):
        d = np.load(p, allow_pickle=True)
        Xs.append(d["X"])
        ys.append(d["y"])
        ss.append(np.repeat(str(d["subject"]), len(d["y"])))
    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.int64)
    s = np.concatenate(ss)
    return X, y, s


def split_subjects(subjects, seed=42, ratios=(0.8, 0.1, 0.1)):
    subs = np.array(sorted(set(subjects)))
    rng = np.random.RandomState(seed)
    rng.shuffle(subs)
    n = len(subs)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    tr = set(subs[:n_tr])
    va = set(subs[n_tr:n_tr + n_va])
    te = set(subs[n_tr + n_va:])
    return tr, va, te


def infer(model, X, batch=512, mc_passes=0):
    model.eval()
    probs, embs, mc = [], [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).unsqueeze(1)
            logit, z = model(xb)
            probs.append(torch.softmax(logit, 1).numpy())
            embs.append(z.numpy())
    probs = np.concatenate(probs)
    embs = np.concatenate(embs)
    if mc_passes:
        model.train()  # 打开 dropout
        for _ in range(mc_passes):
            ps = []
            with torch.no_grad():
                for i in range(0, len(X), batch):
                    xb = torch.from_numpy(X[i:i + batch]).unsqueeze(1)
                    logit, _ = model(xb)
                    ps.append(torch.softmax(logit, 1).numpy())
            mc.append(np.concatenate(ps))
        model.eval()
        mc = np.stack(mc)
    return probs, embs, mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--split-seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    X, y, subj = load_all(args.proc)
    tr_s, va_s, te_s = split_subjects(subj, args.split_seed)
    print("[data] n=%d  ch=%d  T=%d" % (len(y), X.shape[1] if X.ndim > 1 else -1, X.shape[-1]))
    print("[data] subjects train/val/test = %d/%d/%d" % (len(tr_s), len(va_s), len(te_s)))
    print("[data] class counts:", np.bincount(y, minlength=N_CLASS).tolist())

    m_tr = np.isin(subj, list(tr_s))
    m_va = np.isin(subj, list(va_s))
    m_te = np.isin(subj, list(te_s))
    for name, m in [("train", m_tr), ("val", m_va), ("test", m_te)]:
        if m.sum() == 0:
            raise SystemExit("empty %s split" % name)

    cnt = np.bincount(y[m_tr], minlength=N_CLASS).astype(np.float64)
    cnt[cnt == 0] = 1.0
    cw = (cnt.sum() / (N_CLASS * cnt))
    class_w = torch.tensor(cw, dtype=torch.float32)
    print("[data] class weights:", np.round(cw, 3).tolist())

    meta = {
        "subjects_train": sorted(tr_s), "subjects_val": sorted(va_s),
        "subjects_test": sorted(te_s), "n_train": int(m_tr.sum()),
        "n_val": int(m_va.sum()), "n_test": int(m_te.sum()),
        "class_counts_train": np.bincount(y[m_tr], minlength=N_CLASS).tolist(),
    }
    with open(os.path.join(args.out, "split.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    Xtr = torch.from_numpy(X[m_tr])
    ytr = torch.from_numpy(y[m_tr])

    for seed in args.seeds:
        out_path = os.path.join(args.out, "run_seed%d.npz" % seed)
        if os.path.exists(out_path):
            print("[skip] %s exists" % out_path)
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = SmallEEGNet(N_CLASS)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, epochs=args.epochs,
            steps_per_epoch=max(1, len(ytr) // args.batch))
        lossf = nn.CrossEntropyLoss(weight=class_w)
        n = len(ytr)
        best_ba, best_state = -1.0, None
        t0 = time.time()
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(n)
            tot = 0.0
            for i in range(0, n - args.batch + 1, args.batch):
                idx = perm[i:i + args.batch]
                xb = Xtr[idx].unsqueeze(1)
                yb = ytr[idx]
                opt.zero_grad()
                logit, _ = model(xb)
                loss = lossf(logit, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                tot += float(loss) * len(idx)
            vp, _, _ = infer(model, X[m_va])
            va = balanced_accuracy_score(y[m_va], vp.argmax(1))
            acc = accuracy_score(y[m_va], vp.argmax(1))
            if va > best_ba:
                best_ba = va
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print("  seed%d ep%02d loss %.3f val_BA %.3f acc %.3f (%.0fs)"
                  % (seed, ep + 1, tot / n, va, acc, time.time() - t0), flush=True)

        if best_state is not None:
            model.load_state_dict(best_state)
        vp, ve, _ = infer(model, X[m_va])
        tp, te, tmc = infer(model, X[m_te], mc_passes=args.mc)
        trp, tre, _ = infer(model, X[m_tr])
        np.savez_compressed(
            out_path,
            val_probs=vp, val_emb=ve, val_y=y[m_va], val_subj=subj[m_va],
            test_probs=tp, test_emb=te, test_mc_probs=tmc,
            test_y=y[m_te], test_subj=subj[m_te],
            train_emb=tre, train_y=y[m_tr], train_pred=trp.argmax(1),
            train_probs=trp,
            best_val_ba=np.float32(best_ba),
        )
        print("[saved] %s  best_val_BA=%.3f  test_acc=%.3f test_BA=%.3f"
              % (out_path, best_ba, accuracy_score(y[m_te], tp.argmax(1)),
                 balanced_accuracy_score(y[m_te], tp.argmax(1))), flush=True)


if __name__ == "__main__":
    main()

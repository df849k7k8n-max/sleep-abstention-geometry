# -*- coding: utf-8 -*-
"""按 row group 拉取 HMC 前 16 名被试，只保留 EEG F4-M1 通道，做 100 Hz 下采样。

依赖 src/hmc_locate.py 产出的 data/hmc/rg_index.json。
每个 RG 200 帧；逐 RG 磁盘缓存 + 指数退避重试，可断点续跑（429 限流友好）。

输出 data/proc_hmc/SNxxx.npz，格式与 Sleep-EDF 的 data/proc/*.npz 一致：
  X[n,3000], y[n], epoch[n], subject
可直接复用 src/train_loso.py（--proc data/proc_hmc --root results/hmc）。

口径（与主数据集一致）：
- HMC 256 Hz, 7680 点/帧 → butter(4,0.5-30) + resample_poly 到 100 Hz → 3000 点；
- 每帧去均值除标准差；
- 先打标签再裁到首/末个非 W 帧；
- HMC 标签是 W/N1/N2/N3/R（R=REM，不是 "REM"）。
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import fsspec
import numpy as np
import pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, resample_poly

BASE = "https://hf-mirror.com/datasets/dronefreak/HMC-Sleep-Staging/resolve/main/data/"
N_SHARD = 19
LABELS = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}
OUT_DIR = "data/proc_hmc"
CACHE_DIR = "data/hmc/cache"
RG_INDEX = "data/hmc/rg_index.json"
CH = 0
FSRC, FTGT = 256.0, 100.0
SOS = butter(4, [0.5, 30.0], btype="bandpass", fs=FSRC, output="sos")


def cache_path(shard, rg):
    return os.path.join(CACHE_DIR, "s%02d_r%03d.npz" % (shard, rg))


def fetch_rg(shard, rg, want_set, retries=4):
    """返回 dict[recording] = (ep[], stage[], X[n,3000])；带磁盘缓存与重试。"""
    cp = cache_path(shard, rg)
    if os.path.exists(cp):
        d = np.load(cp, allow_pickle=True)
        return {str(r): (d["ep"], d["stage"], d["x"])
                for r in d["recs"].tolist()}

    fn = "train-%05d-of-%05d.parquet" % (shard, N_SHARD)
    url = BASE + fn
    last = None
    for attempt in range(retries):
        try:
            fs = fsspec.filesystem("http", simple_links=True, block_size=512 * 1024)
            with fs.open(url, "rb") as f:
                tab = pq.ParquetFile(f).read_row_group(
                    rg, columns=["recording", "epoch", "stage", "signal", "channels"])
            break
        except Exception as e:
            last = e
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 3)
    else:
        raise RuntimeError("fetch fail s%d r%d: %s" % (shard, rg, last))

    recs = tab.column("recording").to_pylist()
    eps = np.asarray(tab.column("epoch").to_pylist(), dtype=np.int32)
    sts = np.asarray(tab.column("stage").to_pylist())
    sig = tab.column("signal").to_pylist()
    chans = tab.column("channels").to_pylist()

    keep = [i for i, r in enumerate(recs) if r in want_set]
    got = {}
    if keep:
        ch0 = list(chans[keep[0]]) if chans[keep[0]] is not None else []
        hit = [j for j, c in enumerate(ch0) if "F4-M1" in str(c)]
        idx = hit[0] if hit else CH
        xs = []
        for i in keep:
            raw = np.asarray(sig[i][idx], dtype=np.float64)
            if raw.shape[0] != 7680:
                xs.append(None)
                continue
            raw = sosfiltfilt(SOS, raw - raw.mean())
            x = resample_poly(raw, 100, 256).astype(np.float32)
            x = x - x.mean()
            sd = x.std()
            xs.append((x / sd).astype(np.float32) if sd > 1e-8 else None)
        for i in keep:
            if xs[keep.index(i)] is None:
                continue
            got.setdefault(str(recs[i]), ([], [], []))
            g = got[str(recs[i])]
            g[0].append(int(eps[i])); g[1].append(LABELS.get(str(sts[i]), -1))
            g[2].append(xs[keep.index(i)])

    # 缓存（即使空结果也存，避免重试）
    os.makedirs(CACHE_DIR, exist_ok=True)
    if got:
        allrecs = list(got.keys())
        epl = [np.asarray(got[r][0], np.int32) for r in allrecs]
        stl = [np.asarray(got[r][1], np.int8) for r in allrecs]
        xl = [np.stack(got[r][2]).astype(np.float32) for r in allrecs]
        np.savez_compressed(cp, recs=np.asarray(allrecs), ep=np.asarray(epl, dtype=object),
                            stage=np.asarray(stl, dtype=object), x=np.asarray(xl, dtype=object))
    else:
        np.savez(cp, recs=np.asarray([], dtype="U16"), ep=np.asarray([], dtype=object),
                 stage=np.asarray([], dtype=object), x=np.asarray([], dtype=object))
    return {r: (np.asarray(g[0], np.int32), np.asarray(g[1], np.int8),
                np.stack(g[2]).astype(np.float32)) for r, g in got.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--subjects", type=int, default=16)
    args = ap.parse_args()

    idx = json.load(open(RG_INDEX))
    want = ["SN%03d" % i for i in range(1, args.subjects + 1)]
    want_set = set(want)
    jobs = sorted(set((sh, rg) for s in want for sh, rg, _ in idx[s]))
    print("[hmc] subjects=%d, RG=%d, workers=%d, cache=%s" %
          (len(want), len(jobs), args.workers, CACHE_DIR), flush=True)

    acc = {s: [] for s in want}
    t0, done, fail = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_rg, sh, rg, want_set): (sh, rg) for sh, rg in jobs}
        for fut in as_completed(futs):
            sh, rg = futs[fut]
            try:
                part = fut.result()
            except Exception as e:
                print("[hmc] FAIL s%d r%d: %s" % (sh, rg, e), flush=True)
                fail += 1
                continue
            for s, (ep, st, x) in part.items():
                acc[s].append((ep, st, x))
            done += 1
            if done % 10 == 0:
                print("[hmc] %d/%d RG, %.1f min, fail=%d" %
                      (done, len(jobs), (time.time() - t0) / 60, fail), flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    grand, nsave = 0, 0
    for s in want:
        chunks = acc[s]
        if not chunks:
            print("  %s: NO DATA (all RG failed)" % s, flush=True)
            continue
        ep = np.concatenate([c[0] for c in chunks])
        y = np.concatenate([c[1] for c in chunks])
        X = np.concatenate([c[2] for c in chunks], axis=0)
        order = np.argsort(ep, kind="stable")
        X, y, ep = X[order], y[order], ep[order]
        good = np.where((y >= 1) & (y <= 4))[0]
        if len(good) == 0:
            print("  %s: no non-W" % s, flush=True)
            continue
        lo, hi = int(good[0]), int(good[-1])
        X, y, ep = X[lo:hi + 1], y[lo:hi + 1], ep[lo:hi + 1]
        keep = y >= 0
        X, y, ep = X[keep], y[keep], ep[keep]
        np.savez(os.path.join(OUT_DIR, "%s.npz" % s),
                 X=X, y=y, epoch=ep, subject=s)
        print("  %s: %d frames  W/N1/N2/N3/REM=%s" %
              (s, len(y), np.bincount(y, minlength=5).tolist()), flush=True)
        grand += len(y); nsave += 1
    print("[hmc] DONE %d subjects, %d frames, %.1f min, failRG=%d" %
          (nsave, grand, (time.time() - t0) / 60, fail), flush=True)


if __name__ == "__main__":
    main()

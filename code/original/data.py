# -*- coding: utf-8 -*-
"""Sleep-EDF 读取与 30s 分段。

数据：sleep-edf 1.0.0 / sleep-cassette，单通道 Fpz-Cz，原生 100 Hz。
30 s 一帧 => 3000 点（不是 6000；该数据集原生 100 Hz，上采样到 200 Hz 不增加信息量）。
标签：W=0, N1=1, N2=2, N3=3, REM=4（N3 = 原始 stage 3 + stage 4）
"""
import os
import re
import sys

import numpy as np

LABELS = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4}
LABEL_NAMES = ["W", "N1", "N2", "N3", "REM"]
EPOCH_SEC = 30.0
CHANNEL = "EEG Fpz-Cz"


def _stage_map():
    return {
        "Sleep stage W": "W",
        "Sleep stage 1": "N1",
        "Sleep stage 2": "N2",
        "Sleep stage 3": "N3",
        "Sleep stage 4": "N3",
        "Sleep stage R": "REM",
    }


def read_record(psg_path, hyp_path, sfreq_target=None, bandpass=(0.5, 30.0),
                verbose=False):
    """返回 (X[n, T] float32, y[n] int8, sfreq)。

    标注对齐：优先用 hypnogram 自身的 onset 时间轴（Sleep-EDF 的 PSG 与 hypnogram
    起始时刻一致）；若覆盖率过低再退回到 mne 的 set_annotations 时移对齐。
    部分记录头文件 meas_date 无效，这一步不能省。
    """
    import mne

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(psg_path, preload=True, verbose=False)
    ch = [c for c in raw.ch_names if c.strip().lower() == CHANNEL.lower()]
    if not ch:
        ch = [c for c in raw.ch_names if "Fpz" in c]
    if not ch:
        raise RuntimeError("no Fpz-Cz channel in %s: %s" % (psg_path, raw.ch_names))
    raw.pick([ch[0]])
    if bandpass:
        raw.filter(bandpass[0], bandpass[1], verbose=False)

    ann = mne.read_annotations(hyp_path)
    smap = _stage_map()
    sfreq = float(raw.info["sfreq"])
    data = raw.get_data()[0]
    total_ep = int(data.shape[0] // (EPOCH_SEC * sfreq))

    def build(starts, durations, descs):
        """先给每帧打标签，再裁到真正的睡眠区间（首/末个非 W 帧之间）。

        Sleep-EDF 的 hypnogram 覆盖整整 24 h，PSG 覆盖约 22 h，开头一大段是
        上床后清醒期（W）。不裁掉会让 W 占 60% 以上，分类问题和 margin 分布全被污染。
        """
        lab = np.full(total_ep, -1, dtype=np.int8)
        for k in range(total_ep):
            tc = k * EPOCH_SEC + EPOCH_SEC / 2.0
            for i in range(len(starts)):
                if starts[i] <= tc < starts[i] + durations[i]:
                    lab[k] = LABELS.get(smap.get(descs[i]), -1)
                    break
        sleep_idx = np.where((lab >= 1) & (lab <= 4))[0]
        if len(sleep_idx) < 10:
            return [], []
        lo, hi = int(sleep_idx[0]), int(sleep_idx[-1])
        X, y = [], []
        for k in range(lo, hi + 1):
            if lab[k] < 0:
                continue
            s = int(round(k * EPOCH_SEC * sfreq))
            e = s + int(round(EPOCH_SEC * sfreq))
            seg = data[s:e].astype(np.float32)
            if seg.shape[0] != int(round(EPOCH_SEC * sfreq)):
                continue
            seg = seg - seg.mean()
            sd = seg.std()
            if sd < 1e-8:
                continue
            X.append(seg / sd)
            y.append(lab[k])
        return X, y

    # 方案 1：hypnogram 原始时间轴
    X, y = build(np.asarray(ann.onset), np.asarray(ann.duration), list(ann.description))
    cov1 = len(y) / max(total_ep, 1)

    # 方案 2：交回 mne 做时移对齐
    if cov1 < 0.30:
        raw.set_annotations(ann)
        a2 = raw.annotations
        X2, y2 = build(np.asarray(a2.onset), np.asarray(a2.duration), list(a2.description))
        cov2 = len(y2) / max(total_ep, 1)
        if cov2 > cov1:
            X, y, cov1 = X2, y2, cov2
    if verbose:
        print("    coverage %.2f of %d epochs" % (cov1, total_ep))

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int8)
    if len(y) == 0:
        raise RuntimeError("no labelled epochs in %s" % psg_path)
    if sfreq_target and abs(sfreq_target - sfreq) > 1e-6:
        from scipy.signal import resample_poly
        up, down = int(sfreq_target), int(sfreq)
        g = np.gcd(up, down)
        X = resample_poly(X, up // g, down // g, axis=1).astype(np.float32)
        sfreq = float(sfreq_target)
    return X, y, sfreq


def record_id(name):
    # Sleep-EDF 命名：SC4 + 被试两位 + 晚次一位，例如 SC4001E0 = 被试 00 第 1 晚
    m = re.match(r"(SC4\d{3})", os.path.basename(name))
    return m.group(1) if m else None


def subject_id_of(rec):
    """SC4001 -> SC400（同一被试的两晚共享 id）"""
    return rec[:5]


def build_subject_npz(raw_dir, out_dir, sfreq_target=None, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    for fn in sorted(os.listdir(raw_dir)):
        if not fn.lower().endswith(".edf"):
            continue
        rid = record_id(fn)
        if rid is None:
            continue
        kind = "psg" if "PSG" in fn else ("hyp" if "Hypnogram" in fn else None)
        if kind:
            files.setdefault(rid, {})[kind] = os.path.join(raw_dir, fn)

    made = []
    for rid in sorted(files):
        d = files[rid]
        if "psg" not in d or "hyp" not in d:
            if verbose:
                print("  skip %s (missing pair)" % rid)
            continue
        out = os.path.join(out_dir, "%s.npz" % rid)
        if os.path.exists(out):
            made.append(out)
            continue
        X, y, sf = read_record(d["psg"], d["hyp"], sfreq_target=sfreq_target)
        np.savez(out, X=X, y=y, sfreq=np.float32(sf),
                 subject=np.asarray(subject_id_of(rid)))
        if verbose:
            cnt = np.bincount(y, minlength=5)
            print("  %s n=%5d sf=%.0f  W/N1/N2/N3/R = %s"
                  % (rid, len(y), sf, "/".join(str(c) for c in cnt)), flush=True)
        made.append(out)
    return made


if __name__ == "__main__":
    raw = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    out = sys.argv[2] if len(sys.argv) > 2 else "data/proc"
    files = build_subject_npz(raw, out)
    print("done: %d records -> %s" % (len(files), out))

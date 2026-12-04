# -*- coding: utf-8 -*-
"""Sleep-EDF 多线程分块下载器（physionet 按连接限速，靠并发拉带宽）。

用法:
    python src/download.py --plan plan_e0.json --out data/raw --workers 24
支持断点续传：每个文件旁边有 <name>.chunks.json 记录已完成分块。
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BASE = "https://physionet.org/files/"
CHUNK = 1 << 20  # 1 MB
RETRY = 4

_lock = threading.Lock()
_done_bytes = [0]


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": "sleep-pilot/1.0"})
    return s


def fetch_chunk(url, start, end, path, idx, state_path, state, timeout=90):
    last = None
    for attempt in range(RETRY):
        try:
            r = requests.get(url, headers={"Range": "bytes=%d-%d" % (start, end)},
                             timeout=timeout, allow_redirects=True)
            if r.status_code not in (200, 206):
                raise RuntimeError("HTTP %d" % r.status_code)
            data = r.content
            if len(data) != end - start + 1:
                raise RuntimeError("short read %d/%d" % (len(data), end - start + 1))
            with open(path, "r+b") as f:
                f.seek(start)
                f.write(data)
            with _lock:
                state["done"].append(idx)
                _done_bytes[0] += len(data)
                if len(state["done"]) % 8 == 0:
                    _save_state(state_path, state)
            return len(data)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("chunk %d failed: %s" % (idx, last))


def _save_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(tmp, path)


def download_file(sess_url, size, out_path, workers):
    if os.path.exists(out_path) and os.path.getsize(out_path) == size:
        return "cached"
    state_path = out_path + ".chunks.json"
    n_chunks = (size + CHUNK - 1) // CHUNK
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as f:
            state = json.load(f)
        state["done"] = [i for i in state.get("done", []) if i < n_chunks]
    else:
        state = {"done": []}

    # 预分配文件
    if not os.path.exists(out_path):
        with open(out_path, "wb") as f:
            f.truncate(size)

    todo = [i for i in range(n_chunks) if i not in set(state["done"])]
    if not todo:
        if os.path.getsize(out_path) == size:
            return "cached"
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = []
        for i in todo:
            s = i * CHUNK
            e = min(s + CHUNK - 1, size - 1)
            futs.append(ex.submit(fetch_chunk, sess_url, s, e, out_path, i,
                                  state_path, state))
        errs = []
        for fu in as_completed(futs):
            try:
                fu.result()
            except Exception as e:  # noqa: BLE001
                errs.append(str(e))
    _save_state(state_path, state)
    if errs:
        raise RuntimeError("%d chunk errors, first: %s" % (len(errs), errs[0]))
    got = os.path.getsize(out_path)
    if got != size:
        raise RuntimeError("size mismatch %d != %d" % (got, size))
    os.remove(state_path)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(args.plan, encoding="utf-8") as f:
        plan = json.load(f)

    total = sum(p["size"] for p in plan)
    print("[dl] files=%d total=%.0f MB workers=%d" % (len(plan), total / 1e6, args.workers),
          flush=True)

    t0 = time.time()
    for n, item in enumerate(plan, 1):
        key, size = item["key"], item["size"]
        name = key.split("/")[-1]
        out_path = os.path.join(args.out, name)
        url = BASE + key
        try:
            st = download_file(url, size, out_path, args.workers)
        except Exception as e:  # noqa: BLE001
            print("[dl] FAIL %s -> %s" % (name, e), flush=True)
            continue
        el = time.time() - t0
        rate = _done_bytes[0] / max(el, 1) / 1024
        print("[dl] %3d/%d %-30s %-7s %6.1f MB  %.0f KB/s  eta %.0f min"
              % (n, len(plan), name, st, size / 1e6, rate,
                 (total - _done_bytes[0]) / max(rate * 1024, 1) / 60), flush=True)

    print("[dl] finished in %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    sys.exit(main())

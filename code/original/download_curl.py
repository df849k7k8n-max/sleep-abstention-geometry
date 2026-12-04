# -*- coding: utf-8 -*-
"""curl 并行分块下载（physionet 按连接限速；实测 curl 子进程比 requests 明显更快）。

用法:
    python src/download_curl.py --plan plan_e0.json --out data/raw --workers 24
断点续传：<name>.chunks.json 记录已完成分块号；已存在且大小一致的文件直接跳过。
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://physionet.org/files/"
CHUNK = 1 << 20
TMP = "_chunktmp"


def sh(cmd, timeout=180):
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def grab(url, start, end, dest, tries=4):
    for a in range(tries):
        r = sh(["curl", "-sS", "-L", "-m", "150", "-r", "%d-%d" % (start, end),
                "-o", dest, url])
        if r.returncode == 0 and os.path.exists(dest):
            want = end - start + 1
            if os.path.getsize(dest) == want:
                return True
        time.sleep(1.0 + a)
    return False


def edf_ok(path):
    """文件头前 8 字节是记录数（数字串），预分配产生的空洞文件会在这里暴露。"""
    try:
        with open(path, "rb") as f:
            head = f.read(8)
        int(head.decode("ascii").strip())
        return True
    except Exception:  # noqa: BLE001
        return False


def is_complete(out_path, size):
    if not os.path.exists(out_path):
        return False
    if os.path.getsize(out_path) != size:
        return False
    if os.path.exists(out_path + ".chunks.json"):
        return False
    return edf_ok(out_path)


def download_file(key, size, out_dir, workers):
    name = key.split("/")[-1]
    out_path = os.path.join(out_dir, name)
    if is_complete(out_path, size):
        return "cached", 0

    state_path = out_path + ".chunks.json"
    n_chunks = (size + CHUNK - 1) // CHUNK
    done = set()
    if os.path.exists(state_path):
        try:
            with open(state_path, encoding="utf-8") as f:
                done = {i for i in json.load(f).get("done", []) if i < n_chunks}
        except Exception:  # noqa: BLE001
            done = set()

    if not os.path.exists(out_path):
        with open(out_path, "wb") as f:
            f.truncate(size)

    todo = [i for i in range(n_chunks) if i not in done]
    if not todo:
        return "cached", 0

    os.makedirs(TMP, exist_ok=True)
    url = BASE + key
    gained = 0
    failed = []
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for i in todo:
            s = i * CHUNK
            e = min(s + CHUNK - 1, size - 1)
            tmp = os.path.join(TMP, "%s.%d" % (name, i))
            futs[ex.submit(grab, url, s, e, tmp)] = (i, s, tmp)
        for fu in as_completed(futs):
            i, s, tmp = futs[fu]
            ok = False
            try:
                ok = fu.result()
            except Exception:  # noqa: BLE001
                ok = False
            if ok:
                with open(tmp, "rb") as src, open(out_path, "r+b") as dst:
                    dst.seek(s)
                    dst.write(src.read())
                gained += os.path.getsize(tmp)
                done.add(i)
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            else:
                failed.append(i)
            if len(done) % 8 == 0:
                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump({"done": sorted(done)}, f)
            if len(done) % 16 == 0:
                el = max(time.time() - t_start, 1)
                left = (n_chunks - len(done)) * CHUNK
                print("    %-24s %3d/%3d chunks  %.0f KB/s  eta %.0f min"
                      % (name, len(done), n_chunks, gained / el / 1024,
                         left / max(gained / el, 1) / 60), flush=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump({"done": sorted(done)}, f)
    if failed:
        raise RuntimeError("%d chunks failed (e.g. %s)" % (len(failed), failed[:5]))
    if os.path.getsize(out_path) != size:
        raise RuntimeError("size mismatch")
    try:
        os.remove(state_path)
    except OSError:
        pass
    return "ok", gained


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plan = json.load(open(args.plan, encoding="utf-8"))
    total = sum(p["size"] for p in plan)
    print("[dl] files=%d total=%.0f MB workers=%d" % (len(plan), total / 1e6, args.workers),
          flush=True)
    t0, got_all = time.time(), 0
    for n, item in enumerate(plan, 1):
        try:
            st, got = download_file(item["key"], item["size"], args.out, args.workers)
        except Exception as e:  # noqa: BLE001
            print("[dl] FAIL %s -> %s" % (item["key"], e), flush=True)
            continue
        got_all += got
        el = max(time.time() - t0, 1)
        rate = got_all / el / 1024
        print("[dl] %2d/%d %-28s %-6s %5.1f MB  %.0f KB/s  eta %.0f min"
              % (n, len(plan), item["key"].split("/")[-1], st, item["size"] / 1e6,
                 rate, (total - got_all) / max(rate * 1024, 1) / 60), flush=True)
    print("[dl] done in %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    sys.exit(main())

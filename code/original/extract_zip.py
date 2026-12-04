# -*- coding: utf-8 -*-
"""从 physionet-sleep-data.zip 中解出所需记录（默认 SC400–SC419 的第一晚）。"""
import argparse
import os
import re
import sys
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/physionet-sleep-data.zip")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--max-subject", type=int, default=19)
    ap.add_argument("--night", default="1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    pat = re.compile(r"SC4(\d{2})(\d)[A-Z0-9]{0,2}-(PSG|Hypnogram)\.edf$")
    n_ok = 0
    with zipfile.ZipFile(args.zip) as z:
        members = []
        for info in z.infolist():
            name = os.path.basename(info.filename)
            m = pat.match(name)
            if not m:
                continue
            if int(m.group(1)) > args.max_subject:
                continue
            if args.night != "all" and m.group(2) != args.night:
                continue
            members.append(info)
        print("[zip] matched %d members" % len(members), flush=True)
        for info in members:
            name = os.path.basename(info.filename)
            dest = os.path.join(args.out, name)
            if os.path.exists(dest) and os.path.getsize(dest) == info.file_size:
                continue
            with z.open(info) as src, open(dest, "wb") as dst:
                while True:
                    buf = src.read(1 << 22)
                    if not buf:
                        break
                    dst.write(buf)
            n_ok += 1
            print("  + %-30s %6.1f MB" % (name, info.file_size / 1e6), flush=True)
    print("[zip] extracted %d new files -> %s" % (n_ok, args.out))


if __name__ == "__main__":
    sys.exit(main())

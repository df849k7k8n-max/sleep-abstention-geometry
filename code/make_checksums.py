# -*- coding: utf-8 -*-
"""Write SHA256SUMS over the files that would be distributed.

By default the cache is skipped, because it is not in the public repository;
pass --include-cache for the full distribution so that the shipped arrays are
covered too.

    python code/make_checksums.py                 # code + docs only
    python code/make_checksums.py --include-cache # also hash cache/
    python code/make_checksums.py --check         # verify, exit 1 on mismatch
"""
import argparse
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {"dist", "__pycache__", ".git", ".ipynb_checkpoints"}


def iter_files(root, include_cache=False):
    skip = set(SKIP_DIRS)
    if not include_cache:
        skip.add("cache")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for name in filenames:
            if name in ("SHA256SUMS", "SHA256SUMS.tmp"):
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace("\\", "/")
            yield rel, full


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--include-cache", action="store_true",
                    help="also hash cache/, for the full distribution")
    args = ap.parse_args()
    path = os.path.join(args.root, "SHA256SUMS")
    if args.check:
        if not os.path.exists(path):
            print("[FAIL] no SHA256SUMS at %s" % path)
            return 1
        have = {}
        for line in open(path, encoding="utf-8"):
            h, rel = line.rstrip("\n").split("  ", 1)
            have[rel] = h
        bad = 0
        seen = set()
        for rel, full in sorted(iter_files(args.root, args.include_cache)):
            seen.add(rel)
            if rel not in have:
                print("[extra] %s" % rel)
                bad += 1
            elif sha256(full) != have[rel]:
                print("[mismatch] %s" % rel)
                bad += 1
        for rel in have:
            if rel not in seen:
                print("[missing] %s" % rel)
                bad += 1
        print("[%s] %d files listed, %d problem(s)"
              % ("OK" if bad == 0 else "FAILED", len(have), bad))
        return 1 if bad else 0
    lines = ["%s  %s" % (sha256(full), rel)
             for rel, full in sorted(iter_files(args.root, args.include_cache))]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("[wrote] SHA256SUMS, %d files" % len(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

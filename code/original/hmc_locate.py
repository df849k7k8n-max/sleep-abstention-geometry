# -*- coding: utf-8 -*-
"""只读 parquet footer，定位前 N 名被试所在的 (shard, row_group)。

HMC 镜像（dronefreak/HMC-Sleep-Staging）把 151 个整夜 PSG 存成 19 个 parquet
分片，每帧 30 s、8 通道 int16。全量 13 GB 不现实；row group 的 recording 列
有 min/max 统计，可用 HTTP Range 只读 footer 来定位需要的组，再按需拉取。

用法：
  PYTHONPATH= python src/hmc_locate.py            # 输出 data/hmc/rg_index.json
"""
import json
import os
import sys

import fsspec
import pyarrow.parquet as pq

BASE = "https://hf-mirror.com/datasets/dronefreak/HMC-Sleep-Staging/resolve/main/data/"
N_SHARD = 19
WANT = ["SN%03d" % i for i in range(1, 17)]  # 前 16 名被试
OUT = "data/hmc/rg_index.json"


def main():
    fs = fsspec.filesystem("http", simple_links=True, block_size=256 * 1024)
    index = {s: [] for s in WANT}
    for k in range(N_SHARD):
        fn = "train-%05d-of-%05d.parquet" % (k, N_SHARD)
        url = BASE + fn
        with fs.open(url, "rb") as f:
            md = pq.ParquetFile(f).metadata
        hits = []
        for rg_i in range(md.num_row_groups):
            rg = md.row_group(rg_i)
            ci = next((i for i in range(rg.num_columns)
                       if rg.column(i).path_in_schema == "recording"), None)
            if ci is None:
                continue
            st = rg.column(ci).statistics
            if st is None or st.min is None:
                continue
            lo, hi = str(st.min), str(st.max)
            # RG 内 recording 可能跨被试（边界组）；只要区间内有目标被试就纳入
            for s in WANT:
                if lo <= s <= hi:
                    index[s].append([k, rg_i, rg.num_rows])
                    hits.append((s, rg_i, rg.num_rows))
        print("shard %2d: %d RG, hits=%s" % (k, md.num_row_groups, hits[:6]))
        sys.stdout.flush()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(index, open(OUT, "w"), indent=1)
    print("\n=== 汇总 ===")
    tot = 0
    for s in WANT:
        rgs = index[s]
        n = sum(x[2] for x in rgs)
        tot += n
        print("  %s: %d RG, %d frames, shards=%s" %
              (s, len(rgs), n, sorted(set(x[0] for x in rgs))))
    print("TOTAL frames=%d, RG=%d" % (tot, sum(len(v) for v in index.values())))


if __name__ == "__main__":
    main()

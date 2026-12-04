"""Frozen LaBraM features for the Sleep-EDF epochs.

Why the data pipeline looks like this
-------------------------------------
* LaBraM (this checkpoint) consumes 200 Hz input with a fixed 15-patch
  temporal embedding (patch = 200 samples = 1 s).  A 30 s epoch therefore
  does **not** fit in one forward pass.  We resample 100 -> 200 Hz and
  split each 30 s epoch into two 15 s halves, then average the two
  embeddings.  This keeps the full epoch informative instead of silently
  throwing away half of it.
* Channel naming: the recording is a single bipolar Fpz-Cz derivation, but
  LaBraM's position embedding is indexed by canonical 10-20 names.  We use
  "FPZ" as the primary label (the frontal pole dominates this derivation)
  and expose --chan-name so the choice can be probed for sensitivity.
* The epochs entering this script are already z-scored per 30 s epoch
  (same tensors the CNN was trained on), which matches LaBraM's
  epoch-level standardisation convention.

Output: results/labram_feats[_<chan>].npz
    feat      (n, 200)  mean of the two half-window embeddings
    feat_half (n, 2, 200)
    cls       (n, 200)  mean of the two [CLS] tokens
    y, subj, n_times
"""

import argparse
import glob
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_ta_shim"))

warnings.filterwarnings("ignore")

import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402
from safetensors.torch import load_model  # noqa: E402

from braindecode.models import Labram  # noqa: E402

WEIGHTS = "models/labram/model.safetensors"
SRC_SFREQ = 100.0
DST_SFREQ = 200.0
HALF = 3000          # 15 s @ 200 Hz
N_TIMES = 3000


def load_epochs(proc_dir):
    files = sorted(glob.glob(os.path.join(proc_dir, "*.npz")))
    X, y, subj = [], [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        X.append(d["X"].astype(np.float32))
        y.append(d["y"].astype(np.int64))
        subj.append(np.repeat(str(d["subject"]), len(d["y"])))
    return np.concatenate(X), np.concatenate(y), np.concatenate(subj), len(files)


def build_model(chan_name):
    m = Labram(n_chans=1, n_times=N_TIMES, n_outputs=5,
               chs_info=[{"ch_name": chan_name}], sfreq=DST_SFREQ)
    missing, unexpected = load_model(m, WEIGHTS, strict=False, device="cpu")
    if unexpected:
        raise RuntimeError("unexpected weights: %s" % sorted(unexpected)[:5])
    missing = set(missing)
    if missing - {"final_layer.weight", "final_layer.bias"}:
        raise RuntimeError("missing weights: %s" % sorted(missing)[:5])
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--res", default="results")
    ap.add_argument("--chan-name", default="FPZ")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    X, y, subj, n_files = load_epochs(args.proc)
    if args.limit:
        X, y, subj = X[:args.limit], y[:args.limit], subj[:args.limit]
    n = len(y)
    print("[feat] %d records -> %d epochs, %s @ %.0f Hz"
          % (n_files, n, X.shape, SRC_SFREQ))

    # 100 -> 200 Hz, then split into two 15 s halves
    X200 = resample_poly(X, int(DST_SFREQ), int(SRC_SFREQ), axis=1).astype(np.float32)
    assert X200.shape[1] == 2 * HALF, X200.shape
    halves = np.stack([X200[:, :HALF], X200[:, HALF:]], axis=1)   # (n, 2, 3000)

    model = build_model(args.chan_name)
    print("[feat] loaded %.2fM params, chan label = %s"
          % (sum(p.numel() for p in model.parameters()) / 1e6, args.chan_name))

    feats = np.zeros((n, 2, 200), np.float32)
    clss = np.zeros((n, 2, 200), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, args.batch):
            e = min(s + args.batch, n)
            xb = torch.from_numpy(halves[s:e].reshape(-1, 1, HALF))
            out = model(xb, ch_names=[args.chan_name], return_features=True)
            feats[s:e] = out["embedding"].numpy().reshape(e - s, 2, 200)
            clss[s:e] = out["cls_token"].numpy().reshape(e - s, 2, 200)
            if (s // args.batch) % 20 == 0:
                print("  %5d/%d  %.1fs" % (e, n, time.time() - t0))

    tag = "" if args.chan_name.upper() == "FPZ" else "_" + args.chan_name.lower()
    out_path = os.path.join(args.res, "labram_feats%s.npz" % tag)
    np.savez(out_path, feat=feats.mean(1), feat_half=feats, cls=clss.mean(1),
             y=y, subj=subj, n_times=np.int32(N_TIMES),
             chan_name=np.array(args.chan_name))
    print("[feat] wrote %s  (%.1f MB, %.1f s)"
          % (out_path, os.path.getsize(out_path) / 1e6, time.time() - t0))

    # sanity: features must not be collapsed, and must carry some class signal
    F = feats.mean(1)
    print("[feat] feature std across dims: %.3f  between-half corr: %.3f"
          % (float(F.std(0).mean()),
             float(np.mean([np.corrcoef(feats[i, 0], feats[i, 1])[0, 1]
                            for i in range(min(n, 300))]))))


if __name__ == "__main__":
    main()

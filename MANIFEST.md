# Manifest

Fourteen files of code and documentation, seventy-one original analysis scripts,
plus the Sleep-EDF cache in the `full` tier. Sizes and zip totals are written to
`dist/SUMMARY.txt` by `code/make_dist.py`; the file-level hashes are in
`SHA256SUMS`.

```
sleep_repro/
├── README.md                 entry point, expected output, verdict table
├── MANIFEST.md               this file
├── LICENSE                   MIT for code, no rights over data
├── environment.json          versions, runtime, cache inventory
├── .gitignore                cache/, dist/ and byte-compiled files
├── code/
│   ├── repro.py              loader + metrics (AUROC with mid-ranks, balanced
│   │                         accuracy, switching rate, per-pair WLS); numpy only
│   ├── run_core.py           the gate: recompute, compare, verdict, exit code
│   ├── make_checksums.py     SHA256SUMS over the shipped files, with --check
│   ├── make_dist.py          dist/public and dist/full, zipped
│   └── original/             the 71 analysis scripts that produced the paper,
│                             unchanged, plus a README mapping script → paper
├── reference/
│   └── reference.json        frozen values, one entry per block and dataset
├── docs/
│   ├── DATA.md               licences, privacy, what a reviewer can check
│   ├── PROVENANCE.md         which script wrote which cache; number → block → script
│   └── REPRO_DESIGN.md       tolerance, the three verdicts, blind spots
└── cache/                    (full tier only; not in git)
    └── loso/main/            10 folds × 5 seeds, 64 files, 98.1 MB
        ├── meta.json         subjects, fold assignment, seeds, training schedule
        └── fold??/
            ├── split.json    the three subject sets of this fold
            └── run_seed?.npz probs (n,5), embeddings (n,128), labels, subjects,
                              train centroids (5,128), train inverse covariance
```

Not included: `cache/hmc/` (31 files, 55.0 MB) — the HMC terms do not permit
redistribution. The `hmc` block is skipped by the gate and the reference values
are shipped so that it can be checked by anyone who holds the cache.

Not included, and out of scope: the training scripts and the rescue-path
experiments. They live in the companion source tree and are listed in
`docs/PROVENANCE.md`.

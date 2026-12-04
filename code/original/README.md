# Original analysis scripts

These 71 files are the scripts that produced the paper, copied unchanged from
the working tree. They are here for protocol inspection: every number in the
paper can be traced to one of them, and `docs/PROVENANCE.md` gives the mapping.

They are **not** part of the gate. They expect the full data tree
(`data/sleep-edf/`, `data/hmc/`, `results/`), a PyTorch install and, for the
LaBraM probe, a 23 MB checkpoint; running them re-trains models and is bounded
by compute, not by anything withheld. `code/run_core.py` is independent of them
and needs only numpy and the cache.

Entry points, in the order the paper uses them:

| script | does |
|---|---|
| `download.py`, `extract_zip.py` | fetch Sleep-EDF from PhysioNet and unpack the EDFs |
| `data.py` | epoch extraction, trimming of leading and trailing wake, normalisation |
| `model.py` | SmallEEGNet: three Conv1d blocks (32/64/128, k = 9/7/5, stride 2), GAP, dropout 0.3, linear 5 |
| `train_loso.py` | the ten interleaved folds × five seeds behind `cache/loso/main` |
| `train.py`, `train_save.py` | the earlier 8:1:1 split, retired to the Supplementary material |
| `loso_analyze.py` | Table 2 and Table 4; the loader this package re-implements |
| `within_bin_err.py` | Table S1: binned AUROC on an all-sample denominator |
| `fce_span.py`, `fce_rate_why.py` | Section 5.3–5.5: τ identity, 17 pairs, two-factor fit |
| `hmc_fetch.py`, `hmc_locate.py`, `hmc_train.py` | HMC retrieval and the five-fold replication |
| `hmc_table2.py`, `hmc_purity.py`, `hmc_tau.py` | Table 4, the purity forest, the τ check on HMC |
| `labram_probe.py`, `perturb.py`, `mahalanobis.py`, `dim_ablate.py`, `err_subspace.py`, `temporal_*.py` | the seven rescue paths of Section 4.6 |
| `u_definitions.py` | Table 3: six uncertainty proxies under one yardstick |

Two known warts, kept rather than patched so that the shipped scripts match what
was run: `torch.set_num_threads` must not be changed between runs or the same
seed stops reproducing, and `_ta_shim/` in the working tree is a stub for a
`torchaudio` build that is unavailable offline.

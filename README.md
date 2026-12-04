# Recomputation package

**Uncertainty adds nothing beyond margin: a geometric account of why abstention fails in single-channel sleep staging**

Xinlu Li — Institute of Collaborative Innovation, University of Macau

This package recomputes the numbers the paper rests on from the cached per-epoch
model outputs. It needs no raw EEG, no GPU and no training: **numpy only**, about
two seconds on a laptop.

```
python code/run_core.py
```

## Expected output

```
[sleep_edf] n=18226 errors=4717 FCE=786 acc=0.741 BA=0.706
            A(margin)=0.792  A(U)=0.693  A(sw)=0.759
[within-bin] weighted A(U|margin)=0.450
[identity]  FCE<=>tau<0.5 : 0 violations in 4717 errors
[pairs]     17 pairs, R2=0.724 (adj 0.599)
  sleep_edf  MATCH
  hmc        MATCH
[verdict] EXACT_MATCH
```

Exit codes are the verdict:

| code | verdict | meaning |
|---|---|---|
| 0 | `EXACT_MATCH` | every shipped block reproduced within 1e-6 |
| 3 | `EXPECTED_DEGRADED` | a block was skipped because its cache is not redistributable (HMC) |
| 1 | `HARD_FAIL` | at least one number drifted; the report names it |

## What is in the cache

`cache/<dataset>/main/fold??/run_seed?.npz` holds, for each held-out fold and
each of five seeds: the five-class probabilities for every held-out epoch, the
128-dimensional embedding of that epoch, the epoch label, the subject code, and
the class centroids and inverse covariance of that fold's training set. Nothing
else. The raw recordings are not here and are not needed.

A fold is `fold k = (test = subjects[k], subjects[k+10])`, ten interleaved folds
so that each of the twenty subjects is held out exactly once. The training code
(SmallEEGNet, 30 epochs, batch 128, lr 1e-3, five seeds, MC-dropout 20 passes) is
in the companion source tree; `--seeds` and `--cache` let you point the gate at a
different freeze.

## What each block reproduces

| block | paper location | quantity |
|---|---|---|
| `global` | Table 2, Section 4.1 | accuracy, balanced accuracy, AUROC of margin / U / switching rate against the error label |
| `per_subject` | Section 4.1, Table 4 | per-subject AUROCs, how often U beats margin, median Δ |
| `within_bin` | Section 4.5, Table S1 | AUROC(U, err) inside margin quintiles, all-sample denominator |
| `identity` | Section 5.3 | FCE ⟺ τ < 0.5, checked frame by frame (0 violations) |
| `pairs` | Table S14, Section 5.5 | per-pair FCE rates, and the weighted two-factor fit (R² = 0.724) |

## What this package does not recompute

The seven rescue paths of Section 4.6 require retraining (LaBraM probe,
perturbation runs, temporal features). Their scripts are included in the source
tree and are listed in `docs/PROVENANCE.md`; they are outside the gate because
they cost GPU-hours, not because the code is withheld. The gate covers what can
be recomputed from frozen predictions, which is every number quoted in the
abstract and in Tables 2–4.

## Contents

```
code/repro.py          loader + metrics, numpy only
code/run_core.py       the gate (--write-reference re-freezes)
code/original/         the 71 analysis scripts that produced the paper, unchanged
code/make_checksums.py SHA256SUMS over the shipped files
code/make_dist.py      builds dist/public (code only) and dist/full (+ Sleep-EDF cache)
reference/reference.json  frozen values, one entry per block
docs/DATA.md           data licences and what may be redistributed
docs/PROVENANCE.md     which script produced which cache
docs/REPRO_DESIGN.md   tolerance, verdict states, known limits
```

`code/original/` is for protocol inspection — it needs PyTorch and the full data
tree, and it re-trains. The gate does not touch it.

## Licence

Code MIT. The HMC cache and the HMC recordings are not covered and are not
distributed; see `docs/DATA.md`.

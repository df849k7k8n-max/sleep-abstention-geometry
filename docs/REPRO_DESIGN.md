# How the gate decides

## Three states, and no fourth

`run_core.py` recomputes each block, compares it with `reference/reference.json`
and returns one of three verdicts. There is deliberately no "warning" state: a
number either reproduces or it does not, and a block either has its inputs or it
does not.

| state | exit | trigger |
|---|---|---|
| `EXACT_MATCH` | 0 | every block with inputs agrees within tolerance |
| `EXPECTED_DEGRADED_<blocks>` | 3 | a block's cache is absent; the reason is a licensing constraint, not a failure |
| `HARD_FAIL` | 1 | any integer differs, or any float by more than 1e-6 |

The distinction matters for a reviewer: exit 3 on the public distribution is the
expected outcome and is explained by `docs/DATA.md`; the same exit code on the
authors' machine would be a red flag.

## Tolerance

*Integers are compared exactly.* Epoch counts, error counts, FCE counts, the
number of subjects and the number of τ violations are discrete; a difference of
one is a real difference, not noise.

*Floats are compared at 1e-6 absolute.* The reason a tighter bound is not used is
that the cached probabilities are `float32`:

* `margin` = top-1 minus top-2 of the seed-averaged probability, subtracted in
  float32 as in the training script;
* `U` = standard deviation over five seeds of the predicted-class probability,
  accumulated in float32;
* `AUROC` is rank-based and therefore exact given an ordering; the only
  version-sensitivity is the tie handling, which is implemented explicitly
  (mid-ranks) rather than delegated to a library.

A change of numpy or BLAS version can move a float32 reduction in the seventh
decimal. 1e-6 is below the fourth decimal the paper reports and above that
noise. If a future run drifts by more, the block is wrong, not unlucky.

The reference was frozen with Python 3.13.14 / numpy 2.5.5 on x86-64; the values
it contains were cross-checked against `results/summary_loso.json` and
`results/summary_hmc_table2.json` produced by the original scripts, and agree to
the last printed digit (AUROC 0.792051626227, 0.693115338132, 0.758781820450).

## What is asserted, exactly

For Sleep-EDF, `global` asserts nine quantities, `per_subject` five,
`within_bin` a weighted value plus five bins (n, n_err, AUROC, std(U) each),
`identity` six, `pairs` seven scalars plus seventeen rows of
(name, n, n_fce, rate, L). That is 33 scalars and two element-wise lists —
136 individual values, all compared; a single mismatch fails the block and the
report prints the key, the expected value and the recomputed one.

## Failure modes this gate is meant to catch

1. **Silent cache corruption.** A truncated `.npz` changes the epoch count and
   fails immediately.
2. **Silent protocol drift.** Re-running training with a different seed list
   changes every AUROC; the count-level checks fire first.
3. **Wrong denominator.** The within-bin block exists because the paper's §4.5
   was once computed on an error-only denominator. Any regression to that
   convention moves the weighted AUROC from 0.450 to 0.517 and fails the block.
4. **Sign errors in the identity.** τ < 0.5 versus τ > 0.5 changes the FCE count
   from 786 to 3 931 and fails both `identity` and `pairs`.

## What it cannot catch

* Whether the *protocol* is the right one — only that the number follows from the
  stated protocol. That is what the paper's §3.5 reporting rules are for.
* Whether the HMC block is right when the HMC cache is absent. The reference
  values are shipped, so a reader who obtains the cache can check them; a reader
  who cannot must rely on the published count, which is stated in the paper.
* Anything downstream of the cached predictions: the six proxies of Table 3 and
  the seven rescue paths of §4.6 (see `docs/PROVENANCE.md`).

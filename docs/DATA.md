# Data: what is here, what is not, and why

## Sleep-EDF (Cassette)

Public. PhysioNet, `sleep-cassette`, twenty subjects `SC400`–`SC419`, single
channel Fpz-Cz at 100 Hz, 30 s epochs (3 000 samples), five classes W/N1/N2/N3/REM.
No access agreement is needed; the derived per-epoch arrays are redistributed here
because the source is open and the arrays contain no new personal data.

Twenty subjects × 1 822 epochs after trimming leading and trailing wake:
18 226 epochs, 4 717 errors. Subject codes (`SC4xx`) are the public record names
and are kept so that Table 4 and the SC411 discussion can be checked.

## HMC Sleep Staging

Not redistributable. The dataset was obtained under its provider's terms, which
do not permit passing the recordings or derived per-subject material to third
parties. Consequently:

* `cache/hmc/` is **not** in the public distribution and not in `dist/full`;
* the `hmc` block of the gate is reported as `SKIPPED` and the run exits 3;
* the block **is** recomputable if you hold the cache: drop
  `cache/hmc/main/{meta.json,fold??/run_seed?.npz}` in place and re-run. The
  reference values are in `reference/reference.json`, so the check is the same
  one the authors ran (we verified 11 526 epochs, 3 759 errors, 0 τ violations,
  Δ = 3/15).

Fifteen subjects, 11 526 epochs, labels `W/N1/N2/N3/R` (`R`, not `REM`).

## Privacy

No record in this package contains a name, a date of birth, a recording date, a
hospital identifier or any free-text field. Sleep-EDF subject codes are the
public PhysioNet record identifiers. The HMC cache, which is not distributed,
keeps the provider's anonymous subject codes only.

## What a reviewer can check without any data

Everything in `run_core.py`: 18 226 epochs, 4 717 errors, 786 FCE, acc 0.741,
BA 0.706, A(margin) 0.792, A(U) 0.693, A(sw) 0.759, weighted within-bin
A(U|margin) 0.450, 0 τ violations, 17 pairs, R² 0.724. Those are the numbers in
the abstract and in Tables 2 and 3.

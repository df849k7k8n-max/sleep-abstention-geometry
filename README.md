# Sleep Boundary Geometry

### The label is discrete, the error is not: geometry and spectrum of misclassification in sleep staging

**Xinlu Li** · Institute of Collaborative Innovation, University of Macau

Sleep changes continuously, but sleep staging cuts it into discrete 30-second labels. This repository asks three plain questions:

1. Does model uncertainty identify difficult boundary samples after we control for margin?
2. Are forced and reasonable misclassifications really two kinds of error, or two positions on the same geometric axis?
3. Does that geometric position correspond to an actual physiological transition?

The repository contains the **recomputation package** for the paper. It can reproduce every number quoted in the abstract and Tables 2–4 from cached model outputs using NumPy only—no raw EEG, no GPU, and no retraining are required.

## Navigate by reader

| If you want to… | Go to |
|---|---|
| Understand the project in 30 seconds | [30-second overview](#30-second-overview) |
| Read the conclusions and evidence in two minutes | [Two-minute reading route](#two-minute-reading-route) |
| See what the symbols mean | [Key terms explained](#key-terms-explained) |
| Reproduce the main numerical results | [Quick start](#quick-start-reproduce-the-main-results) |
| Inspect the files and cache | [Repository contents](#what-this-repository-contains) |
| Check the limits of the claim | [Evidence boundaries](#evidence-and-redistribution-limits) |
| Read a Chinese summary | [中文速览](#中文速览) |

## Contents

- [30-second overview](#30-second-overview)
- [Two-minute reading route](#two-minute-reading-route)
- [Key terms explained](#key-terms-explained)
- [Quick start: reproduce the main results](#quick-start-reproduce-the-main-results)
- [Expected output and exit codes](#expected-output-and-exit-codes)
- [What this repository contains](#what-this-repository-contains)
- [What each block recomputes](#what-each-block-recomputes)
- [What this package does not recompute](#what-this-package-does-not-recompute)
- [Cache layout and fold definition](#cache-layout-and-fold-definition)
- [Evidence and redistribution limits](#evidence-and-redistribution-limits)
- [中文速览](#中文速览)
- [License](#license)

## 30-second overview

Discrete sleep stages are useful summaries, but they are not natural discontinuities. Near a transition, one 30-second epoch can contain mixed features from two stages. A model must nevertheless choose one side of the label boundary.

The paper shows that:

- **Uncertainty is not a stable extra difficulty signal.** On the primary Sleep-EDF cohort, ensemble uncertainty `U` reached AUROC 0.693, versus 0.792 for margin. Once margin was controlled, the increment from adding `U` was only +0.004, with a confidence interval spanning zero.
- **The two error categories behave like positions.** Under a shared invertible linear metric, forced classification error is exactly the region `τ < 0.5`. This identity held for 4 717/4 717 errors on Sleep-EDF and showed zero violations on HMC and three keyword-spotting systems.
- **The position can be physiological.** For errors forced from N2 into N1, epochs had lower spindle prominence and a lower aperiodic exponent, and occupied an intermediate position between the N1 and N2 spectral endpoints.
- **A continuous target alone did not solve classification.** Replacing the hard target with an ordinal target reduced accuracy from 0.7297 to 0.6730; only 2/20 subjects improved.

Together, these findings support a bounded interpretation: boundary errors are structured by the geometry created when a discrete label cuts a continuous physiological process. They do not establish a clinically validated sleep-staging or abstention system.

## Two-minute reading route

For an advisor, reviewer, or first-time visitor, read the paper in this order:

> **Research question**  
> Can uncertainty tell us which boundary samples will fail after margin is already known?
>
> **What was tested**  
> Leave-one-subject-out evaluation on Sleep-EDF, replication on the independent HMC cohort, six uncertainty proxies, seven alternative analyses, three keyword-spotting systems, and a physiological audit of N2→N1 and N2→N3 errors.
>
> **What was found**  
> `U` did not provide a stable conditional increment beyond margin. The FCE/RCE distinction reduced to a geometric position on the true-to-predicted centroid axis. For N2→N1, that position corresponded to a measurable spectral transition.
>
> **Why it matters**  
> The result changes the question from “which confidence score should trigger abstention?” to “where does a discrete criterion cut a continuous signal, and which coordinate describes that cut?”
>
> **What remains open**  
> The τ identity requires a shared linear metric. The study is not a prospective clinical evaluation and does not show that an ordinal objective should replace conventional staging.

## Key terms explained

| Term | Plain-language meaning |
|---|---|
| `U` | How much the model disagrees with itself; the primary proxy is the standard deviation of predicted-class probability across five seeds. |
| `margin` | How far the current prediction is from being changed; small margin means close to the decision boundary. |
| `FCE` | Forced classification error: the model predicts the wrong class, but the sample is still closer to the true-class centroid than to the predicted-class centroid. |
| `RCE` | Reasonable classification error: the wrong prediction is also closer to the predicted-class centroid. |
| `τ` | Relative position on the axis joining the true and predicted centroids, from 0 at the true centroid to 1 at the predicted centroid. |

```text
True centroid                         Midpoint                         Predicted centroid
     τ = 0 -------------------------------- τ = 0.5 -------------------------------- τ = 1
                                              ↑
                                     geometric criterion
```

Under the assumptions of the analysis, `τ < 0.5` is exactly FCE and `τ > 0.5` is RCE. The midpoint is the perpendicular bisector of the two class centroids; it is not simply another name for the softmax decision boundary.

## Quick start: reproduce the main results

Requirements:

- Python 3
- NumPy

Run from the repository root:

```bash
python code/run_core.py
```

The check runs from cached per-epoch outputs and normally finishes in about two seconds. To point it at another freeze, use `--cache`; to change the seed subset, use `--seeds`.

## Expected output and exit codes

```text
[sleep_edf] n=18226 errors=4717 FCE=786 acc=0.741 BA=0.706
            A(margin)=0.792  A(U)=0.693  A(sw)=0.759
[within-bin] weighted A(U|margin)=0.450
[identity] FCE<=>tau<0.5 : 0 violations in 4717 errors
[pairs]     17 pairs, R2=0.724 (adj 0.599)
  sleep_edf  MATCH
  hmc        MATCH
[verdict] EXACT_MATCH
```

The exit code is part of the result:

| Exit code | Verdict | Meaning |
|---:|---|---|
| 0 | `EXACT_MATCH` | Every shipped block reproduced within `1e-6`. |
| 3 | `EXPECTED_DEGRADED` | A non-redistributable cache block was skipped, as expected for HMC. |
| 1 | `HARD_FAIL` | At least one numerical result drifted; the report identifies it. |

## What this repository contains

```text
code/repro.py             loader and metrics; NumPy only
code/run_core.py          reproduction gate
code/original/            analysis scripts used for the paper
code/make_checksums.py    regenerates file checksums
code/make_dist.py         builds public/full distribution packages
reference/reference.json  frozen numerical baseline
docs/DATA.md              data licenses and redistribution rules
docs/PROVENANCE.md        which script produced which cached output
docs/REPRO_DESIGN.md      tolerance, verdict states, and known limits
```

Useful direct links:

- [`code/run_core.py`](code/run_core.py) — recomputation gate
- [`reference/reference.json`](reference/reference.json) — frozen values compared by the gate
- [`docs/REPRO_DESIGN.md`](docs/REPRO_DESIGN.md) — what exact reproduction means here
- [`docs/DATA.md`](docs/DATA.md) — what may and may not be redistributed
- [`docs/PROVENANCE.md`](docs/PROVENANCE.md) — provenance of caches and analyses

`code/original/` is included for protocol inspection. Those 71 scripts need PyTorch and the full data tree and are not required for the lightweight gate.

## What each block recomputes

| Block | Paper location | Quantity |
|---|---|---|
| `global` | Section 4.1; Table 2 | Accuracy, balanced accuracy, and error AUROC for margin, `U`, and switching rate |
| `per_subject` | Section 4.1; between-cohort comparison in Table 4 | Per-subject AUROCs, how often `U` beats margin, and median difference |
| `within_bin` | Section 4.1; Table 3 and Supplementary Table S1 | Weighted within-margin-quintile AUROC of `U`, using all samples as the denominator |
| `identity` | Section 4.2.1; Figure 4 | Frame-by-frame check of `FCE ⇔ τ < 0.5` |
| `pairs` | Section 4.2.2; Supplementary Table S14 | Per-pair FCE rates and the weighted two-factor fit (`R² = 0.724`) |

## What this package does not recompute

The seven alternative analyses in Section 4.1 are outside this fast gate because they need additional cached inputs, retraining, or GPU-hours. Examples include the LaBraM probe, perturbation experiments, and temporal-feature analyses. Their scripts remain in `code/original/` and are documented in `docs/PROVENANCE.md`; they are excluded because of scope and cost, not because they are unavailable.

The gate covers the values recomputable from frozen predictions: every number quoted in the abstract and in Tables 2–4.

## Cache layout and fold definition

```text
cache/<dataset>/main/fold??/run_seed?.npz
```

Each file contains, for one held-out fold and seed:

- five-class probabilities for each held-out epoch;
- its 128-dimensional embedding;
- the epoch label and subject code;
- training-set class centroids and inverse covariance.

No raw EEG recording is included or required.

Fold `k` tests on `subjects[k]` and `subjects[k+10]`. Ten interleaved folds cover the 20 primary-cohort subjects, holding each out exactly once.

The primary model is `SmallEEGNet` trained for 30 epochs with batch size 128, learning rate `1e-3`, five seeds, and 20 MC-dropout passes where applicable.

## Evidence and redistribution limits

- The primary cohort is Sleep-EDF (20 subjects; 18 226 epochs; 4 717 errors). HMC is an independent external cohort (15 subjects; 11 526 epochs; 3 759 errors).
- The τ identity is exact for a shared linear metric. Per-class covariance or nonlinear boundaries break it for 3.2%–4.7% of all samples and 21.4%–31.3% of errors; it still holds for the majority of those errors, indicating predominantly local linearity rather than universality.
- The study uses single-channel EEG, lacks EOG/EMG, and has not been tested prospectively in clinical decision-making.
- The code is MIT licensed. HMC recordings and the HMC cache are not redistributed. See [`docs/DATA.md`](docs/DATA.md).

## 中文速览

睡眠是连续变化的，但自动分期把每 30 秒强行分到一个离散阶段。本项目研究的不是“把模型训练得更大”，而是：**当离散标签切开连续生理过程时，错误发生在哪里，为什么不确定度没有提供稳定帮助。**

- 主要结果：`U` 单独识别错误不如 margin；控制 margin 后，`U` 没有稳定增量。一个与 margin 几乎无关的马氏距离指标也只达到 AUROC 0.474。
- 几何结果：FCE 与 `τ < 0.5` 是严格的代数关系；在共享线性度量下，4 717/4 717 个 Sleep-EDF 错误均满足该关系。
- 生理结果：被迫从 N2 错判为 N1 的 epoch 呈现中间频谱，纺锤波显著度降低 0.41 dex，非周期指数降低 1.03，方向在 14/14 名受试者中一致。
- 负结果：仅把分类目标改成连续/序数目标没有改善分类，准确率从 0.7297 降至 0.6730。
- 主要限制：这不是临床验证，且 `τ` 恒等式要求共享线性度量。

如果只想复现主要数字，在仓库根目录运行：

```bash
python code/run_core.py
```

## License

Code is licensed under the MIT License. Data and cached HMC outputs follow the restrictions in [`docs/DATA.md`](docs/DATA.md).

# Frozen CFDBench cavity-flow amendment

Frozen on 2026-07-17, before inspecting any learned-model result.

## Baseline-completion amendment (2026-07-18)

After completion and inspection of the original 42-run matrix, U-Net was added
to each directional protocol to make comparisons with the five-model official
split logically complete. This amendment adds nine runs (three directional
axes times seeds 0, 1, and 2) and changes no data partition, case record,
support endpoint, distance definition, optimizer, training budget, checkpoint
selection rule, or outcome. The addition is a post-hoc baseline completion;
the U-Net directional results were not available when the original matrix or
this amendment was specified. The expanded public-task matrix contains 51
models: 15 official-split runs and 36 directional runs.

## Autoregressive-rollout evaluation amendment (2026-07-18)

After the 51 checkpoints and their one-step results were complete, we specified
a post-hoc 10-step autoregressive evaluation that requires no retraining or
checkpoint selection. At each step, the predicted nondimensional `(u, v)` field
replaces the two dynamic input channels; the mask and five training-standardized
case-parameter channels remain fixed. Targets are read from the original
consecutive 0.1 s frames.

To preserve the frozen sampling and case balance, rollout starts are restricted
to frame indices already recorded in each prepared test JSONL. A common cohort
is used for horizons 1 through 10: a start is eligible only if all 10 targets
occur before the first pair excluded by the frozen steady-state threshold.
Thus, horizon comparisons do not change their start-frame composition. Errors
are averaged over eligible starts within a case and then equally over cases.
Every official and directional checkpoint is evaluated. We report relative L2,
normalized divergence, finite-prediction fraction, and the horizon-10/horizon-1
error-growth ratio. No rollout result is used to alter training, splits,
hyperparameters, checkpoints, or one-step outcomes.

## Property-shift U-Net seed-robustness amendment (2026-07-18)

After observing the three-seed U-Net property-shift dispersion, we specified a
post-hoc robustness extension before training any additional model. The frozen
directional-property split, training tensors, optimizer, 120-epoch maximum,
development-only checkpoint rule, architecture, and all evaluation metrics are
unchanged. Five independent initialization and data-loader seeds (3, 4, 5, 6,
and 7) are added, yielding eight U-Net property-shift runs in total.

The original seeds 0--2 remain the matched three-seed comparison used for the
pre-existing cross-model table. The eight-seed results are reported separately
as a robustness audit using every seed-level error plus mean, SD, median, IQR,
minimum, and maximum; no added seed is used to select a checkpoint or revise a
split. Each additional checkpoint also receives the already specified rollout
evaluation, but the matched three-seed rollout curves remain the main comparison.

The abnormal-seed field diagnostic is deterministic rather than visually
selected: within seed 0, select the test case with the largest case-mean
relative L2 error and then the prepared frame with the largest relative L2
error in that case. Report the target and prediction fields, absolute vector
error, target and prediction norms, absolute RMSE, and relative L2 error. The
same input/target pair is evaluated for all eight U-Net seeds. This diagnostic
is explanatory and does not change any quantitative outcome.

## Purpose

This amendment adds a complex public CFD task and two modern operator baselines
without changing the claims or pass/fail rules of the original controlled study.
CFDBench cavity flow is a 64 x 64, two-component transient velocity benchmark
with separate boundary-condition, physical-property, and geometry subsets.

## Task and leakage controls

- Predict `(u, v)` at the next recorded frame (0.1 s) from the present frame,
  the domain mask, and five broadcast case parameters.
- Divide velocities by the per-case lid speed. Log-transform and standardize
  case parameters using training cases only.
- Split complete cases, never frames. No trajectory contributes to more than one
  partition.
- Stop forming pairs once the mean nondimensional speed change is below 0.001.
  Uniformly retain at most 24 pairs per case so long trajectories cannot dominate.

## Protocol A: official case split

Reproduce the public loader's subset order (`prop`, `bc`, `geo`), seed-0 shuffle,
and rounded 80/10/10 case split. This is called the *official case-split protocol*;
our balanced frame sampling and shared training harness are reported explicitly.

## Protocol B: directional support split

Analyze each subset independently so changes in the fixed background regime do
not confound axes. Coordinates are lid speed for BC, log10 Reynolds number for
properties, and absolute log2 aspect ratio for geometry. The central 20th--80th
percentile interval is the training support; 20% of its cases form development
data and every case outside it is test-only. Test distance is distance to the
nearest endpoint divided by training-support width.

## Models and reporting

The official protocol compares U-Net, FNO, DeepONet, F-FNO, and MgNO for seeds
0, 1, and 2. Following the 2026-07-18 amendment, directional tests compare
U-Net, FNO, F-FNO, and MgNO for all three axes and seeds. Hyperparameters are
fixed in `configs/cfdbench_cavity.json`.
Report seed-level and mean/95% interval relative L2, parameter count, wall time,
and stability. Public-task results are confirmatory external-validity evidence;
they do not replace the original synthetic-system causal controls.

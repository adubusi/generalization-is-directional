# Pilot study protocol

Version: `0.1`  
Status: frozen before model training

## Primary question

Does a reproducible generalization boundary emerge as test conditions move away
from the explicitly excluded training support, and does increasing the diversity
of physical training conditions move that boundary farther than repeated sampling
at the same conditions?

## Confirmatory hypotheses

1. **Axis specificity:** parameter, initial/boundary-condition, and resolution
   generalization produce different model rankings.
2. **Support frontier:** success probability decreases monotonically with
   standardized support distance within each generalization axis.
3. **Diversity effect:** at fixed total sample count, increasing the number of
   distinct physical conditions increases the critical support distance.
4. **Metric separation:** accuracy, physical consistency, and numerical stability
   do not necessarily fail at the same support distance.

## Pilot design

- Systems: 1D viscous Burgers and 2D variable-coefficient Darcy flow.
- Models: U-Net, FNO, and DeepONet.
- Physical-condition counts: 4, 8, and 16.
- Total training examples per run: 96.
- Seeds: 0, 1, and 2.
- Shift levels: 0, 0.25, 0.5, 1.0, and 2.0 standardized units.
- Primary repetition unit: independently generated seed-level training run.

This gives 54 training runs before model-specific ablations. Evaluation points do
not require retraining.

## Required split rule (I4)

Every out-of-support test must name one varied axis, hold the remaining data
generation mechanism fixed, record the closed training interval or set, and
demonstrate that test conditions are excluded from it. Random train/test splits
are not evidence of out-of-support generalization.

## Diversity intervention

For total sample count `N=96`, compare `M` distinct physical conditions with
`R=N/M` instances per condition. The same condition sets and generated instances
must be shared across model families within a seed.

## Outcomes

Primary continuous outcomes:

- relative L2 prediction error;
- normalized governing-equation residual;
- stability or solver-failure indicator.

Secondary outcomes include maximum error, boundary-region error, conserved-
quantity violation, and seed-to-seed dispersion.

For visualization only, success is defined prospectively as all of:

- OOD/ID prediction-error ratio no greater than 2;
- normalized physics residual no greater than 0.1;
- no numerical instability.

Continuous outcomes remain primary; conclusions may not depend only on these
thresholds.

## Critical boundary

For model `m`, axis `k`, and diversity `M`, define

`delta_c = max(delta: P(success | delta, m, k, M) >= 0.8)`.

Uncertainty intervals must be reported for the boundary. A sharp phase transition
will not be claimed unless the transition is stable across seeds and systems;
otherwise the result will be called a generalization regime map.

## Go/no-go criteria for expansion

Proceed to the full study if at least three conditions hold:

1. two or more axes show monotonic, repeatable failure boundaries;
2. increased physical diversity moves at least one boundary consistently;
3. model ranking reverses across at least two axes or outcome types;
4. the direction of a central effect agrees between Burgers and Darcy.

## Guardrails

- Tune models using interpolation validation only, never the OOD evaluation grid.
- Report practical-best and compute-matched comparisons separately.
- Retain all seeds and null or contradictory results.
- Do not combine axis-specific support distances into a universal scalar during
  the pilot.
- The literature corpus motivates the experiment; it is not the experimental
  sample and is not a prevalence estimate.

## Prospective expansion amendment v0.2 (2026-07-17)

This amendment was registered after the two-system pilot and before training on
the new systems. Existing Burgers and Darcy results are not used to tune the new
support intervals or select models.

- Add 2D reaction--Poisson on a square with a rotated elliptical Dirichlet
  obstacle. Its axes are reaction coefficient, obstacle aspect ratio (geometry),
  and resolution.
- Add the periodic 1D wave equation with zero initial velocity. Its axes are wave
  speed, initial-condition spectrum, and resolution.
- Keep `N=96`, `M in {4, 8, 16}`, seeds `{0, 1, 2}`, and support distances
  `{0, 0.25, 0.5, 1, 2}` unchanged.
- Use the same U-Net, FNO, and DeepONet implementations and interpolation-only
  model-selection rule. No OOD point may be used for hyperparameter selection.
- Primary new diagnostic outcomes are the masked reaction--Poisson residual and
  periodic mean-displacement violation for the wave equation.

The expanded confirmatory comparison contains 108 independently trained runs;
the original v0.1 protocol remains an immutable description of the first 54.

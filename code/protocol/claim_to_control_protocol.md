# Claim-to-control protocol specification

Version: `0.1-draft`

## Purpose

The protocol converts a scientific claim about learned physical reasoning into
the minimum falsifiable controls needed to support it. Interventions are treated
as orthogonal axes rather than a fixed sequence of stages.

## Claim families

### C1 — Structural alignment

The model's learned representations, attention, latent variables, kernels, or
operators align with a physical structure, invariant, parameter, or mechanism.

### C2 — Unseen-physics generalization

The model transfers beyond the training support. The exact held-out dimension
must be named: trajectory, parameter value, boundary/initial condition,
resolution/geometry, operator family, or physics family.

### C3 — Embedded-physics benefit

A physical prior, equation, simulator, invariant, or symbolic component improves
accuracy, robustness, calibration, sample efficiency, or interpretability.

### C4 — Physical discovery

The model recovers a previously hidden law, mechanism, parameter, invariant, or
scientifically meaningful relation rather than merely reproducing a supplied
formula.

## Intervention axes

### I1 — Content or relational randomization

Break the relevant temporal, spatial, pairing, or relational structure while
preserving marginal distributions as closely as possible. This tests whether the
model uses the claimed information rather than order-invariant summaries or
unrelated cues.

### I2 — Learned-structure randomization

Freeze a claimed component at random initialization, reinitialize it, or replace
its learned values with a distribution-matched randomized counterpart while
holding the remainder of the architecture fixed. This tests whether the learned
values of the component matter.

### I3 — Architecture-matched substitution

Replace the physical component with a non-physical alternative matched for
shape, capacity, optimization budget, inputs, and outputs. This tests whether the
specific physical structure contributes beyond generic capacity.

### I4 — Explicit support-exclusion test

Construct a split that excludes the claimed dimension of generalization from
training. The held-out axis and support boundary must be reported explicitly.
Random train/test splits are not sufficient evidence for unseen physics.

### I5 — Tautology and self-consistency audit

Determine whether the reported physical consistency follows mechanically from a
hard-coded equation or evaluation definition. Where possible, compare with a
model lacking the hard-coded relation and measure both task performance and
consistency.

## Minimum claim-to-control mapping

| Claim | Minimum evidence | Strong evidence |
|---|---|---|
| C1 structural alignment | I1 or I2 plus predictive relevance | I1 + I2 + causal intervention |
| C2 unseen-physics generalization | I4 with explicit support boundary | Multiple I4 axes plus matched interpolation baseline |
| C3 embedded-physics benefit | I3 | Multi-seed I3 across data regimes or domains |
| C4 physical discovery | I1 + I2 + I4 + I5 | Independent-system replication and external validation |

## Evidence status labels

- `supported`: all minimum controls are present and results favor the claim.
- `partially_supported`: some relevant evidence exists, but a minimum control is
  missing or underpowered.
- `unsupported`: a matched control contradicts the claim.
- `not_testable`: artifacts or claim specificity are insufficient for assessment.
- `not_applicable`: the paper does not make the coded claim.

## Reporting requirements

Every executable result must record:

- exact claim text and location;
- intervention ID and falsified alternative explanation;
- dataset and split construction;
- architecture- and compute-matching details;
- number of seeds and seed values;
- raw per-seed metric values;
- confidence interval and effect size;
- code revision, environment, command, and output checksum;
- negative, null, and heterogeneous results without selective omission.

## Provisional decisions to resolve

1. Whether C1 requires both I1 and I2 for a `supported` label or whether either is
   sufficient when paired with a causal patching/ablation result.
2. Whether paper-level scores should remain ordinal `0–2` values or be replaced
   entirely by claim-level evidence statuses.
3. Whether the literature corpus is framed as a purposeful demonstration corpus
   or expanded through a systematic search before submission.

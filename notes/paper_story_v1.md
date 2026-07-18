# Paper story v1 — Directional generalization frontiers

## Working title

**Generalization Is Directional: Support Coverage and Representation Govern
Neural-Operator Extrapolation**

## Central result

Neural operators do not possess a scalar or architecture-only generalization
capacity. Their failure frontier depends jointly on physical system, shift axis,
representation, and which support coordinates training actually covers.

## Evidence chain

1. Four systems and three shift axes per system produce repeated architecture
   ranking reversals and sharply different degradation curves.
2. FNO transfers almost perfectly across Wave and Burgers resolution changes,
   yet fails catastrophically under Wave speed and spectrum shifts.
3. Controlled axis-aligned interventions show large benefits when training
   covers the missing parameter coordinate: Wave speed and Poisson reaction.
4. Merely assigning diversity to the same semantic axis is insufficient when
   the actual missing support is different, as with unseen Fourier modes.
5. Increasing in-support condition count from 4 to 16 at fixed sample budget
   does not systematically move the far-OOD frontier.
6. The Wave transfer-function probe identifies both phase-response error and a
   spectral boundary, while rejecting a universal single-variable collapse.
7. A frozen support-width intervention causally closes the argument: wider speed
   support improves both architectures, while wider frequency support improves
   FNO by 4.23-fold at the far endpoint but leaves U-Net unchanged. Coverage is
   necessary, and architecture-specific representation determines whether it is
   usable.

## Claim language

Use "generalization regime map" and "directional frontier." Do not claim a
universal phase transition. State that support-distance curves are empirical
coordinates, not universal scalars. Treat diversity-count invariance as a
retained null result.

## Main figures

1. Four-system axis-specificity map.
2. Axis-aligned versus crossed training intervention.
3. Wave transfer-function and spectral-support mechanism probe.
4. Diversity-count null result.

DeepONet belongs in the appendix because its interpolation underfit makes its
relative OOD ratios difficult to interpret. Accuracy and physical residual
frontiers should be shown separately rather than compressed into one score.

# Complete expansion results — 2026-07-17

The preregistered Poisson-geometry and wave expansion is complete for all three
models, diversity levels `M={4,8,16}`, seeds `{0,1,2}`, three shift axes, and five
support distances. All 54 training runs used an RTX 3050 Laptop GPU through
PyTorch 2.5.1+cu121. All 810 seed-level evaluation rows were numerically stable.

## M=8 headline results (mean across three training seeds)

| System | Axis | Model | ID L2 | delta=2 L2 | Error ratio |
|---|---|---:|---:|---:|---:|
| Poisson geometry | parameter | U-Net | 0.0977 | 0.4996 | 5.22 |
| Poisson geometry | parameter | FNO | 0.0809 | 0.1440 | 1.80 |
| Poisson geometry | geometry | U-Net | 0.0960 | 0.1210 | 1.38 |
| Poisson geometry | geometry | FNO | 0.0853 | 0.1363 | 1.60 |
| Poisson geometry | resolution | U-Net | 0.0977 | 0.7278 | 8.93 |
| Poisson geometry | resolution | FNO | 0.0809 | 0.1416 | 1.75 |
| Wave | parameter | U-Net | 0.1554 | 2.1424 | 13.92 |
| Wave | parameter | FNO | 0.0269 | 2.2243 | 84.67 |
| Wave | initial condition | U-Net | 0.1554 | 0.7726 | 4.99 |
| Wave | initial condition | FNO | 0.0269 | 0.6991 | 26.25 |
| Wave | resolution | U-Net | 0.1554 | 0.4829 | 3.12 |
| Wave | resolution | FNO | 0.0269 | 0.0270 | 1.003 |

## Interpretation

The expansion strongly reinforces axis specificity. FNO is nearly invariant to
wave-grid refinement while catastrophically degrading under wave-speed and
initial-spectrum shifts. On Poisson geometry, FNO transfers better across
reaction and resolution shifts, while neither architecture has a large geometry
failure at the tested aspect-ratio distances. Diversity does not visibly repair
the largest wave failures.

DeepONet is retained as required but is underfit at interpolation under the
compute-matched profile. Its sometimes-flat OOD ratio is therefore not evidence
of superior absolute generalization. Main four-system plots use U-Net and FNO;
the complete expansion appendix includes DeepONet.

The current four-system figure combines the previously retained practical-best
Darcy profiles with 100-epoch compute-matched profiles for Burgers, Poisson, and
Wave. Within-system shift curves are valid, but absolute error levels should not
be interpreted as a compute-matched cross-system benchmark.

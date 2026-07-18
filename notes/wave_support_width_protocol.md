# Wave support-width intervention protocol

Status: frozen before training on 2026-07-17.

At fixed `N=96`, `M=8`, models, optimizer budget, and three random seeds, vary
either the width of wave-speed training support or the maximum represented
Fourier mode. Evaluate every retained model on the same absolute speed and
spectral-cutoff grids. The primary outcome is absolute mean relative L2; error
ratios normalized separately within each support are secondary because they can
confound improved interpolation accuracy with extrapolation degradation.

The prediction is directional: wider speed support should reduce error on the
common speed grid, while larger maximum training mode should reduce error on the
common frequency-support grid. A null result is retained. FNO uses 20 spectral
modes in every run so the largest training cutoff (18) is not precluded by the
architecture setting. Hyperparameters are fixed before these OOD results.

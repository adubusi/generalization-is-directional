# Four-system expansion log — 2026-07-17

## Added systems

- `poisson_geometry_2d`: reaction--Poisson equation on a square with a rotated
  elliptical zero-Dirichlet obstacle. Geometry support is defined by aspect ratio
  `[0.75, 1.25]`; area is approximately held fixed through reciprocal semi-axis
  scaling. Inputs are source, active mask, clipped level set, and reaction field.
- `wave_1d`: exact periodic spectral propagation with zero initial velocity.
  Inputs are initial displacement and wave-speed field.

## Verification

- 19 deterministic tests pass after expansion.
- Reference truth diagnostics on the retained smoke data are about `2.6e-4` to
  `2.8e-4` for Poisson residual and below `1.1e-8` for wave mean drift.
- Checksummed train and OOD smoke datasets were generated for both systems.
- Two-epoch U-Net runs completed solely as end-to-end software checks. Their
  errors are not scientific results and must not be included in paper figures.
- The manifest now declares 108 training runs and 1,620 evaluations.

## Figure typography

`scripts/build_core_figure.py` uses Times New Roman, STIX mathematical glyphs,
and TrueType font embedding. Matplotlib resolves Times New Roman to
`C:\\Windows\\Fonts\\times.ttf` on the current machine.

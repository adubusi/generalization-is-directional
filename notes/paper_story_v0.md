# Paper story v0

## Working title

**Generalization regimes of neural operators are axis- and system-specific**

## Central claim supported by the current pilot

Generalization cannot be represented by one model score. A model's transfer
boundary depends jointly on the held-out physical axis, architecture, physical
system, and representation. Diversity along one training axis does not generally
move boundaries along another axis.

## Result sequence

1. **Define explicit support distance.** Parameter, initial/boundary-condition,
   and resolution shifts are constructed by I4 support exclusion and evaluated
   on paired physical instances.
2. **Show axis specificity within Burgers.** FNO remains stable from resolution
   64 to 256, yet fails under initial-condition spectral shift. U-Net degrades on
   both axes. Therefore resolution transfer is not evidence of general physical
   transfer.
3. **Show system specificity.** The same FNO implementation that transfers across
   Burgers resolutions degrades strongly across Darcy resolutions. Therefore
   discretization transfer is not an architecture-only property.
4. **Show diversity saturation and mismatch.** Increasing viscosity or
   permeability-contrast diversity produces limited gains after 4--8 conditions
   and does not repair IC, boundary, or resolution shifts.
5. **Separate performance boundaries.** Absolute error, relative-to-ID
   degradation, and governing-equation diagnostics can rank models differently.
   An underfit model can appear relatively robust because its ID baseline is poor.

## Current numerical anchors at M=8

All values below are means across three training seeds at support distance 0 and 2.

| System / axis | U-Net | FNO |
|---|---|---|
| Burgers parameter | 0.057 -> 0.085 | 0.013 -> 0.056 |
| Burgers initial condition | 0.058 -> 0.470 | 0.013 -> 0.323 |
| Burgers resolution | 0.058 -> 0.198 | 0.013 -> 0.013 |
| Darcy parameter | 0.053 -> 0.709 | 0.042 -> 0.930 |
| Darcy boundary condition | 0.059 -> 0.393 | 0.045 -> 0.230 |
| Darcy resolution | 0.053 -> 1.014 | 0.042 -> 0.363 |

## What is not yet supported

- A universal phase transition or universal support-distance metric.
- Field-wide prevalence claims from the purposeful 47-paper corpus.
- Superiority of one architecture across physical systems.
- A general theorem that parameter diversity never helps another axis.
- Nature Communications-level breadth: additional systems, stronger baselines,
  and a higher-fidelity application are still required.

## Next evidence needed

1. Add at least two further systems with distinct equation type and geometry.
2. Add a geometry-aware neural operator and a physics-informed model.
3. Increase evaluation instances near empirically observed boundaries.
4. Fit a hierarchical boundary model with system and seed effects.
5. Add matched-compute and practical-best results as separate panels.
6. Validate one central boundary in a high-fidelity engineering dataset.


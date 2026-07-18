# Directional diversity and wave mechanism results — 2026-07-17

## Design

At fixed `N=96`, two axis-aligned training families were generated per system.
Wave varies either speed or spectral decay while fixing the other at its support
midpoint. Poisson varies either reaction coefficient or ellipse aspect ratio
while fixing the other at midpoint. Each family uses `M={4,8,16}`, three seeds,
and U-Net/FNO. Controlled OOD sets vary only the named evaluation axis.

## Main findings

Training-axis alignment strongly improves parameter extrapolation. At `M=8` and
`delta=2`, speed-directed Wave training reduces error relative to spectrum-only
training from 3.74 to 1.65 for U-Net and 3.71 to 1.55 for FNO. Reaction-directed
Poisson training reduces error relative to geometry-only training from 2.59 to
0.38 for U-Net and from 0.219 to 0.113 for FNO.

The same statement does not hold mechanically for every named axis. Varying
spectral decay within support does not repair the Wave initial-condition shift,
because that intervention introduces Fourier modes beyond the training maximum.
Geometry-aligned training gives only modest gains on the tested aspect-ratio
shift. Thus axis labels are too coarse: coverage of the missing coordinate or
mode support matters, not merely diversity assigned the same semantic label.

Increasing the number of distinct in-support conditions from 4 to 16 does not
systematically reduce maximum-shift error. This is a retained null result and
falsifies the original strong diversity-count hypothesis under fixed sample
budget. The paper should distinguish support coverage from support point count.

## Wave mechanism probe

The exact modal gain is `cos(c k T)`. A 9,504-point probe shows a spectral
boundary beyond training mode 6 and failure of learned gains to track the
oscillatory transfer function outside learned phase support. However, the pooled
log-error correlation with the single phase-distance variable is modest (0.17
for U-Net, 0.27 for FNO), so a universal one-coordinate phase collapse is not
supported. Phase distance, modal training weight, and frequency support are all
needed to organize the failure.

## Revised central claim

Generalization frontiers are directional and representation-dependent. They
expand when training covers the physically relevant missing coordinate, but do
not expand reliably by adding more points inside an already covered interval.

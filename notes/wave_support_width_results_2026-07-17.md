# Wave support-width results — 2026-07-17

## Completion

All 42 models in the frozen intervention completed on CUDA. The experiment uses
three speed supports, four maximum training modes, two architectures, and three
seeds at fixed `N=96`, `M=8`, and training budget.

## Speed-support effect

At test speed `c=0.4`, widening support from `[0.9,1.1]` to `[0.6,1.4]` reduces
U-Net error from 0.553 to 0.319 (1.74-fold) and FNO error from 0.643 to 0.301
(2.14-fold). At `c=2.0`, the corresponding improvements are 2.990 to 2.135 for
U-Net (1.40-fold) and 2.846 to 1.827 for FNO (1.56-fold). The wide and baseline
supports are not strictly ordered at every far endpoint, so the result is a
frontier shift rather than a universal monotone error reduction.

## Frequency-support effect

At `K_test=24`, increasing FNO training support from `K_train=6` to 18 reduces
error from 0.0653 to 0.0154, a 4.23-fold improvement. U-Net errors remain around
0.273--0.278 for all four training cutoffs. Thus additional support is useful
only when the architecture can represent and learn from it.

## Consequence for the paper

The diversity-count null result and this support-width intervention jointly show
that point count inside fixed support is not the operative variable. Support
coverage is necessary, but not sufficient: architecture-specific representation
determines whether additional physical or spectral support moves the frontier.

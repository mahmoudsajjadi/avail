# AVAIL Card: Z_meas (synthetic)

- **Dataset:** synthetic cohort
- **Task:** label 1 vs 0
- **Windows / participants:** 192 / 8
- **Created:** 2026-11-30

## Incremental and reference-sensitive lift (held-out log loss, nats)

| Quantity | Mean | SE | 95% t-CI | 95% BCa CI | n |
|---|---:|---:|---|---|---:|
| Delta_w (lift over wrist baseline) | +0.0923 | 0.0435 | [-0.0106, +0.1951] | [+0.0089, +0.1628] | 8 |
| Delta_r (lift over reference baseline) | -0.0028 | 0.0118 | [-0.0308, +0.0252] | [-0.0305, +0.0154] | 8 |
| M = Delta_w - Delta_r (reference-sensitive lift) | +0.0951 | 0.0340 | [+0.0147, +0.1754] | [+0.0294, +0.1504] | 8 |

Reference-sensitive share of the wrist lift (M / Delta_w): 103.0%

Pooled out-of-fold AUROC: w = 0.544, wz = 0.736, r = 0.746, rz = 0.744
(w = wrist baseline, wz = wrist baseline + representation, r = reference baseline, rz = reference + representation)

## Validation coverage for 'psychological stress'

Requirements met by no cohort in the atlas: none

## Reading

- Lift over the wrist baseline is not distinguishable from 0 at the 95% level.
- Lift over the reference-device baseline is not distinguishable from 0 at the 95% level.
- Part of the wrist lift is reference-sensitive (M CI excludes 0): it is consistent with improved measurement of cardiac physiology rather than additional outcome information.
- Labels are experimental conditions; they are not confirmed psychological states.

_Uncertainty is participant-level: mean of per-participant held-out log-loss differences, standard error across participants, 95% paired t interval, and 95% BCa bootstrap interval resampling participants._

"""Sensitivity bounds and paired model ranking diagnostics."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ReferenceErrorBounds:
    """Bounded nonnegative lift under prespecified error allowances."""

    point: float
    lower: float
    upper: float
    min_meaningful: float

    @property
    def empty(self) -> bool:
        """Whether the bounds contradict a nonnegative target."""
        return self.upper < self.lower

    @property
    def supports_meaningful_lift(self) -> bool:
        return not self.empty and self.lower > self.min_meaningful

    @property
    def rules_out_meaningful_lift(self) -> bool:
        return not self.empty and self.upper <= self.min_meaningful


def reference_error_bounds(
    delta_r: float, ci_low: float, ci_high: float, eps_ref: float,
    kappa_learn: float = 0.0, min_meaningful: float = 0.0,
) -> ReferenceErrorBounds:
    """Expand the reference interval by prespecified error and learning bounds.

    The allowances and minimum meaningful lift use the same loss units as
    delta_r. The target is nonnegative. A negative expanded upper endpoint
    gives an empty identified set and signals incompatible assumptions.
    """
    if not all(math.isfinite(x) for x in (delta_r, ci_low, ci_high, eps_ref, kappa_learn, min_meaningful)):
        raise ValueError("reference estimate, interval, and allowances must be finite")
    if ci_low > ci_high:
        raise ValueError("ci_low must not exceed ci_high")
    if min(eps_ref, kappa_learn, min_meaningful) < 0:
        raise ValueError("reference allowances and min_meaningful must be non-negative")
    margin = eps_ref + kappa_learn
    return ReferenceErrorBounds(delta_r, max(0.0, ci_low - margin), ci_high + margin, min_meaningful)


@dataclass(frozen=True)
class RankingReversal:
    """Point reversal and optional evidence from paired gap intervals."""

    operational_gap: float
    reference_gap: float
    reversal: bool
    supported: bool | None


def ranking_reversal_check(
    lift_a_op: float, lift_b_op: float, lift_a_ref: float, lift_b_ref: float, *,
    operational_ci: tuple[float, float] | None = None,
    reference_ci: tuple[float, float] | None = None,
) -> RankingReversal:
    """Compare A-minus-B lift gaps across operational and reference baselines.

    Intervals, if supplied, must describe paired A-minus-B differences on the
    same evaluation units. The supported flag requires both intervals to
    resolve the directions of their respective point estimates.
    """
    if not all(math.isfinite(x) for x in (lift_a_op, lift_b_op, lift_a_ref, lift_b_ref)):
        raise ValueError("lifts must be finite")
    op, ref = lift_a_op - lift_b_op, lift_a_ref - lift_b_ref
    reversal = (op > 0 > ref) or (ref > 0 > op)
    if (operational_ci is None) != (reference_ci is None):
        raise ValueError("supply both paired gap intervals or neither")
    if operational_ci is None or reference_ci is None:
        return RankingReversal(op, ref, reversal, None)
    for lo, hi in (operational_ci, reference_ci):
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError("paired gap intervals must have finite ordered endpoints")
    supported = reversal and (
        (op > 0 and operational_ci[0] > 0 and reference_ci[1] < 0) or
        (op < 0 and operational_ci[1] < 0 and reference_ci[0] > 0)
    )
    return RankingReversal(op, ref, reversal, supported)

"""Assumption-sensitive tools for continuous outcomes and ordered baselines."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Mapping

import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator

from .audit import AuditResult, Loss, Task, audit
from .interpretation import ReferenceErrorBounds, ranking_reversal_check
from .uncertainty import summarize


@dataclass(frozen=True)
class TippingPoint:
    """Strict reference-error threshold for ruling out lift at or below delta."""

    epsilon_tip: float
    status: str
    interpretation: str


def tipping_point_analysis(ci_low: float, kappa_learn: float, min_meaningful: float) -> TippingPoint:
    """Return the signed allowance at which the lower endpoint reaches the meaningful effect."""
    if not all(math.isfinite(x) for x in (ci_low, kappa_learn, min_meaningful)):
        raise ValueError("ci_low and the allowances must be finite")
    if min(kappa_learn, min_meaningful) < 0:
        raise ValueError("kappa_learn and min_meaningful must be non-negative")
    threshold = ci_low - kappa_learn - min_meaningful
    if threshold > 0:
        return TippingPoint(threshold, "positive_tolerance",
                            "Reference error strictly below this threshold preserves meaningful lift.")
    if threshold == 0:
        return TippingPoint(threshold, "at_boundary", "Zero reference error reaches the meaningful-effect boundary.")
    return TippingPoint(threshold, "unsupported_at_zero", "Meaningful lift is unresolved even at zero reference error.")


def continuous_information_bounds(
    delta_r: float, ci_low: float, ci_high: float, bound_a: float, bound_b: float,
    kappa_learn: float = 0.0,
) -> ReferenceErrorBounds:
    """Apply asymmetric residual-information and learning-error allowances.

    All inputs share information units. The calculation needs no discrete
    entropy. The assumed bounds on residual information apply separately.
    An upper endpoint below zero makes the identified set empty.
    """
    if not all(math.isfinite(x) for x in (delta_r, ci_low, ci_high, bound_a, bound_b, kappa_learn)):
        raise ValueError("estimate, interval and allowances must be finite")
    if ci_low > ci_high:
        raise ValueError("ci_low must not exceed ci_high")
    if min(bound_a, bound_b, kappa_learn) < 0:
        raise ValueError("information and learning allowances must be non-negative")
    return ReferenceErrorBounds(delta_r, max(0.0, ci_low - bound_a - kappa_learn),
                                ci_high + bound_b + kappa_learn, 0.0)


@dataclass(frozen=True)
class ReferenceQualityLadder:
    """Per-rung lift and model comparisons on identical evaluation units."""

    lifts: pd.DataFrame
    ranking_checks: pd.DataFrame
    audits: dict[tuple[str, str], AuditResult]


def reference_quality_ladder(
    outcomes: ArrayLike, baselines_dict: Mapping[str, ArrayLike], representation: ArrayLike,
    groups: ArrayLike | None = None, *, comparators: Mapping[str, ArrayLike] | None = None,
    representation_name: str = "Candidate", covariates: ArrayLike | None = None,
    task: Task = "classification", loss: Loss | None = None, estimator: BaseEstimator | None = None,
    seed: int = 42, n_boot: int = 2000,
) -> ReferenceQualityLadder:
    """Evaluate lift along a caller-ordered measurement ladder.

    Rung order follows mapping insertion order and expresses external quality
    assumptions. Use the same rows, groups and frozen features at every rung.
    With comparators, compute paired model gaps for all rung pairs, with
    separate flags for point reversals and interval support. Intervals are
    pointwise.
    """
    rungs = list(baselines_dict)
    if len(rungs) < 2 or any(not isinstance(k, str) or not k.strip() for k in rungs):
        raise ValueError("baselines_dict must contain at least two named rungs")
    extras = dict(comparators or {})
    if not isinstance(representation_name, str) or not representation_name.strip() or representation_name in extras:
        raise ValueError("representation_name must be nonempty and distinct from comparator names")
    if any(not isinstance(k, str) or not k.strip() for k in extras):
        raise ValueError("comparators must have nonempty names")
    models = {representation_name: representation, **extras}
    audits, rows = {}, []
    for order, (rung, baseline) in enumerate(baselines_dict.items(), 1):
        for name, x in models.items():
            result = audit(outcomes, x, baseline, covariates=covariates, groups=groups,
                           task=task, loss=loss, estimator=estimator, seed=seed, n_boot=n_boot)
            audits[rung, name] = result
            rows.append({"order": order, "rung": rung, "model": name, "loss": result.loss,
                         **result.delta_o.as_dict("lift_")})
    checks = []
    for a, b in combinations(models, 2):
        gaps = {rung: summarize((audits[rung, a].per_unit.delta_o - audits[rung, b].per_unit.delta_o).to_numpy(),
                                seed=seed, n_boot=n_boot) for rung in rungs}
        for first, second in combinations(rungs, 2):
            g1, g2 = gaps[first], gaps[second]
            diagnostic = ranking_reversal_check(
                g1.mean, 0.0, g2.mean, 0.0, operational_ci=(g1.t_lo, g1.t_hi), reference_ci=(g2.t_lo, g2.t_hi))
            checks.append({"rung_first": first, "rung_second": second, "model_a": a, "model_b": b,
                           "gap_first": g1.mean, "gap_second": g2.mean,
                           "first_t_lo": g1.t_lo, "first_t_hi": g1.t_hi,
                           "second_t_lo": g2.t_lo, "second_t_hi": g2.t_hi, "reversal": diagnostic.reversal,
                           "supported": diagnostic.supported})
    return ReferenceQualityLadder(pd.DataFrame(rows), pd.DataFrame.from_records(checks, columns=[
        "rung_first", "rung_second", "model_a", "model_b", "gap_first", "gap_second",
        "first_t_lo", "first_t_hi", "second_t_lo", "second_t_hi", "reversal", "supported"]), audits)

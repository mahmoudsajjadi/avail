"""Tests for V5 partial identification, model ranking, and equivalence."""

from dataclasses import replace

import pytest

from avail_physio import from_predictions, plain_verdict, ranking_reversal_check, reference_error_bounds


def test_reference_bounds_and_meaningfulness():
    bounds = reference_error_bounds(0.20, 0.15, 0.25, 0.02, 0.03, 0.08)
    assert bounds.lower == pytest.approx(0.10)
    assert bounds.upper == pytest.approx(0.30)
    assert bounds.supports_meaningful_lift and not bounds.rules_out_meaningful_lift


def test_nonnegative_reference_and_empty_identified_set():
    assert reference_error_bounds(0.01, -0.03, 0.02, 0.01, min_meaningful=0.05).rules_out_meaningful_lift
    bounds = reference_error_bounds(-0.15, -0.20, -0.10, 0.01)
    assert bounds.lower == 0 and bounds.upper < 0 and bounds.empty


@pytest.mark.parametrize("args", [(0.1, 0.2, 0.1, 0.01), (0.1, 0.0, 0.2, -0.01), (float("nan"), 0.0, 0.2, 0.01)])
def test_reference_bounds_validation(args):
    with pytest.raises(ValueError):
        reference_error_bounds(*args)


def test_reversal_and_paired_support():
    point = ranking_reversal_check(0.3, 0.1, 0.05, 0.2)
    assert point.reversal and point.supported is None
    supported = ranking_reversal_check(0.3, 0.1, 0.05, 0.2,
                                      operational_ci=(0.1, 0.3), reference_ci=(-0.25, -0.05))
    assert supported.supported
    unresolved = ranking_reversal_check(0.3, 0.1, 0.05, 0.2,
                                       operational_ci=(-0.1, 0.3), reference_ci=(-0.25, -0.05))
    assert unresolved.reversal and not unresolved.supported
    assert not ranking_reversal_check(0.1, 0.1, 0.05, 0.2).reversal


def test_ranking_requires_both_intervals():
    with pytest.raises(ValueError, match="both"):
        ranking_reversal_check(0.3, 0.1, 0.05, 0.2, operational_ci=(0.1, 0.3))


def test_prespecified_equivalence_requires_entire_interval():
    fit = from_predictions([0, 1, 0, 1], ["a", "a", "b", "b"], [0.5]*4, [0.5]*4, n_boot=30)
    assert plain_verdict(fit, min_meaningful=0.02).headline == "Practically equivalent"
    imprecise = replace(fit, delta_w=replace(fit.delta_w, t_lo=-0.03, t_hi=0.02))
    assert plain_verdict(imprecise, min_meaningful=0.02).headline == "Inconclusive"
    with pytest.raises(ValueError, match="min_meaningful"):
        plain_verdict(fit, min_meaningful=-0.01)

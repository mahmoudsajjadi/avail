"""Check V6 theory tools and an analytically predictable ranking reversal."""

import numpy as np
import pytest

from avail_physio import continuous_information_bounds, reference_quality_ladder, tipping_point_analysis


@pytest.mark.parametrize("low, expected, status", [
    (0.75, 0.25, "positive_tolerance"),
    (0.5, 0, "at_boundary"),
    (0.25, -0.25, "unsupported_at_zero"),
])
def test_tipping_point(low, expected, status):
    result = tipping_point_analysis(low, 0.25, 0.25)
    assert result.epsilon_tip == pytest.approx(expected)
    assert result.status == status
    assert result.interpretation


@pytest.mark.parametrize("parameters", [(0.2, -0.1, 0), (0.2, 0, -0.1), (float("nan"), 0, 0)])
def test_tipping_validation(parameters):
    with pytest.raises(ValueError):
        tipping_point_analysis(*parameters)


def test_asymmetric_continuous_bounds():
    result = continuous_information_bounds(.6, .4, .8, .1, .3, .05)
    assert result.lower == pytest.approx(.25)
    assert result.upper == pytest.approx(1.15)
    assert result.supports_meaningful_lift


def test_clipped_and_empty_continuous_bounds():
    assert continuous_information_bounds(.02, -.02, .07, .02, .01).lower == 0
    assert continuous_information_bounds(-.2, -.3, -.1, .01, .01).empty
    with pytest.raises(ValueError):
        continuous_information_bounds(.5, .6, .4, .02, .01)
    with pytest.raises(ValueError):
        continuous_information_bounds(.5, .4, .6, .02, -.01)


def test_ladder_detects_paired_ranking_reversal():
    rng = np.random.default_rng(12)
    p, u, weak = rng.normal(size=(3, 360))
    groups = np.repeat(np.arange(20), 18)
    ladder = reference_quality_ladder(
        2*p+u, {"Weak": weak, "Accurate": p}, p, groups, comparators={"Other": u},
        task="regression", estimator=None, n_boot=80,
    )
    assert ladder.lifts.rung.to_list() == ["Weak", "Weak", "Accurate", "Accurate"]
    assert ladder.lifts.lift_n.eq(20).all()
    row = ladder.ranking_checks.iloc[0]
    assert row.gap_first > 0 > row.gap_second
    assert row.reversal and row.supported
    assert ladder.audits["Weak", "Candidate"].per_unit.index.equals(
        ladder.audits["Accurate", "Other"].per_unit.index)


def test_single_candidate_has_no_undefined_ranking_claims():
    x = np.arange(30)
    ladder = reference_quality_ladder(x, {"Noisy": x%3, "Direct": x}, x,
                                      task="regression", n_boot=40)
    assert ladder.ranking_checks.empty
    assert len(ladder.lifts) == 2
    with pytest.raises(ValueError, match="two"):
        reference_quality_ladder(x, {"one": x}, x, task="regression")
    with pytest.raises(ValueError, match="distinct"):
        reference_quality_ladder(x, {"one": x, "two": x}, x, comparators={"Candidate": x},
                                 task="regression")

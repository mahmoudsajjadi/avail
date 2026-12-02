"""Regression coverage for conservative interpretation of lift results."""

from dataclasses import replace
import math

import pytest

from avail_physio import AVAILCard, from_predictions, plain_verdict


def example():
    return from_predictions(
        [0, 1] * 4, ["A", "A", "B", "B", "C", "C", "D", "D"],
        [0.5] * 8, [0.1, 0.9] * 4, reference=[0.5] * 8,
        reference_plus_model=[0.1, 0.9] * 4, n_boot=30,
    )


@pytest.mark.parametrize("flag", ["shortcut_passed", "design_passed"])
def test_failed_design_takes_precedence_over_positive_lift(flag):
    result = example()
    assert plain_verdict(result).level == "success"
    assert plain_verdict(result, **{flag: False}).headline == "Specificity not established"


def test_wide_interval_takes_precedence_and_guards_ratio():
    result = example()
    wide = replace(result.delta_w, mean=0.05, t_lo=-0.3, t_hi=0.4)
    result = replace(result, delta_w=wide)
    assert plain_verdict(result).headline == "Inconclusive"
    assert math.isnan(result.reference_share)


def test_small_positive_denominator_is_guarded():
    result = example()
    tiny = replace(result.delta_w, mean=1e-5, t_lo=1e-6, t_hi=2e-5)
    assert math.isnan(replace(result, delta_w=tiny).reference_share)


def test_prediction_provenance_warning_is_visible_in_card(caplog):
    result = example()
    notice = result.meta["prediction_warning"]
    assert "assumed participant-disjoint" in notice
    assert notice in caplog.messages
    assert notice in AVAILCard("Probe", "Toy", "Binary", result).to_markdown()

"""Synthetic calibration, leakage and export tests for avail-physio v0.1."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from avail_physio import AVAILCard, coverage, incremental_lift, load_atlas, specificity, summarize
from avail_physio.lift import loso_predict
from avail_physio.simulate import simulate_scenario


def _cohort(scenario: str, n_subj: int = 20, n_per: int = 40, seed: int = 0):
    """Wrist baseline = physiology + large noise; reference = physiology + small noise."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_subj), n_per)
    n = len(g)
    phys = rng.normal(0, 0.5, n_subj)[g] + rng.normal(0, 1, n)
    extra = rng.normal(0, 1, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(1.3 * phys + 1.1 * extra))))
    Bw = (phys + rng.normal(0, 1.5, n))[:, None]
    Br = (phys + rng.normal(0, 0.1, n))[:, None]
    Z = rng.normal(0, 1, (n, 6))
    if scenario == "measurement":
        Z[:, 0] = phys + rng.normal(0, 0.25, n)
    elif scenario == "outcome":
        Z[:, 0] = extra + rng.normal(0, 0.35, n)
    return y, Z, Bw, Br, g


# 1. Uncertainty summaries --------------------------------------------------
def test_summarize_matches_t_formula_and_is_seeded():
    x = np.array([0.1, 0.3, -0.05, 0.2, 0.15, 0.25, 0.0, 0.12])
    s = summarize(x, seed=1)
    from scipy import stats
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    assert s.mean == pytest.approx(x.mean())
    assert s.t_lo == pytest.approx(x.mean() - half)
    assert s.t_hi == pytest.approx(x.mean() + half)
    assert s.bca_lo < s.mean < s.bca_hi
    assert summarize(x, seed=1) == s


# 2. Measurement-only representation: lift over wrist, none over reference, M > 0
def test_measurement_only_lift_is_reference_sensitive():
    res = incremental_lift(*_cohort("measurement"), n_boot=2000)
    assert res.delta_w.t_lo > 0
    assert abs(res.delta_r.mean) < 0.02
    assert res.M.t_lo > 0
    assert res.reference_share > 0.7


# 3. Outcome information: lift survives the reference baseline, M near 0 -----
def test_outcome_information_lift_survives_reference():
    res = incremental_lift(*_cohort("outcome"), n_boot=2000)
    assert res.delta_r.t_lo > 0
    assert res.M.t_lo < 0.02 and res.M.t_hi > -0.05
    assert abs(res.reference_share) < 0.35


# 4. Null representation: no reliable lift ----------------------------------
def test_null_representation_has_no_lift():
    res = incremental_lift(*_cohort("null"), n_boot=2000)
    assert res.delta_w.t_hi > 0 > res.delta_w.mean - 0.01
    assert res.delta_w.mean < 0.01
    assert res.delta_r.mean < 0.01


# 5. No test-fold leakage: held-out labels never influence held-out predictions
def test_loso_predictions_ignore_held_out_labels():
    y, Z, Bw, _, g = _cohort("outcome", n_subj=8, n_per=30)
    p1 = loso_predict(Bw, Z, y, g)
    y2 = y.copy()
    held = g == 3
    y2[held] = 1 - y2[held]
    p2 = loso_predict(Bw, Z, y2, g)
    np.testing.assert_allclose(p1[held], p2[held])
    assert not np.allclose(p1[~held], p2[~held])


# 6. Conditional AUROC removes a covariate-driven difference ----------------
def test_conditional_auroc_removes_heart_rate_confound():
    rng = np.random.default_rng(5)
    n_subj, n_per = 20, 60
    g = np.repeat(np.arange(n_subj), n_per)
    cond = np.where(rng.random(len(g)) < 0.5, "stress", "exertion")
    hr = rng.normal(85, 8, len(g)) + np.where(cond == "stress", 6, 0)
    score = hr + rng.normal(0, 3, len(g))  # depends on condition only through HR
    res = specificity(score, cond, hr[:, None], g, target="stress")
    row = res.table.iloc[0]
    assert row["auroc_pooled"] > 0.65
    assert abs(row["auroc_cond_ow"] - 0.5) < 0.06
    # and keeps a real difference that is not explained by HR
    score2 = score + np.where(cond == "stress", 3, 0)
    row2 = specificity(score2, cond, hr[:, None], g, target="stress").table.iloc[0]
    assert row2["auroc_cond_ow"] > 0.7


# 7. Coverage atlas ---------------------------------------------------------
def test_coverage_atlas_and_custom_metadata():
    atlas = load_atlas()
    assert len(atlas) >= 8
    assert {"cohort", "verification_status", "source"} <= set(atlas.columns)
    cov = coverage()
    assert cov.matrix.loc["GalaxyPPG", "reference_ecg"]
    assert cov.matrix.loc["GalaxyPPG", "physical_arousal_control"]
    assert not cov.matrix.loc["PPG-DaLiA", "target_condition"]
    custom = coverage([{"cohort": "X", "target_condition": True, "rest_contrast": 1}], "psychological stress")
    assert custom.by_cohort.iloc[0]["n_met"] == 2
    assert "ambulatory" in custom.gaps
    with pytest.raises(KeyError):
        coverage(None, "happiness")


# 8. AVAIL Card exports -----------------------------------------------------
def test_card_exports(tmp_path):
    res = incremental_lift(*_cohort("measurement", n_subj=10, n_per=30), n_boot=500)
    card = AVAILCard("Synthetic-Z", "synthetic", "stress vs rest", res, coverage=coverage())
    md = card.to_markdown(tmp_path / "card.md")
    assert "reference-sensitive" in md and "experimental conditions" in md
    df = pd.read_csv(card.to_csv(tmp_path / "card.csv"))
    assert len(df) == 3 and {"mean", "se", "t_ci_lo", "bca_ci_hi"} <= set(df.columns)
    assert r"\begin{tabular}" in card.to_latex(tmp_path / "card.tex")
    card.to_figure(tmp_path / "card.png")
    assert (tmp_path / "card.png").stat().st_size > 10_000


# 9. Simulation module reproduces the recorded scenario values --------------
def test_simulation_reproduces_recorded_values():
    grid = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]  # noise is drawn sequentially over the grid, so use the script's grid
    b = simulate_scenario("B", grid)
    assert b["delta"].round(4).tolist()[0] == -0.0011
    assert b["delta"].round(4).tolist()[-1] == 0.0958
    c = simulate_scenario("C", grid)
    assert round(c["delta"].iloc[0], 4) == 0.1025


def test_input_validation():
    y, Z, Bw, Br, g = _cohort("null", n_subj=4, n_per=10)
    with pytest.raises(ValueError):
        incremental_lift(y[:-1], Z, Bw, Br, g)
    with pytest.raises(ValueError):
        incremental_lift(y, Z, Bw, None, g, degradation_levels=[0.5])

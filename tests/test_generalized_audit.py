"""Exercise the V4 API without changing the legacy card or lift contracts."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from avail_physio import AVAILCard, ReliabilityAssumptions, audit, gaussian_reliability_lift


@pytest.fixture
def data():
    rng = np.random.default_rng(4)
    g = np.repeat(["B", "D", "A", "C"], 10)
    x = np.tile(np.linspace(-2, 2, 10), 4)
    b = x + rng.normal(0, 1, len(x))
    return x, b, g


@pytest.mark.parametrize("kwargs,mode", [
    ({}, "Basic"),
    ({"reliability": ReliabilityAssumptions((0, 1, 2), 0.5)}, "Sensitivity"),
    ({"reference": True}, "Reference"),
    ({"covariates": True}, "Extended"),
    ({"shortcut_flags": {"motion": False}}, "Extended"),
    ({"reference": True, "covariates": True, "shortcut_flags": {}}, "Extended"),
])
def test_modes(data, kwargs, mode):
    x, b, g = data
    kwargs = {k: x if k == "reference" else x**2 if k == "covariates" else v for k, v in kwargs.items()}
    result = audit(x, x, b, groups=g, task="regression", n_boot=50, **kwargs)
    assert result.mode == mode
    assert result.n_units == 4
    assert result.per_unit.index.tolist() == ["B", "D", "A", "C"]
    assert result.delta_o.mean > 0
    if "reference" in kwargs:
        assert result.M_C.mean == pytest.approx(result.delta_o.mean - result.delta_r.mean)
        assert np.allclose(result.per_unit.M_C, result.per_unit.delta_o - result.per_unit.delta_r)
    else:
        assert result.delta_r is None


@pytest.mark.parametrize("loss", ["log_loss", "brier"])
def test_classification_matches_held_out_losses(data, loss):
    x, b, g = data
    y = x > 0
    result = audit(y, x, b, groups=g, loss=loss, n_boot=50)
    p = result.predictions.operational.to_numpy()
    expected = -np.log(np.where(y, p, 1-p)) if loss == "log_loss" else (p-y)**2
    assert result.risks["operational"].mean == pytest.approx(expected.mean())
    assert result.loss == loss


@pytest.mark.parametrize("kwargs,message", [
    ({"task": "classification", "loss": "mse"}, "classification requires"),
    ({"task": "regression", "loss": "brier"}, "regression requires"),
    ({"groups": ["single"] * 40, "task": "regression"}, "two independent"),
    ({"covariates": [1]}, "covariates"),
    ({"shortcut_flags": {"time": 1}}, "boolean"),
    ({"n_boot": 0}, "positive"),
])
def test_validation(data, kwargs, message):
    x, b, _ = data
    with pytest.raises(ValueError, match=message):
        audit(x > 0, x, b, **kwargs)


def test_gaussian_curve_matches_analytic_and_handles_clean_limit():
    sigma = np.array([0., 0.5, 1., 2.])
    v = sigma**2 / (1 + sigma**2)
    actual = gaussian_reliability_lift(sigma, 0.75, beta=2, independent_lift=0.2)
    np.testing.assert_allclose(actual, 4 * v**2 / (v + 0.75**2) + 0.2)
    assert gaussian_reliability_lift(0, 0) == 0
    assert gaussian_reliability_lift(1, 0) == pytest.approx(0.5)


def test_custom_regression_estimator_and_shared_covariates(data):
    x, b, g = data
    fit = audit(x, b, b, covariates=x, groups=g, task="regression",
                estimator=LinearRegression(), n_boot=50)
    assert fit.risks["operational"].mean < 1e-25
    assert fit.risks["operational_plus"].mean < 1e-25


def test_no_groups_uses_independent_rows(data):
    x, b, _ = data
    fit = audit(x, x, b, task="regression", n_boot=50)
    assert fit.n_units == len(x) and "rows treated as independent" in fit.split


def test_six_section_markdown_and_png(data, tmp_path: Path):
    x, b, g = data
    fit = audit(x, x, b, groups=g, task="regression", shortcut_flags={"time": False}, n_boot=50)
    card = AVAILCard.from_audit(fit, model_name="IMU", dataset="Synthetic", task="Gait", claim="Test gait speed.")
    md_path, png_path = tmp_path / "card.md", tmp_path / "card.png"
    md = card.to_markdown(md_path)
    figure = card.to_figure(png_path)
    for index, title in enumerate(("Claim", "Measurement", "Incremental Utility", "Alternative Explanations",
                                   "Generalization", "Interpretation"), 1):
        assert f"## {index}. {title}" in md
        assert f"{index}. {title}" in [item.get_text() for item in figure.texts]
    assert "Specificity not established" in md
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert md == md_path.read_text(encoding="utf-8")

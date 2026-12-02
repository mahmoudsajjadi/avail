"""Tests for the prediction adapter and avail-card CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from avail_physio import AVAILCard, from_predictions, incremental_lift
from avail_physio.cli import main
from avail_physio.lift import loso_predict


@pytest.fixture
def scores() -> pd.DataFrame:
    # The first two participants have different window counts. The last has one class.
    return pd.DataFrame({
        "subject_id": ["01", "01", "02", "02", "02", "02", "NA"],
        "label": [0, 1, 0, 1, 1, 1, 0],
        "p_wrist": [0.4, 0.6, 0.3, 0.7, 0.6, 0.8, 0.99],
        "p_wrist_model": [0.2, 0.8, 0.2, 0.8, 0.75, 0.85, 0.1],
        "p_reference": [0.25, 0.75, 0.2, 0.8, 0.7, 0.9, 0.01],
        "p_reference_model": [0.2, 0.8, 0.1, 0.9, 0.8, 0.95, 0.2],
    })


def test_prediction_adapter_weights_participants_equally(scores: pd.DataFrame) -> None:
    result = from_predictions(
        scores.label, scores.subject_id, scores.p_wrist, scores.p_wrist_model,
        reference=scores.p_reference, reference_plus_model=scores.p_reference_model, n_boot=100,
    )
    expected_wrist = (-np.log(0.6) - np.log([0.7, 0.7, 0.6, 0.8]).mean()) / 2
    expected_wrist_model = (-np.log(0.8) - np.log([0.8, 0.8, 0.75, 0.85]).mean()) / 2
    expected_reference = (-np.log(0.75) - np.log([0.8, 0.8, 0.7, 0.9]).mean()) / 2
    expected_reference_model = (-np.log(0.8) - np.log([0.9, 0.9, 0.8, 0.95]).mean()) / 2

    assert result.n_windows == 7 and result.n_participants == 2
    assert result.per_participant.index.to_list() == ["01", "02"]
    assert result.delta_r is not None and result.M is not None
    assert result.delta_w.mean == pytest.approx(expected_wrist - expected_wrist_model)
    assert result.delta_r.mean == pytest.approx(expected_reference - expected_reference_model)
    assert result.M.mean == pytest.approx(result.delta_w.mean - result.delta_r.mean)
    assert result.auroc["w"] == pytest.approx(roc_auc_score(scores.label, scores.p_wrist))


def test_prediction_and_feature_routes_match() -> None:
    y = np.tile([0, 1], 4)
    groups = np.repeat(["a", "b", "c", "d"], 2)
    rng = np.random.default_rng(7)
    wrist = y + rng.normal(0, 1.2, len(y))
    ref = y + rng.normal(0, 0.4, len(y))
    embedding = y + rng.normal(0, 0.6, len(y))
    fitted = incremental_lift(y, embedding, wrist, ref, groups, n_boot=100)
    adapted = from_predictions(
        y, groups, loso_predict(wrist, None, y, groups), loso_predict(wrist, embedding, y, groups),
        reference=loso_predict(ref, None, y, groups),
        reference_plus_model=loso_predict(ref, embedding, y, groups), n_boot=100,
    )
    pd.testing.assert_frame_equal(fitted.to_frame(), adapted.to_frame())
    pd.testing.assert_frame_equal(fitted.per_participant, adapted.per_participant)


def test_wrist_only_and_single_participant() -> None:
    result = from_predictions([0, 1], [7, 7], [0.5, 0.5], [0, 1])
    assert result.n_participants == 1
    assert result.delta_w.mean > 0.69
    assert result.delta_r is None and result.M is None
    text = AVAILCard("Test", "Cohort", "Synthetic", result).to_markdown()
    assert "require at least two participants" in text


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"labels": [0, 0]}, "both binary classes"),
        ({"labels": [0.5, 1]}, "both binary classes"),
        ({"groups": ["A", None]}, "non-empty participant"),
        ({"groups": ["A", " "]}, "non-empty participant"),
        ({"groups": ["A", "B"]}, "contribute both labels"),
        ({"reference": [0.2, 0.8]}, "supplied together"),
        ({"wrist": [0.6]}, "one-dimensional vector with 2 rows"),
        ({"wrist": [[0.2, 0.8], [0.7, 0.3]]}, "one-dimensional vector"),
        ({"wrist": [0, np.nan]}, "only finite values"),
        ({"wrist_plus_model": [0, 1.1]}, "probabilities"),
        ({"n_boot": 0}, "must be positive"),
    ],
)
def test_adapter_rejects_invalid_input(kwargs: dict[str, object], message: str) -> None:
    inputs = {"labels": [0, 1], "groups": ["A", "A"], "wrist": [0.5, 0.5], "wrist_plus_model": [0.2, 0.8]}
    with pytest.raises(ValueError, match=message):
        from_predictions(**(inputs | kwargs))


@pytest.mark.parametrize("with_reference", [True, False])
def test_cli_writes_requested_markdown(tmp_path: Path, scores: pd.DataFrame, with_reference: bool) -> None:
    source, output = tmp_path / "results.csv", tmp_path / "card.md"
    if not with_reference:
        scores = scores.drop(columns=["p_reference", "p_reference_model"])
    scores.to_csv(source, index=False)
    assert main([str(source), "--out", str(output), "--model", "PPG model", "--task", "Stress vs. amusement"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "AVAIL Card: PPG model" in text and "7 / 2" in text
    assert "Pooled AUROC uses all input rows." in text and "Stress vs. amusement" in text
    assert ("Delta_r (lift over reference baseline)" in text) == with_reference


def test_cli_reports_missing_columns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source, output = tmp_path / "bad.csv", tmp_path / "card.md"
    source.write_text("subject_id,label,p_wrist\nA,0,0.4\n", encoding="utf-8")
    with pytest.raises(SystemExit) as caught:
        main([str(source), "--out", str(output)])
    assert caught.value.code == 2
    assert "missing required CSV columns: p_wrist_model" in capsys.readouterr().err
    assert not output.exists()


def test_cli_preserves_input_if_used_as_output(tmp_path: Path, scores: pd.DataFrame) -> None:
    source = tmp_path / "results.csv"
    scores.to_csv(source, index=False)
    before = source.read_bytes()
    with pytest.raises(SystemExit) as caught:
        main([str(source), "--out", str(source)])
    assert caught.value.code == 2
    assert source.read_bytes() == before

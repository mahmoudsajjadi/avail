"""Regression coverage for input checks and proper scoring rules."""

from __future__ import annotations

import doctest
import importlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from avail_physio import AVAILCard, coverage, from_predictions, incremental_lift, ppg_bench_adapter, specificity
from avail_physio.cli import main
from avail_physio.lift import loso_predict


@pytest.fixture
def feature_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create deterministic features with both labels in each group."""
    y = np.tile([0, 1], 4)
    groups = np.repeat(["A", "B", "C", "D"], 2)
    baseline = np.array([0.4, 0.7, 0.2, 0.4, 0.35, 0.8, 0.16, 0.74])
    embeddings = np.array([0.1, 0.8, 0.2, 0.9, 0.26, 0.78, 0.21, 0.94])
    return y, groups, baseline, embeddings


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("labels", "both binary classes"),
        ("groups", "non-empty participant identifiers"),
        ("embeddings", "only finite values"),
        ("baseline", "only finite values"),
        ("reference", "must have 8 rows"),
    ],
)
def test_feature_api_rejects_bad_inputs(
    feature_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], field: str, message: str,
) -> None:
    y, groups, baseline, embeddings = feature_data
    data = {"labels": y.astype(float), "groups": groups.astype(object), "baseline": baseline,
            "embeddings": embeddings, "reference": baseline[:-1] if field == "reference" else None}
    if field == "labels":
        data["labels"][0] = 0.5
    elif field == "groups":
        data["groups"][0] = None
    elif field in {"embeddings", "baseline"}:
        data[field][0] = np.nan
    with pytest.raises(ValueError, match=message):
        incremental_lift(**data)


def test_feature_api_names_single_class_training_fold() -> None:
    with pytest.raises(ValueError, match="participant 'A'.*single-class training fold"):
        incremental_lift([0, 0, 1, 1], [1, 2, 3, 4], [0, 1, 2, 3], None, ["A", "A", "B", "B"])


def test_feature_api_requires_paired_eligible_participants() -> None:
    with pytest.raises(ValueError, match="contribute both labels"):
        incremental_lift([0, 0, 1, 1], [1, 2, 3, 4], [0, 1, 2, 3], None, ["A", "B", "C", "D"])


def test_brier_uses_unclipped_probabilities_and_participant_weights() -> None:
    y = [0, 1, 0, 1, 0, 1, 0]
    groups = ["A", "A", "B", "B", "B", "B", "C"]
    wrist = [0.5] * len(y)
    model = [0, 1, 0.25, 0.75, 0.25, 0.75, 0.95]
    result = from_predictions(y, groups, wrist, model, metric="brier", n_boot=100)
    logloss = from_predictions(y, groups, wrist, model, n_boot=100)

    assert result.metric == "brier"
    assert result.n_participants == 2 and result.n_windows == 7
    assert result.risk["R_w"] == 0.25
    assert result.risk["R_wz"] == 0.03125
    assert result.delta_w.mean == 0.21875
    assert result.delta_w.mean != logloss.delta_w.mean
    assert result.auroc == logloss.auroc
    assert result.to_frame().loc[0, "metric"] == "brier"
    assert "metric" not in logloss.to_frame()


def test_brier_feature_and_prediction_routes_match(
    feature_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    y, groups, baseline, embeddings = feature_data
    ref = baseline * 2
    fit = incremental_lift(y, embeddings, baseline, ref, groups, [0], metric="brier", n_boot=100)
    ext = from_predictions(
        y, groups, loso_predict(baseline, None, y, groups), loso_predict(baseline, embeddings, y, groups),
        reference=loso_predict(ref, None, y, groups), reference_plus_model=loso_predict(ref, embeddings, y, groups),
        metric="brier", n_boot=100,
    )
    pd.testing.assert_frame_equal(fit.to_frame(), ext.to_frame(), atol=1e-12)
    assert fit.delta_r is not None and fit.degradation is not None
    assert fit.degradation.loc[0, "mean"] == pytest.approx(fit.delta_r.mean)


def test_feature_api_keeps_numeric_and_string_ids_distinct() -> None:
    y = [0, 1, 0, 1]
    groups = [1, 1, "1", "1"]
    result = incremental_lift(y, y, [0, 1, 2, 3], None, groups, n_boot=100)
    assert result.n_participants == 2
    assert result.per_participant.index.tolist() == [1, "1"]


def test_predictions_reject_an_unknown_metric() -> None:
    with pytest.raises(ValueError, match="metric must be"):
        from_predictions([0, 1], ["A", "A"], [0.4, 0.6], [0.2, 0.8], metric="accuracy")


@pytest.mark.parametrize(
    ("conditions", "covariates", "message"),
    [
        (["rest", "stress", "rest"], None, "conditions.*4 rows"),
        (["rest", "stress"] * 2, [[0], [1], [np.nan], [1]], "covariates.*finite"),
        (["stress"] * 4, None, "at least one comparison condition"),
    ],
)
def test_specificity_rejects_invalid_alignment_or_data(
    conditions: list[str], covariates: list[list[float]] | None, message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        specificity([0.3, 0.8, 0.4, 0.7], conditions, covariates, ["A", "A", "B", "B"])


def test_conditional_specificity_rejects_single_class_training_fold() -> None:
    with pytest.raises(ValueError, match="single-class training fold"):
        specificity([0.3, 0.4, 0.7, 0.8], ["rest", "rest", "stress", "stress"],
                    [[0], [1], [0], [1]], ["A", "A", "B", "B"])


def test_coverage_rejects_duplicate_cohort_names() -> None:
    with pytest.raises(ValueError, match="cohort names must be unique"):
        coverage([{"cohort": "A"}, {"cohort": "A"}])


def _write_fold(path: Path, *, reversed_columns: bool = False, groups: list[str] | None = None) -> None:
    order = [1, 0] if reversed_columns else [0, 1]
    np.savez(
        path,
        classes=order,
        y_true=[0, 1, 0, 1],
        subjects=["A", "A", "B", "B"] if groups is None else groups,
        y_prob=np.array([[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.3, 0.7]])[:, order],
    )


def test_bench_adapter_tracks_positive_label_across_class_orders(tmp_path: Path) -> None:
    base, model = tmp_path / "base.npz", tmp_path / "model.npz"
    _write_fold(base)
    _write_fold(model, reversed_columns=True)
    lift = ppg_bench_adapter([base], [model], metric="brier", n_boot=100)
    assert lift.delta_w.mean == 0
    assert lift.metric == "brier"


def test_bench_adapter_rejects_unmatched_reference_folds(tmp_path: Path) -> None:
    path = tmp_path / "fold.npz"
    _write_fold(path)
    with pytest.raises(ValueError, match="reference predictions must list the same folds"):
        ppg_bench_adapter([path], [path], reference_files=[], reference_model_files=[])


def test_bench_adapter_rejects_bad_subject_array(tmp_path: Path) -> None:
    base, model = tmp_path / "base.npz", tmp_path / "model.npz"
    _write_fold(base)
    _write_fold(model, groups=["A"])
    with pytest.raises(ValueError, match="groups.*4 rows"):
        ppg_bench_adapter([base], [model])


def test_cli_metric_flag_and_exports(tmp_path: Path) -> None:
    csv = tmp_path / "probabilities.csv"
    md = tmp_path / "card.md"
    csv.write_text(
        "subject_id,label,p_wrist,p_wrist_model\nA,0,0.5,0\nA,1,0.5,1\nB,0,0.5,0.2\nB,1,0.5,0.8\n",
        encoding="utf-8",
    )
    assert main([str(csv), "--out", str(md), "--metric", "brier"]) == 0
    card = md.read_text(encoding="utf-8")
    assert "held-out Brier score" in card and "log-loss differences" not in card
    lift = from_predictions([0, 1], ["A", "A"], [0.5, 0.5], [0.2, 0.8], metric="brier")
    report = AVAILCard("Model", "Test", "Task", lift)
    assert report.estimates()["metric"].tolist() == ["brier"]
    assert "Brier score" in report.to_latex()


def test_cli_reports_nonfinite_prediction(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv = tmp_path / "bad.csv"
    out = tmp_path / "card.md"
    csv.write_text("subject_id,label,p_wrist,p_wrist_model\nA,0,NaN,0.1\nA,1,0.5,0.9\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main([str(csv), "--out", str(out)])
    assert exc.value.code == 2 and not out.exists()
    assert "wrist must contain only finite values" in capsys.readouterr().err


def test_core_runs_without_trying_to_import_pytorch() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    script = (
        "import sys\n"
        "class TorchGuard:\n"
        "    def find_spec(self, name, *args):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise AssertionError('AVAIL attempted to import PyTorch')\n"
        "sys.meta_path.insert(0, TorchGuard())\n"
        "from avail_physio import incremental_lift, from_predictions, coverage, specificity\n"
        "from_predictions([0,1,0,1], ['A','A','B','B'], [0.5]*4, [0,1]*2, metric='brier')\n"
        "incremental_lift([0,1,0,1], [0,1]*2, [1]*4, None, ['A','A','B','B'])\n"
    )
    subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True)


@pytest.mark.parametrize("module", ["lift", "specificity", "coverage", "card", "adapters"])
def test_public_docstring_examples_are_runnable(module: str) -> None:
    failed, attempted = doctest.testmod(importlib.import_module(f"avail_physio.{module}"))
    assert failed == 0 and attempted > 0

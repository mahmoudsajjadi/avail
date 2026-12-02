"""Tests for the plain-English verdict, teaching datasets, spreadsheet checks and the PPG-Bench adapter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from avail_physio import from_predictions, incremental_lift, plain_verdict, ppg_bench_adapter
from avail_physio.spreadsheet import default_target, guess_roles, prepare
from avail_physio.teaching import EXPECTED, load_example, template


# ------------------------------------------------------------------ teaching data + verdict
@pytest.mark.parametrize("key", list(EXPECTED))
def test_teaching_examples_reach_their_known_answer(key):
    df = load_example(key)
    roles = guess_roles(df)
    prep = prepare(df, **roles)
    assert prep.ok, prep.errors
    res = incremental_lift(prep.labels, prep.ai, prep.wearable, prep.reference, prep.groups, n_boot=1000)
    assert plain_verdict(res).headline == EXPECTED[key]


def test_teaching_examples_are_deterministic():
    pd.testing.assert_frame_equal(load_example("ppg_stress"), load_example("ppg_stress"))


def _lift_from_probs(seed, gain_w, gain_r, with_reference=True):
    """Build predictions with chosen improvements over the wrist and reference baselines."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(12), 40)
    y = np.tile(np.repeat([0, 1], 20), 12)
    logit = (y - 0.5) * 1.0 + rng.normal(0, 1, len(y))
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    pw, pwz = sig(logit), sig(logit + gain_w * (y - 0.5) * 4)
    pr, prz = sig(logit * 1.2), sig(logit * 1.2 + gain_r * (y - 0.5) * 4)
    if with_reference:
        return from_predictions(y, g, pw, pwz, reference=pr, reference_plus_model=prz, n_boot=500)
    return from_predictions(y, g, pw, pwz, n_boot=500)


def test_verdict_levels_cover_each_case():
    assert plain_verdict(_lift_from_probs(1, 0.5, 0.5)).level == "success"
    assert plain_verdict(_lift_from_probs(2, 0.5, 0.0)).headline == "Looks like sensor cleanup"
    assert plain_verdict(_lift_from_probs(3, 0.0, 0.0)).level == "info"
    assert plain_verdict(_lift_from_probs(4, -0.6, -0.6)).level == "error"
    no_ref = plain_verdict(_lift_from_probs(5, 0.5, 0.0, with_reference=False))
    assert no_ref.level == "warning" and "Without a clean reference" in no_ref.explanation


# ------------------------------------------------------------------ spreadsheet checks
def test_guess_roles_on_template_and_research_style_names():
    g = guess_roles(template())
    assert g == {"participant": "participant_id", "condition": "condition", "wearable": ["wearable_hr_bpm"],
                 "reference": ["reference_ecg_hr_bpm"], "ai": ["ai_score"]}
    research = pd.DataFrame(columns=["subject_id", "label", "baseline_wrist_hr", "reference_ecg_hr", "model_pc1"])
    g2 = guess_roles(research)
    assert (g2["participant"], g2["condition"], g2["wearable"], g2["reference"], g2["ai"]) == (
        "subject_id", "label", ["baseline_wrist_hr"], ["reference_ecg_hr"], ["model_pc1"])


def test_default_target_prefers_the_non_rest_condition():
    assert default_target(["rest", "stress"]) == "stress"
    assert default_target(["baseline", "amusement"]) == "amusement"
    assert default_target([0, 1]) == 1


def test_prepare_reports_problems_in_plain_english():
    df = load_example("ppg_stress")
    roles = guess_roles(df)
    assert any("AI score column" in e for e in prepare(df, **{**roles, "ai": []}).errors)
    dup = prepare(df, **{**roles, "reference": roles["wearable"]})
    assert any("used twice" in e for e in dup.errors)
    few = df[df["participant_id"].isin(["P01", "P02", "P03"])]
    assert any("at least 5 are needed" in e for e in prepare(few, **roles).errors)
    text = df.copy()
    col = roles["wearable"][0]
    text[col] = text[col].astype(object)  # as a spreadsheet column containing a stray word would load
    text.loc[0, col] = "n/a"
    assert any("not numbers" in e for e in prepare(text, **roles).errors)


def test_prepare_warns_and_cleans():
    df = load_example("ppg_stress")
    roles = guess_roles(df)
    holes = df.copy()
    holes.loc[:9, roles["ai"][0]] = np.nan
    one_sided = holes[~((holes["participant_id"] == "P01") & (holes["condition"] == "rest"))]
    three = pd.concat([one_sided, df.head(4).assign(condition="exercise")])
    prep = prepare(three, **{**roles, "reference": []})
    assert prep.ok
    joined = " ".join(prep.warnings)
    assert "empty cells" in joined and "only one condition" in joined and "different values" in joined
    assert "No clean reference" in joined
    assert prep.n_participants == 19 and set(np.unique(prep.labels)) == {0, 1}


# ------------------------------------------------------------------ PPG-Bench adapter
def _write_fold(path, y, subjects, p1, classes=("rest", "stress")):
    prob = np.column_stack([1 - p1, p1])
    np.savez_compressed(path, y_true=np.asarray(y, dtype=object), y_pred=np.where(p1 > 0.5, classes[1], classes[0]),
                        subjects=np.asarray(subjects), y_prob=prob, classes=np.asarray(classes, dtype=object))


def test_ppg_bench_adapter_matches_from_predictions(tmp_path):
    rng = np.random.default_rng(0)
    base, model, all_y, all_g, all_pb, all_pm = [], [], [], [], [], []
    for fold in range(3):
        subj = np.repeat([f"S{fold}{k}" for k in range(4)], 10)
        y = np.tile(np.array(["rest"] * 5 + ["stress"] * 5, dtype=object), 4)
        yy = (y == "stress").astype(int)
        pb = np.clip(0.5 + 0.1 * (yy - 0.5) + rng.normal(0, 0.1, len(y)), 0.01, 0.99)
        pm = np.clip(0.5 + 0.4 * (yy - 0.5) + rng.normal(0, 0.1, len(y)), 0.01, 0.99)
        _write_fold(tmp_path / f"b{fold}.npz", y, subj, pb)
        _write_fold(tmp_path / f"m{fold}.npz", y, subj, pm)
        base.append(tmp_path / f"b{fold}.npz")
        model.append(tmp_path / f"m{fold}.npz")
        all_y.append(yy), all_g.append(subj), all_pb.append(pb), all_pm.append(pm)
    res = ppg_bench_adapter(base, model, n_boot=500)
    ref = from_predictions(np.concatenate(all_y), np.concatenate(all_g), np.concatenate(all_pb),
                           np.concatenate(all_pm), n_boot=500)
    assert res.delta_w.mean == pytest.approx(ref.delta_w.mean)
    assert res.n_participants == 12 and res.delta_w.t_lo > 0
    assert res.meta["source"] == "ppg-bench predictions"


def test_ppg_bench_adapter_rejects_misaligned_or_multiclass(tmp_path):
    y = np.array(["rest", "stress"] * 5, dtype=object)
    _write_fold(tmp_path / "a.npz", y, np.repeat(["S1", "S2"], 5), np.full(10, 0.5))
    _write_fold(tmp_path / "b.npz", y, np.repeat(["S1", "S3"], 5), np.full(10, 0.6))
    with pytest.raises(ValueError, match="not aligned"):
        ppg_bench_adapter([tmp_path / "a.npz"], [tmp_path / "b.npz"])
    np.savez_compressed(tmp_path / "c.npz", y_true=np.zeros(3), y_pred=np.zeros(3), subjects=np.array(["S1"] * 3),
                        y_prob=np.full((3, 3), 1 / 3), classes=np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="positive_class"):
        ppg_bench_adapter([tmp_path / "c.npz"], [tmp_path / "c.npz"])
    with pytest.raises(ValueError, match="same folds"):
        ppg_bench_adapter([tmp_path / "a.npz"], [])

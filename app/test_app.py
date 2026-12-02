"""Headless functional tests of the AVAIL Lab app (streamlit.testing).

    python -m pytest code/app/test_app.py -q
"""

from pathlib import Path
from shutil import copyfile, copytree

import pandas as pd

import pytest
from streamlit.testing.v1 import AppTest, app_test

APP = str(Path(__file__).resolve().parent / "app.py")
EXAMPLE_CACHE = Path.home() / "data_cache" / "12_AVAIL" / "derived" / "galaxyppg_example.csv"



@pytest.fixture(scope="session", autouse=True)
def cleanup_streamlit_test_directory():
    yield
    # Streamlit's test harness allocates this directory at import time.
    # Clean it explicitly so Python's shutdown does not emit a ResourceWarning.
    test_directory = getattr(app_test, "TMP_DIR", None)
    if test_directory is not None:
        test_directory.cleanup()


def _app(timeout: int = 120) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=timeout).run()
    assert not at.exception, at.exception
    return at


def _banners(at: AppTest) -> str:
    return " ".join(e.value for kind in (at.success, at.warning, at.info, at.error) for e in kind)


def test_hero_start_here_and_glossary():
    at = _app()
    text = " ".join(m.value for m in at.markdown)
    assert "reading the mind" in text and "cleaning up a noisy sensor" in text
    for step in ("Play with the Noise Trap", "Test Your Own Spreadsheet", "Explore Public Datasets"):
        assert step in text
    assert "Key Terms in Plain English" in [e.label for e in at.expander]
    assert len(at.tabs) == 3


def test_every_control_has_a_tooltip():
    at = _app()
    widgets = list(at.select_slider) + list(at.multiselect) + list(at.selectbox) + list(at.radio) + list(at.slider)
    assert widgets
    missing = [w.label for w in widgets if not w.help]
    assert not missing, f"controls without a tooltip: {missing}"
    assert all(m.help for m in at.metric)


def test_noise_slider_updates_metrics():
    at = _app()
    at.select_slider(key="noise_sigma").set_value(0.0).run()
    assert not at.exception, at.exception
    labels = {m.label: m.value for m in at.metric}
    assert float(labels["Lift of B (cleanup only)"]) < 0.01  # no measurement lift with a clean baseline


@pytest.mark.parametrize("example, expected", [
    ("PPG stress (simulated)", "Looks like sensor cleanup"),
    ("EDA arousal (simulated)", "Adds information beyond a clean reference measurement"),
    ("EEG cognitive load (simulated)", "Adds information beyond a clean reference measurement"),
])
def test_builtin_examples_give_expected_verdict(example, expected):
    at = _app(600)
    at.radio(key="data_source").set_value("Use a built-in example").run()
    at.selectbox(key="example_choice").set_value(example).run()
    assert not at.exception, at.exception
    assert "Ready:" in _banners(at)  # column guesses and data check passed
    at.button(key="run_card").click().run()
    assert not at.exception, at.exception
    assert expected in _banners(at)
    assert {"Lift over wearable", "Lift over clean reference", "Sensor-cleanup part (M)"} <= {m.label for m in at.metric}
    assert "Show the full AVAIL Card" in [e.label for e in at.expander]


def test_mapping_errors_are_reported_in_plain_english():
    at = _app()
    at.radio(key="data_source").set_value("Use a built-in example").run()
    at.selectbox(key="example_choice").set_value("PPG stress (simulated)").run()
    at.multiselect(key="map_ai_PPG stress (simulated)").set_value([]).run()
    assert not at.exception, at.exception
    assert any("Choose at least one AI score column" in e.value for e in at.error)
    assert not [b for b in at.button if b.key == "run_card"]


@pytest.mark.skipif(not EXAMPLE_CACHE.is_file(), reason="GalaxyPPG example lives in the local data cache")
def test_galaxyppg_real_example_card():
    at = _app(600)
    at.selectbox(key="example_choice").set_value("GalaxyPPG stress vs. rest (real data, needs local cache)").run()
    at.button(key="run_card").click().run()
    assert not at.exception, at.exception
    assert any(t in _banners(at) for t in ("Looks like sensor cleanup", "No reliable improvement", "Better than the wearable",
                                           "Adds information beyond"))


def test_atlas_filter():
    at = _app()
    at.multiselect(key="atlas_need").set_value(["reference_ecg"]).run()
    assert not at.exception, at.exception


def test_replication_tables_render_for_each_cohort():
    at = _app()
    for cohort, heading in (("WESAD", "Alternative-condition specificity"),
                            ("Hongn", "Stress versus exercise specificity"),
                            ("CLAS", "Reference lift for cognitive tasks")):
        at.selectbox(key="cohort").set_value(cohort).run()
        assert not at.exception, at.exception
        assert heading in [expander.label for expander in at.expander]


def test_research_checks_render_local_summaries(tmp_path: Path) -> None:
    app = tmp_path / "app"
    copytree(Path(APP).parent / "data", app / "data")
    copyfile(APP, app / "app.py")
    results = tmp_path / "results"
    results.mkdir()
    pd.DataFrame([{
        "dataset": "WESAD fixture", "comparison": "amusement", "n_participants": 5, "auroc_eda_only": 0.7,
        "delta_w_mean": 0.02, "delta_w_t_lo": -0.01, "delta_w_t_hi": 0.05,
    }]).to_csv(results / "multimodal_eda.csv", index=False)
    pd.DataFrame([{
        "representation": "Workload fixture", "delta_w_mean": 0.18, "delta_r_mean": 0.10, "M_mean": 0.08,
    }]).to_csv(results / "eeg_toy_demo.csv", index=False)
    for filename, design in (
        ("sensitivity_probes.csv", {"probe": "logistic fixture", "C": 0.5}),
        ("sensitivity_pca_dim.csv", {"pca_dim": 16}),
        ("sensitivity_metrics.csv", {"metric": "logloss", "probe": "logistic fixture", "C": 0.5, "pca_dim": 16}),
    ):
        pd.DataFrame([{
            "dataset": "WESAD", "task": "stress amusement", "baseline_variant": "Wrist HR",
            "model": "PaPaGei-S", "M_mean": 0.05, "M_t_lo": 0.01, "M_t_hi": 0.09, **design,
        }]).to_csv(results / filename, index=False)
    pd.DataFrame([{
        "estimand": "M", "n_participants": 23, "t_coverage": 0.95, "bca_coverage": 0.94,
        "degenerate_repetitions": 0, "n_repetitions": 200,
    }]).to_csv(results / "sensitivity_sim_stress.csv", index=False)

    view = AppTest.from_file(str(app / "app.py"), default_timeout=120).run()
    assert not view.exception, view.exception
    assert {"EDA and EEG demonstrations", "Sensitivity analyses"} <= {item.label for item in view.expander}
    tables = [item.value for item in view.dataframe]
    assert any("WESAD fixture" in table.get("Cohort", pd.Series(dtype=str)).values for table in tables)
    assert any("Workload fixture" in table.get("EEG features", pd.Series(dtype=str)).values for table in tables)
    headers = set().union(*(set(table.columns) for table in tables))
    assert {"Probe", "Requested PCA components", "Metric", "BCa maximum"} <= headers

def test_gaussian_reliability_widget_updates_mse():
    at = _app()
    assert "Gaussian reference-reliability curve" in [e.label for e in at.expander]
    at.slider(key="reliability_sigma").set_value(0.0)
    at.slider(key="reliability_tau").set_value(0.0)
    at.slider(key="reliability_independent").set_value(0.25).run()
    assert not at.exception, at.exception
    messages = " ".join(item.value for item in at.markdown)
    assert "**0.000 MSE**" in messages and "**0.250 MSE**" in messages

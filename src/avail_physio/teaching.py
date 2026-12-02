"""Simulated teaching datasets with a known answer, in the spreadsheet format used by AVAIL Lab.

Each function returns one row per recording window with the columns

    participant_id, condition, wearable_* (noisy wearable baseline), reference_* (clean reference),
    ai_score_* (the AI model's output or embedding components)

All three are simulations, not recordings. They are built so that the correct reading is known:

ppg_stress()        The AI score is only a cleaner heart-rate measurement. Expected: sensor cleanup
                    (lift over the wearable baseline, none over the clean ECG reference).
eda_arousal()       The AI score carries arousal information that heart rate lacks (as skin
                    conductance can). Expected: lift that survives the clean reference.
eeg_cognitive_load() The AI score mixes workload rhythms (theta up, alpha down) with blink and
                    muscle artifact that also rise with workload. Expected: lift over the clean
                    EOG/EMG reference plus a part that is artifact cleanup.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EXAMPLES = {
    "PPG stress (simulated)": "ppg_stress",
    "EDA arousal (simulated)": "eda_arousal",
    "EEG cognitive load (simulated)": "eeg_cognitive_load",
}

EXPECTED = {
    "ppg_stress": "Looks like sensor cleanup",
    "eda_arousal": "Adds information beyond a clean reference measurement",
    "eeg_cognitive_load": "Adds information beyond a clean reference measurement",
}


def _design(n_participants: int, windows: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    groups = np.repeat(np.arange(n_participants), windows)
    half = np.repeat([0, 1], windows // 2)
    labels = np.concatenate([rng.permutation(half) for _ in range(n_participants)])
    return groups, labels


def _frame(groups, labels, names, wearable: dict, reference: dict, ai: dict) -> pd.DataFrame:
    df = pd.DataFrame({"participant_id": [f"P{g + 1:02d}" for g in groups],
                       "condition": np.where(labels == 1, names[1], names[0])})
    for prefix, cols in (("wearable_", wearable), ("reference_", reference), ("ai_score_", ai)):
        for k, v in cols.items():
            df[prefix + k] = np.round(v, 4)
    return df


def ppg_stress(seed: int = 7, n_participants: int = 20, windows: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g, y = _design(n_participants, windows, rng)
    n = len(y)
    hr = 72 + rng.normal(0, 6, n_participants)[g] + 9 * y + rng.normal(0, 6, n)  # true heart rate
    rmssd = 40 - 8 * y + rng.normal(0, 6, n)
    return _frame(g, y, ("rest", "stress"),
                  {"hr_bpm": hr + rng.normal(0, 14, n)},
                  {"ecg_hr_bpm": hr + rng.normal(0, 1, n), "ecg_rmssd_ms": rmssd + rng.normal(0, 2, n)},
                  {"pulse_feature_1": hr + rng.normal(0, 2.5, n), "pulse_feature_2": rng.normal(0, 1, n),
                   "pulse_feature_3": rng.normal(0, 1, n)})


def eda_arousal(seed: int = 11, n_participants: int = 20, windows: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g, y = _design(n_participants, windows, rng)
    n = len(y)
    hr = 74 + rng.normal(0, 6, n_participants)[g] + 4 * y + rng.normal(0, 6, n)
    sweat = 0.9 * y + rng.normal(0, 0.8, n)  # arousal signal that heart rate does not carry
    return _frame(g, y, ("neutral", "arousal"),
                  {"hr_bpm": hr + rng.normal(0, 10, n)},
                  {"ecg_hr_bpm": hr + rng.normal(0, 1, n)},
                  {"eda_feature_1": sweat + rng.normal(0, 0.3, n), "eda_feature_2": rng.normal(0, 1, n)})


def eeg_cognitive_load(seed: int = 21, n_participants: int = 16, windows: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g, y = _design(n_participants, windows, rng)
    n = len(y)
    blink = 0.8 * y + rng.normal(0, 1, n)  # log ocular power, rises with workload
    muscle = 0.7 * y + rng.normal(0, 1, n)  # log muscle power, rises with workload
    theta = 0.6 * y + rng.normal(0, 1, n)
    alpha = -0.5 * y + rng.normal(0, 1, n)
    return _frame(g, y, ("low load", "high load"),
                  {"eog_power": blink + rng.normal(0, 2.0, n), "emg_power": muscle + rng.normal(0, 2.0, n)},
                  {"eog_power_clean": blink + rng.normal(0, 0.1, n), "emg_power_clean": muscle + rng.normal(0, 0.1, n)},
                  {"eeg_low_band": blink + rng.normal(0, 0.2, n), "eeg_high_band": muscle + rng.normal(0, 0.2, n),
                   "eeg_theta": theta + rng.normal(0, 0.3, n), "eeg_alpha": alpha + rng.normal(0, 0.3, n)})


def load_example(key: str) -> pd.DataFrame:
    """Return one teaching dataset by function name (see ``EXAMPLES``)."""
    return {"ppg_stress": ppg_stress, "eda_arousal": eda_arousal, "eeg_cognitive_load": eeg_cognitive_load}[key]()


def template() -> pd.DataFrame:
    """A small blank-style template with the expected column roles."""
    return pd.DataFrame({
        "participant_id": ["P01", "P01", "P01", "P01", "P02", "P02", "P02", "P02"],
        "condition": ["rest", "stress", "rest", "stress", "rest", "stress", "rest", "stress"],
        "wearable_hr_bpm": [71.2, 88.5, 69.8, 92.0, 75.1, 90.3, 77.0, 85.4],
        "reference_ecg_hr_bpm": [70.4, 86.9, 70.1, 90.2, 74.0, 88.8, 75.9, 86.1],
        "ai_score": [0.21, 0.74, 0.18, 0.81, 0.33, 0.69, 0.29, 0.62],
    })

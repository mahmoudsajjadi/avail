"""Copy aggregate results into code/app/data/ and build the GalaxyPPG example in the local cache.

The example contains, per 20 s window (stress vs. rest only): participant ID, condition label,
wrist (Empatica E4) HR features, chest-ECG (Polar H10) HR/HRV features, and the first eight
principal components of the frozen PaPaGei-S embedding (unsupervised; no labels used).
GalaxyPPG is CC-BY-4.0 (Park, Zheng & Lee, 2025; doi:10.1038/s41597-025-05152-z).

    python build_app_data.py [--summaries-only]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

APP = Path(__file__).resolve().parent
RES = APP.parent / "results"
OUT = APP / "data"
SUMMARY_FILES = (
    "simulation_scenarios.csv",
    "galaxyppg_degradation.csv",
    "wesad_lift_table.csv",
    "wesad_specificity.csv",
    "wesad_shortcut_audit.csv",
    "hongn_specificity.csv",
    "hongn_shortcut_audit.csv",
    "clas_lift_table.csv",
    "clas_shortcut_audit.csv",
)


def build_summaries() -> None:
    missing = [name for name in SUMMARY_FILES if not (RES / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing aggregate results: {', '.join(missing)}")
    OUT.mkdir(exist_ok=True)
    for name in SUMMARY_FILES:
        shutil.copyfile(RES / name, OUT / name)


def build_example() -> None:
    sys.path.insert(0, str(APP.parent / "scripts"))
    import galaxyppg_data

    # Read metadata and embeddings from the local cache without loading the signal archive.
    df = pd.read_csv(galaxyppg_data.DERIVED / "galaxyppg_w20.csv")
    with np.load(galaxyppg_data.DERIVED / "emb_galaxyppg_w20.npz") as z:
        emb = z["papagei_s_e4"]
    if len(emb) != len(df):
        raise ValueError("GalaxyPPG windows and embeddings must have the same row count.")
    m = df["state"].isin(["S", "R"]).to_numpy()
    pcs = PCA(n_components=8, random_state=0).fit_transform(StandardScaler().fit_transform(emb[m]))
    sub = df.loc[m]
    ex = pd.DataFrame({
        "subject_id": sub["subject"].to_numpy(),
        "label": (sub["state"] == "S").astype(int).to_numpy(),
        "baseline_wrist_hr_mean": sub["w_hr_mean"].round(3), "baseline_wrist_hr_std": sub["w_hr_std"].round(4),
        "baseline_wrist_hr_slope": sub["w_hr_slope"].round(3), "baseline_wrist_sqi": sub["w_snr"].round(4),
        "reference_ecg_hr_mean": sub["r_hr_mean"].round(3), "reference_ecg_hr_std": sub["r_hr_std"].round(4),
        "reference_ecg_rmssd": sub["r_rmssd"].round(3), "reference_ecg_sdnn": sub["r_sdnn"].round(3),
    })
    for k in range(8):
        ex[f"model_papagei_pc{k + 1}"] = pcs[:, k].round(5)
    path = galaxyppg_data.DERIVED / "galaxyppg_example.csv"
    ex.to_csv(path, index=False)
    print(f"example: {len(ex)} windows, {ex['subject_id'].nunique()} participants -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries-only", action="store_true", help="Copy aggregate results without reading the cache.")
    args = parser.parse_args()
    build_summaries()
    if not args.summaries_only:
        build_example()


if __name__ == "__main__":
    main()

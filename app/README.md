---
title: AVAIL Lab
emoji: 💓
colorFrom: blue
colorTo: gray
sdk: streamlit
sdk_version: 1.66.1
app_file: app.py
pinned: false
license: mit
---

# AVAIL Lab

An interactive demo of **AVAIL** (Assessing Validity and Incremental Lift): does a physiological
foundation model learn more about the mind, or does it measure the body better?

The app opens with the core question in plain English, three "Start here" steps, and an expandable
glossary ("Key Terms in Plain English"). Every control and metric has a tooltip.

1. **The Noise Trap.** Add measurement noise to a heart-rate baseline and see which kinds of model
   gain lift in a simulation with known ground truth, then compare with GalaxyPPG results (wrist PPG
   plus chest-ECG reference, 23 participants) and aggregate WESAD, Hongn, and CLAS tables.
   Expand the research examples to see recorded EDA, simulated EEG, and local sensitivity summaries.
2. **Test Your Own Spreadsheet.** Download a CSV (or Excel, if `openpyxl` is installed) template, or pick
   one of three simulated teaching datasets with a known answer (PPG stress, EDA arousal, EEG cognitive
   load). Map your columns (participant, condition, wearable baseline, clean reference, AI score) with
   dropdowns; the app checks for missing values, non-numeric cells, too few participants and participants
   seen in only one condition. It then shows a color-coded plain-English verdict, the lift over the wearable
   (Delta_w), over the clean reference (Delta_r) and the sensor-cleanup part M = Delta_w - Delta_r with 95%
   intervals, and offers the AVAIL Card as PNG and Markdown.
3. **Explore Public Datasets.** Filter public wearable stress datasets by device, control condition and sample size.

The verdict rules (`avail_physio.plain_verdict`), the column checks (`avail_physio.spreadsheet`) and the
teaching datasets (`avail_physio.teaching`) live in the package and are covered by `code/tests/`.

## Run locally

Use the existing project or studio Python environment from this directory.

```bash
python build_app_data.py --summaries-only  # refresh aggregate tables from ../results
python build_app_data.py                   # also build the optional example in the local data cache
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

The app imports the statistical core from the adjacent source directory.

## Data and licenses

- `data/simulation_scenarios.csv`: simulation output (seed 42) from `code/scripts/run_simulation_scenarios.py`.
- `data/galaxyppg_degradation.csv`: aggregate results from `code/scripts/run_galaxyppg_audits.py`.
- `C:\Users\17756\data_cache\12_AVAIL\derived\galaxyppg_example.csv`: window-level features derived from GalaxyPPG
  (Park, Zheng & Lee, 2025, *Scientific Data*, doi:10.1038/s41597-025-05152-z; data CC-BY-4.0,
  Zenodo 10.5281/zenodo.14635823). Model columns are the first eight principal components of frozen
  PaPaGei-S embeddings (BSD-3-Clause model, Zenodo 10.5281/zenodo.13983110).

Labels are experimental conditions (for example a social stress task versus rest), not confirmed
psychological states.

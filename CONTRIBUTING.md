# Contributing to avail-physio

Use the project or studio Python environment with the required dependencies
already installed. From the AVAIL project root, run the package and app tests.

```powershell
python -m pytest -q -p no:cacheprovider code/tests code/app/test_app.py -W error
```

The package tests include the public docstring examples, analytical checks of
participant weighting, and a check that the statistics run without importing
PyTorch. Cover new metrics using small arrays with a known expected value.

Use the same participant-held-out partitions for every model. Fit preprocessing,
PCA and calibration on the training participants in each partition. When adding
a loss, record its name on the result and preserve the default log-loss estimates
and CSV columns. Keep raw datasets, checkpoints, and embeddings in the local
data cache. Put new sensitivity tables under `code/results/sensitivity_*.csv`.

For the staged local replay during manuscript work, run this command.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File code/run_all.ps1 -SkipPresentation
```

Follow the active ownership plan in the project root when editing files in
parallel.

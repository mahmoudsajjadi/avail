# avail-physio

AVAIL compares held-out predictions from a physiological baseline with those
from the same baseline plus a model representation. Use a second pair of
predictions with a reference baseline to estimate reference-sensitive lift.

## Five-minute Quickstart

### Prepare your predictions

Export one row per recording window. All prediction columns must refer to
the same window and give the probability of label 1. Use the same
participant-held-out splits for every column, including for preprocessing and
probability calibration. For scikit-learn, take the column of
`predict_proba` associated with class 1 in `estimator.classes_`. For a
PPG-Bench run, export probabilities for the baseline and augmented probes
from the matched evaluation splits.

| Column | Contents |
|---|---|
| `subject_id` | Participant identifier |
| `label` | Binary outcome, 0 or 1 |
| `p_wrist` | Probability from the wrist baseline |
| `p_wrist_model` | Probability from the wrist baseline plus the model |
| `p_reference` | Probability from the reference baseline, if available |
| `p_reference_model` | Probability from the reference baseline plus the model, if available |

Supply both reference columns to report reference lift and the difference
between the two lift estimates. You can try the command with this
illustrative `results.csv`.

```csv
subject_id,label,p_wrist,p_wrist_model,p_reference,p_reference_model
P01,0,0.40,0.15,0.28,0.20
P01,1,0.65,0.82,0.75,0.80
P02,0,0.38,0.22,0.30,0.25
P02,1,0.58,0.72,0.66,0.74
P03,0,0.44,0.27,0.34,0.25
P03,1,0.68,0.81,0.71,0.79
```

### Create a Markdown card

Install the checkout in a Python environment with the required dependencies
already available. Run these commands from the directory containing this
README.

```powershell
python -m pip install --no-index --no-deps --no-build-isolation .
avail-card results.csv --out card.md
```

Use `--model`, `--dataset`, and `--task` to label the report. The
same command is available as `python -m avail_physio.cli`. Add `--metric brier` to report Brier score lift.

### Use arrays in Python

With your labels, participant IDs, and out-of-fold probability vectors
already in memory, create the same card in three lines.

```python
from avail_physio import AVAILCard, from_predictions
lift = from_predictions(y, groups, p_wrist, p_wrist_model, reference=p_ref, reference_plus_model=p_ref_model)
AVAILCard("My model", "My cohort", "Stress versus amusement", lift).to_markdown("card.md")
```

For wrist-only evaluation, omit both reference arguments. `lift.to_frame()`
returns one row of estimates, and `lift.per_participant` holds the paired
losses and lift values. This adapter uses the supplied probabilities
directly. For aligned, trusted local PPG-Bench prediction archives, the
`ppg_bench_adapter` accepts paired lists of fold files. A PPG-Bench probe
containing only encoder features yields a head-to-head comparison. Use matched
baseline and baseline-plus-representation probes to estimate incremental lift.

### Read the estimates

Positive wrist or reference lift means the augmented model lowered the chosen loss.
Log loss is the default. Pass `metric="brier"` to the Python estimator for
participant-weighted Brier loss. The result records the metric in `lift.metric`.
Risk and lift weight each participant with both labels equally. Pooled AUROC
uses all supplied rows. Participant-level intervals require two or more
participants with both labels. A reference-sensitive difference describes the
change in lift between your two baselines. Its interpretation depends on
the reference quality and the evaluation design.

## Examples and contributing

The [examples](examples/) include the five-minute simulated cohort and EEG toy
demonstration. See [CONTRIBUTING.md](CONTRIBUTING.md) for local tests and replay.

## How to cite

Cite Mahmoud Sajjadi, *avail-physio* v0.1.0, using the software metadata in
[CITATION.cff](CITATION.cff). The code is available under the [MIT license](LICENSE).

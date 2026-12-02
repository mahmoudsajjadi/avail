"""Adapters from external benchmark outputs to :func:`avail_physio.from_predictions`.

PPG-Bench (Kulkarni et al., 2026, arXiv:2610.13435; https://github.com/mannas-ai/ppg-bench)
saves, for every subject-disjoint outer fold, a ``predictions_repeat{r}.npz`` file under
``jobs/`` with the arrays ``y_true``, ``y_pred``, ``subjects`` and, for classifiers,
``y_prob`` (n_windows x n_classes) and ``classes``. This layout is taken from
``ppg_bench/run.py`` (function ``predictions``) as published; the adapter has been tested on
files built to that layout, not on output produced by PPG-Bench itself.

Important difference in meaning. A PPG-Bench run evaluates one encoder's features on its own,
whereas AVAIL's Delta_w compares a baseline with the *same baseline plus* the representation.
When the "model" files come from an encoder evaluated alone, the returned Delta_w is a
paired head-to-head difference in held-out loss (baseline minus encoder), not incremental
lift. It is still participant-weighted and comes with participant-level intervals.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ._validation import finite_array, identifiers

from .lift import LiftResult, LossMetric, from_predictions

PathLike = str | Path


def _load_fold(
    path: PathLike, positive_class: object | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, object]:
    with np.load(path, allow_pickle=True) as archive:
        required = ("y_true", "subjects", "y_prob", "classes")
        missing = [key for key in required if key not in archive.files]
        if missing:
            raise ValueError(f"{path}: missing arrays {missing}; only classification predictions can be used")
        labels = archive["y_true"]
        if labels.ndim != 1 or len(labels) == 0:
            raise ValueError(f"{path}: y_true must be a non-empty one-dimensional vector")
        groups = identifiers(archive["subjects"], "groups", len(labels))
        p = finite_array(archive["y_prob"], f"{path}: y_prob")
        classes = archive["classes"]
    if (classes.ndim != 1 or len(classes) != len(pd.unique(classes)) or
            np.asarray(pd.isna(classes)).any() or len(classes) < 2):
        raise ValueError(f"{path}: classes must be a one-dimensional vector of distinct, non-missing labels")
    if p.shape != (len(labels), len(classes)):
        raise ValueError(f"{path}: y_prob must be (n_windows, n_classes) and match y_true")
    if (p < 0).any() or (p > 1).any():
        raise ValueError(f"{path}: y_prob must contain probabilities in [0, 1]")
    if not np.isin(labels, classes).all():
        raise ValueError(f"{path}: y_true contains labels outside classes")
    if positive_class is None:
        if len(classes) != 2:
            raise ValueError(f"{path}: {len(classes)} classes; pass positive_class for a one-versus-rest comparison")
        positive_class = classes[1]
    if positive_class not in classes:
        raise ValueError(f"{path}: positive_class {positive_class!r} not among classes {classes.tolist()}")
    column = classes.tolist().index(positive_class)
    return labels, groups, p[:, column], positive_class


def ppg_bench_adapter(
    baseline_files: Sequence[PathLike],
    model_files: Sequence[PathLike],
    *,
    reference_files: Sequence[PathLike] | None = None,
    reference_model_files: Sequence[PathLike] | None = None,
    positive_class: object | None = None,
    seed: int = 20261130,
    n_boot: int = 10_000,
    metric: LossMetric = "logloss",
) -> LiftResult:
    """Summarize paired scores from locally saved PPG-Bench prediction files.

    Use trusted files, which may store label arrays using pickle. If the
    model run uses encoder features alone, the difference describes a
    head-to-head comparison. Incremental lift requires the augmented run to
    include the same baseline features as the baseline run.

    Parameters
    ----------
    baseline_files, model_files:
        Prediction archives from the same task, repeat and outer folds.
        List the files in matching fold order with windows aligned within
        every fold.
    reference_files, reference_model_files:
        Optional matched pair using the reference signal.
    positive_class:
        Label treated as class 1. By default, use the second class in the
        first baseline file. Multiclass tasks require an explicit value.
    seed, n_boot:
        Seed and resample count for the participant bootstrap.
    metric:
        Participant risk uses log loss or Brier score.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as folder:
    ...     base, model = Path(folder) / "base.npz", Path(folder) / "model.npz"
    ...     metadata = dict(y_true=[0, 1, 0, 1], classes=[0, 1],
    ...                     subjects=["A", "A", "B", "B"])
    ...     np.savez(base, y_prob=[[0.5, 0.5]] * 4, **metadata)
    ...     np.savez(model, y_prob=[[0.9, 0.1], [0.1, 0.9]] * 2, **metadata)
    ...     result = ppg_bench_adapter([base], [model], metric="brier")
    >>> round(result.delta_w.mean, 2)
    0.24
    """
    n_folds = len(baseline_files)
    if n_folds == 0 or n_folds != len(model_files):
        raise ValueError("baseline_files and model_files must be non-empty and list the same folds")
    if (reference_files is None) != (reference_model_files is None):
        raise ValueError("reference_files and reference_model_files must be supplied together")
    routes = [model_files]
    if reference_files is not None and reference_model_files is not None:
        if len(reference_files) != n_folds or len(reference_model_files) != n_folds:
            raise ValueError("reference predictions must list the same folds as baseline_files")
        routes.extend((reference_files, reference_model_files))

    selected_class = positive_class
    labels, groups = [], []
    scores: list[list[np.ndarray]] = [[] for _ in range(1 + len(routes))]
    for i, baseline_path in enumerate(baseline_files):
        y, g, p, selected_class = _load_fold(baseline_path, selected_class)
        labels.append((y == selected_class).astype(int))
        groups.append(g)
        scores[0].append(p)
        for j, files in enumerate(routes, start=1):
            path = files[i]
            y_peer, g_peer, p_peer, _ = _load_fold(path, selected_class)
            if not np.array_equal(y, y_peer) or not np.array_equal(g, g_peer):
                raise ValueError(f"{path}: predictions are not aligned with the baseline labels or subjects in fold {i + 1}")
            scores[j].append(p_peer)

    vectors = [np.concatenate(folds) for folds in scores]
    result = from_predictions(
        np.concatenate(labels), np.concatenate(groups), vectors[0], vectors[1],
        reference=vectors[2] if len(vectors) == 4 else None,
        reference_plus_model=vectors[3] if len(vectors) == 4 else None,
        seed=seed, n_boot=n_boot, metric=metric,
    )
    result.meta.update({"source": "ppg-bench predictions", "n_fold_files": n_folds,
                        "note": "Delta_w is a head-to-head difference if the model run did not include the baseline features"})
    return result

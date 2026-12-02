"""Input validation shared by AVAIL estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


def finite_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Read real numeric data without silently dropping non-finite values."""
    try:
        if np.iscomplexobj(values):
            raise ValueError("complex data")
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real numbers") from exc
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def float_vector(values: ArrayLike, name: str, n: int | None = None) -> NDArray[np.float64]:
    """Read a finite real vector with the expected row count."""
    vector = finite_array(values, name)
    if vector.ndim != 1 or (n is not None and len(vector) != n):
        length = f" with {n} rows" if n is not None else ""
        raise ValueError(f"{name} must be a one-dimensional vector{length}")
    return vector


def binary_labels(values: ArrayLike, name: str = "labels") -> NDArray[np.int_]:
    """Require both binary classes before encoding labels as integers."""
    labels = float_vector(values, name)
    if not np.isin(labels, [0, 1]).all() or len(np.unique(labels)) != 2:
        raise ValueError(f"{name} must contain both binary classes, 0 and 1")
    return labels.astype(int)


def identifiers(values: ArrayLike, name: str, n: int) -> NDArray[np.object_]:
    """Require nonempty, hashable identifiers aligned with the rows."""
    array = np.asarray(values, dtype=object)
    if array.ndim != 1 or len(array) != n:
        raise ValueError(f"{name} must be a one-dimensional vector with {n} rows")
    try:
        codes, unique = pd.factorize(array, sort=False)
    except TypeError as exc:
        raise ValueError(f"{name} must contain scalar identifiers") from exc
    if (codes < 0).any() or any(isinstance(value, str) and not value.strip() for value in unique):
        raise ValueError(f"{name} must contain non-empty participant identifiers" if name == "groups"
                         else f"{name} must contain non-empty identifiers")
    return array


def feature_matrix(values: ArrayLike, name: str, n: int) -> NDArray[np.float64]:
    """Require a finite feature matrix and treat a vector as one column."""
    array = finite_array(values, name)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or len(array) != n or array.shape[1] == 0:
        raise ValueError(f"{name} must have {n} rows and at least one feature column")
    return array


def check_training_classes(labels: np.ndarray, groups: np.ndarray, participants: np.ndarray) -> None:
    """Reject LOSO splits whose training portion has fewer than two classes."""
    unique, inverse = np.unique(groups, return_inverse=True)
    for label in (0, 1):
        group_counts = np.bincount(inverse[labels == label], minlength=len(unique))
        bad = np.flatnonzero(group_counts == (labels == label).sum())
        if bad.size:
            raise ValueError(f"holding out participant {participants[unique[bad[0]]]!r} leaves a single-class training fold")

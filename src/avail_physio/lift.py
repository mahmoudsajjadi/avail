"""Incremental lift and reference-sensitive lift (AVAIL Axis 1, Test B).

Definitions (participant-balanced held-out log loss, leave-one-participant-out):

    Delta_w = R(B_w) - R(B_w, Z)      lift of representation Z over a wrist baseline
    Delta_r = R(B_r) - R(B_r, Z)      lift of Z over a reference (for example chest ECG) baseline
    M       = Delta_w - Delta_r       reference-sensitive part of the wrist lift

R(.) is the mean over participants of each participant's held-out log loss, so
every participant carries equal weight regardless of how many windows they
contribute. A positive Delta means adding Z lowered held-out loss. A positive M
means part of the lift over the wrist baseline disappears once the baseline is
measured with the reference device, which is the pattern expected when Z
improves the measurement of cardiac physiology rather than adding information
about the outcome (Westfall & Yarkoni, 2016).
"""

from __future__ import annotations

import logging

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ._validation import binary_labels, check_training_classes, feature_matrix, float_vector, identifiers
from .uncertainty import Summary, summarize

EPS = 1e-6
LossMetric = Literal["logloss", "brier"]


@dataclass(frozen=True)
class ProbeConfig:
    """Linear probe settings (defaults match the 2026-11-30 GalaxyPPG sprint)."""

    pca_k: int = 16
    C: float = 0.5
    max_iter: int = 500
    random_state: int = 42


def _check_metric(metric: LossMetric) -> None:
    if metric not in ("logloss", "brier"):
        raise ValueError("metric must be 'logloss' or 'brier'")


def _fold_groups(groups: ArrayLike, n: int) -> tuple[np.ndarray, np.ndarray]:
    codes, participants = pd.factorize(identifiers(groups, "groups", n), sort=True)
    return codes, participants


def loso_predict(
    baseline: ArrayLike | None,
    embedding: ArrayLike | None,
    labels: ArrayLike,
    groups: ArrayLike,
    probe: ProbeConfig = ProbeConfig(),
) -> NDArray[np.float64]:
    """Return held-out class-1 probabilities from a logistic probe.

    Scaling and PCA are fit on training participants within each split.
    Every training split must contain both binary labels.
    """
    if baseline is None and embedding is None:
        raise ValueError("baseline and embedding cannot both be None")
    y = binary_labels(labels)
    g, participants = _fold_groups(groups, len(y))
    B = None if baseline is None else feature_matrix(baseline, "baseline", len(y))
    Z = None if embedding is None else feature_matrix(embedding, "embedding", len(y))
    check_training_classes(y, g, participants)
    if probe.pca_k < 1:
        raise ValueError("probe.pca_k must be positive")
    oof = np.zeros(len(y), dtype=np.float64)
    for subj in np.unique(g):
        tr, te = g != subj, g == subj
        parts_tr, parts_te = [], []
        if B is not None:
            sc = StandardScaler()
            parts_tr.append(sc.fit_transform(B[tr]))
            parts_te.append(sc.transform(B[te]))
        if Z is not None:
            if Z.shape[1] > probe.pca_k:
                if tr.sum() < probe.pca_k:
                    raise ValueError("probe.pca_k exceeds the number of training rows in a held-out fold")
                pipe = Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=probe.pca_k, random_state=probe.random_state))])
            else:
                pipe = Pipeline([("sc", StandardScaler())])
            parts_tr.append(pipe.fit_transform(Z[tr]))
            parts_te.append(pipe.transform(Z[te]))
        clf = LogisticRegression(C=probe.C, max_iter=probe.max_iter)
        clf.fit(np.hstack(parts_tr), y[tr])
        oof[te] = np.clip(clf.predict_proba(np.hstack(parts_te))[:, 1], EPS, 1.0 - EPS)
    return oof


def _per_participant_loss(
    labels: np.ndarray, probs: np.ndarray, groups: np.ndarray, metric: LossMetric,
) -> pd.Series:
    y = np.asarray(labels).astype(int)
    p = np.asarray(probs, dtype=np.float64)
    if metric == "logloss":
        p = np.clip(p, EPS, 1.0 - EPS)
    g = np.asarray(groups)
    out = {}
    for subj in np.unique(g):
        mask = g == subj
        if len(np.unique(y[mask])) == 2:
            if metric == "logloss":
                out[subj] = float(log_loss(y[mask], p[mask], labels=[0, 1]))
            else:
                out[subj] = float(np.mean((p[mask] - y[mask]) ** 2))
    return pd.Series(out, dtype=np.float64)


def per_participant_logloss(labels: np.ndarray, probs: np.ndarray, groups: np.ndarray) -> pd.Series:
    """Return held-out log loss for participants contributing both classes."""
    return _per_participant_loss(labels, probs, groups, "logloss")


def pooled_auroc(labels: np.ndarray, probs: np.ndarray) -> float:
    """Return pooled AUROC across all rows, with NaN for a single class."""
    y = np.asarray(labels).astype(int)
    return float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else float("nan")


@dataclass
class LiftResult:
    """Participant-balanced lift from fitted probes or supplied probabilities."""

    delta_w: Summary
    delta_r: Summary | None
    M: Summary | None
    auroc: dict[str, float]
    risk: dict[str, float]
    per_participant: pd.DataFrame
    degradation: pd.DataFrame | None = None
    n_windows: int = 0
    n_participants: int = 0
    meta: dict[str, object] = field(default_factory=dict)
    metric: LossMetric = "logloss"

    def to_frame(self) -> pd.DataFrame:
        """One-row summary table."""
        row: dict[str, float | int | str] = {"n_windows": self.n_windows, "n_participants": self.n_participants}
        if self.metric != "logloss":
            row["metric"] = self.metric
        row.update(self.delta_w.as_dict("delta_w_"))
        if self.delta_r is not None:
            row.update(self.delta_r.as_dict("delta_r_"))
        if self.M is not None:
            row.update(self.M.as_dict("M_"))
        row.update({f"auroc_{k}": v for k, v in self.auroc.items()})
        row.update({f"risk_{k}": v for k, v in self.risk.items()})
        return pd.DataFrame([row])

    @property
    def reference_share(self) -> float:
        """Return M / Delta_w when the denominator is materially positive and resolved."""
        if self.M is None or self.delta_w.mean <= 1e-3 or not self.delta_w.t_lo > 0:
            return float("nan")
        return self.M.mean / self.delta_w.mean


def incremental_lift(
    labels: ArrayLike,
    embeddings: ArrayLike,
    baseline: ArrayLike,
    reference: ArrayLike | None,
    groups: ArrayLike,
    degradation_levels: list[float] | None = None,
    *,
    probe: ProbeConfig = ProbeConfig(),
    seed: int = 20261130,
    n_boot: int = 10_000,
    metric: LossMetric = "logloss",
) -> LiftResult:
    """Estimate Delta_w, Delta_r and M with participant-level uncertainty.

    Parameters
    ----------
    labels:
        Binary outcome per window (1 = target condition, for example stress).
    embeddings:
        Representation Z per window (n_windows x D). PCA to ``probe.pca_k``
        components is fit inside each training fold when D exceeds it.
    baseline:
        Wrist-derived baseline features B_w (n_windows x p).
    reference:
        Reference-device baseline features B_r (n_windows x q), for example
        chest-ECG heart rate and HRV. Pass ``None`` to compute Delta_w only.
    groups:
        Participant identifier per window; folds leave one participant out.
    degradation_levels:
        Optional noise levels sigma (in units of each reference feature's
        standard deviation). For each level, Gaussian noise is added to B_r and
        Delta(sigma) = R(B_r^sigma) - R(B_r^sigma, Z) is recorded. The feature
        standard deviation is computed without labels.
    probe, seed, n_boot:
        Probe settings, random seed for noise and bootstrap, bootstrap size.
    metric:
        Per-window loss used for the paired estimates. Brier loss is the
        squared error of the probability of label 1.

    Examples
    --------
    >>> lift = incremental_lift([0, 1, 0, 1], [0, 1, 0, 1], [1, 1, 1, 1],
    ...                         None, ["A", "A", "B", "B"], n_boot=100)
    >>> lift.n_participants
    2
    """
    _check_metric(metric)
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    y = binary_labels(labels)
    g, participants = _fold_groups(groups, len(y))
    Z = feature_matrix(embeddings, "embeddings", len(y))
    Bw = feature_matrix(baseline, "baseline", len(y))
    Br = None if reference is None else feature_matrix(reference, "reference", len(y))
    check_training_classes(y, g, participants)
    levels = None
    if degradation_levels is not None:
        if Br is None:
            raise ValueError("degradation_levels requires a reference baseline")
        levels = float_vector(degradation_levels, "degradation_levels")
        if (levels < 0).any():
            raise ValueError("degradation_levels must be nonnegative")

    probabilities = {
        "w": loso_predict(Bw, None, y, g, probe),
        "wz": loso_predict(Bw, Z, y, g, probe),
    }
    if Br is not None:
        probabilities["r"] = loso_predict(Br, None, y, g, probe)
        probabilities["rz"] = loso_predict(Br, Z, y, g, probe)

    deg = None
    if levels is not None and Br is not None:
        rng = np.random.default_rng(seed)
        sd = Br.std(axis=0, keepdims=True)
        rows = []
        for sig in levels:
            Br_deg = Br + rng.normal(0.0, 1.0, size=Br.shape) * (sig * sd)
            d = _per_participant_loss(y, loso_predict(Br_deg, None, y, g, probe), g, metric) - _per_participant_loss(
                y, loso_predict(Br_deg, Z, y, g, probe), g, metric
            )
            s = summarize(d.to_numpy(), n_boot=n_boot, seed=seed)
            rows.append({"sigma": float(sig), **s.as_dict()})
        deg = pd.DataFrame(rows)

    result = _summarize_lift(
        y, g, probabilities, seed=seed, n_boot=n_boot, degradation=deg, metric=metric,
        meta={"probe": probe, "seed": seed, "n_boot": n_boot},
    )

    return _restore_participants(result, participants)


def _restore_participants(result: LiftResult, participants: np.ndarray) -> LiftResult:
    if not result.n_participants:
        raise ValueError("at least one participant must contribute both labels")
    result.per_participant.index = pd.Index(participants[result.per_participant.index.to_numpy(dtype=int)])
    return result


def from_predictions(
    labels: ArrayLike,
    groups: ArrayLike,
    wrist: ArrayLike,
    wrist_plus_model: ArrayLike,
    *,
    reference: ArrayLike | None = None,
    reference_plus_model: ArrayLike | None = None,
    seed: int = 20261130,
    n_boot: int = 10_000,
    metric: LossMetric = "logloss",
) -> LiftResult:
    """Estimate AVAIL lift from aligned, participant-held-out class-1 probabilities.

    Supply one row per recording window and use identical held-out participants
    for every model. Each probability is for label 1. The wrist pair consists of
    the baseline and the same baseline augmented with the model representation.
    Supply both reference predictions to estimate Delta_r and M as well.

    Warning: external probabilities are assumed participant-disjoint. The adapter\n    cannot verify the training split. This adapter uses the provided predictions directly. The caller is responsible
    for holding out each test participant during feature processing, fitting, and
    probability calibration. Rows must already be aligned by window. Paired lift
    and risk use participants with both labels, while pooled AUROC uses all rows.
    At least one participant must have both labels. Confidence intervals require
    at least two such participants.

    Parameters
    ----------
    labels, groups:
        One-dimensional binary labels (0 and 1) and participant identifiers.
    wrist, wrist_plus_model:
        One-dimensional probabilities in [0, 1] for both wrist models.
    reference, reference_plus_model:
        Optional 1D probabilities in [0, 1] for both reference models.
    seed, n_boot:
        Seed and resample count for the participant bootstrap.
    metric:
        Use log loss (default) or the Brier score. Pooled AUROC stays the same.

    Examples
    --------
    >>> lift = from_predictions([0, 1, 0, 1], ["A", "A", "B", "B"],
    ...                         [0.5] * 4, [0.1, 0.9, 0.1, 0.9], metric="brier")
    >>> round(lift.delta_w.mean, 2)
    0.24
    """
    _check_metric(metric)
    y = binary_labels(labels)
    codes, participants = pd.factorize(identifiers(groups, "groups", len(y)), sort=False)
    if (reference is None) != (reference_plus_model is None):
        raise ValueError("reference and reference_plus_model must be supplied together")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")

    columns = {"w": ("wrist", wrist), "wz": ("wrist_plus_model", wrist_plus_model)}
    if reference is not None and reference_plus_model is not None:
        columns.update({"r": ("reference", reference), "rz": ("reference_plus_model", reference_plus_model)})
    probabilities = {}
    for key, (name, values) in columns.items():
        p = float_vector(values, name, len(y))
        if (p < 0).any() or (p > 1).any():
            raise ValueError(f"{name} must contain probabilities in [0, 1]")
        probabilities[key] = p

    notice = "External predictions are assumed participant-disjoint. The adapter cannot verify the training split."
    logging.getLogger(__name__).warning(notice)
    result = _summarize_lift(
        y, codes, probabilities, seed=seed, n_boot=n_boot, metric=metric,
        meta={"source": "predictions", "seed": seed, "n_boot": n_boot,
              "prediction_warning": notice},
    )
    return _restore_participants(result, participants)


def _summarize_lift(
    labels: np.ndarray,
    groups: np.ndarray,
    probabilities: dict[str, np.ndarray],
    *,
    seed: int,
    n_boot: int,
    meta: dict[str, object],
    metric: LossMetric,
    degradation: pd.DataFrame | None = None,
) -> LiftResult:
    """Apply the same paired risk and uncertainty definitions to either input route."""
    ll = pd.DataFrame({
        f"R_{name}": _per_participant_loss(labels, score, groups, metric)
        for name, score in probabilities.items()
    })
    has_reference = "r" in probabilities
    ll["delta_w"] = ll["R_w"] - ll["R_wz"]
    if has_reference:
        ll["delta_r"] = ll["R_r"] - ll["R_rz"]
        ll["M"] = ll["delta_w"] - ll["delta_r"]

    return LiftResult(
        delta_w=summarize(ll["delta_w"].to_numpy(), n_boot=n_boot, seed=seed),
        delta_r=summarize(ll["delta_r"].to_numpy(), n_boot=n_boot, seed=seed) if has_reference else None,
        M=summarize(ll["M"].to_numpy(), n_boot=n_boot, seed=seed) if has_reference else None,
        auroc={name: pooled_auroc(labels, score) for name, score in probabilities.items()},
        risk={name: float(ll[name].mean()) for name in ll.columns if name.startswith("R_")},
        per_participant=ll,
        degradation=degradation,
        n_windows=len(labels),
        n_participants=len(ll),
        meta=meta,
        metric=metric,
    )

"""Modality-independent held-out lift and analytical reliability scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ._validation import binary_labels, feature_matrix, finite_array, float_vector, identifiers
from .uncertainty import Summary, summarize

Task = Literal["classification", "regression"]
Loss = Literal["log_loss", "brier", "mse"]
Mode = Literal["Basic", "Sensitivity", "Reference", "Extended"]


def gaussian_reliability_lift(
    sigma: ArrayLike, tau: float, *, beta: float = 1.0, independent_lift: float = 0.0,
) -> NDArray[np.float64]:
    """Return Gaussian measurement-recovery MSE lift and any assumed additive lift.

    The latent measurement has unit variance. Operational and representation noise
    are mutually independent and independent of the latent measurement. Beta is
    the outcome coefficient of that measurement. The additive term is an
    assumption about independent outcome information.
    """
    sigma = finite_array(sigma, "sigma")
    params = finite_array([tau, beta, independent_lift], "scenario parameters")
    if (sigma < 0).any() or params[0] < 0 or params[2] < 0:
        raise ValueError("sigma, tau and independent_lift must be non-negative")
    # hypot avoids overflow for very large, finite noise values.
    v = (sigma / np.hypot(1, sigma)) ** 2
    if tau == 0:
        recovery = v
    else:
        ratio = np.sqrt(v) / np.hypot(np.sqrt(v), tau)
        recovery = v * ratio**2
    return np.asarray(beta**2 * recovery + independent_lift)


@dataclass(frozen=True)
class ReliabilityAssumptions:
    """Scenario grid for the standardized Gaussian reliability model."""

    sigma: tuple[float, ...]
    tau: float
    beta: float = 1.0
    independent_lift: float = 0.0

    def to_frame(self) -> pd.DataFrame:
        sigma = finite_array(self.sigma, "sigma")
        if sigma.ndim != 1 or not len(sigma):
            raise ValueError("sigma must be a nonempty one-dimensional scenario grid")
        recovery = gaussian_reliability_lift(sigma, self.tau, beta=self.beta)
        total = gaussian_reliability_lift(sigma, self.tau, beta=self.beta, independent_lift=self.independent_lift)
        return pd.DataFrame({"sigma": sigma, "reliability": (1 / np.hypot(1, sigma)) ** 2,
                             "measurement_recovery_mse": recovery, "assumed_total_mse": total})


@dataclass(frozen=True)
class AuditResult:
    """Held-out risks and paired unit-level lift with separate scenario results."""

    mode: Mode
    task: Task
    loss: Loss
    risks: dict[str, Summary]
    delta_o: Summary
    delta_r: Summary | None
    M_C: Summary | None
    per_unit: pd.DataFrame
    predictions: pd.DataFrame
    reliability_curve: pd.DataFrame | None
    reliability_assumptions: ReliabilityAssumptions | None
    shortcut_flags: dict[str, bool]
    has_covariates: bool
    split: str
    n_rows: int
    n_units: int
    probe_name: str


def audit(
    outcome: ArrayLike, representation: ArrayLike, baseline: ArrayLike,
    reference: ArrayLike | None = None, covariates: ArrayLike | None = None,
    groups: ArrayLike | None = None, task: Task = "classification", loss: Loss | None = None,
    *, reliability: ReliabilityAssumptions | None = None,
    shortcut_flags: Mapping[str, bool] | None = None, estimator: BaseEstimator | None = None,
    seed: int = 42, n_boot: int = 2000,
) -> AuditResult:
    """Audit a frozen representation against aligned operational and reference measurements.

    Classification accepts binary 0/1 outcomes and uses log loss by default.
    Regression accepts a continuous outcome and defaults to mean squared error.
    All arms share folds, and shared covariates enter every arm. Grouped data
    use leave-one-group-out and equal group weights. If groups are omitted,
    rows are treated as independent and cross-fitted over up to five folds.
    Input features must already be available without leakage from held-out
    outcomes. Estimators are cloned and standardized within each fold.

    Basic requires the operational baseline. Sensitivity adds explicit
    reliability assumptions, reported as analytical MSE scenarios even when
    the empirical loss uses another scale. Reference adds a matched reference.
    Extended adds shared covariates or named shortcut checks (True means passed).
    Extended takes precedence, followed by Reference and Sensitivity.
    """
    if task not in ("classification", "regression"):
        raise ValueError("task must be classification or regression")
    loss = loss if loss is not None else ("log_loss" if task == "classification" else "mse")
    if loss not in (("log_loss", "brier") if task == "classification" else ("mse",)):
        raise ValueError("classification requires log_loss or brier, and regression requires mse")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    y = binary_labels(outcome, "outcome") if task == "classification" else float_vector(outcome, "outcome")
    n = len(y)
    z, b = feature_matrix(representation, "representation", n), feature_matrix(baseline, "baseline", n)
    reference_x = feature_matrix(reference, "reference", n) if reference is not None else None
    context = feature_matrix(covariates, "covariates", n) if covariates is not None else np.empty((n, 0))
    flags = dict(shortcut_flags or {})
    if any(not isinstance(k, str) or not k.strip() or not isinstance(v, (bool, np.bool_)) for k, v in flags.items()):
        raise ValueError("shortcut_flags must map nonempty names to boolean pass values")
    curve = reliability.to_frame() if reliability is not None else None
    if groups is None:
        codes = np.arange(n)
        unit_names = codes
    else:
        codes, unit_names = pd.factorize(identifiers(groups, "groups", n), sort=False)
    if len(unit_names) < 2:
        raise ValueError("audit needs at least two independent evaluation units")
    if groups is not None:
        splits = LeaveOneGroupOut().split(b, y, codes)
        split_name = "Leave one supplied group out"
    elif task == "classification":
        k = min(5, int(np.bincount(y).min()))
        if k < 2:
            raise ValueError("classification needs at least two observations per class without groups")
        splits = StratifiedKFold(k, shuffle=True, random_state=seed).split(b, y)
        split_name = f"{k}-fold stratified split, rows treated as independent"
    else:
        k = min(5, n)
        splits = KFold(k, shuffle=True, random_state=seed).split(b)
        split_name = f"{k}-fold split, rows treated as independent"
    designs = {"operational": np.column_stack((b, context)),
               "operational_plus": np.column_stack((b, context, z))}
    if reference_x is not None:
        designs["reference"] = np.column_stack((reference_x, context))
        designs["reference_plus"] = np.column_stack((reference_x, context, z))
    probe = estimator if estimator is not None else (
        LogisticRegression(C=0.5, max_iter=1000, random_state=seed) if task == "classification" else Ridge(alpha=1))
    if task == "classification" and not hasattr(probe, "predict_proba"):
        raise ValueError("a classification estimator must support predict_proba")
    predictions = {key: np.empty(n) for key in designs}
    for train, test in splits:
        if task == "classification" and np.unique(y[train]).size < 2:
            raise ValueError(f"holding out group {unit_names[codes[test[0]]]!r} leaves a single-class training fold")
        for name, x in designs.items():
            fit = make_pipeline(StandardScaler(), clone(probe)).fit(x[train], y[train])
            predictions[name][test] = fit.predict_proba(x[test])[:, 1] if task == "classification" else fit.predict(x[test])
    losses = {}
    for name, p in predictions.items():
        if loss == "log_loss":
            p = np.clip(p, 1e-6, 1 - 1e-6)
            losses[name] = -np.log(np.where(y, p, 1 - p))
        else:
            losses[name] = (p - y) ** 2
        if not np.isfinite(losses[name]).all():
            raise ValueError("the estimator produced nonfinite held-out losses")
    per_unit = pd.DataFrame(losses).groupby(codes, sort=True).mean()
    risks = {name: summarize(per_unit[name].to_numpy(), n_boot=n_boot, seed=seed) for name in designs}
    per_unit["delta_o"] = per_unit.operational - per_unit.operational_plus
    delta_o = summarize(per_unit.delta_o.to_numpy(), n_boot=n_boot, seed=seed)
    delta_r = contrast = None
    if reference_x is not None:
        per_unit["delta_r"] = per_unit.reference - per_unit.reference_plus
        per_unit["M_C"] = per_unit.delta_o - per_unit.delta_r
        delta_r = summarize(per_unit.delta_r.to_numpy(), n_boot=n_boot, seed=seed)
        contrast = summarize(per_unit.M_C.to_numpy(), n_boot=n_boot, seed=seed)
    per_unit.index = pd.Index(unit_names, name="unit")
    mode: Mode = "Extended" if covariates is not None or shortcut_flags is not None else (
        "Reference" if reference_x is not None else "Sensitivity" if reliability is not None else "Basic")
    return AuditResult(mode, task, loss, risks, delta_o, delta_r, contrast, per_unit, pd.DataFrame(predictions),
                       curve, reliability, flags, covariates is not None, split_name, n, len(unit_names), type(probe).__name__)

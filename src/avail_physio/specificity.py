"""Specificity of a score against alternative (non-target) conditions (AVAIL Axis 1, Test A).

For each comparison condition c, :func:`specificity` reports

* the unadjusted pooled AUROC of the score for target versus c,
* the mean of within-participant AUROCs with participant-level uncertainty, and
* the overlap-weighted conditional placement-value AUROC, AUROC_cond,OW, which
  compares target and comparison windows only at matched covariate values
  (for example heart rate, motion and signal quality).

AUROC_cond,OW (Janes & Pepe, 2009 placement values; overlap weights) is
cross-fitted by participant: for each held-out participant, a propensity model
e(z) = P(target | z) and a location-scale model of the comparison-condition score
given z are fit on the remaining participants. Each held-out target window u
receives the placement value U_u = 1 - F_c(s_u | z_u) and the weight 1 - e(z_u).
A value near 0.5 means the score does not separate the target condition from the
comparison condition once the covariates are held fixed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ._validation import binary_labels, check_training_classes, feature_matrix, float_vector, identifiers
from .uncertainty import Summary, summarize


@dataclass
class SpecificityResult:
    """Condition-level and participant-level discrimination summaries."""

    table: pd.DataFrame
    per_participant: pd.DataFrame

    def __repr__(self) -> str:  # pragma: no cover - display helper
        return f"SpecificityResult(\n{self.table.to_string(index=False)}\n)"


def _ess(w: np.ndarray) -> float:
    w = np.asarray(w, dtype=np.float64)
    return float(w.sum() ** 2 / (w ** 2).sum()) if w.size and (w ** 2).sum() > 0 else 0.0


def _conditional_ow_components(
    s: np.ndarray, t: np.ndarray, X: np.ndarray, g: np.ndarray, *, C: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return held-out placement values and overlap weights."""
    U = np.full(len(s), np.nan)
    w = np.full(len(s), np.nan)
    for subj in np.unique(g):
        tr, te = g != subj, g == subj
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        prop = LogisticRegression(C=C, max_iter=1000).fit(Xtr, t[tr])
        e = prop.predict_proba(Xte)[:, 1]
        comp = tr & (t == 0)
        Xc = sc.transform(X[comp])
        mu = LinearRegression().fit(Xc, s[comp])
        resid = s[comp] - mu.predict(Xc)
        sig = LinearRegression().fit(Xc, np.log(np.abs(resid) + 1e-6))
        scale_c = np.exp(sig.predict(Xc))
        std_resid = np.sort(resid / scale_c)
        mu_te = mu.predict(Xte)
        scale_te = np.exp(sig.predict(Xte))
        z = (s[te] - mu_te) / scale_te
        F = np.searchsorted(std_resid, z, side="right") / len(std_resid)
        U[te] = 1.0 - F
        w[te] = np.where(t[te] == 1, 1.0 - e, e)
    return U, w


def conditional_ow_auroc(
    scores: ArrayLike, is_target: ArrayLike, covariates: ArrayLike, groups: ArrayLike, *, C: float = 1.0
) -> dict[str, float]:
    """Cross-fitted overlap-weighted conditional placement-value AUROC.

    Parameters
    ----------
    scores, is_target:
        Score and binary condition indicator per window. Label 1 is the target.
    covariates, groups:
        Nuisance features and participant identifiers aligned with those windows.
        Each LOSO training split must contain both conditions.
    C:
        Inverse regularization strength for the logistic propensity model.

    Returns
    -------
    dict[str, float]
        Conditional AUROC and overlap-weighted effective sample sizes in
        windows and participant equivalents.

    Examples
    --------
    >>> value = conditional_ow_auroc([0.1, 0.8, 0.2, 0.7], [0, 1, 0, 1],
    ...                              [0, 1, 0, 1], ["A", "A", "B", "B"])
    >>> 0 <= value["auroc_cond_ow"] <= 1
    True
    """
    t = binary_labels(is_target, "is_target")
    s = float_vector(scores, "scores", len(t))
    X = feature_matrix(covariates, "covariates", len(t))
    g, participants = pd.factorize(identifiers(groups, "groups", len(t)), sort=True)
    check_training_classes(t, g, participants)
    U, w = _conditional_ow_components(s, t, X, g, C=C)
    tm = (t == 1) & np.isfinite(U)
    cm = (t == 0) & np.isfinite(w)
    total_weight = float(np.sum(w[tm]))
    est = float(np.sum(w[tm] * U[tm]) / total_weight) if total_weight > 0 else float("nan")
    # Placement value U is P(comparison score > target score); report AUROC = 1 - mean U.
    est = 1.0 - est if np.isfinite(est) else est
    ess_t, ess_c = _ess(w[tm]), _ess(w[cm])
    # Participant equivalents: ESS divided by the mean number of windows per participant in that class.
    per_t = tm.sum() / max(1, len(np.unique(g[tm])))
    per_c = cm.sum() / max(1, len(np.unique(g[cm])))
    return {"auroc_cond_ow": est, "ess_target": ess_t, "ess_comparison": ess_c,
            "ess_target_participants": ess_t / per_t if per_t else 0.0,
            "ess_comparison_participants": ess_c / per_c if per_c else 0.0}


def specificity(
    scores: ArrayLike,
    conditions: ArrayLike,
    covariates: ArrayLike | None,
    groups: ArrayLike,
    *,
    target: str = "stress",
    seed: int = 20261130,
) -> SpecificityResult:
    """Separate a score's target-condition signal from alternative conditions.

    Parameters
    ----------
    scores:
        One score per window (for example out-of-fold stress probabilities, or a
        single feature such as heart rate).
    conditions:
        Condition label per window. Every label other than ``target`` is treated
        as a separate comparison condition (for example rest, exertion, amusement).
    covariates:
        Nuisance covariates per window used for AUROC_cond,OW (for example heart
        rate, accelerometer motion, signal quality). ``None`` skips the
        conditional estimate.
    groups:
        Participant identifier per window.
    target:
        Name of the target condition.
    seed:
        Seed for participant-level bootstrap intervals.

    Examples
    --------
    >>> result = specificity([0.1, 0.8, 0.2, 0.7], ["rest", "stress"] * 2,
    ...                      None, ["A", "A", "B", "B"])
    >>> float(result.table.loc[0, "auroc_pooled"])
    1.0
    """
    s = float_vector(scores, "scores")
    c = identifiers(conditions, "conditions", len(s)).astype(str)
    raw_groups = identifiers(groups, "groups", len(s))
    g, participants = pd.factorize(raw_groups, sort=True)
    X = None if covariates is None else feature_matrix(covariates, "covariates", len(s))
    if target not in set(c):
        raise ValueError(f"target condition {target!r} not found in conditions")
    if len(set(c)) < 2:
        raise ValueError("conditions must include at least one comparison condition")
    rows, pp_rows = [], []
    for comp in sorted(set(c) - {target}):
        m = np.isin(c, [target, comp])
        y = (c[m] == target).astype(int)
        gm = g[m]
        per = {}
        for subj in np.unique(gm):
            k = gm == subj
            if len(np.unique(y[k])) == 2:
                per[subj] = roc_auc_score(y[k], s[m][k])
        summ: Summary = summarize(np.fromiter(per.values(), float), seed=seed)
        row = {"target": target, "comparison": comp, "n_windows": int(m.sum()),
               "auroc_pooled": float(roc_auc_score(y, s[m])), **summ.as_dict("auroc_within_")}
        if X is not None:
            row.update(conditional_ow_auroc(s[m], y, X[m], raw_groups[m]))
        rows.append(row)
        pp_rows += [{"comparison": comp, "participant": participants[k], "auroc": v} for k, v in per.items()]
    return SpecificityResult(pd.DataFrame(rows), pd.DataFrame(pp_rows))

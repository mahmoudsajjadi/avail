"""Validation coverage of public cohorts for a target psychological claim (AVAIL Axis 4 support).

A model trained or evaluated on a cohort can only support claims that the
cohort's design can test. :func:`coverage` maps each cohort onto a list of
design requirements for a target claim and reports which requirements are met,
which cohorts meet them, and which requirements no cohort meets.

The bundled atlas (``avail_physio/data/atlas.csv``) records, per cohort, the
source of each entry and its verification status. Entries marked
``NEEDS_VERIFICATION`` were taken from the project blueprint and have not yet
been checked against the dataset files or documentation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources

import pandas as pd

REQUIREMENTS: dict[str, dict[str, str]] = {
    "psychological stress": {
        "target_condition": "Induced or reported psychological stress condition",
        "rest_contrast": "Calm rest or baseline condition",
        "physical_arousal_control": "Physical exertion condition (separates metabolic from psychological arousal)",
        "valence_control": "Non-stress affective arousal condition (for example amusement)",
        "cognitive_load_control": "Non-social cognitive task condition (for example n-back or Stroop)",
        "reference_ecg": "Synchronized chest ECG reference (enables reference-sensitive lift M)",
        "self_report": "Self-reported stress or affect per condition (manipulation check)",
        "counterbalanced_order": "Condition order counterbalanced or randomized (protocol-order checks)",
        "multi_device_ppg": "Two or more wrist PPG devices worn simultaneously",
        "ambulatory": "Recordings outside the laboratory",
        "n_ge_30": "At least 30 participants with usable PPG",
    },
    "physiological arousal": {
        "target_condition": "Induced arousal condition (stress or exertion)",
        "rest_contrast": "Calm rest or baseline condition",
        "physical_arousal_control": "Physical exertion condition",
        "reference_ecg": "Synchronized chest ECG reference",
        "n_ge_30": "At least 30 participants with usable PPG",
    },
}


@dataclass
class CoverageResult:
    """Design coverage for a claim across the supplied cohorts."""

    claim: str
    matrix: pd.DataFrame  # cohorts x requirements (bool)
    by_requirement: pd.DataFrame  # requirement, description, n_cohorts, cohorts
    by_cohort: pd.DataFrame  # cohort, n_met, share_met, missing

    @property
    def gaps(self) -> list[str]:
        """Requirements that no cohort in the atlas meets."""
        return self.by_requirement.loc[self.by_requirement["n_cohorts"] == 0, "requirement"].tolist()


def load_atlas() -> pd.DataFrame:
    """Return the bundled cohort atlas."""
    with resources.files("avail_physio.data").joinpath("atlas.csv").open("r", encoding="utf-8") as f:
        return pd.read_csv(f)


def coverage(
    dataset_metadata: pd.DataFrame | Sequence[Mapping[str, object]] | None = None,
    target_claim: str = "psychological stress",
) -> CoverageResult:
    """Score cohorts against the design requirements for ``target_claim``.

    Parameters
    ----------
    dataset_metadata:
        One row per cohort with a ``cohort`` column and one boolean (or 0/1)
        column per requirement key in ``REQUIREMENTS[target_claim]``. Missing
        requirement columns count as not met. ``None`` uses the bundled atlas.
    target_claim:
        A key of REQUIREMENTS.

    Examples
    --------
    >>> result = coverage([{"cohort": "Example", "reference_ecg": True}])
    >>> bool(result.matrix.loc["Example", "reference_ecg"])
    True
    """
    if target_claim not in REQUIREMENTS:
        raise KeyError(f"unknown claim {target_claim!r}; choose from {sorted(REQUIREMENTS)}")
    meta = load_atlas() if dataset_metadata is None else pd.DataFrame(dataset_metadata)
    if "cohort" not in meta.columns:
        raise ValueError("dataset_metadata needs a 'cohort' column")
    if meta.empty:
        raise ValueError("dataset_metadata must contain at least one cohort")
    cohort = meta["cohort"].astype("string")
    if cohort.isna().any() or cohort.str.strip().eq("").any() or cohort.duplicated().any():
        raise ValueError("cohort names must be unique and non-empty")
    reqs = REQUIREMENTS[target_claim]
    mat = pd.DataFrame(index=meta["cohort"].astype(str))
    for key in reqs:
        col = meta[key] if key in meta.columns else pd.Series(False, index=meta.index)
        mat[key] = col.fillna(False).astype(str).str.lower().isin(["true", "1", "1.0", "yes"]).to_numpy()
    by_req = pd.DataFrame([
        {"requirement": k, "description": d, "n_cohorts": int(mat[k].sum()), "cohorts": ", ".join(mat.index[mat[k]])}
        for k, d in reqs.items()
    ])
    by_cohort = pd.DataFrame([
        {"cohort": c, "n_met": int(mat.loc[c].sum()), "share_met": float(mat.loc[c].mean()),
         "missing": ", ".join(k for k in reqs if not mat.loc[c, k])}
        for c in mat.index
    ]).sort_values("n_met", ascending=False, kind="stable").reset_index(drop=True)
    return CoverageResult(target_claim, mat, by_req, by_cohort)

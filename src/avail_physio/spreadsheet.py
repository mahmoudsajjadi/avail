"""Turn a user's spreadsheet into AVAIL inputs, with plain-English data checks.

Used by AVAIL Lab's "Test Your Own Spreadsheet" tab, and usable directly::

    roles = guess_roles(df)
    prep = prepare(df, **roles, target="stress")
    if prep.ok:
        lift = incremental_lift(prep.labels, prep.ai, prep.wearable, prep.reference, prep.groups)

Every problem is reported as a sentence a non-programmer can act on. ``errors`` stop the
analysis; ``warnings`` are allowed but shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MIN_PARTICIPANTS = 5
RECOMMENDED_PARTICIPANTS = 10
COMPARISON_WORDS = ("rest", "baseline", "neutral", "calm", "low", "control", "relax", "0", "no")

_PATTERNS = {
    "participant": r"participant|subject|^id$|_id$|person|^pid",
    "condition": r"condition|label|state|class|group|task",
    "wearable": r"wearable|wrist|baseline|watch|device|ppg_hr|^hr",
    "reference": r"reference|ecg|clean|chest|gold",
    "ai": r"ai_|model|score|embedding|feature|pred|prob",
}


def guess_roles(df: pd.DataFrame) -> dict:
    """Guess which columns play which role from their names (the user can override every guess)."""
    cols = list(df.columns)
    lower = {c: str(c).lower() for c in cols}

    def first(pattern: str, exclude: set) -> str | None:
        return next((c for c in cols if c not in exclude and re.search(pattern, lower[c])), None)

    participant = first(_PATTERNS["participant"], set())
    condition = first(_PATTERNS["condition"], {participant})
    used = {participant, condition}
    reference = [c for c in cols if c not in used and re.search(_PATTERNS["reference"], lower[c])]
    used |= set(reference)
    ai = [c for c in cols if c not in used and re.search(_PATTERNS["ai"], lower[c])]
    used |= set(ai)
    wearable = [c for c in cols if c not in used and re.search(_PATTERNS["wearable"], lower[c])]
    return {"participant": participant, "condition": condition, "wearable": wearable, "reference": reference, "ai": ai}


def default_target(values) -> object:
    """Pick the condition most likely to be the 'target' (for example stress rather than rest)."""
    vals = list(pd.unique(pd.Series(list(values)).dropna()))
    for v in vals:
        if not any(w == str(v).strip().lower() or str(v).strip().lower().startswith(w) for w in COMPARISON_WORDS):
            return v
    return vals[-1] if vals else None


@dataclass
class Prepared:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    labels: np.ndarray | None = None
    groups: np.ndarray | None = None
    wearable: np.ndarray | None = None
    reference: np.ndarray | None = None
    ai: np.ndarray | None = None
    n_rows: int = 0
    n_participants: int = 0
    target: object = None
    comparison: object = None

    @property
    def ok(self) -> bool:
        return not self.errors


def prepare(df: pd.DataFrame, participant: str | None, condition: str | None, wearable: list, reference: list,
            ai: list, target: object = None, comparison: object = None) -> Prepared:
    """Validate the column mapping and return arrays ready for :func:`incremental_lift`."""
    out = Prepared()
    if participant is None or participant not in df:
        out.errors.append("Choose the column that identifies each participant.")
    if condition is None or condition not in df:
        out.errors.append("Choose the column that says which condition each row belongs to.")
    if not wearable:
        out.errors.append("Choose at least one wearable baseline column (for example wrist heart rate).")
    if not ai:
        out.errors.append("Choose at least one AI score column.")
    roles = {"participant": [participant], "condition": [condition], "wearable baseline": wearable,
             "clean reference": reference, "AI score": ai}
    seen: dict = {}
    for role, cols in roles.items():
        for c in cols or []:
            if c is None:
                continue
            if c in seen:
                out.errors.append(f"Column '{c}' is used twice (as {seen[c]} and as {role}); each column can have one role.")
            seen[c] = role
    if out.errors:
        return out

    numeric = list(wearable) + list(reference) + list(ai)
    for c in numeric:
        if not pd.api.types.is_numeric_dtype(df[c]):
            converted = pd.to_numeric(df[c], errors="coerce")
            bad = int(converted.isna().sum() - df[c].isna().sum())
            if bad > 0:
                out.errors.append(f"Column '{c}' has {bad} entries that are not numbers (for example text); "
                                  "measurement and score columns must contain numbers only.")
    if out.errors:
        return out

    values = list(pd.unique(df[condition].dropna()))
    if len(values) < 2:
        out.errors.append(f"The condition column '{condition}' has only one value ({values[0] if values else 'none'}); "
                          "two conditions are needed to compare.")
        return out
    target = default_target(values) if target is None else target
    if comparison is None:
        others = [v for v in values if v != target]
        comparison = others[0]
        if len(values) > 2:
            out.warnings.append(f"The condition column has {len(values)} different values. Only '{target}' versus "
                                f"'{comparison}' is compared; rows with other conditions are left out.")
    if target == comparison:
        out.errors.append("The target and comparison conditions must be different.")
        return out
    out.target, out.comparison = target, comparison

    d = df[df[condition].isin([target, comparison])].copy()
    for c in numeric:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    used = [participant, condition] + numeric
    missing = int(d[used].isna().any(axis=1).sum())
    if missing:
        share = missing / max(1, len(d))
        out.warnings.append(f"{missing} rows ({share:.0%}) have empty cells in the chosen columns and were left out.")
    d = d.dropna(subset=used)
    both = d.groupby(participant)[condition].nunique()
    single = both[both < 2].index
    if len(single):
        out.warnings.append(f"{len(single)} participant(s) have rows from only one condition and cannot be compared "
                            f"within themselves; they are left out ({', '.join(map(str, list(single)[:5]))}"
                            f"{', ...' if len(single) > 5 else ''}).")
        d = d[~d[participant].isin(single)]
    n_part = d[participant].nunique()
    if n_part < MIN_PARTICIPANTS:
        out.errors.append(f"Only {n_part} participant(s) have both conditions; at least {MIN_PARTICIPANTS} are needed "
                          "because every participant is held out once to test the model on new people.")
        return out
    if n_part < RECOMMENDED_PARTICIPANTS:
        out.warnings.append(f"Only {n_part} participants: results will have wide confidence intervals. "
                            f"{RECOMMENDED_PARTICIPANTS} or more is better.")
    if not reference:
        out.warnings.append("No clean reference column was chosen, so AVAIL can say whether the AI beats the wearable, "
                            "but not whether it reads the mind or only cleans up the sensor.")
    for c in numeric:
        if d[c].std() == 0:
            out.warnings.append(f"Column '{c}' has the same value in every row and carries no information.")
    out.labels = (d[condition] == target).astype(int).to_numpy()
    out.groups = d[participant].astype(str).to_numpy()
    out.wearable = d[list(wearable)].to_numpy(float)
    out.reference = d[list(reference)].to_numpy(float) if reference else None
    out.ai = d[list(ai)].to_numpy(float)
    out.n_rows, out.n_participants = len(d), n_part
    return out

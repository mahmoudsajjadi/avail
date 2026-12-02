"""Known-ground-truth simulation of measurement lift versus outcome lift.

Four scenarios for a representation Z added to a degraded reference baseline
B_r^sigma = true physiology + reference noise + N(0, sigma^2):

    A  Z carries no relevant information
    B  Z carries a better measurement of the same physiology (measurement-only lift)
    C  Z carries outcome information that is independent of the physiology
    D  Z carries both

Delta(sigma) = R(B_r^sigma) - R(B_r^sigma, Z) in participant-balanced held-out
log loss. Under B, Delta grows with sigma from about 0: the lift exists only
because the baseline is measured badly. Under C, Delta stays positive at
sigma = 0. The reference pipeline is ``code/scripts/run_simulation_scenarios.py``;
this module reproduces it (same seed, same draws) so figures and the demo app
use identical numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .lift import ProbeConfig, loso_predict, per_participant_logloss

SCENARIOS = {
    "A": "No relevant information",
    "B": "Measurement improvement only",
    "C": "Additional outcome information",
    "D": "Measurement improvement + outcome information",
}


def simulate_scenario(scenario: str, sigma_grid: list[float], n_subj: int = 30, n_per: int = 60, seed: int = 42) -> pd.DataFrame:
    """Return Delta(sigma) with participant-level SE for one scenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {sorted(SCENARIOS)}")
    rng = np.random.default_rng(seed)
    n = n_subj * n_per
    groups = np.repeat(np.arange(n_subj), n_per)
    subj_base = rng.normal(0.0, 0.5, size=n_subj)[groups]
    phys_true = subj_base + rng.normal(0.0, 1.0, size=n)
    construct_extra = rng.normal(0.0, 1.0, size=n)
    logits = 1.3 * phys_true + 1.1 * construct_extra
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits)))
    b_r_clean = phys_true + rng.normal(0.0, 0.10, size=n)
    Z = rng.normal(0.0, 1.0, size=(n, 8))
    if scenario == "B":
        Z[:, 0] = phys_true + rng.normal(0.0, 0.25, size=n)
    elif scenario == "C":
        Z[:, 0] = construct_extra + rng.normal(0.0, 0.35, size=n)
    elif scenario == "D":
        Z[:, 0] = phys_true + rng.normal(0.0, 0.25, size=n)
        Z[:, 1] = construct_extra + rng.normal(0.0, 0.35, size=n)
    probe = ProbeConfig(pca_k=10_000, C=1.0)  # the simulation probe uses no PCA and C = 1
    rows = []
    for sig in sigma_grid:
        b = (b_r_clean + rng.normal(0.0, sig, size=n))[:, None]
        base = per_participant_logloss(y, loso_predict(b, None, y, groups, probe), groups)
        comb = per_participant_logloss(y, loso_predict(np.hstack([b, Z]), None, y, groups, probe), groups)
        d = (base - comb).to_numpy()
        rows.append({"scenario": scenario, "sigma": float(sig), "delta": float(d.mean()),
                     "se": float(d.std(ddof=1) / np.sqrt(len(d)))})
    return pd.DataFrame(rows)

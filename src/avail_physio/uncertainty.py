"""Participant-level uncertainty summaries used throughout AVAIL.

Every summary treats the participant as the unit of analysis: the input is one
value per participant (for example a per-participant log-loss difference), and
the output reports the mean, the participant-level standard error, a paired
t interval, and a BCa bootstrap interval resampling participants.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Summary:
    """Mean of per-participant values with participant-level uncertainty."""

    mean: float
    se: float
    t_lo: float
    t_hi: float
    bca_lo: float
    bca_hi: float
    n: int

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        return {f"{prefix}{k}": v for k, v in asdict(self).items()}

    def fmt(self, digits: int = 4) -> str:
        return (
            f"{self.mean:+.{digits}f} (SE {self.se:.{digits}f}; "
            f"95% t-CI [{self.t_lo:+.{digits}f}, {self.t_hi:+.{digits}f}]; "
            f"BCa [{self.bca_lo:+.{digits}f}, {self.bca_hi:+.{digits}f}]; n={self.n})"
        )


def summarize(values: np.ndarray, *, n_boot: int = 10_000, seed: int = 20261130, level: float = 0.95) -> Summary:
    """Summarize per-participant values.

    Parameters
    ----------
    values:
        One value per participant. Non-finite values are dropped.
    n_boot:
        Number of bootstrap resamples for the BCa interval.
    seed:
        Seed for the bootstrap generator (recorded so intervals are reproducible).
    level:
        Confidence level for both intervals.
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        nan = float("nan")
        return Summary(nan, nan, nan, nan, nan, nan, 0)
    mean = float(x.mean())
    if n < 2:
        return Summary(mean, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), n)
    se = float(x.std(ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.5 + level / 2.0, df=n - 1))
    t_lo, t_hi = mean - tcrit * se, mean + tcrit * se
    if np.allclose(x, x[0]):
        bca_lo = bca_hi = mean
    else:
        res = stats.bootstrap(
            (x,), np.mean, n_resamples=n_boot, confidence_level=level,
            method="BCa", random_state=np.random.default_rng(seed),
        )
        bca_lo, bca_hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
    return Summary(mean, se, float(t_lo), float(t_hi), bca_lo, bca_hi, n)

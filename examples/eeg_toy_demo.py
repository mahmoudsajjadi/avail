"""Contrast simulated workload information with ocular and muscle artifact in EEG.

Run from the project root: python code/examples/eeg_toy_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from avail_physio import incremental_lift  # noqa: E402

SEED = 721
N_PARTICIPANTS, WINDOWS_PER_PARTICIPANT = 12, 36
FS, WINDOW_S = 128, 2
OUTPUT = CODE / "results" / "eeg_toy_demo.csv"


def log_band_power(traces: np.ndarray, low: float, high: float) -> np.ndarray:
    taper = np.hanning(traces.shape[-1])
    frequencies = np.fft.rfftfreq(traces.shape[-1], d=1 / FS)
    spectrum = np.abs(np.fft.rfft(traces * taper, axis=-1)) ** 2
    return np.log(np.maximum(spectrum[:, (frequencies >= low) & (frequencies <= high)].sum(axis=1), 1e-12))


def simulate() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(SEED)
    groups = np.repeat(np.arange(N_PARTICIPANTS), WINDOWS_PER_PARTICIPANT)
    balanced = np.repeat([0, 1], WINDOWS_PER_PARTICIPANT // 2)
    labels = np.concatenate([rng.permutation(balanced) for _ in range(N_PARTICIPANTS)])
    n = len(labels)
    sec = np.arange(WINDOW_S * FS) / FS

    def amplitude(shift: float, noise: float) -> np.ndarray:
        participant_offset = rng.normal(0, 0.18, N_PARTICIPANTS)[groups]
        return np.exp(shift * labels + participant_offset + rng.normal(0, noise, n))[:, None]

    def oscillation(freq: float) -> np.ndarray:
        return np.sin(2 * np.pi * freq * sec + rng.uniform(0, 2 * np.pi, n)[:, None])

    cortex = amplitude(0.52, 0.55) * oscillation(6) + amplitude(-0.45, 0.55) * oscillation(10)
    blink_time = rng.uniform(0.6, 1.4, n)[:, None]
    ocular = 4 * amplitude(0.7, 0.85) * np.exp(-0.5 * ((sec - blink_time) / 0.08) ** 2)
    muscle = amplitude(0.65, 0.80) * (oscillation(30) + oscillation(36) + oscillation(42)) / np.sqrt(3)
    scalp = cortex + ocular + muscle + rng.normal(0, 0.15, (n, len(sec)))

    # Synthetic EOG and EMG references measure the two nuisance sources separately.
    reference = np.column_stack([log_band_power(ocular, 0.5, 3), log_band_power(muscle, 28, 45)])
    noisy = reference + rng.normal(0, 2.5, reference.shape)
    artifact = np.column_stack([log_band_power(scalp, 0.5, 3), log_band_power(scalp, 28, 45)])
    mixed = np.column_stack([artifact, log_band_power(scalp, 5, 7), log_band_power(scalp, 9, 11)])
    return labels, groups, noisy, reference, {"artifact bands": artifact, "artifact and workload bands": mixed}


def main() -> None:
    labels, groups, noisy, reference, representations = simulate()
    rows = []
    for name, features in representations.items():
        lift = incremental_lift(labels, features, noisy, reference, groups, seed=SEED, n_boot=2_000)
        row = lift.to_frame().assign(
            representation=name, seed=SEED, sample_hz=FS, window_seconds=WINDOW_S,
        )
        rows.append(row)
        print(f"{name}: noisy lift {lift.delta_w.mean:+.4f}, reference lift {lift.delta_r.mean:+.4f}, "
              f"M {lift.M.mean:+.4f} [{lift.M.t_lo:+.4f}, {lift.M.t_hi:+.4f}]")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(OUTPUT, index=False)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()

"""Generate a synthetic AVAIL Card in PNG and Markdown without PyTorch.

Run from the project root: python code/examples/avail_5min_demo.py --output-dir code/examples
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avail_physio import AVAILCard, coverage, incremental_lift  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    n_participants, windows_per_participant = 8, 24
    groups = np.repeat(np.arange(n_participants), windows_per_participant)
    n_windows = len(groups)
    heart = rng.normal(0, 0.5, n_participants)[groups] + rng.normal(0, 1, n_windows)
    extra = rng.normal(0, 1, n_windows)
    labels = rng.binomial(1, 1 / (1 + np.exp(-(1.3 * heart + 1.1 * extra))))
    wrist = (heart + rng.normal(0, 1.5, n_windows))[:, None]
    reference = (heart + rng.normal(0, 0.1, n_windows))[:, None]
    measurement = np.column_stack(
        [heart + rng.normal(0, 0.25, n_windows), rng.normal(0, 1, (n_windows, 5))]
    )
    lift = incremental_lift(labels, measurement, wrist, reference, groups, n_boot=500)
    card = AVAILCard("Z_meas (synthetic)", "synthetic cohort", "label 1 vs 0", lift,
                     coverage=coverage(target_claim="psychological stress"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    png_path = args.output_dir / "avail_card_demo.png"
    md_path = args.output_dir / "avail_card_demo.md"
    card.to_figure().savefig(png_path, dpi=140, bbox_inches="tight")
    md_path.write_text(card.to_markdown(), encoding="utf-8")
    print(f"Wrote {png_path} and {md_path}")


if __name__ == "__main__":
    main()

"""Use AVAIL without a reference sensor and compare explicit Gaussian scenarios."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avail_physio import AVAILCard, ReliabilityAssumptions, audit


def main() -> None:
    rng = np.random.default_rng(725)
    groups = np.repeat(np.arange(30), 15)
    latent = rng.normal(size=len(groups))
    outcome = 1.2 * latent + rng.normal(0, 0.5, len(groups))
    operational = latent + rng.normal(0, 0.8, len(groups))
    representation = latent + rng.normal(0, 0.4, len(groups))
    scenarios = ReliabilityAssumptions(sigma=(0, 0.4, 0.8, 1.2), tau=0.4, beta=1.2)
    result = audit(outcome, representation, operational, groups=groups, task="regression",
                   loss="mse", reliability=scenarios)
    card = AVAILCard.from_audit(
        result, model_name="Synthetic auxiliary sensor", dataset="Simulated repeated measures",
        task="Continuous outcome", claim="An auxiliary sensor may improve prediction over a noisy operational sensor.",
        measurement="The audit sees the operational sensor and the auxiliary features.",
        alternative_explanations="The scenario parameters are supplied by the tutorial and would require justification in a real study.",
    )
    print(card.to_markdown())
    print(result.reliability_curve.to_string(index=False))


if __name__ == "__main__":
    main()

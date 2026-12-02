"""Audit synthetic IMU gait features for continuous speed and binary slow-gait labels."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avail_physio import AVAILCard, audit


def main() -> None:
    rng = np.random.default_rng(721)
    groups = np.repeat(np.arange(24), 12)
    speed = 1.2 + np.repeat(rng.normal(0, 0.18, 24), 12) + rng.normal(0, 0.16, len(groups))
    outcome = speed + rng.normal(0, 0.06, len(groups))
    low_cost_imu = speed + rng.normal(0, 0.28, len(groups))
    walkway = speed + rng.normal(0, 0.04, len(groups))
    stride_features = np.column_stack((speed + rng.normal(0, 0.09, len(groups)),
                                      0.8 * speed + rng.normal(0, 0.14, len(groups))))
    for y, task, loss in ((outcome, "regression", "mse"), (outcome < 1.2, "classification", "brier")):
        result = audit(y, stride_features, low_cost_imu, walkway, groups=groups, task=task, loss=loss)
        card = AVAILCard.from_audit(
            result, model_name="Synthetic IMU stride features", dataset="Simulated gait", task=task,
            claim="Stride features may improve gait prediction beyond low-cost sensor readings.",
            measurement="The outcome, operational sensor and walkway analogue share latent gait speed.",
            generalization="Each held-out unit is a simulated participant.",
        )
        print(card.to_markdown())


if __name__ == "__main__":
    main()

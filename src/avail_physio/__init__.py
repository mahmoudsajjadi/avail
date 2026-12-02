"""AVAIL: Assessing Validity and Incremental Lift in physiological foundation models.

Public API (NumPy / pandas / scikit-learn only; no PyTorch dependency):

    incremental_lift(labels, embeddings, baseline, reference, groups, degradation_levels=None)
    from_predictions(labels, groups, wrist, wrist_plus_model, **reference_predictions)
    specificity(scores, conditions, covariates, groups)
    coverage(dataset_metadata=None, target_claim="psychological stress")
    AVAILCard(model_name, dataset, task, lift, specificity=None, coverage=None)
    plain_verdict(lift)                                    -> Verdict(level, headline, explanation)
    ppg_bench_adapter(baseline_files, model_files, ...)    -> LiftResult from PPG-Bench prediction files
"""

from .adapters import ppg_bench_adapter
from .audit import AuditResult, ReliabilityAssumptions, audit, gaussian_reliability_lift
from .card import AVAILCard, Verdict, plain_verdict
from .coverage import REQUIREMENTS, CoverageResult, coverage, load_atlas
from .interpretation import RankingReversal, ReferenceErrorBounds, ranking_reversal_check, reference_error_bounds
from .lift import LiftResult, ProbeConfig, from_predictions, incremental_lift
from .specificity import SpecificityResult, conditional_ow_auroc, specificity
from .theory import (
    ReferenceQualityLadder, TippingPoint, continuous_information_bounds,
    reference_quality_ladder, tipping_point_analysis,
)
from .uncertainty import Summary, summarize

__version__ = "0.1.0"

__all__ = [
    "AVAILCard", "CoverageResult", "LiftResult", "ProbeConfig", "REQUIREMENTS", "SpecificityResult", "Summary", "Verdict",
    "conditional_ow_auroc", "coverage", "from_predictions", "incremental_lift", "load_atlas", "plain_verdict",
    "AuditResult", "ReliabilityAssumptions", "audit", "gaussian_reliability_lift",
    "RankingReversal", "ReferenceErrorBounds", "ranking_reversal_check", "reference_error_bounds",
    "ReferenceQualityLadder", "TippingPoint", "continuous_information_bounds",
    "reference_quality_ladder", "tipping_point_analysis",
    "ppg_bench_adapter", "specificity", "summarize", "__version__",
]

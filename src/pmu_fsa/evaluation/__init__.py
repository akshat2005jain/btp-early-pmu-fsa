"""Evaluation benchmarks for window sensitivity, OOD, noise, latency, statistics, interpretability, threshold validation, grouped CV, COI gap, and detection delay."""

from pmu_fsa.evaluation.sensitivity import WindowSensitivityBenchmark, split_scenarios_by_partition
from pmu_fsa.evaluation.ood_generalization import OODGeneralizationBenchmark
from pmu_fsa.evaluation.noise_stress import (
    DEFAULT_MATCHED_NOISE_LEVELS_HZ,
    MeasurementNoiseBenchmark,
)
from pmu_fsa.evaluation.latency import LatencyBenchmark, collect_hardware_software_info
from pmu_fsa.evaluation.statistical_tests import (
    paired_bootstrap_ci,
    paired_model_comparison_test,
    compare_all_models_statistical,
    LearningCurveEvaluator,
    MultiSeedStabilityEvaluator,
)
from pmu_fsa.evaluation.interpretability import (
    InterpretabilityAnalyzer,
    CANONICAL_14_FEATURES,
    FEATURE_GROUP_INDICES,
)
from pmu_fsa.evaluation.threshold_validation import (
    ValidationThresholdSelector,
    bayes_optimal_threshold,
    clopper_pearson_upper_bound,
    select_validation_thresholds,
)
from pmu_fsa.evaluation.grouped_cv import (
    GroupedCVEvaluator,
    build_reliability_bins_table,
    nested_tune_ridge_alpha,
)
from pmu_fsa.evaluation.coi_gap import (
    COIPMuGapAnalyzer,
    COIPMugapAnalyzer,
    compute_scenario_coi_pmu_metrics,
)
from pmu_fsa.evaluation.detection_delay import (
    DetectionDelayBenchmark,
    compute_pre_event_baseline_hz,
    extract_delayed_features_batch,
)

__all__ = [
    "WindowSensitivityBenchmark",
    "split_scenarios_by_partition",
    "OODGeneralizationBenchmark",
    "DEFAULT_MATCHED_NOISE_LEVELS_HZ",
    "MeasurementNoiseBenchmark",
    "LatencyBenchmark",
    "collect_hardware_software_info",
    "paired_bootstrap_ci",
    "paired_model_comparison_test",
    "compare_all_models_statistical",
    "LearningCurveEvaluator",
    "MultiSeedStabilityEvaluator",
    "InterpretabilityAnalyzer",
    "CANONICAL_14_FEATURES",
    "FEATURE_GROUP_INDICES",
    "ValidationThresholdSelector",
    "bayes_optimal_threshold",
    "clopper_pearson_upper_bound",
    "select_validation_thresholds",
    "GroupedCVEvaluator",
    "build_reliability_bins_table",
    "nested_tune_ridge_alpha",
    "COIPMuGapAnalyzer",
    "COIPMugapAnalyzer",
    "compute_scenario_coi_pmu_metrics",
    "DetectionDelayBenchmark",
    "compute_pre_event_baseline_hz",
    "extract_delayed_features_batch",
]

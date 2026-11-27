"""
Experiments package for Candy Crush AI.
Exposes experiment runner, metrics, statistical tools, and plotting utilities.
"""

from experiments.metrics import GameResult, AgentSummary, summarize_results
from experiments.statistics import (
    compute_paired_comparison,
    apply_holm_bonferroni,
    compute_feature_correlation_matrix,
)
from experiments.runner import (
    run_single_game,
    save_results_to_csv,
    run_experiment_e1,
    run_experiment_e2,
    run_experiment_e3,
    run_experiment_e4,
    run_experiment_e5,
)
from experiments.plots import (
    plot_average_scores,
    plot_score_distributions,
    plot_depth_vs_time,
    plot_k_vs_score,
    plot_beam_width_vs_time,
    plot_ablation_comparison,
    plot_cascade_contributions,
)

__all__ = [
    "GameResult",
    "AgentSummary",
    "summarize_results",
    "compute_paired_comparison",
    "apply_holm_bonferroni",
    "compute_feature_correlation_matrix",
    "run_single_game",
    "save_results_to_csv",
    "run_experiment_e1",
    "run_experiment_e2",
    "run_experiment_e3",
    "run_experiment_e4",
    "run_experiment_e5",
    "plot_average_scores",
    "plot_score_distributions",
    "plot_depth_vs_time",
    "plot_k_vs_score",
    "plot_beam_width_vs_time",
    "plot_ablation_comparison",
    "plot_cascade_contributions",
]

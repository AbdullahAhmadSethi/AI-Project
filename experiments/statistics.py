"""
Statistical analysis tools for Candy Crush AI experiments.
Calculates paired win rates, mean differences, 95% bootstrap confidence intervals,
paired t-tests, Wilcoxon signed-rank tests, Cohen's d effect sizes, and Holm corrections.
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from scipy import stats

from experiments.metrics import GameResult


def compute_paired_comparison(
    results_a: List[GameResult],
    results_b: List[GameResult],
    bootstrap_iterations: int = 1000,
    confidence_level: float = 0.95
) -> Dict[str, Any]:
    """
    PERFORMS RIGOROUS PAIRED STATISTICAL COMPARISON BETWEEN AGENT A AND AGENT B
    EVALUATED ON THE SAME RANDOM SEEDS.
    """
    # MATCH RESULTS BY SEED
    dict_b = {r.seed: r.final_score for r in results_b}
    paired_a = []
    paired_b = []

    for r_a in results_a:
        if r_a.seed in dict_b:
            paired_a.append(r_a.final_score)
            paired_b.append(dict_b[r_a.seed])

    scores_a = np.array(paired_a, dtype=float)
    scores_b = np.array(paired_b, dtype=float)
    n = len(scores_a)

    if n == 0:
        raise ValueError("No common seeds found between the two agent results.")

    # 1. PAIRED WIN RATE (A WINS: 1.0, TIE: 0.5, B WINS: 0.0)
    wins = np.sum(scores_a > scores_b)
    ties = np.sum(scores_a == scores_b)
    win_rate = (wins + 0.5 * ties) / float(n)

    # 2. PAIRED DIFFERENCES
    differences = scores_a - scores_b
    mean_diff = float(np.mean(differences))
    std_diff = float(np.std(differences, ddof=1)) if n > 1 else 0.0

    # 3. 95% BOOTSTRAP CONFIDENCE INTERVAL FOR MEAN DIFFERENCE
    rng = np.random.default_rng(12345)
    bootstrap_means = np.empty(bootstrap_iterations)
    for i in range(bootstrap_iterations):
        sample = rng.choice(differences, size=n, replace=True)
        bootstrap_means[i] = np.mean(sample)

    alpha = 1.0 - confidence_level
    ci_lower = float(np.percentile(bootstrap_means, 100 * (alpha / 2.0)))
    ci_upper = float(np.percentile(bootstrap_means, 100 * (1.0 - alpha / 2.0)))

    # 4. PAIRED T-TEST
    if n > 1 and std_diff > 1e-6:
        t_stat, p_val_t = stats.ttest_rel(scores_a, scores_b)
    else:
        t_stat, p_val_t = 0.0, 1.0

    # 5. WILCOXON SIGNED-RANK TEST
    if n > 1 and np.any(differences != 0):
        try:
            w_stat, p_val_wilcoxon = stats.wilcoxon(scores_a, scores_b)
        except Exception:
            w_stat, p_val_wilcoxon = 0.0, 1.0
    else:
        w_stat, p_val_wilcoxon = 0.0, 1.0

    # 6. COHEN'S D EFFECT SIZE
    cohen_d = (mean_diff / std_diff) if std_diff > 1e-6 else 0.0

    return {
        "n_pairs": n,
        "agent_a": results_a[0].agent_name,
        "agent_b": results_b[0].agent_name,
        "win_rate_a": win_rate,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "t_statistic": float(t_stat),
        "p_value_t": float(p_val_t),
        "wilcoxon_stat": float(w_stat),
        "p_value_wilcoxon": float(p_val_wilcoxon),
        "cohens_d": float(cohen_d),
    }


def apply_holm_bonferroni(p_values: List[float], alpha: float = 0.05) -> List[Tuple[float, bool]]:
    """
    APPLIES HOLM-BONFERRONI STEP-DOWN CORRECTION FOR MULTIPLE HYPOTHESIS TESTING.
    RETURNS A LIST OF (adjusted_p_value, is_significant) IN ORIGINAL ORDER.
    """
    m = len(p_values)
    if m == 0:
        return []

    # SORT P-VALUES WHILE PRESERVING ORIGINAL INDICES
    sorted_pairs = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    significant = [False] * m

    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(sorted_pairs):
        # HOLM FORMULA: ADJ_P = MIN(1, (M - RANK) * P)
        adj_p = min(1.0, (m - rank) * p_val)
        adj_p = max(adj_p, running_max)  # MONOTONICITY ENFORCEMENT
        running_max = adj_p

        adjusted[orig_idx] = float(adj_p)
        significant[orig_idx] = bool(adj_p <= alpha)

    return list(zip(adjusted, significant))


def compute_feature_correlation_matrix(feature_data: Dict[str, List[float]]) -> Dict[str, Any]:
    """
    COMPUTES PEARSON CORRELATION MATRIX ACROSS HEURISTIC FEATURES ON TRAINING BOARDS.
    USED FOR EXPERIMENT E3 (FEATURE ABLATION & CORRELATION ANALYSIS).
    """
    feature_names = list(feature_data.keys())
    data_matrix = np.column_stack([feature_data[name] for name in feature_names])
    corr_matrix = np.corrcoef(data_matrix, rowvar=False)

    return {
        "features": feature_names,
        "correlation_matrix": corr_matrix.tolist(),
    }

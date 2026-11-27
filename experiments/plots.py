"""
Plotting and visual reporting tools for Candy Crush AI.
Generates publication-quality charts using Matplotlib from actual experiment results:
  1. Average score by agent
  2. Final score distribution by agent (Box plot)
  3. Search depth vs. execution time
  4. Chance sample count vs. score
  5. Beam width vs. execution time
  6. Heuristic feature ablation comparison
  7. Cascade contribution by agent
"""

import os
from typing import Dict, List, Any
import numpy as np
import matplotlib
matplotlib.use("Agg")  # NON-INTERACTIVE BACKEND SUITABLE FOR HEADLESS EXECUTION
import matplotlib.pyplot as plt

from experiments.metrics import GameResult, AgentSummary
from config import RESULTS_GRAPHS_DIR


def ensure_graphs_dir():
    """CREATES GRAPHS DIRECTORY IF IT DOES NOT EXIST."""
    os.makedirs(RESULTS_GRAPHS_DIR, exist_ok=True)


def plot_average_scores(summaries: Dict[str, AgentSummary], filename: str = "fig1_average_scores.png") -> str:
    """FIG 1: BAR CHART OF AVERAGE SCORE BY AGENT WITH STANDARD ERROR BARS."""
    ensure_graphs_dir()
    filepath = os.path.join(RESULTS_GRAPHS_DIR, filename)

    names = list(summaries.keys())
    means = [s.mean_score for s in summaries.values()]
    stds = [s.std_score for s in summaries.values()]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(names, means, yerr=stds, capsize=5, color="#2b5c8f", edgecolor="black", alpha=0.85)

    plt.title("Candy Crush AI — Average Final Score by Agent", fontsize=14, fontweight="bold")
    plt.xlabel("AI Agent", fontsize=12)
    plt.ylabel("Mean Final Score", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, mean in zip(bars, means):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval / 2.0, f"{mean:.1f}", ha="center", va="center", color="white", fontweight="bold")

    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    return filepath


def plot_score_distributions(all_results: Dict[str, List[GameResult]], filename: str = "fig2_score_distributions.png") -> str:
    """FIG 2: BOX PLOT SHOWING SCORE DISTRIBUTIONS ACROSS AGENTS."""
    ensure_graphs_dir()
    filepath = os.path.join(RESULTS_GRAPHS_DIR, filename)

    labels = list(all_results.keys())
    data = [[r.final_score for r in all_results[name]] for name in labels]

    plt.figure(figsize=(10, 5))
    plt.boxplot(data, tick_labels=labels, patch_artist=True,
                boxprops=dict(facecolor="#5b9bd5", color="black"),
                medianprops=dict(color="#c00000", linewidth=2))

    plt.title("Candy Crush AI — Final Score Distribution by Agent", fontsize=14, fontweight="bold")
    plt.xlabel("AI Agent", fontsize=12)
    plt.ylabel("Final Score", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    return filepath


def plot_depth_vs_time(e2_results: Dict[str, List[GameResult]], filename: str = "fig3_depth_vs_time.png") -> str:
    """FIG 3: SEARCH DEPTH VERSUS AVERAGE EXECUTION TIME PER MOVE."""
    ensure_graphs_dir()
    filepath = os.path.join(RESULTS_GRAPHS_DIR, filename)

    # FILTER KEYS MATCHING DEPTH VARIATIONS (d=1 vs d=2)
    depths = []
    times = []
    for key, results in e2_results.items():
        if "d=1" in key or "d=2,K=3,N=6" in key:
            depth_val = 1 if "d=1" in key else 2
            avg_t = np.mean([r.avg_decision_time_sec for r in results])
            depths.append(depth_val)
            times.append(avg_t)

    sorted_indices = np.argsort(depths)
    depths = np.array(depths)[sorted_indices]
    times = np.array(times)[sorted_indices]

    plt.figure(figsize=(7, 4.5))
    plt.plot(depths, times, marker="o", linewidth=2, markersize=8, color="#c00000")
    plt.title("Expectimax — Search Depth vs. Decision Time per Move", fontsize=13, fontweight="bold")
    plt.xlabel("Search Depth (d)", fontsize=11)
    plt.ylabel("Avg Decision Time per Move (seconds)", fontsize=11)
    plt.xticks(depths)
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    return filepath


def plot_k_vs_score(e2_results: Dict[str, List[GameResult]], filename: str = "fig4_k_vs_score.png") -> str:
    """FIG 4: CHANCE SAMPLES K VERSUS AVERAGE SCORE."""
    ensure_graphs_dir()
    filepath = os.path.join(RESULTS_GRAPHS_DIR, filename)

    k_vals = []
    scores = []
    for key, results in e2_results.items():
        if "d=2,K=" in key and ("N=6" in key):
            # EXTRACT K VALUE
            k_str = key.split("K=")[1].split(",")[0]
            k_val = int(k_str)
            avg_score = np.mean([r.final_score for r in results])
            k_vals.append(k_val)
            scores.append(avg_score)

    sorted_indices = np.argsort(k_vals)
    k_vals = np.array(k_vals)[sorted_indices]
    scores = np.array(scores)[sorted_indices]

    plt.figure(figsize=(7, 4.5))
    plt.plot(k_vals, scores, marker="s", linewidth=2, markersize=8, color="#385723")
    plt.title("Expectimax — Chance Sample Count (K) vs. Final Score", fontsize=13, fontweight="bold")
    plt.xlabel("Number of Chance Samples (K)", fontsize=11)
    plt.ylabel("Mean Final Score", fontsize=11)
    plt.xticks(k_vals)
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    return filepath


def plot_beam_width_vs_time(e2_results: Dict[str, List[GameResult]], filename: str = "fig5_beam_width_vs_time.png") -> str:
    """FIG 5: BEAM WIDTH N VERSUS AVERAGE EXECUTION TIME."""
    ensure_graphs_dir()
    filepath = os.path.join(RESULTS_GRAPHS_DIR, filename)

    n_vals = []
    times = []
    for key, results in e2_results.items():
        if "K=3,N=" in key:
            n_str = key.split("N=")[1].split(" ")[0].replace(")", "")
            n_val = int(n_str)
            avg_t = np.mean([r.avg_decision_time_sec for r in results])
            n_vals.append(n_val)
            times.append(avg_t)

    sorted_indices = np.argsort(n_vals)
    n_vals = np.array(n_vals)[sorted_indices]
    times = np.array(times)[sorted_indices]

    plt.figure(figsize=(7, 4.5))
    plt.plot(n_vals, times, marker="^", linewidth=2, markersize=8, color="#7030a0")
    plt.title("Expectimax — Beam Width (N) vs. Decision Time per Move", fontsize=13, fontweight="bold")
    plt.xlabel("Beam Width (N)", fontsize=11)
    plt.ylabel("Avg Decision Time per Move (seconds)", fontsize=11)
    plt.xticks(n_vals)
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    return filepath


def plot_ablation_comparison(e3_summaries: Dict[str, AgentSummary], filename: str = "fig6_ablation_comparison.png") -> str:
    """FIG 6: HEURISTIC FEATURE ABLATION COMPARISON."""
    ensure_graphs_dir()
    filepath = os.path.join(RESULTS_GRAPHS_DIR, filename)

    labels = list(e3_summaries.keys())
    scores = [s.mean_score for s in e3_summaries.values()]

    plt.figure(figsize=(9, 4.5))
    bars = plt.barh(labels, scores, color="#ed7d31", edgecolor="black", alpha=0.85)
    plt.title("Experiment E3 — Heuristic Feature Ablation Impact", fontsize=13, fontweight="bold")
    plt.xlabel("Mean Final Score", fontsize=11)
    plt.ylabel("Ablation Configuration", fontsize=11)
    plt.grid(axis="x", linestyle="--", alpha=0.5)

    for bar, score in zip(bars, scores):
        plt.text(score + 10, bar.get_y() + bar.get_height()/2.0, f"{score:.1f}", va="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    return filepath


def plot_cascade_contributions(summaries: Dict[str, AgentSummary], filename: str = "fig7_cascade_contribution.png") -> str:
    """FIG 7: PERCENTAGE OF FINAL SCORE DERIVED FROM AUTOMATIC CASCADES."""
    ensure_graphs_dir()
    filepath = os.path.join(RESULTS_GRAPHS_DIR, filename)

    names = list(summaries.keys())
    shares = [s.avg_cascade_share * 100.0 for s in summaries.values()]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(names, shares, color="#00b050", edgecolor="black", alpha=0.85)
    plt.title("Candy Crush AI — Score Percentage from Automatic Cascades", fontsize=13, fontweight="bold")
    plt.xlabel("AI Agent", fontsize=12)
    plt.ylabel("Share from Cascades (%)", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, share in zip(bars, shares):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1.0, f"{share:.1f}%", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    return filepath

"""
Agents package for Candy Crush AI.
Exposes all 5 agents and heuristic functions.
"""

from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent, GreedyHeuristicAgent
from agents.heuristic import (
    calculate_mobility,
    calculate_potential_matches,
    calculate_colour_balance,
    calculate_clustering,
    extract_raw_features,
    evaluate_board,
)
from agents.expectimax_agent import ExpectimaxAgent
from agents.monte_carlo_agent import MonteCarloRolloutAgent

__all__ = [
    "RandomAgent",
    "GreedyAgent",
    "GreedyHeuristicAgent",
    "calculate_mobility",
    "calculate_potential_matches",
    "calculate_colour_balance",
    "calculate_clustering",
    "extract_raw_features",
    "evaluate_board",
    "ExpectimaxAgent",
    "MonteCarloRolloutAgent",
]

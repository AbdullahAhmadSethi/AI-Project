"""
Metrics collection and logging for Candy Crush AI experiments.
Records decision quality, temporal and spatial cost, search nodes, and cascade behaviour.
"""

from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
import numpy as np


@dataclass
class GameResult:
    """Stores full evaluation metrics for a single completed game."""
    agent_name: str
    seed: int
    final_score: int
    moves_played: int
    total_time_sec: float
    avg_decision_time_sec: float
    peak_memory_kb: float
    total_nodes_evaluated: int
    total_nodes_expanded: int
    total_cascades: int
    cascade_waves_per_move: float
    cascade_score: int
    immediate_score: int
    cascade_score_share: float  # FRACTION OF SCORE DERIVED FROM CASCADES >= LEVEL 2

    def to_dict(self) -> Dict[str, Any]:
        """CONVERTS METRICS TO A DICTIONARY FOR CSV/JSON EXPORT."""
        return asdict(self)


@dataclass
class AgentSummary:
    """Summary statistics for an agent across multiple seeded games."""
    agent_name: str
    num_games: int
    mean_score: float
    median_score: float
    std_score: float
    min_score: int
    max_score: int
    avg_time_per_move_sec: float
    avg_game_time_sec: float
    avg_peak_memory_kb: float
    avg_cascade_share: float
    avg_nodes_per_move: float


def summarize_results(results: List[GameResult]) -> AgentSummary:
    """CALCULATES AGGREGATE SUMMARY STATISTICS FOR A LIST OF GAME RESULTS."""
    if not results:
        raise ValueError("Cannot summarize empty results list.")

    agent_name = results[0].agent_name
    scores = np.array([r.final_score for r in results], dtype=float)
    game_times = np.array([r.total_time_sec for r in results], dtype=float)
    decision_times = np.array([r.avg_decision_time_sec for r in results], dtype=float)
    memories = np.array([r.peak_memory_kb for r in results], dtype=float)
    cascade_shares = np.array([r.cascade_score_share for r in results], dtype=float)
    nodes = np.array([
        (r.total_nodes_evaluated / max(1, r.moves_played)) for r in results
    ], dtype=float)

    return AgentSummary(
        agent_name=agent_name,
        num_games=len(results),
        mean_score=float(np.mean(scores)),
        median_score=float(np.median(scores)),
        std_score=float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        min_score=int(np.min(scores)),
        max_score=int(np.max(scores)),
        avg_time_per_move_sec=float(np.mean(decision_times)),
        avg_game_time_sec=float(np.mean(game_times)),
        avg_peak_memory_kb=float(np.mean(memories)),
        avg_cascade_share=float(np.mean(cascade_shares)),
        avg_nodes_per_move=float(np.mean(nodes)),
    )

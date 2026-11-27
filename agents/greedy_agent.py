"""
Greedy decision-making agents for Candy Crush AI.
Contains:
  1. GreedyAgent: Baseline agent choosing the highest immediate score (cascade level 1).
  2. GreedyHeuristicAgent: Depth-1 agent that samples refill outcomes and evaluates the board.
"""

from typing import List, Optional, Tuple, Dict, Any, Set
import numpy as np

from game.state import GameState, Move
from game.mechanics import (
    get_legal_moves,
    calculate_immediate_score,
    resolve_cascades,
)
from agents.heuristic import evaluate_board
from config import POINTS_PER_CANDY, NUM_COLORS, DEFAULT_CHANCE_SAMPLES_K


class GreedyAgent:
    """
    AGENT 2: GREEDY IMMEDIATE-SCORE BASELINE AGENT.
    FOR EVERY LEGAL MOVE, EVALUATES THE IMMEDIATE MATCH (CASCADE LEVEL 1 ONLY).
    SELECTS THE MOVE WITH THE HIGHEST IMMEDIATE SCORE.
    TIES ARE BROKEN RANDOMLY USING A PRIVATE REPRODUCIBLE RANDOM GENERATOR.
    NEVER LOOKS AT REFILLS OR FUTURE CASCADES.
    """
    def __init__(self, seed: Optional[int] = None, points_per_candy: int = POINTS_PER_CANDY):
        self.name = "Greedy"
        self.rng = np.random.default_rng(seed)
        self.points_per_candy = points_per_candy

    def select_move(self, state: GameState) -> Tuple[Optional[Move], Dict[str, Any]]:
        """
        EVALUATES ALL LEGAL MOVES BY IMMEDIATE SCORE AND SELECTS THE MAXIMUM.
        RETURNS (selected_move, decision_metadata).
        """
        legal_moves = get_legal_moves(state.board)
        if not legal_moves:
            return None, {
                "agent": self.name,
                "score_evaluated": 0,
                "nodes_evaluated": 0,
                "explanation": "No legal moves available.",
            }

        scored_moves: List[Tuple[Move, int]] = []
        for move in legal_moves:
            score = calculate_immediate_score(state.board, move, self.points_per_candy)
            scored_moves.append((move, score))

        # FIND MAXIMUM IMMEDIATE SCORE
        max_score = max(score for _, score in scored_moves)
        best_moves = [move for move, score in scored_moves if score == max_score]

        # BREAK TIES RANDOMLY USING PRIVATE RNG
        chosen_move = best_moves[self.rng.integers(0, len(best_moves))]

        metadata = {
            "agent": self.name,
            "immediate_score": max_score,
            "legal_moves_count": len(legal_moves),
            "tied_best_count": len(best_moves),
            "nodes_evaluated": len(legal_moves),
            "explanation": f"Selected move with highest immediate score of {max_score} pts (from {len(best_moves)} tied best).",
        }
        return chosen_move, metadata


class GreedyHeuristicAgent:
    """
    AGENT 3: GREEDY + HEURISTIC AGENT (DEPTH-1 LOOK-AHEAD).
    FOR EVERY LEGAL MOVE:
      1. SIMULATES THE SWAP.
      2. SAMPLES K REFILL OUTCOMES USING A PRIVATE RANDOM GENERATOR.
      3. RESOLVES THE RESULTING CASCADES.
      4. EVALUATES THE RESULTING BOARD USING THE HEURISTIC EVALUATION FUNCTION.
      5. ADDS THE SCORE OBTAINED DURING THE SIMULATED MOVE.
      6. AVERAGES THE K SAMPLED OUTCOMES.
      7. SELECTS THE MOVE WITH HIGHEST EXPECTED VALUE.
    """
    def __init__(
        self,
        seed: Optional[int] = None,
        k_samples: int = DEFAULT_CHANCE_SAMPLES_K,
        num_colors: int = NUM_COLORS,
        points_per_candy: int = POINTS_PER_CANDY,
        weights: Optional[Dict[str, float]] = None,
        disabled_features: Optional[Set[str]] = None
    ):
        self.name = "GreedyHeuristic"
        self.rng = np.random.default_rng(seed)
        self.k_samples = k_samples
        self.num_colors = num_colors
        self.points_per_candy = points_per_candy
        self.weights = weights
        self.disabled_features = disabled_features

    def select_move(self, state: GameState) -> Tuple[Optional[Move], Dict[str, Any]]:
        """
        EVALUATES ALL LEGAL MOVES USING DEPTH-1 HEURISTIC LOOK-AHEAD WITH K SAMPLES.
        RETURNS (selected_move, decision_metadata).
        """
        legal_moves = get_legal_moves(state.board)
        if not legal_moves:
            return None, {
                "agent": self.name,
                "score_evaluated": 0.0,
                "nodes_evaluated": 0,
                "explanation": "No legal moves available.",
            }

        best_move: Optional[Move] = None
        best_expected_val = -float("inf")
        candidate_evaluations: List[Tuple[Move, float]] = []
        nodes_evaluated = 0

        for move in legal_moves:
            sample_evals: List[float] = []

            for _ in range(self.k_samples):
                nodes_evaluated += 1
                # COPY BOARD AND PERFORM SWAP
                sim_board = state.board.copy()
                sim_board[move.r1, move.c1], sim_board[move.r2, move.c2] = (
                    sim_board[move.r2, move.c2],
                    sim_board[move.r1, move.c1],
                )

                # RESOLVE CASCADES WITH PRIVATE REFILL STREAM
                final_sim_board, move_score, _, _ = resolve_cascades(
                    sim_board, self.num_colors, self.rng, self.points_per_candy
                )

                # HEURISTIC EVALUATION OF THE RESULTING BOARD
                h_val = evaluate_board(
                    board=final_sim_board,
                    accumulated_score=move_score,
                    weights=self.weights,
                    num_colors=self.num_colors,
                    disabled_features=self.disabled_features
                )
                sample_evals.append(h_val)

            avg_val = float(np.mean(sample_evals))
            candidate_evaluations.append((move, avg_val))

            if avg_val > best_expected_val:
                best_expected_val = avg_val
                best_move = move

        # TIE-BREAKING AMONG CLOSEST CANDIDATES
        top_candidates = [m for m, val in candidate_evaluations if abs(val - best_expected_val) < 1e-5]
        if len(top_candidates) > 1:
            best_move = top_candidates[self.rng.integers(0, len(top_candidates))]

        metadata = {
            "agent": self.name,
            "expected_value": best_expected_val,
            "legal_moves_count": len(legal_moves),
            "k_samples": self.k_samples,
            "nodes_evaluated": nodes_evaluated,
            "explanation": f"Selected move with highest depth-1 expected evaluation ({best_expected_val:.2f}) over {self.k_samples} samples.",
        }
        return best_move, metadata

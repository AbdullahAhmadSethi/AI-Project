"""
Sampled Expectimax Agent with Beam Search for Candy Crush AI.
Implements depth-limited expectimax search over a single-agent stochastic tree:
  - MAX nodes: Player selects a legal swap to maximize expected utility.
  - CHANCE nodes: Environment refills are approximated by sampling K chance outcomes.
  - Leaf nodes: Evaluated using the heuristic board evaluation function.
  - Beam search: Expands all legal moves at the root, and top-N moves at inner levels.
  - Alpha-beta pruning is NOT applicable because there is no opposing MIN player.
"""

from typing import List, Optional, Tuple, Dict, Any, Set
import numpy as np

from game.state import GameState, Move
from game.mechanics import (
    get_legal_moves,
    calculate_immediate_score,
    resolve_cascades,
    reshuffle_board,
)
from agents.heuristic import evaluate_board
from config import (
    DEFAULT_EXPECTIMAX_DEPTH,
    DEFAULT_CHANCE_SAMPLES_K,
    DEFAULT_BEAM_WIDTH_N,
    MAX_SIMULATION_BUDGET,
    POINTS_PER_CANDY,
    NUM_COLORS,
)


class ExpectimaxAgent:
    """
    AGENT 4: SAMPLED EXPECTIMAX SEARCH AGENT WITH BEAM FILTERING.
    """
    def __init__(
        self,
        depth: int = DEFAULT_EXPECTIMAX_DEPTH,
        chance_samples_k: int = DEFAULT_CHANCE_SAMPLES_K,
        beam_width_n: int = DEFAULT_BEAM_WIDTH_N,
        max_budget: int = MAX_SIMULATION_BUDGET,
        seed: Optional[int] = None,
        num_colors: int = NUM_COLORS,
        points_per_candy: int = POINTS_PER_CANDY,
        weights: Optional[Dict[str, float]] = None,
        disabled_features: Optional[Set[str]] = None
    ):
        self.name = f"Expectimax(d={depth},K={chance_samples_k},N={beam_width_n})"
        self.max_depth = depth
        self.k_samples = chance_samples_k
        self.beam_width = beam_width_n
        self.max_budget = max_budget
        self.rng = np.random.default_rng(seed)
        self.num_colors = num_colors
        self.points_per_candy = points_per_candy
        self.weights = weights
        self.disabled_features = disabled_features

        # PERFORMANCE TRACKING METRICS
        self.nodes_evaluated: int = 0
        self.nodes_expanded: int = 0
        self.budget_exceeded: bool = False

    def select_move(self, state: GameState) -> Tuple[Optional[Move], Dict[str, Any]]:
        """
        RUNS DEPTH-LIMITED EXPECTIMAX FROM THE CURRENT GAME STATE.
        RETURNS (best_move, decision_metadata).
        """
        self.nodes_evaluated = 0
        self.nodes_expanded = 0
        self.budget_exceeded = False

        legal_moves = get_legal_moves(state.board)
        if not legal_moves:
            return None, {
                "agent": self.name,
                "expected_value": 0.0,
                "nodes_evaluated": 0,
                "nodes_expanded": 0,
                "explanation": "No legal moves available.",
            }

        # ROOT LEVEL: CONSIDER ALL LEGAL MOVES
        best_move: Optional[Move] = None
        best_expected_val = -float("inf")
        candidate_evaluations: List[Tuple[Move, float]] = []

        for move in legal_moves:
            move_val = self._chance_node(
                board=state.board,
                move=move,
                current_depth=0,
                accumulated_score=0.0
            )
            candidate_evaluations.append((move, move_val))

            if move_val > best_expected_val:
                best_expected_val = move_val
                best_move = move

        # RESOLVE TIES RANDOMLY
        top_candidates = [m for m, val in candidate_evaluations if abs(val - best_expected_val) < 1e-4]
        if len(top_candidates) > 1:
            best_move = top_candidates[self.rng.integers(0, len(top_candidates))]

        # PREPARE EXPLAINABLE CANDIDATE VALUES FOR VIVA DEMONSTRATION
        candidate_evaluations.sort(key=lambda item: item[1], reverse=True)
        top_3_summary = [
            f"{m}: {val:.2f}" for m, val in candidate_evaluations[:3]
        ]

        metadata = {
            "agent": self.name,
            "expected_value": best_expected_val,
            "legal_moves_count": len(legal_moves),
            "nodes_evaluated": self.nodes_evaluated,
            "nodes_expanded": self.nodes_expanded,
            "budget_exceeded": self.budget_exceeded,
            "top_candidates": top_3_summary,
            "explanation": (
                f"Selected {best_move} with highest expected value ({best_expected_val:.2f}) "
                f"across {len(legal_moves)} root moves (evaluated {self.nodes_evaluated} nodes)."
            ),
        }
        return best_move, metadata

    def _max_node(
        self,
        board: np.ndarray,
        current_depth: int,
        accumulated_score: float
    ) -> float:
        """
        MAX NODE: AGENT DECISION NODE.
        CHOOSES A MOVE TO MAXIMIZE EXPECTED REWARD.
        """
        self.nodes_evaluated += 1

        # CHECK DEPTH LIMIT OR SIMULATION BUDGET SAFEGUARD
        if current_depth >= self.max_depth or self.nodes_evaluated >= self.max_budget:
            if self.nodes_evaluated >= self.max_budget:
                self.budget_exceeded = True
            return evaluate_board(
                board=board,
                accumulated_score=accumulated_score,
                weights=self.weights,
                num_colors=self.num_colors,
                disabled_features=self.disabled_features
            )

        legal_moves = get_legal_moves(board)
        if not legal_moves:
            # IF NO LEGAL MOVES, RESHUFFLE STOCHASTICALLY AS IN RULES
            reshuffled = reshuffle_board(board, self.num_colors, self.rng)
            legal_moves = get_legal_moves(reshuffled)
            if not legal_moves:
                return evaluate_board(
                    board=board,
                    accumulated_score=accumulated_score,
                    weights=self.weights,
                    num_colors=self.num_colors,
                    disabled_features=self.disabled_features
                )
            board = reshuffled

        self.nodes_expanded += 1

        # BEAM SEARCH: AT INNER LEVELS, EXPAND ONLY TOP-N MOVES SORTED BY IMMEDIATE SCORE
        if len(legal_moves) > self.beam_width:
            scored_moves = [
                (m, calculate_immediate_score(board, m, self.points_per_candy))
                for m in legal_moves
            ]
            scored_moves.sort(key=lambda item: item[1], reverse=True)
            candidate_moves = [m for m, _ in scored_moves[:self.beam_width]]
        else:
            candidate_moves = legal_moves

        max_val = -float("inf")
        for move in candidate_moves:
            val = self._chance_node(
                board=board,
                move=move,
                current_depth=current_depth,
                accumulated_score=accumulated_score
            )
            if val > max_val:
                max_val = val

        return max_val

    def _chance_node(
        self,
        board: np.ndarray,
        move: Move,
        current_depth: int,
        accumulated_score: float
    ) -> float:
        """
        CHANCE NODE: REPRESENTS STOCHASTIC REFILLS AND CASCADES.
        AVERAGES OUTCOMES ACROSS K SAMPLES.
        EXPECTED_VALUE = SUM(OUTCOMES) / K.
        """
        sample_sum = 0.0

        for _ in range(self.k_samples):
            # SIMULATE SWAP ON COPY
            sim_board = board.copy()
            sim_board[move.r1, move.c1], sim_board[move.r2, move.c2] = (
                sim_board[move.r2, move.c2],
                sim_board[move.r1, move.c1],
            )

            # RESOLVE ALL RESULTING CASCADES WITH PRIVATE RANDOM REFILL
            resulting_board, move_score, _, _ = resolve_cascades(
                sim_board, self.num_colors, self.rng, self.points_per_candy
            )

            # RECURSE TO MAX NODE AT NEXT DEPTH LEVEL
            child_value = self._max_node(
                board=resulting_board,
                current_depth=current_depth + 1,
                accumulated_score=accumulated_score + move_score
            )
            sample_sum += child_value

        return sample_sum / float(self.k_samples)

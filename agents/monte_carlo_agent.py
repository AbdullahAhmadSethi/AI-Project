"""
Monte Carlo Rollout Agent for Candy Crush AI.
Evaluates candidate root moves by playing multiple random rollouts to the end
of the game and selecting the move with the highest average final score.
"""

from typing import List, Optional, Tuple, Dict, Any
import numpy as np

from game.state import GameState, Move
from game.mechanics import (
    get_legal_moves,
    resolve_cascades,
    reshuffle_board,
)
from config import DEFAULT_MC_ROLLOUTS, POINTS_PER_CANDY, NUM_COLORS


class MonteCarloRolloutAgent:
    """
    AGENT 5: MONTE CARLO ROLLOUT AGENT.
    FOR EACH CANDIDATE ROOT MOVE:
      1. SIMULATES THE SWAP AND CASCADES.
      2. PLAYS MULTIPLE RANDOM ROLLOUT SEQUENCES UNTIL THE GAME ENDS.
      3. AVERAGES THE FINAL CUMULATIVE SCORE OBTAINED.
      4. SELECTS THE MOVE WITH THE HIGHEST AVERAGE ROLLOUT SCORE.
    """
    def __init__(
        self,
        num_rollouts: int = DEFAULT_MC_ROLLOUTS,
        max_rollout_steps: Optional[int] = None,
        seed: Optional[int] = None,
        num_colors: int = NUM_COLORS,
        points_per_candy: int = POINTS_PER_CANDY
    ):
        self.name = f"MonteCarlo(R={num_rollouts})"
        self.num_rollouts = num_rollouts
        self.max_rollout_steps = max_rollout_steps
        self.rng = np.random.default_rng(seed)
        self.num_colors = num_colors
        self.points_per_candy = points_per_candy

    def select_move(self, state: GameState) -> Tuple[Optional[Move], Dict[str, Any]]:
        """
        EVALUATES ALL CANDIDATE ROOT MOVES VIA MONTE CARLO ROLLOUTS.
        RETURNS (best_move, decision_metadata).
        """
        legal_moves = get_legal_moves(state.board)
        if not legal_moves:
            return None, {
                "agent": self.name,
                "expected_score": 0.0,
                "nodes_evaluated": 0,
                "explanation": "No legal moves available.",
            }

        candidate_scores: List[Tuple[Move, float]] = []
        total_simulations = 0

        # DETERMINE ROLLOUT HORIZON FOR THIS TURN (DEFAULTS TO 6 STEPS TO KEEP RUNTIME SNAPPY)
        rollout_limit = state.moves_remaining - 1
        if self.max_rollout_steps is not None:
            rollout_limit = min(rollout_limit, self.max_rollout_steps)
        else:
            rollout_limit = min(rollout_limit, 6)

        for root_move in legal_moves:
            rollout_accumulated_scores: List[float] = []

            for _ in range(self.num_rollouts):
                total_simulations += 1
                
                # EXECUTE INITIAL ROOT MOVE ON COPY
                sim_board = state.board.copy()
                sim_board[root_move.r1, root_move.c1], sim_board[root_move.r2, root_move.c2] = (
                    sim_board[root_move.r2, root_move.c2],
                    sim_board[root_move.r1, root_move.c1],
                )
                sim_board, root_score, _, _ = resolve_cascades(
                    sim_board, self.num_colors, self.rng, self.points_per_candy
                )

                # PLAY RANDOM ROLLOUT SEQUENCE UNTIL END
                sim_score = float(root_score)
                steps_remaining = rollout_limit

                while steps_remaining > 0:
                    rollout_moves = get_legal_moves(sim_board)
                    if not rollout_moves:
                        sim_board = reshuffle_board(sim_board, self.num_colors, self.rng)
                        rollout_moves = get_legal_moves(sim_board)
                        if not rollout_moves:
                            break

                    chosen_idx = self.rng.integers(0, len(rollout_moves))
                    rmove = rollout_moves[chosen_idx]

                    sim_board[rmove.r1, rmove.c1], sim_board[rmove.r2, rmove.c2] = (
                        sim_board[rmove.r2, rmove.c2],
                        sim_board[rmove.r1, rmove.c1],
                    )
                    sim_board, step_score, _, _ = resolve_cascades(
                        sim_board, self.num_colors, self.rng, self.points_per_candy
                    )
                    sim_score += step_score
                    steps_remaining -= 1

                rollout_accumulated_scores.append(sim_score)

            avg_score = float(np.mean(rollout_accumulated_scores))
            candidate_scores.append((root_move, avg_score))

        # SELECT MOVE WITH HIGHEST AVERAGE ROLLOUT SCORE
        max_avg_score = max(score for _, score in candidate_scores)
        best_candidates = [m for m, score in candidate_scores if abs(score - max_avg_score) < 1e-4]
        best_move = best_candidates[self.rng.integers(0, len(best_candidates))]

        metadata = {
            "agent": self.name,
            "average_rollout_score": max_avg_score,
            "legal_moves_count": len(legal_moves),
            "rollouts_per_move": self.num_rollouts,
            "total_simulations": total_simulations,
            "explanation": (
                f"Selected {best_move} with highest average rollout score ({max_avg_score:.1f} pts) "
                f"across {self.num_rollouts} rollouts per candidate."
            ),
        }
        return best_move, metadata

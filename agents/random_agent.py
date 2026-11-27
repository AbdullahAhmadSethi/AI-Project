"""
Random legal-move agent.
Serves as the floor reference baseline in the experimental comparison.
"""

from typing import List, Optional, Tuple, Dict, Any
import numpy as np

from game.state import GameState, Move
from game.mechanics import get_legal_moves


class RandomAgent:
    """
    AGENT 1: RANDOM LEGAL MOVE AGENT.
    SELECTS A MOVE UNIFORMLY AT RANDOM FROM ALL CURRENTLY LEGAL MOVES.
    NEVER CHOOSES AN ILLEGAL MOVE.
    """
    def __init__(self, seed: Optional[int] = None):
        self.name = "Random"
        self.rng = np.random.default_rng(seed)

    def select_move(self, state: GameState) -> Tuple[Optional[Move], Dict[str, Any]]:
        """
        PICKS A RANDOM LEGAL MOVE.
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

        # CHOOSE ONE MOVE UNIFORMLY AT RANDOM
        chosen_index = self.rng.integers(0, len(legal_moves))
        selected_move = legal_moves[chosen_index]

        metadata = {
            "agent": self.name,
            "legal_moves_count": len(legal_moves),
            "nodes_evaluated": 1,
            "explanation": f"Selected move {selected_move} uniformly at random from {len(legal_moves)} legal moves.",
        }
        return selected_move, metadata

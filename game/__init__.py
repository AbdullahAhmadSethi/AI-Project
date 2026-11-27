"""
Game package for Candy Crush AI.
Exposes game state, board operations, and mechanics functions.
"""

from game.state import Move, GameState, TransitionResult
from game.board import create_board, format_board, copy_board, validate_board
from game.mechanics import (
    detect_matches,
    has_any_match,
    has_match_at,
    is_legal_swap,
    get_legal_moves,
    calculate_immediate_score,
    apply_gravity_and_refill,
    resolve_cascades,
    reshuffle_board,
    apply_move,
)

__all__ = [
    "Move",
    "GameState",
    "TransitionResult",
    "create_board",
    "format_board",
    "copy_board",
    "validate_board",
    "detect_matches",
    "has_any_match",
    "has_match_at",
    "is_legal_swap",
    "get_legal_moves",
    "calculate_immediate_score",
    "apply_gravity_and_refill",
    "resolve_cascades",
    "reshuffle_board",
    "apply_move",
]

"""
State and action representations for the Candy Crush AI environment.
Provides clean dataclasses for moves, game states, and transition outcomes.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass(frozen=True)
class Move:
    """
    Represents an adjacent swap move between two cells.
    (r1, c1) and (r2, c2) are the coordinates of the two swapped candies.
    """
    r1: int
    c1: int
    r2: int
    c2: int

    def as_tuple(self) -> Tuple[int, int, int, int]:
        """RETURNS COORDINATES AS A 4-TUPLE."""
        return (self.r1, self.c1, self.r2, self.c2)

    def is_adjacent(self) -> bool:
        """VERIFIES THAT THE MOVE IS EITHER HORIZONTALLY OR VERTICALLY ADJACENT."""
        manhattan_distance = abs(self.r1 - self.r2) + abs(self.c1 - self.c2)
        return manhattan_distance == 1

    def __repr__(self) -> str:
        return f"Move(({self.r1}, {self.c1}) <-> ({self.r2}, {self.c2}))"


@dataclass
class GameState:
    """
    Encapsulates the full game state at a given decision step.
    Contains the 2D grid board, remaining moves count, and cumulative score.
    """
    board: np.ndarray
    moves_remaining: int
    score: int = 0

    def copy(self) -> "GameState":
        """CREATES A SAFE DEEP COPY OF THE GAME STATE."""
        return GameState(
            board=self.board.copy(),
            moves_remaining=self.moves_remaining,
            score=self.score
        )

    @property
    def is_terminal(self) -> bool:
        """RETURNS TRUE WHEN NO MOVES REMAIN."""
        return self.moves_remaining <= 0


@dataclass
class TransitionResult:
    """
    Result of executing an action in the environment.
    Contains the updated state, score gained in this turn, cascade count,
    number of cleared candies, and terminal flag.
    """
    next_state: GameState
    score_gained: int
    cascade_count: int
    cleared_candies: int
    is_terminal: bool

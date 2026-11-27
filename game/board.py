"""
Board creation, formatting, and validation utilities for Candy Crush AI.
Generates match-free initial boards that always have at least one legal move.
"""

from typing import List, Optional
import numpy as np

from game.mechanics import has_any_match, get_legal_moves
from config import BOARD_ROWS, BOARD_COLS, NUM_COLORS, CANDY_SYMBOLS


def create_board(
    rows: int = BOARD_ROWS,
    cols: int = BOARD_COLS,
    num_colors: int = NUM_COLORS,
    rng: Optional[np.random.Generator] = None,
    max_attempts: int = 1000
) -> np.ndarray:
    """
    GENERATES A RANDOM INITIAL BOARD USING AN INJECTABLE RANDOM GENERATOR.
    SATISFIES TWO STRICT CONDITIONS:
      1. NO EXISTING HORIZONTAL OR VERTICAL MATCHES OF 3+.
      2. AT LEAST ONE LEGAL MOVE MUST EXIST.
    """
    if rng is None:
        rng = np.random.default_rng()

    for _ in range(max_attempts):
        board = np.empty((rows, cols), dtype=int)

        # FILL CELL BY CELL WHILE PREVENTING 3 IN A ROW
        for r in range(rows):
            for c in range(cols):
                forbidden_colors = set()
                
                # CHECK LEFT NEIGHBORS
                if c >= 2 and board[r, c - 1] == board[r, c - 2]:
                    forbidden_colors.add(board[r, c - 1])
                
                # CHECK TOP NEIGHBORS
                if r >= 2 and board[r - 1, c] == board[r - 2, c]:
                    forbidden_colors.add(board[r - 1, c])

                allowed = [color for color in range(num_colors) if color not in forbidden_colors]
                if not allowed:
                    allowed = list(range(num_colors))
                
                board[r, c] = rng.choice(allowed)

        # CONFIRM NO EXISTING MATCHES AND AT LEAST ONE LEGAL MOVE
        if not has_any_match(board):
            legal_moves = get_legal_moves(board)
            if len(legal_moves) > 0:
                return board

    raise RuntimeError("Failed to generate a valid initial board within attempt limit.")


def format_board(board: np.ndarray, symbols: Optional[List[str]] = None) -> str:
    """
    CREATES A READABLE STRING REPRESENTATION OF THE BOARD FOR CONSOLE DISPLAY.
    USES SYMBOLS LIKE A, B, C, D, E WITH ROW AND COLUMN INDEX HEADERS.
    """
    if symbols is None:
        symbols = CANDY_SYMBOLS

    rows, cols = board.shape
    lines = []
    
    # COLUMN HEADER
    col_header = "   " + " ".join(f"{c}" for c in range(cols))
    lines.append(col_header)
    lines.append("  +" + "--" * cols + "-")

    # BOARD ROWS
    for r in range(rows):
        row_str = f"{r} | "
        for c in range(cols):
            val = board[r, c]
            char = symbols[val] if 0 <= val < len(symbols) else str(val)
            row_str += char + " "
        lines.append(row_str)

    return "\n".join(lines)


def copy_board(board: np.ndarray) -> np.ndarray:
    """CREATES A FAST COPY OF THE NUMPY BOARD ARRAY."""
    return board.copy()


def validate_board(board: np.ndarray, num_colors: int = NUM_COLORS) -> bool:
    """
    VALIDATES THAT THE BOARD HAS CORRECT DIMENSIONS, DATA TYPE,
    AND CANDY VALUE BOUNDS [0, num_colors - 1].
    """
    if not isinstance(board, np.ndarray):
        return False
    if board.ndim != 2:
        return False
    if not np.issubdtype(board.dtype, np.integer):
        return False
    if np.any(board < 0) or np.any(board >= num_colors):
        return False
    return True

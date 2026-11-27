"""
Core game mechanics for the Candy Crush AI environment.
Handles match detection, legal move validation, gravity, random refill,
cascade chain reactions, scoring, and reshuffling.
"""

from typing import List, Tuple, Optional
import numpy as np

from game.state import Move, GameState, TransitionResult
from config import POINTS_PER_CANDY, NUM_COLORS


def detect_matches(board: np.ndarray) -> np.ndarray:
    """
    Detects all horizontal and vertical runs of 3 or more identical candies.
    Returns a Boolean mask of the same shape as board, where True indicates
    that the candy at (r, c) is part of a match and should be cleared.
    Intersections (L-shaped, T-shaped, cross-shaped) naturally evaluate to True once.
    """
    rows, cols = board.shape
    cleared_mask = np.zeros((rows, cols), dtype=bool)

    # 1. HORIZONTAL MATCHES (RUNS OF >= 3 IN ROWS)
    for r in range(rows):
        run_start = 0
        while run_start < cols:
            color = board[r, run_start]
            run_end = run_start + 1
            while run_end < cols and board[r, run_end] == color:
                run_end += 1
            
            run_length = run_end - run_start
            if run_length >= 3:
                cleared_mask[r, run_start:run_end] = True
            
            run_start = run_end

    # 2. VERTICAL MATCHES (RUNS OF >= 3 IN COLUMNS)
    for c in range(cols):
        run_start = 0
        while run_start < rows:
            color = board[run_start, c]
            run_end = run_start + 1
            while run_end < rows and board[run_end, c] == color:
                run_end += 1
            
            run_length = run_end - run_start
            if run_length >= 3:
                cleared_mask[run_start:run_end, c] = True
            
            run_start = run_end

    return cleared_mask


def has_any_match(board: np.ndarray) -> bool:
    """QUICKLY CHECKS IF THE CURRENT BOARD HAS AT LEAST ONE MATCH."""
    rows, cols = board.shape
    
    # CHECK HORIZONTAL RUNS OF 3
    for r in range(rows):
        for c in range(cols - 2):
            if board[r, c] == board[r, c + 1] == board[r, c + 2]:
                return True
                
    # CHECK VERTICAL RUNS OF 3
    for c in range(cols):
        for r in range(rows - 2):
            if board[r, c] == board[r + 1, c] == board[r + 2, c]:
                return True
                
    return False


def has_match_at(board: np.ndarray, r: int, c: int) -> bool:
    """
    CHECKS WHETHER CELL (r, c) IS PART OF ANY HORIZONTAL OR VERTICAL MATCH OF LENGTH >= 3.
    USED FOR FAST O(1) LOCAL MOVE VALIDATION.
    """
    rows, cols = board.shape
    color = board[r, c]

    # HORIZONTAL SPAN CHECK
    h_count = 1
    # CHECK LEFT
    sc = c - 1
    while sc >= 0 and board[r, sc] == color:
        h_count += 1
        sc -= 1
    # CHECK RIGHT
    sc = c + 1
    while sc < cols and board[r, sc] == color:
        h_count += 1
        sc += 1
    if h_count >= 3:
        return True

    # VERTICAL SPAN CHECK
    v_count = 1
    # CHECK UP
    sr = r - 1
    while sr >= 0 and board[sr, c] == color:
        v_count += 1
        sr -= 1
    # CHECK DOWN
    sr = r + 1
    while sr < rows and board[sr, c] == color:
        v_count += 1
        sr += 1
    if v_count >= 3:
        return True

    return False


def is_legal_swap(board: np.ndarray, move: Move) -> bool:
    """
    CHECKS WHETHER SWAPPING (r1, c1) AND (r2, c2) IS LEGAL.
    A MOVE IS LEGAL ONLY IF IT CREATES AT LEAST ONE MATCH OF 3 OR MORE IDENTICAL CANDIES.
    DOES NOT PERMANENTLY MODIFY THE BOARD.
    """
    if not move.is_adjacent():
        return False

    r1, c1, r2, c2 = move.r1, move.c1, move.r2, move.c2
    
    # IF BOTH CELLS HAVE THE SAME COLOR, SWAP CANNOT PRODUCE A NEW MATCH
    if board[r1, c1] == board[r2, c2]:
        return False

    # TEMPORARILY PERFORM SWAP
    board[r1, c1], board[r2, c2] = board[r2, c2], board[r1, c1]

    # FAST LOCAL MATCH CHECK AT THE TWO SWAPPED LOCATIONS
    creates_match = has_match_at(board, r1, c1) or has_match_at(board, r2, c2)

    # REVERT SWAP
    board[r1, c1], board[r2, c2] = board[r2, c2], board[r1, c1]

    return creates_match


def get_legal_moves(board: np.ndarray) -> List[Move]:
    """
    GENERATES ALL CURRENTLY LEGAL ADJACENT SWAPS ON THE BOARD.
    OPTIMIZED TO AVOID TEMPORARY OBJECT ALLOCATION DURING SWAP CHECKS.
    RETURNS A LIST OF MOVE OBJECTS.
    """
    rows, cols = board.shape
    legal_moves: List[Move] = []

    # 1. HORIZONTAL SWAPS (RIGHT NEIGHBOR)
    for r in range(rows):
        for c in range(cols - 1):
            if board[r, c] != board[r, c + 1]:
                board[r, c], board[r, c + 1] = board[r, c + 1], board[r, c]
                if has_match_at(board, r, c) or has_match_at(board, r, c + 1):
                    legal_moves.append(Move(r, c, r, c + 1))
                board[r, c], board[r, c + 1] = board[r, c + 1], board[r, c]

    # 2. VERTICAL SWAPS (BOTTOM NEIGHBOR)
    for r in range(rows - 1):
        for c in range(cols):
            if board[r, c] != board[r + 1, c]:
                board[r, c], board[r + 1, c] = board[r + 1, c], board[r, c]
                if has_match_at(board, r, c) or has_match_at(board, r + 1, c):
                    legal_moves.append(Move(r, c, r + 1, c))
                board[r, c], board[r + 1, c] = board[r + 1, c], board[r, c]

    return legal_moves


def calculate_immediate_score(board: np.ndarray, move: Move, points_per_candy: int = POINTS_PER_CANDY) -> int:
    """
    CALCULATES THE DETERMINISTIC IMMEDIATE SCORE OF A MOVE (CASCADE LEVEL 1 ONLY).
    USED BY THE GREEDY BASELINE AGENT.
    DOES NOT PEEK AT REFILLS OR LOOK AHEAD TO FUTURE CASCADES.
    """
    r1, c1, r2, c2 = move.r1, move.c1, move.r2, move.c2
    
    # TEMPORARY SWAP
    board[r1, c1], board[r2, c2] = board[r2, c2], board[r1, c1]
    
    cleared_mask = detect_matches(board)
    candies_cleared = int(np.sum(cleared_mask))
    immediate_score = points_per_candy * candies_cleared * 1
    
    # REVERT SWAP
    board[r1, c1], board[r2, c2] = board[r2, c2], board[r1, c1]
    
    return immediate_score


def apply_gravity_and_refill(
    board: np.ndarray,
    cleared_mask: np.ndarray,
    num_colors: int,
    rng: np.random.Generator
) -> np.ndarray:
    """
    DROPS REMAINING CANDIES DOWNWARD PRESERVING RELATIVE VERTICAL ORDER,
    THEN REFILLS TOP EMPTY CELLS WITH UNIFORMLY RANDOM CANDY COLOURS.
    """
    rows, cols = board.shape
    new_board = np.empty_like(board)

    for c in range(cols):
        # EXTRACT SURVIVING CANDIES IN THIS COLUMN (TOP TO BOTTOM)
        survivors = board[~cleared_mask[:, c], c]
        num_empty = rows - len(survivors)

        # GENERATE NEW RANDOM CANDIES AT THE TOP
        if num_empty > 0:
            new_candies = rng.integers(0, num_colors, size=num_empty)
            new_board[:num_empty, c] = new_candies

        # PLACE SURVIVING CANDIES BELOW
        new_board[num_empty:, c] = survivors

    return new_board


def resolve_cascades(
    board: np.ndarray,
    num_colors: int,
    rng: np.random.Generator,
    points_per_candy: int = POINTS_PER_CANDY
) -> Tuple[np.ndarray, int, int, int]:
    """
    REPEATEDLY CLEARS MATCHES, ADDS CASCADE-MULTIPLIED SCORES, DROPS CANDIES,
    AND REFILLS UNTIL NO MATCHES REMAIN ON THE BOARD.
    
    RETURNS:
        (stable_board, total_score, cascade_waves, total_candies_cleared)
    """
    current_board = board.copy()
    cascade_level = 1
    total_score = 0
    total_cleared = 0
    cascade_waves = 0

    while True:
        cleared_mask = detect_matches(current_board)
        num_cleared = int(np.sum(cleared_mask))

        if num_cleared == 0:
            break

        total_cleared += num_cleared
        wave_score = points_per_candy * num_cleared * cascade_level
        total_score += wave_score
        cascade_waves += 1
        cascade_level += 1

        # APPLY GRAVITY AND REFILL FOR THE NEXT WAVE
        current_board = apply_gravity_and_refill(current_board, cleared_mask, num_colors, rng)

    return current_board, total_score, cascade_waves, total_cleared


def reshuffle_board(
    board: np.ndarray,
    num_colors: int,
    rng: np.random.Generator,
    max_retries: int = 50
) -> np.ndarray:
    """
    RESHUFFLES THE BOARD WHEN NO LEGAL MOVES ARE AVAILABLE.
    GUARANTEES:
      1. NO EXISTING MATCHES.
      2. AT LEAST ONE LEGAL MOVE EXISTS.
    AVOIDS INFINITE LOOPS BY USING A SAFE RETRY LIMIT.
    """
    rows, cols = board.shape

    # FAST CONSTRAINED CELL-BY-CELL FILL ENSURING NO INITIAL MATCHES
    for _ in range(max_retries):
        new_board = np.empty((rows, cols), dtype=int)
        for r in range(rows):
            for c in range(cols):
                forbidden = set()
                if c >= 2 and new_board[r, c - 1] == new_board[r, c - 2]:
                    forbidden.add(new_board[r, c - 1])
                if r >= 2 and new_board[r - 1, c] == new_board[r - 2, c]:
                    forbidden.add(new_board[r - 1, c])

                allowed = [color for color in range(num_colors) if color not in forbidden]
                if not allowed:
                    allowed = list(range(num_colors))
                new_board[r, c] = rng.choice(allowed)

        if not has_any_match(new_board) and len(get_legal_moves(new_board)) > 0:
            return new_board

    # ULTIMATE SAFE FALLBACK: MODULAR PATTERN THAT CANNOT MATCH HORIZONTALLY OR VERTICALLY
    safe_board = np.zeros((rows, cols), dtype=int)
    for r in range(rows):
        for c in range(cols):
            safe_board[r, c] = (r + 2 * c) % num_colors
    # CREATE ONE LEGAL SWAP IF NEEDED
    if len(get_legal_moves(safe_board)) == 0 and num_colors >= 4:
        safe_board[0, 2] = safe_board[0, 0]
        safe_board[1, 1] = safe_board[0, 0]
    return safe_board


def apply_move(
    state: GameState,
    move: Move,
    num_colors: int = NUM_COLORS,
    rng: Optional[np.random.Generator] = None,
    points_per_candy: int = POINTS_PER_CANDY
) -> TransitionResult:
    """
    APPLIES A MOVE TO THE GIVEN GAME STATE USING AN INJECTABLE RANDOM NUMBER GENERATOR.
    EXECUTES SWAP, RESOLVES ALL CASCADES, DECREMENTS MOVES, AND HANDLES RESHUFFLE IF NEEDED.
    RETURNS A TRANSITION RESULT.
    """
    if rng is None:
        rng = np.random.default_rng()

    if not is_legal_swap(state.board, move):
        raise ValueError(f"Illegal move attempted: {move}")

    # COPY BOARD AND EXECUTE INITIAL SWAP
    new_board = state.board.copy()
    new_board[move.r1, move.c1], new_board[move.r2, move.c2] = (
        new_board[move.r2, move.c2],
        new_board[move.r1, move.c1],
    )

    # RESOLVE AUTOMATIC CASCADES
    final_board, score_gained, cascade_waves, cleared_count = resolve_cascades(
        new_board, num_colors, rng, points_per_candy
    )

    new_remaining = state.moves_remaining - 1
    new_score = state.score + score_gained
    is_terminal = new_remaining <= 0

    # IF NON-TERMINAL AND NO LEGAL MOVES EXIST, RESHUFFLE WITHOUT CONSUMING A MOVE
    if not is_terminal and len(get_legal_moves(final_board)) == 0:
        final_board = reshuffle_board(final_board, num_colors, rng)

    next_state = GameState(
        board=final_board,
        moves_remaining=new_remaining,
        score=new_score
    )

    return TransitionResult(
        next_state=next_state,
        score_gained=score_gained,
        cascade_count=cascade_waves,
        cleared_candies=cleared_count,
        is_terminal=is_terminal
    )

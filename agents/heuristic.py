"""
Heuristic evaluation function and feature calculation for Candy Crush AI.
Implements the 5 evaluation features specified in the project proposal:
  1. Score (accumulated along search path)
  2. Mobility (legal moves capped at 30)
  3. Potential matches (adjacent pairs + gap patterns)
  4. Colour balance (negative sum of squared deviations from even share)
  5. Clustering (negative count of connected same-colour components)
"""

from typing import Dict, Optional, Tuple, Set
import numpy as np

from game.mechanics import get_legal_moves
from config import DEFAULT_HEURISTIC_WEIGHTS, MOBILITY_CAP, NUM_COLORS


# DEFAULT STANDARDIZATION BASELINES COMPUTED ACROSS TRAINING SEEDS
DEFAULT_FEATURE_MEANS: Dict[str, float] = {
    "score": 0.0,
    "mobility": 18.0,
    "potential_matches": 24.0,
    "colour_balance": -25.0,
    "clustering": -38.0,
}

DEFAULT_FEATURE_STDS: Dict[str, float] = {
    "score": 1.0,
    "mobility": 6.0,
    "potential_matches": 7.0,
    "colour_balance": 15.0,
    "clustering": 5.0,
}


def calculate_mobility(board: np.ndarray, cap: int = MOBILITY_CAP) -> float:
    """
    FEATURE 2: NUMBER OF LEGAL MOVES AVAILABLE ON THE BOARD.
    CAPPED AT A THRESHOLD (DEFAULT 30) TO AVOID OVER-DOMINATING THE HEURISTIC.
    """
    legal_moves = get_legal_moves(board)
    return float(min(len(legal_moves), cap))


def calculate_potential_matches(board: np.ndarray, num_colors: int = NUM_COLORS) -> float:
    """
    FEATURE 3: ESTIMATES FUTURE MATCHING OPPORTUNITIES.
    INCLUDES:
      - ADJACENT SAME-COLOUR PAIRS (HORIZONTAL AND VERTICAL)
      - GAP PATTERNS: TWO SAME-COLOUR CANDIES SEPARATED BY ONE CELL WITH A THIRD
        MATCHING CANDY ADJACENT TO THE GAP.
    """
    rows, cols = board.shape
    adjacent_pairs = 0
    gap_patterns = 0

    # 1. ADJACENT PAIRS
    # HORIZONTAL PAIRS
    for r in range(rows):
        for c in range(cols - 1):
            if board[r, c] == board[r, c + 1]:
                adjacent_pairs += 1

    # VERTICAL PAIRS
    for c in range(cols):
        for r in range(rows - 1):
            if board[r, c] == board[r + 1, c]:
                adjacent_pairs += 1

    # 2. GAP PATTERNS (HORIZONTAL SPLIT: C AND C+2 EQUAL, GAP AT C+1)
    for r in range(rows):
        for c in range(cols - 2):
            if board[r, c] == board[r, c + 2]:
                target_color = board[r, c]
                # CHECK IF GAP (r, c+1) HAS A MATCHING CANDY ABOVE OR BELOW
                if r > 0 and board[r - 1, c + 1] == target_color:
                    gap_patterns += 1
                if r + 1 < rows and board[r + 1, c + 1] == target_color:
                    gap_patterns += 1

    # 3. GAP PATTERNS (VERTICAL SPLIT: R AND R+2 EQUAL, GAP AT R+1)
    for c in range(cols):
        for r in range(rows - 2):
            if board[r, c] == board[r + 2, c]:
                target_color = board[r, c]
                # CHECK IF GAP (r+1, c) HAS A MATCHING CANDY LEFT OR RIGHT
                if c > 0 and board[r + 1, c - 1] == target_color:
                    gap_patterns += 1
                if c + 1 < cols and board[r + 1, c + 1] == target_color:
                    gap_patterns += 1

    return float(adjacent_pairs + gap_patterns)


def calculate_colour_balance(board: np.ndarray, num_colors: int = NUM_COLORS) -> float:
    """
    FEATURE 4: MEASURES HOW EVENLY CANDIES ARE DISTRIBUTED AMONG THE COLOURS.
    CALCULATES THE NEGATIVE SUM OF SQUARED DEVIATIONS FROM THE EVEN SHARE.
    FOR 5 COLOURS ON AN 8X8 BOARD: EXPECTED SHARE = 64 / 5 = 12.8.
    """
    total_cells = board.size
    expected_share = total_cells / float(num_colors)
    counts = np.bincount(board.flatten(), minlength=num_colors)
    squared_deviations = np.sum((counts - expected_share) ** 2)
    return -float(squared_deviations)


def calculate_clustering(board: np.ndarray) -> float:
    """
    FEATURE 5: CONNECTED SAME-COLOUR COMPONENTS.
    USES BFS OVER 4-NEIGHBOR CONNECTIVITY (HORIZONTAL AND VERTICAL).
    RETURNS THE NEGATIVE NUMBER OF CONNECTED COMPONENTS.
    FEWER, LARGER CLUSTERS PRODUCE A HIGHER (LESS NEGATIVE) SCORE.
    """
    rows, cols = board.shape
    visited = np.zeros((rows, cols), dtype=bool)
    component_count = 0

    for r in range(rows):
        for c in range(cols):
            if not visited[r, c]:
                component_count += 1
                visited[r, c] = True
                target_color = board[r, c]
                
                # BFS QUEUE FOR THE CONNECTED COMPONENT
                queue = [(r, c)]
                head = 0
                while head < len(queue):
                    curr_r, curr_c = queue[head]
                    head += 1

                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = curr_r + dr, curr_c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            if not visited[nr, nc] and board[nr, nc] == target_color:
                                visited[nr, nc] = True
                                queue.append((nr, nc))

    return -float(component_count)


def extract_raw_features(
    board: np.ndarray,
    accumulated_score: float = 0.0,
    num_colors: int = NUM_COLORS
) -> Dict[str, float]:
    """EXTRACTS ALL RAW UNSTANDARDISED HEURISTIC FEATURES FOR A BOARD STATE."""
    return {
        "score": float(accumulated_score),
        "mobility": calculate_mobility(board),
        "potential_matches": calculate_potential_matches(board, num_colors),
        "colour_balance": calculate_colour_balance(board, num_colors),
        "clustering": calculate_clustering(board),
    }


def evaluate_board(
    board: np.ndarray,
    accumulated_score: float = 0.0,
    weights: Optional[Dict[str, float]] = None,
    num_colors: int = NUM_COLORS,
    means: Optional[Dict[str, float]] = None,
    stds: Optional[Dict[str, float]] = None,
    disabled_features: Optional[Set[str]] = None
) -> float:
    """
    COMPUTES THE WEIGHTED LINEAR EVALUATION H(board).
    STANDARDISES RAW FEATURES SAFELY (HANDLING ZERO STD), APPLIES WEIGHTS,
    AND SUPPORTS FEATURE ABLATION BY IGNORING DISABLED FEATURES.
    """
    if weights is None:
        weights = DEFAULT_HEURISTIC_WEIGHTS
    if means is None:
        means = DEFAULT_FEATURE_MEANS
    if stds is None:
        stds = DEFAULT_FEATURE_STDS
    if disabled_features is None:
        disabled_features = set()

    raw_features = extract_raw_features(board, accumulated_score, num_colors)
    total_eval = 0.0

    for feature_name, raw_value in raw_features.items():
        if feature_name in disabled_features:
            continue

        weight = weights.get(feature_name, 0.0)
        if weight == 0.0:
            continue

        # STANDARDISE FEATURE VALUE
        mean = means.get(feature_name, 0.0)
        std = stds.get(feature_name, 1.0)
        std_safe = std if abs(std) > 1e-6 else 1.0
        
        # SCORE IS TYPICALLY SCALED OR TAKEN DIRECTLY; BOTH CONVENTIONS PRESERVE ORDER
        if feature_name == "score":
            normalized_value = raw_value
        else:
            normalized_value = (raw_value - mean) / std_safe

        total_eval += weight * normalized_value

    return float(total_eval)

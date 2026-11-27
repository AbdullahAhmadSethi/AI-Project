"""
Configuration module for the Candy Crush AI project.
Contains all default game settings, AI search parameters, heuristic weights,
and experimental evaluation configurations.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


# DEFAULT GAME CONFIGURATION
BOARD_ROWS: int = 8
BOARD_COLS: int = 8
NUM_COLORS: int = 5
DEFAULT_MAX_MOVES: int = 30
POINTS_PER_CANDY: int = 10

# ALTERNATIVE SETTINGS FOR SENSITIVITY EXPERIMENTS
ALTERNATIVE_MOVE_LIMITS: List[int] = [20, 30, 40]
ALTERNATIVE_COLOR_COUNTS: List[int] = [4, 5, 6]

# CONSOLE DISPLAY SYMBOLS FOR CANDY COLOURS
CANDY_SYMBOLS: List[str] = ["A", "B", "C", "D", "E", "F", "G", "H"]

# HEURISTIC FEATURE WEIGHTS (DEFAULT PRE-TUNED WEIGHTS)
DEFAULT_HEURISTIC_WEIGHTS = {
    "score": 1.0,
    "mobility": 0.8,
    "potential_matches": 0.6,
    "colour_balance": 0.3,
    "clustering": 0.4,
}

# MOBILITY CAP TO PREVENT OVER-DOMINATING THE HEURISTIC
MOBILITY_CAP: int = 30

# EXPECTIMAX SEARCH PARAMETERS
DEFAULT_EXPECTIMAX_DEPTH: int = 2
DEEPER_EXPECTIMAX_DEPTH: int = 3
DEFAULT_CHANCE_SAMPLES_K: int = 3
DEFAULT_BEAM_WIDTH_N: int = 6
MAX_SIMULATION_BUDGET: int = 5000

# MONTE CARLO ROLLOUT PARAMETERS
DEFAULT_MC_ROLLOUTS: int = 20

# SEED RANGES FOR EXPERIMENT SPLITS
TRAINING_SEEDS: Tuple[int, int] = (0, 99)
VALIDATION_SEEDS: Tuple[int, int] = (100, 199)
TEST_SEEDS_START: int = 1000
TEST_SEEDS_COUNT: int = 200

# RESULTS DIRECTORIES
RESULTS_CSV_DIR: str = "results/csv"
RESULTS_GRAPHS_DIR: str = "results/graphs"


@dataclass
class GameConfig:
    """Holds configuration parameters for a game session or experiment."""
    rows: int = BOARD_ROWS
    cols: int = BOARD_COLS
    num_colors: int = NUM_COLORS
    max_moves: int = DEFAULT_MAX_MOVES
    points_per_candy: int = POINTS_PER_CANDY
    expectimax_depth: int = DEFAULT_EXPECTIMAX_DEPTH
    chance_samples_k: int = DEFAULT_CHANCE_SAMPLES_K
    beam_width_n: int = DEFAULT_BEAM_WIDTH_N
    mc_rollouts: int = DEFAULT_MC_ROLLOUTS
    heuristic_weights: dict = field(default_factory=lambda: dict(DEFAULT_HEURISTIC_WEIGHTS))

"""
Unit tests for core game mechanics: legal swaps, gravity, refill, cascades, and scoring.
"""

import unittest
import numpy as np

from game.state import Move, GameState
from game.mechanics import (
    is_legal_swap,
    get_legal_moves,
    calculate_immediate_score,
    apply_gravity_and_refill,
    resolve_cascades,
    apply_move,
    reshuffle_board,
)


class TestMechanics(unittest.TestCase):
    def test_legal_and_illegal_swaps(self):
        """
        TEST THAT SWAPS ARE ACCEPTED ONLY WHEN THEY CREATE A MATCH OF >= 3.
        """
        # BOARD WITH A POTENTIAL HORIZONTAL MATCH AT ROW 0: [0, 0, 1] AND [0, 2] HAS COLOR 0
        board = np.array([
            [0, 0, 1, 2],
            [3, 4, 0, 1],
            [1, 2, 3, 4],
            [2, 3, 4, 0]
        ], dtype=int)

        # SWAPPING (0, 2) WITH (1, 2) BRINGS COLOR 0 INTO (0, 2), CREATING [0, 0, 0]
        legal_move = Move(0, 2, 1, 2)
        self.assertTrue(is_legal_swap(board, legal_move))

        # SWAPPING (2, 0) WITH (2, 1) CREATES NO MATCH
        illegal_move = Move(2, 0, 2, 1)
        self.assertFalse(is_legal_swap(board, illegal_move))

        # NON-ADJACENT SWAP IS ALWAYS ILLEGAL
        diagonal_move = Move(0, 0, 1, 1)
        self.assertFalse(is_legal_swap(board, diagonal_move))

    def test_immediate_score_calculation(self):
        """TEST DETERMINISTIC IMMEDIATE SCORE (10 * CANDIES_CLEARED * 1)."""
        board = np.array([
            [0, 0, 1, 2],
            [3, 4, 0, 1],
            [1, 2, 3, 4],
            [2, 3, 4, 0]
        ], dtype=int)

        move = Move(0, 2, 1, 2)
        score = calculate_immediate_score(board, move, points_per_candy=10)
        self.assertEqual(score, 30)

    def test_gravity_preserves_vertical_order(self):
        """TEST THAT SURVIVING CANDIES DROP DOWN AND KEEP RELATIVE ORDER."""
        board = np.array([
            [1, 0],
            [2, 0],
            [3, 0],
            [4, 0]
        ], dtype=int)

        # CLEAR CELLS AT (1, 0) AND (3, 0) IN COLUMN 0
        cleared_mask = np.zeros_like(board, dtype=bool)
        cleared_mask[1, 0] = True
        cleared_mask[3, 0] = True

        rng = np.random.default_rng(42)
        new_board = apply_gravity_and_refill(board, cleared_mask, num_colors=5, rng=rng)

        # IN COLUMN 0: ORIGINAL CANDIES AT (0,0) VAL 1 AND (2,0) VAL 3 MUST DROP TO ROWS 2 AND 3
        self.assertEqual(new_board[2, 0], 1)
        self.assertEqual(new_board[3, 0], 3)
        # TOP TWO CELLS (0, 0) AND (1, 0) ARE NEWLY REFILLED
        self.assertTrue(0 <= new_board[0, 0] < 5)
        self.assertTrue(0 <= new_board[1, 0] < 5)

    def test_cascade_scoring_formula(self):
        """
        TEST MULTI-LEVEL CASCADE RESOLUTION AND SCORING FORMULA.
        SCORE = 10 * NUM_CLEARED * CASCADE_LEVEL.
        """
        # CAREFULLY CRAFTED BOARD PRODUCING A 2-WAVE CASCADE:
        # ROW 2 HAS [0, 0, 0, 4] WHICH CLEARS AT WAVE 1 (3 CANDIES).
        # AFTER ROW 2 DROPS, COL 0 BECOMES [refill, 2, 2, 2], FORMING A VERTICAL 3-MATCH AT WAVE 2.
        board = np.array([
            [2, 0, 1, 3],
            [2, 3, 4, 0],
            [0, 0, 0, 4],
            [2, 1, 3, 2]
        ], dtype=int)

        # DETERMINISTIC REFILL RNG SUPPLYING NON-MATCHING CANDIES
        class SeqRNG:
            def __init__(self):
                self.stream = [4, 3, 1, 0, 4, 3, 1, 0]
                self.idx = 0

            def integers(self, low, high, size=None):
                count = size if isinstance(size, int) else int(np.prod(size))
                out = [self.stream[(self.idx + j) % len(self.stream)] for j in range(count)]
                self.idx += count
                return np.array(out, dtype=int).reshape(size)

        final_board, score, waves, total_cleared = resolve_cascades(
            board, num_colors=5, rng=SeqRNG(), points_per_candy=10
        )

        # WAVE 1: 3 CANDIES CLEARED AT LEVEL 1 -> 3 * 10 * 1 = 30 POINTS
        # WAVE 2: 3 CANDIES CLEARED AT LEVEL 2 -> 3 * 10 * 2 = 60 POINTS
        # TOTAL SCORE: 30 + 60 = 90 POINTS
        # TOTAL CLEARED: 6 CANDIES
        # TOTAL WAVES: 2
        self.assertEqual(score, 90)
        self.assertEqual(total_cleared, 6)
        self.assertEqual(waves, 2)

    def test_apply_move_transitions(self):
        """TEST FULL MOVE APPLICATION IN ENVIRONMENT."""
        board = np.array([
            [0, 0, 1, 2],
            [3, 4, 0, 1],
            [1, 2, 3, 4],
            [2, 3, 4, 0]
        ], dtype=int)

        state = GameState(board=board, moves_remaining=10, score=50)
        legal_move = Move(0, 2, 1, 2)
        rng = np.random.default_rng(99)

        result = apply_move(state, legal_move, num_colors=5, rng=rng)

        self.assertEqual(result.next_state.moves_remaining, 9)
        self.assertGreater(result.score_gained, 0)
        self.assertEqual(result.next_state.score, 50 + result.score_gained)
        self.assertFalse(result.is_terminal)

        # ENSURE ORIGINAL STATE WAS NOT MODIFIED
        self.assertEqual(state.moves_remaining, 10)
        self.assertEqual(state.score, 50)
        self.assertEqual(state.board[0, 2], 1)
        self.assertEqual(state.board[1, 2], 0)

    def test_illegal_move_raises_exception(self):
        """TEST THAT ATTEMPTING AN ILLEGAL MOVE RAISES VALUEERROR."""
        board = np.array([
            [0, 1, 2, 3],
            [1, 2, 3, 0],
            [2, 3, 0, 1],
            [3, 0, 1, 2]
        ], dtype=int)
        state = GameState(board=board, moves_remaining=5, score=0)
        illegal_move = Move(0, 0, 0, 1)

        with self.assertRaises(ValueError):
            apply_move(state, illegal_move, num_colors=5)


if __name__ == "__main__":
    unittest.main()

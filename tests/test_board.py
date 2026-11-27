"""
Unit tests for board generation, copying, and validation.
"""

import unittest
import numpy as np

from game.board import create_board, copy_board, validate_board, format_board
from game.mechanics import has_any_match, get_legal_moves


class TestBoard(unittest.TestCase):
    def test_board_shape_and_bounds(self):
        """TEST THAT GENERATED BOARD HAS 8X8 SHAPE AND VALUES IN [0, 4]."""
        rng = np.random.default_rng(42)
        board = create_board(rows=8, cols=8, num_colors=5, rng=rng)
        
        self.assertEqual(board.shape, (8, 8))
        self.assertTrue(validate_board(board, num_colors=5))
        self.assertTrue(np.all(board >= 0))
        self.assertTrue(np.all(board < 5))

    def test_no_initial_matches(self):
        """TEST THAT GENERATED BOARD HAS NO EXISTING 3-MATCHES."""
        for seed in [1, 2, 3, 42, 100, 999]:
            rng = np.random.default_rng(seed)
            board = create_board(rows=8, cols=8, num_colors=5, rng=rng)
            self.assertFalse(has_any_match(board), f"Board with seed {seed} has initial matches.")

    def test_initial_board_has_legal_moves(self):
        """TEST THAT GENERATED BOARD HAS AT LEAST ONE LEGAL MOVE."""
        for seed in [1, 2, 3, 42, 100, 999]:
            rng = np.random.default_rng(seed)
            board = create_board(rows=8, cols=8, num_colors=5, rng=rng)
            moves = get_legal_moves(board)
            self.assertGreater(len(moves), 0, f"Board with seed {seed} has 0 legal moves.")

    def test_reproducibility_with_seed(self):
        """TEST THAT IDENTICAL SEED PRODUCES EXACTLY IDENTICAL BOARDS."""
        rng1 = np.random.default_rng(777)
        board1 = create_board(rows=8, cols=8, num_colors=5, rng=rng1)

        rng2 = np.random.default_rng(777)
        board2 = create_board(rows=8, cols=8, num_colors=5, rng=rng2)

        np.testing.assert_array_equal(board1, board2)

    def test_copy_board_independence(self):
        """TEST THAT COPYING THE BOARD DOES NOT AFFECT THE ORIGINAL."""
        board = np.zeros((8, 8), dtype=int)
        copied = copy_board(board)
        copied[0, 0] = 4
        self.assertEqual(board[0, 0], 0)
        self.assertEqual(copied[0, 0], 4)

    def test_format_board_output(self):
        """TEST THAT FORMAT BOARD PRODUCES A NON-EMPTY STRING WITH EXPECTED HEADERS."""
        board = np.zeros((4, 4), dtype=int)
        rendered = format_board(board)
        self.assertIn("0 | A A A A", rendered)


if __name__ == "__main__":
    unittest.main()

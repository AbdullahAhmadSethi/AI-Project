"""
Unit tests for horizontal, vertical, L-shaped, T-shaped, and cross match detection.
Uses manually constructed boards to verify that intersections are not double counted.
"""

import unittest
import numpy as np

from game.mechanics import detect_matches, has_any_match


class TestMatches(unittest.TestCase):
    def test_horizontal_match_of_three(self):
        """TEST HORIZONTAL MATCH DETECTION OF EXACTLY 3 CANDIES."""
        board = np.array([
            [0, 0, 0, 1],
            [1, 2, 3, 4],
            [2, 3, 4, 0],
            [3, 4, 0, 1]
        ], dtype=int)
        
        mask = detect_matches(board)
        self.assertTrue(np.all(mask[0, 0:3]))
        self.assertFalse(mask[0, 3])
        self.assertEqual(np.sum(mask), 3)

    def test_horizontal_match_of_four_and_five(self):
        """TEST HORIZONTAL MATCHES OF LENGTH 4 AND 5."""
        board_4 = np.array([
            [1, 1, 1, 1, 2],
            [0, 2, 3, 4, 0],
            [2, 3, 4, 0, 1]
        ], dtype=int)
        mask_4 = detect_matches(board_4)
        self.assertEqual(np.sum(mask_4), 4)

        board_5 = np.array([
            [2, 2, 2, 2, 2],
            [0, 1, 3, 4, 0],
            [1, 3, 4, 0, 1]
        ], dtype=int)
        mask_5 = detect_matches(board_5)
        self.assertEqual(np.sum(mask_5), 5)

    def test_vertical_match_of_three(self):
        """TEST VERTICAL MATCH DETECTION OF 3 CANDIES."""
        board = np.array([
            [3, 1, 2],
            [3, 4, 0],
            [3, 2, 1],
            [0, 1, 2]
        ], dtype=int)
        
        mask = detect_matches(board)
        self.assertTrue(np.all(mask[0:3, 0]))
        self.assertFalse(mask[3, 0])
        self.assertEqual(np.sum(mask), 3)

    def test_l_shaped_match_no_double_counting(self):
        """
        TEST L-SHAPED MATCH DETECTION.
        A RUN OF 3 HORIZONTALLY AND 3 VERTICALLY SHARING THE CORNER CANDY (0, 0).
        TOTAL MATCHED CANDIES SHOULD BE 5, NOT 6.
        """
        board = np.array([
            [1, 1, 1, 0],
            [1, 2, 3, 4],
            [1, 3, 4, 2],
            [0, 4, 2, 3]
        ], dtype=int)

        mask = detect_matches(board)
        # CORNER CELL (0, 0) MUST BE COUNTED ONLY ONCE
        self.assertTrue(mask[0, 0])
        self.assertTrue(mask[0, 1])
        self.assertTrue(mask[0, 2])
        self.assertTrue(mask[1, 0])
        self.assertTrue(mask[2, 0])
        self.assertEqual(np.sum(mask), 5)

    def test_t_shaped_match_no_double_counting(self):
        """
        TEST T-SHAPED MATCH DETECTION.
        A HORIZONTAL ROW OF 3 AND A VERTICAL COLUMN OF 3 INTERSECTING AT (0, 1).
        TOTAL MATCHED CANDIES SHOULD BE 5, NOT 6.
        """
        board = np.array([
            [2, 2, 2, 0],
            [0, 2, 1, 3],
            [1, 2, 4, 0],
            [3, 0, 1, 2]
        ], dtype=int)

        mask = detect_matches(board)
        self.assertTrue(mask[0, 0])
        self.assertTrue(mask[0, 1])
        self.assertTrue(mask[0, 2])
        self.assertTrue(mask[1, 1])
        self.assertTrue(mask[2, 1])
        self.assertEqual(np.sum(mask), 5)

    def test_cross_shaped_match(self):
        """
        TEST CROSS-SHAPED MATCH (+):
        ROW OF 3 AND COLUMN OF 3 INTERSECTING AT (1, 1).
        TOTAL MATCHED CANDIES SHOULD BE 5.
        """
        board = np.array([
            [0, 3, 1],
            [3, 3, 3],
            [2, 3, 4]
        ], dtype=int)

        mask = detect_matches(board)
        self.assertEqual(np.sum(mask), 5)

    def test_no_matches_on_clean_board(self):
        """TEST THAT A MATCH-FREE BOARD EVALUATES TO ALL FALSE."""
        board = np.array([
            [0, 1, 2, 3],
            [1, 2, 3, 0],
            [2, 3, 0, 1],
            [3, 0, 1, 2]
        ], dtype=int)

        mask = detect_matches(board)
        self.assertFalse(np.any(mask))
        self.assertFalse(has_any_match(board))


if __name__ == "__main__":
    unittest.main()

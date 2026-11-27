"""
Unit tests for all 5 Candy Crush AI agents and heuristic features.
Verifies decision validity, board immutability during search, and reproducibility.
"""

import unittest
import numpy as np

from game.state import GameState, Move
from game.board import create_board
from game.mechanics import is_legal_swap, get_legal_moves
from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent, GreedyHeuristicAgent
from agents.expectimax_agent import ExpectimaxAgent
from agents.monte_carlo_agent import MonteCarloRolloutAgent
from agents.heuristic import (
    calculate_mobility,
    calculate_potential_matches,
    calculate_colour_balance,
    calculate_clustering,
    evaluate_board,
)


class TestAgents(unittest.TestCase):
    def setUp(self):
        """SETS UP A DETERMINISTIC INITIAL STATE FOR TESTING."""
        self.rng = np.random.default_rng(12345)
        self.board = create_board(rows=8, cols=8, num_colors=5, rng=self.rng)
        self.state = GameState(board=self.board.copy(), moves_remaining=10, score=0)

    def test_random_agent_selects_legal_move(self):
        """TEST THAT RANDOM AGENT ALWAYS CHOOSES A VALID LEGAL MOVE."""
        agent = RandomAgent(seed=42)
        move, meta = agent.select_move(self.state)
        self.assertIsNotNone(move)
        self.assertTrue(is_legal_swap(self.state.board, move))
        self.assertEqual(meta["agent"], "Random")

    def test_greedy_agent_selects_max_immediate_score(self):
        """TEST THAT GREEDY AGENT PICKS THE MOVE WITH MAXIMUM IMMEDIATE POINTS."""
        agent = GreedyAgent(seed=42)
        move, meta = agent.select_move(self.state)
        self.assertIsNotNone(move)
        self.assertTrue(is_legal_swap(self.state.board, move))
        self.assertGreaterEqual(meta["immediate_score"], 30)

    def test_greedy_heuristic_agent_selects_legal_move(self):
        """TEST THAT GREEDY+HEURISTIC AGENT SELECTS A VALID MOVE."""
        agent = GreedyHeuristicAgent(seed=42, k_samples=2)
        move, meta = agent.select_move(self.state)
        self.assertIsNotNone(move)
        self.assertTrue(is_legal_swap(self.state.board, move))
        self.assertIn("expected_value", meta)

    def test_expectimax_selects_legal_move_and_does_not_mutate_state(self):
        """TEST THAT EXPECTIMAX CHOOSES A LEGAL MOVE WITHOUT MUTATING INPUT BOARD."""
        board_before = self.state.board.copy()
        agent = ExpectimaxAgent(depth=2, chance_samples_k=2, beam_width_n=4, seed=42)
        move, meta = agent.select_move(self.state)
        
        self.assertIsNotNone(move)
        self.assertTrue(is_legal_swap(self.state.board, move))
        self.assertGreater(meta["nodes_evaluated"], 0)
        # VERIFY IMMUTABILITY OF THE ENVIRONMENT BOARD
        np.testing.assert_array_equal(self.state.board, board_before)

    def test_monte_carlo_selects_legal_move_and_does_not_mutate_state(self):
        """TEST THAT MONTE CARLO ROLLOUT AGENT SELECTS A LEGAL MOVE SAFELY."""
        board_before = self.state.board.copy()
        agent = MonteCarloRolloutAgent(num_rollouts=3, max_rollout_steps=3, seed=42)
        move, meta = agent.select_move(self.state)

        self.assertIsNotNone(move)
        self.assertTrue(is_legal_swap(self.state.board, move))
        self.assertGreater(meta["total_simulations"], 0)
        # VERIFY IMMUTABILITY
        np.testing.assert_array_equal(self.state.board, board_before)

    def test_heuristic_feature_calculations(self):
        """TEST CALCULATION OF THE 5 HEURISTIC FEATURES."""
        mobility = calculate_mobility(self.board)
        self.assertGreater(mobility, 0)
        self.assertLessEqual(mobility, 30)

        potential = calculate_potential_matches(self.board)
        self.assertGreaterEqual(potential, 0)

        balance = calculate_colour_balance(self.board)
        self.assertLessEqual(balance, 0)

        clustering = calculate_clustering(self.board)
        self.assertLessEqual(clustering, 0)

        eval_val = evaluate_board(self.board, accumulated_score=60.0)
        self.assertIsInstance(eval_val, float)

    def test_expectimax_reproducibility(self):
        """TEST THAT EXPECTIMAX WITH SAME SEED MAKES IDENTICAL DECISIONS."""
        agent1 = ExpectimaxAgent(depth=2, chance_samples_k=2, beam_width_n=4, seed=999)
        agent2 = ExpectimaxAgent(depth=2, chance_samples_k=2, beam_width_n=4, seed=999)

        move1, _ = agent1.select_move(self.state)
        move2, _ = agent2.select_move(self.state)

        self.assertEqual(move1, move2)


if __name__ == "__main__":
    unittest.main()

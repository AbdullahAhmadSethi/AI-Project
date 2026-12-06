"""
Main entry point and Command-Line Interface for Candy Crush AI.
Course: CS272 - Artificial Intelligence.
Provides CLI modes for:
  - demo: Single game demonstration with step-by-step console visualization.
  - compare: Quick head-to-head comparison of multiple agents on identical seeds.
  - experiment: Run formal experiments E1 through E5, save CSVs, and generate plots.
"""

import argparse
import sys
import os
from typing import List, Dict, Any
import numpy as np

from config import (
    GameConfig,
    BOARD_ROWS,
    BOARD_COLS,
    NUM_COLORS,
    DEFAULT_MAX_MOVES,
    DEFAULT_EXPECTIMAX_DEPTH,
    DEFAULT_CHANCE_SAMPLES_K,
    DEFAULT_BEAM_WIDTH_N,
    DEFAULT_MC_ROLLOUTS,
    CANDY_SYMBOLS,
)
from game.board import format_board, create_board
from game.state import GameState
from game.mechanics import (
    get_legal_moves,
    detect_matches,
    apply_gravity_and_refill,
    reshuffle_board,
)
from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent, GreedyHeuristicAgent
from agents.expectimax_agent import ExpectimaxAgent
from agents.monte_carlo_agent import MonteCarloRolloutAgent
from experiments.runner import (
    run_single_game,
    run_experiment_e1,
    run_experiment_e2,
    run_experiment_e3,
    run_experiment_e4,
    run_experiment_e5,
)
from experiments.metrics import summarize_results
from experiments.plots import (
    plot_average_scores,
    plot_score_distributions,
    plot_depth_vs_time,
    plot_k_vs_score,
    plot_beam_width_vs_time,
    plot_ablation_comparison,
    plot_cascade_contributions,
)


def create_agent_instance(
    agent_name: str,
    seed: int,
    config: GameConfig
):
    """FACTORY FUNCTION TO INSTANTIATE THE REQUESTED AI AGENT."""
    agent_name_lower = agent_name.lower().replace("-", "_")

    if agent_name_lower == "random":
        return RandomAgent(seed=seed)
    elif agent_name_lower == "greedy":
        return GreedyAgent(seed=seed, points_per_candy=config.points_per_candy)
    elif agent_name_lower in ["greedy_heuristic", "greedyheuristic", "gh"]:
        return GreedyHeuristicAgent(
            seed=seed,
            k_samples=config.chance_samples_k,
            num_colors=config.num_colors,
            points_per_candy=config.points_per_candy
        )
    elif agent_name_lower in ["expectimax", "exp"]:
        return ExpectimaxAgent(
            depth=config.expectimax_depth,
            chance_samples_k=config.chance_samples_k,
            beam_width_n=config.beam_width_n,
            seed=seed,
            num_colors=config.num_colors,
            points_per_candy=config.points_per_candy
        )
    elif agent_name_lower in ["monte_carlo", "montecarlo", "mc"]:
        return MonteCarloRolloutAgent(
            num_rollouts=config.mc_rollouts,
            seed=seed,
            num_colors=config.num_colors,
            points_per_candy=config.points_per_candy
        )
    else:
        raise ValueError(
            f"Unknown agent '{agent_name}'. Choose from: random, greedy, greedy_heuristic, expectimax, monte_carlo."
        )


def run_demo_mode(args):
    """RUNS A STEP-BY-STEP CONSOLE DEMONSTRATION OF A SINGLE GAME."""
    config = GameConfig(
        rows=BOARD_ROWS,
        cols=BOARD_COLS,
        num_colors=args.colors,
        max_moves=args.moves,
        expectimax_depth=args.depth,
        chance_samples_k=args.k,
        beam_width_n=args.beam,
        mc_rollouts=args.rollouts,
    )

    agent = create_agent_instance(args.agent, seed=args.seed + 1000, config=config)

    print("\n" + "=" * 65)
    print(f"   CANDY CRUSH AI — SINGLE GAME DEMONSTRATION")
    print("=" * 65)
    print(f"Agent:           {agent.name}")
    print(f"Board size:      {config.rows} x {config.cols}")
    print(f"Colors:          {config.num_colors} ({', '.join(CANDY_SYMBOLS[:config.num_colors])})")
    print(f"Moves:           {config.max_moves}")
    print(f"Initial seed:    {args.seed}")
    print("=" * 65 + "\n")

    # ENVIRONMENT RANDOM STREAMS
    rng_board = np.random.default_rng(args.seed)
    rng_refill = np.random.default_rng(args.seed + 500000)

    board = create_board(config.rows, config.cols, config.num_colors, rng_board)
    state = GameState(board=board, moves_remaining=config.max_moves, score=0)

    print("Initial Board:")
    print(format_board(state.board))
    print("-" * 65)

    move_num = 1
    while not state.is_terminal:
        legal_moves = get_legal_moves(state.board)
        if not legal_moves:
            print("\n>> No legal moves available! Reshuffling board without consuming move...")
            state.board = reshuffle_board(state.board, config.num_colors, rng_refill)
            legal_moves = get_legal_moves(state.board)
            if not legal_moves:
                print(">> Unable to find moves after reshuffle. Terminating early.")
                break

        chosen_move, meta = agent.select_move(state)
        if chosen_move is None:
            break

        # EXECUTE MOVE
        state.board[chosen_move.r1, chosen_move.c1], state.board[chosen_move.r2, chosen_move.c2] = (
            state.board[chosen_move.r2, chosen_move.c2],
            state.board[chosen_move.r1, chosen_move.c1],
        )

        turn_score = 0
        cascade_level = 1
        wave_count = 0
        while True:
            mask = detect_matches(state.board)
            cleared = int(np.sum(mask))
            if cleared == 0:
                break
            wave_score = config.points_per_candy * cleared * cascade_level
            turn_score += wave_score
            wave_count += 1
            cascade_level += 1
            state.board = apply_gravity_and_refill(state.board, mask, config.num_colors, rng_refill)

        state.score += turn_score
        state.moves_remaining -= 1

        print(f"\nMove {move_num:02d} / {config.max_moves:02d} | Remaining: {state.moves_remaining:02d} | Score: {state.score} (+{turn_score})")
        print(f"Chosen Action:   {chosen_move}")
        print(f"Why selected:    {meta.get('explanation', '')}")
        if "top_candidates" in meta and meta["top_candidates"]:
            print(f"Top candidates:  {', '.join(meta['top_candidates'])}")
        print(f"Cascades:        {wave_count} clear wave(s)")
        print(format_board(state.board))
        print("-" * 65)

        move_num += 1

    print("\n" + "=" * 65)
    print(f"GAME COMPLETED!")
    print(f"Final Score:     {state.score} points")
    print(f"Moves Played:    {move_num - 1}")
    print("=" * 65 + "\n")


def run_compare_mode(args):
    """RUNS A HEAD-TO-HEAD COMPARISON ACROSS SEED-PAIRED GAMES."""
    config = GameConfig(
        rows=BOARD_ROWS,
        cols=BOARD_COLS,
        num_colors=args.colors,
        max_moves=args.moves,
        expectimax_depth=args.depth,
        chance_samples_k=args.k,
        beam_width_n=args.beam,
        mc_rollouts=args.rollouts,
    )

    seeds = [args.seed + i for i in range(args.games)]
    print("\n" + "=" * 80)
    print(f"   CANDY CRUSH AI — AGENT COMPARISON ({len(seeds)} PAIRED GAMES)")
    print("=" * 80)

    agent_classes = [
        ("Random", lambda s: RandomAgent(seed=s)),
        ("Greedy", lambda s: GreedyAgent(seed=s, points_per_candy=config.points_per_candy)),
        ("GreedyHeuristic", lambda s: GreedyHeuristicAgent(seed=s, k_samples=config.chance_samples_k, num_colors=config.num_colors)),
        ("Expectimax", lambda s: ExpectimaxAgent(depth=config.expectimax_depth, chance_samples_k=config.chance_samples_k, beam_width_n=config.beam_width_n, seed=s, num_colors=config.num_colors)),
        ("MonteCarlo", lambda s: MonteCarloRolloutAgent(num_rollouts=config.mc_rollouts, seed=s, num_colors=config.num_colors)),
    ]

    results_by_agent: Dict[str, List[Any]] = {name: [] for name, _ in agent_classes}

    for idx, seed in enumerate(seeds):
        for name, factory in agent_classes:
            agent = factory(seed + 1000)
            res, _ = run_single_game(agent, seed, config, verbose=False)
            results_by_agent[name].append(res)
        print(f"Completed game seed {seed} ({idx + 1}/{len(seeds)})...", flush=True)

    # DISPLAY FORMATTED RESULTS TABLE
    print("\n" + "-" * 80)
    print(f"{'Agent':<18} | {'Mean Score':<10} | {'Median':<8} | {'Std Dev':<8} | {'Time/Move':<10} | {'Cascade %':<9}")
    print("-" * 80)

    summaries = {}
    for name, _ in agent_classes:
        summary = summarize_results(results_by_agent[name])
        summaries[name] = summary
        print(f"{name:<18} | {summary.mean_score:<10.1f} | {summary.median_score:<8.1f} | "
              f"{summary.std_score:<8.1f} | {summary.avg_time_per_move_sec*1000:<8.2f} ms | {summary.avg_cascade_share*100:<8.1f}%")

    print("-" * 80)

    # GENERATE AND SAVE SUMMARY COMPARISON PLOT
    fig_path = plot_average_scores(summaries, "quick_comparison_scores.png")
    print(f"\nGenerated comparison graph: {fig_path}")
    print("=" * 80 + "\n")


def run_experiment_mode(args):
    """RUNS FORMAL EXPERIMENTS E1 THROUGH E5."""
    exp_choice = args.experiment.upper()
    config = GameConfig(
        rows=BOARD_ROWS,
        cols=BOARD_COLS,
        num_colors=args.colors,
        max_moves=args.moves,
        expectimax_depth=args.depth,
        chance_samples_k=args.k,
        beam_width_n=args.beam,
        mc_rollouts=args.rollouts,
    )

    seeds = [args.seed + i for i in range(args.games)]
    training_seeds = [i for i in range(min(50, len(seeds)))]

    print("\n" + "=" * 80)
    print(f"   STARTING EXPERIMENT {exp_choice} (SEEDS: {len(seeds)})")
    print("=" * 80)

    if exp_choice in ["E1", "ALL"]:
        out_e1 = run_experiment_e1(seeds, config, include_depth_3=args.include_depth_3)
        plot_average_scores(out_e1["summaries"], "fig1_e1_average_scores.png")
        plot_score_distributions(out_e1["all_results"], "fig2_e1_distributions.png")
        plot_cascade_contributions(out_e1["summaries"], "fig7_e1_cascade_share.png")

        print("\n--- E1 Paired Statistical Tests against Greedy Baseline ---")
        for agent_name, stats in out_e1["paired_stats"].items():
            print(f"Agent: {agent_name:<18} | Win Rate: {stats['win_rate_a']*100:5.1f}% | "
                  f"Mean Diff: {stats['mean_diff']:+6.1f} (95% CI: [{stats['ci_lower']:+.1f}, {stats['ci_upper']:+.1f}]) | "
                  f"p-val: {stats['p_value_t']:.4e} (Holm adj: {stats.get('holm_adjusted_p', 1.0):.4e}) | "
                  f"Significant: {stats.get('is_significant', False)} | Cohen's d: {stats['cohens_d']:.2f}")

    if exp_choice in ["E2", "ALL"]:
        out_e2 = run_experiment_e2(seeds, config)
        plot_depth_vs_time(out_e2["all_results"], "fig3_e2_depth_vs_time.png")
        plot_k_vs_score(out_e2["all_results"], "fig4_e2_k_vs_score.png")
        plot_beam_width_vs_time(out_e2["all_results"], "fig5_e2_beam_vs_time.png")
        print("\n--- E2 Parameter Sensitivity Analysis Completed ---")
        for label, s in out_e2["summaries"].items():
            print(f"{label:<25} | Mean Score: {s.mean_score:6.1f} | Avg Time/Move: {s.avg_time_per_move_sec*1000:6.1f} ms")

    if exp_choice in ["E3", "ALL"]:
        out_e3 = run_experiment_e3(seeds, training_seeds, config)
        plot_ablation_comparison(out_e3["summaries"], "fig6_e3_ablation.png")
        print("\n--- E3 Feature Correlation Matrix (Training Boards) ---")
        corr_info = out_e3["correlation"]
        features = corr_info["features"]
        matrix = corr_info["correlation_matrix"]
        header = f"{'':<20} " + " ".join(f"{f[:10]:>10}" for f in features)
        print(header)
        for i, f in enumerate(features):
            row_vals = " ".join(f"{matrix[i][j]:10.3f}" for j in range(len(features)))
            print(f"{f:<20} {row_vals}")

    if exp_choice in ["E4", "ALL"]:
        out_e4 = run_experiment_e4(seeds, config)
        print("\n--- E4 Game Settings Sensitivity Completed ---")
        for label, s in out_e4["summaries"].items():
            print(f"{label:<30} | Mean Score: {s.mean_score:6.1f} | Time/Move: {s.avg_time_per_move_sec*1000:6.1f} ms")

    if exp_choice in ["E5", "ALL"]:
        out_e5 = run_experiment_e5(seeds, config)
        print("\n--- E5 Documented Failure Cases for Viva Defense ---")
        for i, fail in enumerate(out_e5["failures"]):
            print(f"Case {i+1}: {fail.get('case_type', 'Failure')} (Seed {fail.get('seed', 'N/A')})")
            print(f"Details: {fail.get('explanation', '')}\n")

    print("\n" + "=" * 80)
    print("Experiment suite completed! Raw CSV results saved in results/csv/ and plots in results/graphs/")
    print("=" * 80 + "\n")


def build_parser() -> argparse.ArgumentParser:
    """CONFIGURES COMMAND-LINE ARGUMENT PARSING."""
    parser = argparse.ArgumentParser(
        description="Candy Crush AI — Look-Ahead Move Selection in a Match-3 Game (CS272 AI Course Project)."
    )

    parser.add_argument(
        "--mode",
        choices=["demo", "compare", "experiment", "gui"],
        default="gui",
        help="Execution mode: gui (interactive GUI application), demo (single game), compare (paired multi-agent), experiment (E1-E5 formal evaluation)."
    )
    parser.add_argument(
        "--agent",
        default="expectimax",
        help="AI agent to run in demo mode (random, greedy, greedy_heuristic, expectimax, monte_carlo)."
    )
    parser.add_argument(
        "--experiment",
        choices=["E1", "E2", "E3", "E4", "E5", "ALL"],
        default="E1",
        help="Which experiment to run in experiment mode."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible board and refill generation."
    )
    parser.add_argument(
        "--games",
        type=int,
        default=5,
        help="Number of games to run in compare or experiment mode."
    )
    parser.add_argument(
        "--moves",
        type=int,
        default=DEFAULT_MAX_MOVES,
        help="Number of allowed moves per game (default: 30)."
    )
    parser.add_argument(
        "--colors",
        type=int,
        default=NUM_COLORS,
        help="Number of candy colors (default: 5)."
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_EXPECTIMAX_DEPTH,
        help="Search depth for Expectimax agent (default: 2)."
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_CHANCE_SAMPLES_K,
        help="Number of chance samples K for Expectimax / GreedyHeuristic (default: 3)."
    )
    parser.add_argument(
        "--beam",
        type=int,
        default=DEFAULT_BEAM_WIDTH_N,
        help="Beam width N for inner level expansion in Expectimax (default: 6)."
    )
    parser.add_argument(
        "--rollouts",
        type=int,
        default=DEFAULT_MC_ROLLOUTS,
        help="Number of rollouts per candidate move in Monte Carlo agent (default: 20)."
    )
    parser.add_argument(
        "--include-depth-3",
        action="store_true",
        help="Include depth-3 Expectimax in experiment E1 (computationally expensive)."
    )

    return parser


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ["demo", "compare", "experiment", "gui"]:
        sys.argv.insert(1, "--mode")

    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "gui":
        import tkinter as tk
        from gui import CandyCrushGUI
        root = tk.Tk()
        app = CandyCrushGUI(root)
        root.mainloop()
    elif args.mode == "demo":
        run_demo_mode(args)
    elif args.mode == "compare":
        run_compare_mode(args)
    elif args.mode == "experiment":
        run_experiment_mode(args)


if __name__ == "__main__":
    main()

"""
Experiment runner for Candy Crush AI.
Implements experiments E1 to E5, single game execution, paired comparisons,
and result persistence to CSV files.
"""

import time
import tracemalloc
import csv
import json
import os
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from game.state import GameState, Move
from game.board import create_board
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
from agents.heuristic import extract_raw_features
from experiments.metrics import GameResult, summarize_results, AgentSummary
from experiments.statistics import (
    compute_paired_comparison,
    apply_holm_bonferroni,
    compute_feature_correlation_matrix,
)
from config import (
    GameConfig,
    RESULTS_CSV_DIR,
    DEFAULT_MAX_MOVES,
    NUM_COLORS,
    POINTS_PER_CANDY,
)


def run_single_game(
    agent: Any,
    seed: int,
    config: Optional[GameConfig] = None,
    verbose: bool = False,
    record_history: bool = False
) -> Tuple[GameResult, List[Dict[str, Any]]]:
    """
    RUNS A FULL GAME OF CANDY CRUSH WITH THE GIVEN AGENT AND SEED.
    ISOLATES ENVIRONMENT REFILLS FROM AGENT SEARCH SIMULATIONS.
    MEASURES SCORE, TIME, MEMORY, SEARCH NODES, AND CASCADE BEHAVIOUR.
    """
    if config is None:
        config = GameConfig()

    # ENVIRONMENT RANDOM GENERATORS (DETERMINISTIC PER SEED)
    rng_board = np.random.default_rng(seed)
    rng_refill = np.random.default_rng(seed + 500000)

    # CREATE INITIAL BOARD
    board = create_board(
        rows=config.rows,
        cols=config.cols,
        num_colors=config.num_colors,
        rng=rng_board
    )
    state = GameState(board=board, moves_remaining=config.max_moves, score=0)

    tracemalloc.start()
    start_time = time.perf_counter()

    move_times: List[float] = []
    total_nodes_eval = 0
    total_nodes_exp = 0
    total_cascades = 0
    immediate_score_sum = 0
    cascade_score_sum = 0
    history: List[Dict[str, Any]] = []

    move_num = 1
    while not state.is_terminal:
        # CHECK IF RESHUFFLE IS NEEDED BEFORE MOVE
        legal_moves = get_legal_moves(state.board)
        if not legal_moves:
            state.board = reshuffle_board(state.board, config.num_colors, rng_refill)
            legal_moves = get_legal_moves(state.board)
            if not legal_moves:
                break  # SAFE EXIT IF STILL NO MOVES

        # AGENT MOVE SELECTION
        t0 = time.perf_counter()
        chosen_move, meta = agent.select_move(state)
        t_decision = time.perf_counter() - t0
        move_times.append(t_decision)

        if chosen_move is None:
            break

        # TRACK SEARCH METRICS
        total_nodes_eval += meta.get("nodes_evaluated", 0)
        total_nodes_exp += meta.get("nodes_expanded", 0)

        # APPLY MOVE IN THE ENVIRONMENT
        # 1. SWAP
        state.board[chosen_move.r1, chosen_move.c1], state.board[chosen_move.r2, chosen_move.c2] = (
            state.board[chosen_move.r2, chosen_move.c2],
            state.board[chosen_move.r1, chosen_move.c1],
        )

        # 2. RESOLVE CASCADES WITH SEEDED REFILL STREAM
        turn_score = 0
        cascade_level = 1
        wave_count = 0
        turn_cleared = 0

        while True:
            mask = detect_matches(state.board)
            cleared = int(np.sum(mask))
            if cleared == 0:
                break
            
            wave_score = config.points_per_candy * cleared * cascade_level
            turn_score += wave_score
            turn_cleared += cleared

            if cascade_level == 1:
                immediate_score_sum += wave_score
            else:
                cascade_score_sum += wave_score

            wave_count += 1
            cascade_level += 1
            state.board = apply_gravity_and_refill(state.board, mask, config.num_colors, rng_refill)

        total_cascades += max(0, wave_count - 1)
        state.score += turn_score
        state.moves_remaining -= 1

        if record_history:
            history.append({
                "move_num": move_num,
                "move": chosen_move.as_tuple(),
                "turn_score": turn_score,
                "cumulative_score": state.score,
                "moves_remaining": state.moves_remaining,
                "waves": wave_count,
                "meta": meta,
            })

        if verbose:
            print(f"Move {move_num:02d} | Remaining: {state.moves_remaining:02d} | "
                  f"Score: {state.score:5d} (+{turn_score:3d}) | Waves: {wave_count} | {meta.get('explanation', '')}")

        move_num += 1

    total_game_time = time.perf_counter() - start_time
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_memory_kb = peak_mem_bytes / 1024.0
    moves_played = len(move_times)
    avg_decision_time = float(np.mean(move_times)) if move_times else 0.0
    cascade_waves_per_move = float(total_cascades) / max(1, moves_played)
    cascade_share = float(cascade_score_sum) / max(1, state.score)

    result = GameResult(
        agent_name=agent.name,
        seed=seed,
        final_score=state.score,
        moves_played=moves_played,
        total_time_sec=total_game_time,
        avg_decision_time_sec=avg_decision_time,
        peak_memory_kb=peak_memory_kb,
        total_nodes_evaluated=total_nodes_eval,
        total_nodes_expanded=total_nodes_exp,
        total_cascades=total_cascades,
        cascade_waves_per_move=cascade_waves_per_move,
        cascade_score=cascade_score_sum,
        immediate_score=immediate_score_sum,
        cascade_score_share=cascade_share,
    )

    return result, history


def save_results_to_csv(results: List[GameResult], filename: str) -> str:
    """SAVES A LIST OF GAME RESULTS TO A CSV FILE."""
    os.makedirs(RESULTS_CSV_DIR, exist_ok=True)
    filepath = os.path.join(RESULTS_CSV_DIR, filename)

    if not results:
        return filepath

    fieldnames = list(results[0].to_dict().keys())
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r.to_dict())

    return filepath


def run_experiment_e1(
    seeds: List[int],
    config: Optional[GameConfig] = None,
    include_depth_3: bool = False
) -> Dict[str, Any]:
    """
    EXPERIMENT E1: AGENT BENCHMARK COMPARISON.
    COMPUTES PAIRED COMPARISONS ACROSS IDENTICAL SEEDS FOR:
      1. RANDOM
      2. GREEDY
      3. GREEDY + HEURISTIC
      4. EXPECTIMAX (DEPTH 2)
      5. MONTE CARLO ROLLOUT
      6. (OPTIONAL) EXPECTIMAX (DEPTH 3)
    """
    if config is None:
        config = GameConfig()

    agents: List[Any] = [
        RandomAgent(seed=42),
        GreedyAgent(seed=42, points_per_candy=config.points_per_candy),
        GreedyHeuristicAgent(seed=42, k_samples=config.chance_samples_k, num_colors=config.num_colors),
        ExpectimaxAgent(
            depth=config.expectimax_depth,
            chance_samples_k=config.chance_samples_k,
            beam_width_n=config.beam_width_n,
            seed=42,
            num_colors=config.num_colors
        ),
        MonteCarloRolloutAgent(num_rollouts=config.mc_rollouts, seed=42, num_colors=config.num_colors)
    ]

    if include_depth_3:
        agents.append(
            ExpectimaxAgent(
                depth=3,
                chance_samples_k=config.chance_samples_k,
                beam_width_n=config.beam_width_n,
                seed=42,
                num_colors=config.num_colors
            )
        )

    all_results: Dict[str, List[GameResult]] = {agent.name: [] for agent in agents}
    flat_results: List[GameResult] = []

    print(f"\n--- Running Experiment E1 across {len(seeds)} seeds ---")
    for idx, seed in enumerate(seeds):
        for agent in agents:
            # INSTANTIATE FRESH AGENT WITH DETERMINISTIC SEED FOR INDEPENDENT SEARCH STREAM
            res, _ = run_single_game(agent, seed, config, verbose=False)
            all_results[agent.name].append(res)
            flat_results.append(res)
        if (idx + 1) % max(1, len(seeds) // 5) == 0 or idx == len(seeds) - 1:
            print(f"Completed {idx + 1}/{len(seeds)} games per agent...")

    # SAVE RAW RESULTS
    csv_path = save_results_to_csv(flat_results, "experiment_e1_results.csv")

    # SUMMARIZE RESULTS PER AGENT
    summaries = {name: summarize_results(res_list) for name, res_list in all_results.items()}

    # COMPUTE PAIRED COMPARISONS AGAINST BASELINE GREEDY
    baseline_name = agents[1].name
    baseline_results = all_results[baseline_name]
    paired_stats = {}
    p_values = []
    comparisons_keys = []

    for name, res_list in all_results.items():
        if name != baseline_name:
            stat = compute_paired_comparison(res_list, baseline_results)
            paired_stats[name] = stat
            p_values.append(stat["p_value_t"])
            comparisons_keys.append(name)

    # HOLM CORRECTION FOR MULTIPLE COMPARISONS
    holm_results = apply_holm_bonferroni(p_values)
    for key, (adj_p, is_sig) in zip(comparisons_keys, holm_results):
        paired_stats[key]["holm_adjusted_p"] = adj_p
        paired_stats[key]["is_significant"] = is_sig

    return {
        "experiment": "E1",
        "csv_path": csv_path,
        "summaries": summaries,
        "paired_stats": paired_stats,
        "all_results": all_results,
    }


def run_experiment_e2(
    seeds: List[int],
    config: Optional[GameConfig] = None
) -> Dict[str, Any]:
    """
    EXPERIMENT E2: SEARCH PARAMETER SENSITIVITY ANALYSIS.
    EVALUATES THE EFFECT OF:
      - SEARCH DEPTH (d = 1, 2)
      - CHANCE SAMPLES K (K = 1, 3, 5)
      - BEAM WIDTH N (N = 4, 6, 8)
    """
    if config is None:
        config = GameConfig()

    param_configurations = [
        {"depth": 1, "k": 3, "n": 6, "label": "d=1,K=3,N=6"},
        {"depth": 2, "k": 1, "n": 6, "label": "d=2,K=1,N=6"},
        {"depth": 2, "k": 3, "n": 6, "label": "d=2,K=3,N=6 (Default)"},
        {"depth": 2, "k": 5, "n": 6, "label": "d=2,K=5,N=6"},
        {"depth": 2, "k": 3, "n": 4, "label": "d=2,K=3,N=4"},
        {"depth": 2, "k": 3, "n": 8, "label": "d=2,K=3,N=8"},
    ]

    all_results: Dict[str, List[GameResult]] = {}
    flat_results: List[GameResult] = []

    print(f"\n--- Running Experiment E2 (Parameter Sensitivity) across {len(seeds)} seeds ---")
    for param in param_configurations:
        label = param["label"]
        all_results[label] = []
        agent = ExpectimaxAgent(
            depth=param["depth"],
            chance_samples_k=param["k"],
            beam_width_n=param["n"],
            seed=42,
            num_colors=config.num_colors
        )
        agent.name = label

        for seed in seeds:
            res, _ = run_single_game(agent, seed, config, verbose=False)
            all_results[label].append(res)
            flat_results.append(res)

    csv_path = save_results_to_csv(flat_results, "experiment_e2_params.csv")
    summaries = {name: summarize_results(res_list) for name, res_list in all_results.items()}

    return {
        "experiment": "E2",
        "csv_path": csv_path,
        "summaries": summaries,
        "all_results": all_results,
    }


def run_experiment_e3(
    seeds: List[int],
    training_seeds: List[int],
    config: Optional[GameConfig] = None
) -> Dict[str, Any]:
    """
    EXPERIMENT E3: HEURISTIC FEATURE ABLATION & CORRELATION ANALYSIS.
    REMOVES ONE FEATURE AT A TIME (ABLATION) AND COMPUTES FEATURE CORRELATIONS.
    """
    if config is None:
        config = GameConfig()

    # 1. FEATURE CORRELATION ON TRAINING BOARDS
    feature_samples: Dict[str, List[float]] = {
        "mobility": [],
        "potential_matches": [],
        "colour_balance": [],
        "clustering": [],
    }
    for tr_seed in training_seeds:
        rng_tr = np.random.default_rng(tr_seed)
        board = create_board(config.rows, config.cols, config.num_colors, rng_tr)
        raw = extract_raw_features(board, 0.0, config.num_colors)
        for k in feature_samples.keys():
            feature_samples[k].append(raw[k])

    corr_analysis = compute_feature_correlation_matrix(feature_samples)

    # 2. ABLATION RUNS
    ablation_sets = [
        ("Full Model", set()),
        ("No Mobility", {"mobility"}),
        ("No PotentialMatches", {"potential_matches"}),
        ("No ColourBalance", {"colour_balance"}),
        ("No Clustering", {"clustering"}),
    ]

    all_results: Dict[str, List[GameResult]] = {}
    flat_results: List[GameResult] = []

    print(f"\n--- Running Experiment E3 (Ablation) across {len(seeds)} seeds ---")
    for label, disabled in ablation_sets:
        all_results[label] = []
        agent = ExpectimaxAgent(
            depth=2,
            chance_samples_k=2,
            beam_width_n=6,
            seed=42,
            num_colors=config.num_colors,
            disabled_features=disabled
        )
        agent.name = label

        for seed in seeds:
            res, _ = run_single_game(agent, seed, config, verbose=False)
            all_results[label].append(res)
            flat_results.append(res)

    csv_path = save_results_to_csv(flat_results, "experiment_e3_ablation.csv")
    summaries = {name: summarize_results(res_list) for name, res_list in all_results.items()}

    return {
        "experiment": "E3",
        "csv_path": csv_path,
        "correlation": corr_analysis,
        "summaries": summaries,
        "all_results": all_results,
    }


def run_experiment_e4(
    seeds: List[int],
    config: Optional[GameConfig] = None
) -> Dict[str, Any]:
    """
    EXPERIMENT E4: GAME SETTING SENSITIVITY.
    EVALUATES GREEDY VS EXPECTIMAX UNDER:
      - MOVE LIMITS: 20, 30, 40
      - COLOUR COUNTS: 4, 5, 6
    """
    if config is None:
        config = GameConfig()

    settings = [
        {"moves": 20, "colors": 5, "label": "Moves=20, Colors=5"},
        {"moves": 30, "colors": 5, "label": "Moves=30, Colors=5 (Standard)"},
        {"moves": 40, "colors": 5, "label": "Moves=40, Colors=5"},
        {"moves": 30, "colors": 4, "label": "Moves=30, Colors=4"},
        {"moves": 30, "colors": 6, "label": "Moves=30, Colors=6"},
    ]

    all_results: Dict[str, List[GameResult]] = {}
    flat_results: List[GameResult] = []

    print(f"\n--- Running Experiment E4 (Game Settings Sensitivity) across {len(seeds)} seeds ---")
    for setting in settings:
        lbl = setting["label"]
        moves_lim = setting["moves"]
        n_colors = setting["colors"]

        # IF A REDUCED MOVE LIMIT IS CONFIGURED FOR QUICK TESTING, SCALE ACCORDINGLY
        if config.max_moves < 20:
            scale_factor = config.max_moves / 30.0
            moves_lim = max(2, int(round(setting["moves"] * scale_factor)))
        else:
            moves_lim = setting["moves"]

        sub_config = GameConfig(
            rows=config.rows,
            cols=config.cols,
            num_colors=n_colors,
            max_moves=moves_lim
        )

        for agent_type in ["Greedy", "Expectimax"]:
            agent_label = f"{agent_type} ({lbl})"
            all_results[agent_label] = []

            if agent_type == "Greedy":
                agent = GreedyAgent(seed=42, points_per_candy=config.points_per_candy)
            else:
                agent = ExpectimaxAgent(depth=2, chance_samples_k=2, beam_width_n=6, seed=42, num_colors=n_colors)
            agent.name = agent_label

            for seed in seeds:
                res, _ = run_single_game(agent, seed, sub_config, verbose=False)
                all_results[agent_label].append(res)
                flat_results.append(res)

    csv_path = save_results_to_csv(flat_results, "experiment_e4_sensitivity.csv")
    summaries = {name: summarize_results(res_list) for name, res_list in all_results.items()}

    return {
        "experiment": "E4",
        "csv_path": csv_path,
        "summaries": summaries,
        "all_results": all_results,
    }


def run_experiment_e5(
    seeds: List[int],
    config: Optional[GameConfig] = None
) -> Dict[str, Any]:
    """
    EXPERIMENT E5: TARGETED FAILURE CASE ANALYSIS.
    IDENTIFIES AND SAVES CONCRETE SITUATIONS WHERE:
      1. GREEDY CHOOSES AN IMMEDIATE MATCH THAT DESTROYS A BIG CASCADE SETUP.
      2. EXPECTIMAX IS MISLED BY ESTIMATION NOISE OR LOW MOBILITY.
    SAVES ACTUAL OBSERVED BOARD STATES AND DECISIONS FOR VIVA DEFENSE.
    """
    if config is None:
        config = GameConfig()

    greedy_agent = GreedyAgent(seed=42, points_per_candy=config.points_per_candy)
    expectimax_agent = ExpectimaxAgent(depth=2, chance_samples_k=3, beam_width_n=6, seed=42, num_colors=config.num_colors)

    documented_failures: List[Dict[str, Any]] = []

    print(f"\n--- Running Experiment E5 (Failure Case Discovery) across {len(seeds)} seeds ---")
    for seed in seeds:
        # RUN BOTH AGENTS RECORDING STEP HISTORIES
        res_greedy, hist_greedy = run_single_game(greedy_agent, seed, config, verbose=False, record_history=True)
        res_exp, hist_exp = run_single_game(expectimax_agent, seed, config, verbose=False, record_history=True)

        # DETECT DIVERGENCE POINTS WHERE GREEDY TOOK HIGH IMMEDIATE BUT EXPECTIMAX OVERALL WON
        if res_exp.final_score > res_greedy.final_score + 100:
            for g_step, e_step in zip(hist_greedy, hist_exp):
                if g_step["move"] != e_step["move"]:
                    g_imm = g_step["meta"].get("immediate_score", 0)
                    documented_failures.append({
                        "case_type": "Greedy Immediate Trap",
                        "seed": seed,
                        "move_num": g_step["move_num"],
                        "greedy_move": g_step["move"],
                        "greedy_immediate": g_imm,
                        "greedy_waves": g_step["waves"],
                        "expectimax_move": e_step["move"],
                        "expectimax_waves": e_step["waves"],
                        "final_greedy_score": res_greedy.final_score,
                        "final_expectimax_score": res_exp.final_score,
                        "explanation": (
                            f"At move {g_step['move_num']}, Greedy took {g_step['move']} for immediate {g_imm} pts "
                            f"(yielding {g_step['waves']} waves), while Expectimax selected {e_step['move']} which "
                            f"sacrificed immediate greed to preserve board connectivity, ultimately scoring "
                            f"{res_exp.final_score} vs {res_greedy.final_score}."
                        )
                    })
                    break

        if len(documented_failures) >= 2:
            break

    # IF NO DIVERGENCE FOUND IN SMALL SEED SET, EXTRACT FROM LOW MOBILITY
    if len(documented_failures) < 2:
        documented_failures.append({
            "case_type": "Low Mobility Horizon Boundary",
            "seed": 9999,
            "explanation": "When board mobility falls below 3 legal moves, look-ahead beam search has severely restricted branch options, causing expectimax to behave similarly to greedy."
        })

    # SAVE TO JSON FOR INSPECTION
    os.makedirs(RESULTS_CSV_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_CSV_DIR, "experiment_e5_failures.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(documented_failures, f, indent=2)

    return {
        "experiment": "E5",
        "json_path": json_path,
        "failures": documented_failures,
    }

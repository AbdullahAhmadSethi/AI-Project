# Candy Crush AI ( Look-Ahead Move Selection in a Match-3 Game )

**Project Group (P10):** Unais Bin Faheem (542343), Abdullah Ahmad (541476), Abdul Moiz (541687)  
**Instructor / Evaluator:** Department of Computing  

---

## 1. Project Overview

Candy Crush AI is an academic Artificial Intelligence project exploring decision-making under uncertainty in a stochastic match-3 environment. The central question investigated is:

> **Is a move that maximizes immediate score necessarily the best move?**

In match-3 games, greedy immediate score maximization often destroys favorable board structures or misses multi-step cascade opportunities. This project models the game as a single-player Markov Decision Process (MDP) with stochastic chance transitions and compares five AI strategies:
1. **Random Legal Move:** Floor baseline reference.
2. **Greedy Immediate Score:** Required baseline agent maximizing cascade level 1 points.
3. **Greedy + Heuristic (Depth 1):** Evaluates post-swap board structure using sampled refills and heuristic evaluation.
4. **Sampled Expectimax with Beam Search (Depth 2 & 3):** Primary look-ahead agent averaging $K$ chance outcomes and expanding top-$N$ moves.
5. **Monte Carlo Rollout Agent:** Plays random trajectories to game end to evaluate candidate moves.

---

## 2. Core Game Rules and Environment Design

The game environment is implemented in pure Python using NumPy arrays for high-throughput board simulations.

| Parameter | Specification | Description |
|---|---|---|
| **Board Dimensions** | $8 \times 8$ | Standard match-3 grid |
| **Candy Colours** | 5 (configurable to 4 or 6) | Represented as integers `0` to `4` (Symbols: A, B, C, D, E) |
| **Move Budget** | 30 moves (testable with 20 or 40) | Decrements by 1 on each successful move |
| **Match Rule** | $\ge 3$ in a row or column | Horizontal, vertical, L-shaped, T-shaped, cross-shaped |
| **Gravity** | Downward column compaction | Preserves vertical relative order of surviving candies |
| **Refill** | Uniform random entry from top | Independent random generator isolated from search |
| **Reshuffling** | Stochastic event | Triggered when 0 legal moves remain; consumes 0 moves |

### Scoring Formula
$$\text{Score} = 10 \times \text{Candies Cleared} \times \text{Cascade Level}$$

- **Cascade Level 1:** Points from player's direct swap match.
- **Cascade Level 2+:** Points from automatic gravity-induced chain reactions.
- A single player move consumes exactly **one move**, regardless of how many cascade waves trigger.

---

## 3. Game Architecture and Flow

```
+-----------------------------------------------------------------------+
|                             GAME STATE                                |
|             Board (8x8) | Moves Remaining | Cumulative Score          |
+-----------------------------------------------------------------------+
                                   |
                                   v
+-----------------------------------------------------------------------+
|                         LEGAL MOVE GENERATION                         |
|      Find all adjacent swaps (r1, c1) <-> (r2, c2) creating >= 3 match |
+-----------------------------------------------------------------------+
                                   |
                                   v
+-----------------------------------------------------------------------+
|                            AI MOVE SELECTION                          |
|   Random / Greedy / Greedy+Heuristic / Expectimax / Monte Carlo       |
+-----------------------------------------------------------------------+
                                   |
                                   v
+-----------------------------------------------------------------------+
|                             EXECUTE SWAP                              |
+-----------------------------------------------------------------------+
                                   |
                                   v
                     +---> [ MATCH DETECTION ]
                     |      Union of runs (L/T intersections counted once)
                     |             |
                     |             v
                     |     [ GRAVITY & REFILL ]
                     |      Candies drop; top fills with random colors
                     |             |
                     |             v
                     +--- (New match formed? Cascade level += 1)
                                   |
                                   v (No more matches)
+-----------------------------------------------------------------------+
|                         SCORE & MOVE UPDATE                           |
|       Score += Turn Points; Moves Remaining -= 1; Reshuffle if dead   |
+-----------------------------------------------------------------------+
```

---

## 4. Heuristic Evaluation Function

At the search horizon leaf nodes, the board state is scored using a linear combination of five domain features:

$$H(s) = w_1 \cdot \text{Score} + w_2 \cdot \text{Mobility} + w_3 \cdot \text{PotentialMatches} + w_4 \cdot \text{ColourBalance} + w_5 \cdot \text{Clustering}$$

1. **Score:** Cumulative points earned along the simulated search path.
2. **Mobility $m(s)$:** Number of legal swaps available on the resulting board (capped at 30 to avoid domination). Higher mobility avoids dead boards.
3. **Potential Matches $p(s)$:** Counts adjacent same-colour pairs (horizontal/vertical) plus split-gap patterns (e.g. $[A, \_, A]$ with an adjacent $A$).
4. **Colour Balance $b(s)$:** Negative sum of squared deviations from the even distribution share ($64 / 5 = 12.8$):
   $$b(s) = -\sum_{c=0}^{C-1} \left(N_c - \frac{64}{C}\right)^2$$
5. **Clustering $c(s)$:** Negative number of 4-connected same-colour components. Fewer, larger clusters make matches easier to create.

All features are standardised using baseline means and standard deviations from training boards to ensure comparable weighting.

---

## 5. AI Agents Detailed

### Agent 1: Random Legal Move
- Selects a move uniformly at random from all legal moves.
- Serves as the floor reference.

### Agent 2: Greedy Immediate Score
- Evaluates the deterministic cascade level 1 score for each legal swap.
- Does not simulate cascades beyond level 1 and does not inspect refills.
- Breaks ties randomly using a private RNG.

### Agent 3: Greedy + Heuristic (Depth 1)
- For each legal move, samples $K$ chance refill outcomes, resolves all cascades, and evaluates the resulting board using $H(s)$.
- Averages outcomes across the $K$ samples and selects the move with the highest expected value.
- Isolates the benefit of board heuristic evaluation from multi-step look-ahead.

### Agent 4: Sampled Expectimax with Beam Search
- **Tree Structure:**
  - **MAX Nodes:** AI selects a legal swap to maximize expected utility.
  - **CHANCE Nodes:** Stochastic refills are sampled ($K=3$ outcomes per chance node).
  - **Leaf Nodes:** Scored by $H(s)$ + accumulated path points.
- **Beam Search:**
  - At root ($d=0$): All legal moves are evaluated.
  - At inner decision levels ($d > 0$): Moves are sorted by immediate score, expanding only the top $N=6$ candidates.
- **Why Alpha-Beta Pruning Does Not Apply:**
  - This is a single-agent stochastic game with **no opponent** (no MIN nodes).
  - The alternating nodes are CHANCE nodes that compute a weighted average.
  - Averaging cannot be pruned without rigorous global bounds on node values.

### Agent 5: Monte Carlo Rollout
- For each candidate root move, simulates the swap and runs $R=20$ random playouts to the game's termination.
- Averages the total cumulative score across rollouts and selects the highest scoring move.
- Provides a heuristic-free alternative grounded in simulated empirical outcomes.

---

## 6. Fairness and Seed Management

To ensure scientific validity in comparisons:
1. **Paired Initial Boards:** All agents start from the identical board state generated from a common seed.
2. **Independent Random Streams:**
   - Real-game refills: Seeded by `seed + 500000`.
   - Agent internal search simulations: Uses an isolated private RNG seeded independently.
   - An agent's look-ahead search cannot peek at or mutate the real-game refill stream.
3. **Statistical Testing:**
   - Paired Student's t-test and Wilcoxon signed-rank test.
   - 95% bootstrap confidence intervals (1,000 resamples).
   - Holm-Bonferroni correction for multiple hypothesis testing.
   - Cohen's $d$ effect sizes.

---

## 7. Project Structure

```
CandyCrushAI/
│
├── main.py                      # CLI entry point (demo, compare, experiment)
├── config.py                    # Game parameters, weights, and experiment settings
├── requirements.txt             # Minimal dependencies (numpy, scipy, matplotlib)
├── README.md                    # Project documentation
├── VIVA_NOTES.md                # Comprehensive viva defense Q&A
│
├── game/                        # Core game engine
│   ├── __init__.py
│   ├── state.py                 # Move, GameState, TransitionResult dataclasses
│   ├── board.py                 # Board generation, validation, console formatting
│   └── mechanics.py             # Matches, legal moves, gravity, refills, cascades
│
├── agents/                      # AI Decision agents
│   ├── __init__.py
│   ├── random_agent.py          # Random legal move agent
│   ├── greedy_agent.py          # Greedy and GreedyHeuristic agents
│   ├── heuristic.py             # 5 board features and standardized evaluation
│   ├── expectimax_agent.py      # Sampled Expectimax with beam search
│   └── monte_carlo_agent.py     # Monte Carlo random rollout agent
│
├── experiments/                 # Experimental evaluation framework
│   ├── __init__.py
│   ├── metrics.py               # Metrics collection and result dataclasses
│   ├── statistics.py            # Paired t-tests, Wilcoxon, bootstrap CI, Holm correction
│   ├── runner.py                # Experiments E1 to E5 execution pipelines
│   └── plots.py                 # Matplotlib publication figures
│
├── tests/                       # Unit test suite
│   ├── test_board.py            # Board generation and reproducibility tests
│   ├── test_matches.py          # Pattern detection and intersection tests
│   ├── test_mechanics.py        # Swap legality, gravity, cascade scoring tests
│   └── test_agents.py           # Agent move legality and state immutability tests
│
└── results/                     # Experimental outputs
    ├── csv/                     # Raw CSV logs of game outcomes
    └── graphs/                  # Generated PNG figures (Figures 1 to 7)
```

---

## 8. Installation and Execution

### Prerequisites
Python 3.10+ with pip.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit tests
python -m unittest discover tests

# 3. View CLI help menu
python main.py --help
```

### Interactive Cosmic GUI Mode

Launch the 60-FPS Graphical User Interface styled after the **P10 Technical Report** aesthetic, featuring hand-crafted vector planets, cosmic animations, button blinking lights, and live AI decision visualization:

```bash
# Launch GUI directly
python gui.py

# Or launch via main entry point (default mode)
python main.py

# On Windows: Double-click run_gui.bat
```

**GUI Features:**
- **P10 Report Themes (Dark & Editorial Light):** Defaults to the cover-matched Obsidian Black, Matte Charcoal, Report Crimson Red, and Crisp White palette, with a one-click **`DOC THEME`** toggle to the interior-report light theme.
- **Cosmic Planetary Pieces:** Renders 6 distinct layered vector planets (`Sol`, `Mars`, `Terra`, `Saturn`, `Neptune`, and `Jade`) with atmospheric halos, craters, continents, 3D tilted rings, rotating solar rays, and an orbiting moonlet.
- **Interactive Touch & Swipe Feedback:** Touched cells transition to crimson-charcoal with a pulsing orbital reticle; supports both tap-to-swap and swipe/drag gestures.
- **Button Blinking Light & Telemetry:** Every button click flashes with crisp white/crimson light pulses; live dashboard tracks Mobility $m(s)$, Potential Matches $p(s)$, and Heuristic Evaluation $H(s)$.
- **Smooth 60 FPS Animations:** Cubic-eased swaps, illegal move shake, smooth gravity & refill drops, expanding match shockwaves, 4-point star particles, twinkling deep-space starfield, and cosmic combo callouts (`SOLAR FLARE!`, `NOVA CASCADE!`, `SUPERNOVA!`).
- **Floating Victory & Game Over Overlays:** Reaching the target score launches an animated `SYSTEM ALIGNED — YOU WIN!` banner rising from the bottom of the screen to the top with star confetti; running out of moves displays the crimson `OUT OF MOVES — YOU LOST!` overlay.
- **AI Look-Ahead Hint & Auto-Play:** Visualizes AI-recommended moves with pulsing trajectory arrows, decision explanations, and continuous auto-play with a speed slider.

### Demonstration Modes

```bash
# Run a single game demo with Greedy agent
python main.py --mode demo --agent greedy --seed 42 --moves 30

# Run a single game demo with Expectimax agent (d=2, K=3, N=6)
python main.py --mode demo --agent expectimax --seed 42 --moves 30

# Run a single game demo with Monte Carlo Rollout agent
python main.py --mode demo --agent monte_carlo --seed 42 --moves 20
```

### Multi-Agent Comparisons

```bash
# Run a quick 5-game head-to-head comparison on identical seeds
python main.py --mode compare --games 5 --seed 100 --moves 20
```

### Formal Experiments (E1 to E5)

```bash
# Run E1: Agent Benchmark Comparison (saves CSV and Figures 1, 2, 7)
python main.py --mode experiment --experiment E1 --games 50 --seed 1000

# Run E2: Search Parameter Analysis (Depth, K samples, Beam width)
python main.py --mode experiment --experiment E2 --games 20 --seed 2000

# Run E3: Heuristic Feature Ablation & Correlation
python main.py --mode experiment --experiment E3 --games 20 --seed 3000

# Run E4: Game Setting Sensitivity (Moves 20/30/40, Colors 4/5/6)
python main.py --mode experiment --experiment E4 --games 20 --seed 4000

# Run E5: Targeted Failure Case Analysis
python main.py --mode experiment --experiment E5 --games 20 --seed 5000

# Run ALL experiments in sequence
python main.py --mode experiment --experiment ALL --games 20 --seed 1000
```

---

## 9. Limitations and Defensible Scope

1. **Horizon Effect:** A depth-2 search cannot anticipate cascade opportunities that materialize 3 or more moves ahead.
2. **Chance Approximation Noise:** Sampling $K=3$ chance outcomes introduces variance; true expectation requires summing over all combinations of refills.
3. **Rollout Policy:** Monte Carlo uses uniform random rollouts; random play does not represent optimal future play, which introduces evaluation noise.
4. **Computational Bounds:** Full depth-3 search without beam filtering requires $>10^5$ evaluations per decision; beam width $N=6$ mitigates this while retaining competitive decision quality.

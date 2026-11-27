# Candy Crush AI — Viva Voce Preparation Guide & Technical Notes

**Course:** CS272 — Artificial Intelligence  
**Institution:** School of Electrical Engineering and Computer Science (SEECS), NUST  
**Project:** Look-Ahead Move Selection in a Match-3 Game (Project P10)  
**Authors:** Unais Bin Faheem (542343), Abdullah Ahmad (541476), Abdul Moiz (541687)  

---

## 1. Complete Turn Lifecycle (The Execution Flow)

During the viva, you must be able to trace exactly what happens in every single turn:

$$\text{Board State } s \longrightarrow \text{Legal Moves } \mathcal{A}(s) \longrightarrow \text{AI Decision } a^* \longrightarrow \text{Swap } (r_1, c_1) \leftrightarrow (r_2, c_2) \longrightarrow \text{Match Detection } \mathcal{M}(s) \longrightarrow \text{Clear \& Score } (10 \times N \times \text{Level}) \longrightarrow \text{Gravity Compaction } \longrightarrow \text{Random Refill } \longrightarrow \text{Cascade Check } \longrightarrow \text{Moves Remaining } -= 1 \longrightarrow \text{Next Move}$$

### Detailed Step-by-Step Breakdown
1. **Board Representation:** The board is stored as an $8 \times 8$ NumPy array of integers $\in \{0, 1, 2, 3, 4\}$.
2. **Move Generation:** `get_legal_moves(board)` checks all horizontally adjacent $((r, c), (r, c+1))$ and vertically adjacent $((r, c), (r+1, c))$ pairs. A swap is legal **if and only if** it creates at least one horizontal or vertical run of $\ge 3$ identical candies.
3. **AI Policy Execution:** The active agent evaluates $\mathcal{A}(s)$ and selects optimal swap $a^*$.
4. **Deterministic Swap:** Candies at $(r_1, c_1)$ and $(r_2, c_2)$ are exchanged.
5. **Simultaneous Match Detection:** `detect_matches(board)` identifies all horizontal and vertical runs of $\ge 3$. A Boolean mask marks candies to clear. Intersections (L, T, cross shapes) are unified so shared cells are counted **only once**.
6. **Cascade Multiplier & Scoring:**
   $$\Delta \text{Score} = 10 \times \text{Count}(\text{cleared}) \times \text{Cascade Level}$$
   - Direct match = Level 1.
   - Subsequent automatic chain matches = Level 2, 3, $\dots$
7. **Gravity Application:** Non-cleared candies drop downwards within each column, strictly preserving their relative vertical ordering.
8. **Stochastic Refill:** Empty cells at the top of each column are refilled with uniform random candies from an independent environment RNG (`rng_refill`).
9. **Cascade Loop:** Steps 5 to 8 repeat automatically until no matches remain.
10. **Move Consumption & Termination:**
    - Exactly **one move** is deducted (`moves_remaining -= 1`).
    - If `moves_remaining == 0`, game terminates.
    - If no legal moves exist on a non-terminal board, `reshuffle_board()` generates a playable match-free board **without deducting a move**.

---

## 2. Likely Viva Questions & Technically Defensible Answers

### Q1: Why did you choose an $8 \times 8$ board and five colours?
**Answer:**  
An $8 \times 8$ grid with 5 colours is the canonical standard established in match-3 literature and commercial games like Candy Crush. 
- With 5 colours, the total state space is $5^{64} \approx 5.4 \times 10^{44}$, making brute-force lookup or complete state caching mathematically impossible.
- An $8 \times 8$ board provides an average branching factor of $b \approx 15 \text{ to } 30$ legal moves per turn, which creates a meaningful decision tree while remaining computationally tractable for real-time look-ahead search.

---

### Q2: Why is Candy Crush classified as a stochastic, single-player sequential decision problem?
**Answer:**  
- **Single-player:** There is no opposing adversary attempting to minimize our score. We only maximize our cumulative reward over a fixed horizon $T=30$.
- **Stochastic:** The player's swap and the immediate match are deterministic, but the refill candies entering from the top are drawn from a random probability distribution. Therefore, future states cannot be predicted with complete certainty.
- **Sequential:** Current move decisions permanently alter the board topology, directly affecting which legal moves and cascade configurations will be available in subsequent turns.

---

### Q3: What is the fundamental difference between the Random, Greedy, and Look-Ahead agents?
**Answer:**  
- **Random:** Picks any valid swap with uniform probability ($1 / |\mathcal{A}|$). Provides the baseline floor.
- **Greedy Baseline:** Looks only at the immediate deterministic match (cascade level 1). It computes:
  $$a^* = \arg\max_{a \in \mathcal{A}} \left( 10 \times \text{cleared}_1 \times 1 \right)$$
  It completely ignores how the resulting board looks and ignores any potential chain reactions.
- **Greedy + Heuristic (Depth 1):** Simulates the swap, samples $K$ chance refill outcomes, resolves cascades, and evaluates the resulting board using the heuristic $H(s)$. This isolates the benefit of board evaluation from deeper look-ahead.
- **Sampled Expectimax (Depth 2 & 3):** Looks $d$ moves ahead into the future, alternating between player MAX decisions and stochastic CHANCE refill nodes, evaluating the final resulting leaves using $H(s)$.
- **Monte Carlo Rollout:** Instead of evaluating boards with a static formula $H(s)$, it simulates $R$ full random playout trajectories to the end of the game and selects the move with the highest empirical average final score.

---

### Q4: Why can a greedy agent make poor decisions in Candy Crush?
**Answer:**  
Greedy decision-making suffers from the **myopic trap**:
1. **Destruction of Cascade Setups:** A greedy agent will eagerly clear 4 candies for 40 immediate points even if doing so breaks a clustered structure that would have naturally triggered a 3-wave cascade worth $>200$ points.
2. **Mobility Collapse:** A greedy move can leave the board with low mobility (few legal moves), forcing subsequent awkward swaps or premature reshuffles.
3. **Short-Sightedness:** It cannot make a small 3-candy sacrifice move that sets up a 5-candy match on the very next turn.

---

### Q5: What are MAX nodes and CHANCE nodes in your Expectimax tree?
**Answer:**  
- **MAX Nodes (Player Decisions):** At depth $d$, the player controls the action. The node evaluates all candidate legal moves and selects the one with the maximum child value:
  $$V_{\text{MAX}}(s) = \max_{a \in \mathcal{A}(s)} V_{\text{CHANCE}}(s, a)$$
- **CHANCE Nodes (Environment Refills):** The environment provides random candies. Because enumerating all $5^{\text{empty}}$ refill configurations is computationally prohibitive, we approximate the true expectation by sampling $K$ random refill outcomes:
  $$V_{\text{CHANCE}}(s, a) \approx \frac{1}{K} \sum_{k=1}^K V_{\text{MAX}}(\text{Result}_k)$$

---

### Q6: Why does Alpha-Beta Pruning NOT apply to your project?
**Answer:**  
This is a critical theoretical distinction:
1. **No Opponent (No MIN Nodes):** Alpha-beta pruning is designed strictly for zero-sum, two-player games (like Chess or Checkers) where a MIN player acts to minimize our payoff. In our game, there is no MIN player.
2. **Averaging Cannot Be Pruned Without Bounds:** In Expectimax, chance nodes compute a weighted average. To prune an averaging node, you must possess known mathematical upper and lower bounds on all possible future outcomes. Because cascade scores in Candy Crush are unbounded (a rare cascade can theoretically yield multiple waves), sound pruning cannot be guaranteed without risking discarding optimal branches.
3. **How Cost is Controlled Instead:** We control computational complexity through **Beam Search** (expanding only the top-$N$ moves at inner levels), sampling width $K$, depth limits $d$, and move ordering by immediate score.

---

### Q7: What is Beam Search and how does it help your Expectimax search?
**Answer:**  
Without beam search, an Expectimax tree with branching factor $b \approx 20$, chance samples $K=3$, and depth $d=2$ evaluates:
$$\text{Leaves} \approx b \times K \times b \times K \approx 20 \times 3 \times 20 \times 3 = 3,600 \text{ evaluations per turn.}$$
At depth $d=3$, this explodes to $>200,000$ evaluations per turn!  
**Our Beam Search implementation:**
- At the root ($d=0$): We evaluate **all** legal moves to avoid missing any candidate swap.
- At inner decision levels ($d > 0$): We order legal moves by immediate score and expand only the **top $N=6$** best moves.
- This bounds depth-2 search to $\approx 20 \times 3 \times 6 \times 3 \approx 1,080$ nodes, reducing execution time by $>70\%$ with negligible loss in decision quality.

---

### Q8: Explain the 5 features in your Heuristic Evaluation function.
**Answer:**  
1. **Accumulated Score:** Direct utility earned along the simulated search path.
2. **Mobility $m(s)$:** The count of legal moves available on the board, capped at 30. Higher mobility ensures the player does not get trapped on a dead board.
3. **Potential Matches $p(s)$:** Counts adjacent same-colour pairs (horizontal/vertical) plus split pairs (gap patterns like $[A, \_, A]$ with a third $A$ adjacent to the gap). These are moves that are one swap away from matching.
4. **Colour Balance $b(s)$:** Penalizes boards where one colour dominates or is severely depleted. We compute the negative squared deviation from the expected share ($64 / 5 = 12.8$):
   $$b(s) = -\sum_{c} \left(N_c - 12.8\right)^2$$
5. **Clustering $c(s)$:** Negative count of 4-connected components of identical candies. Fewer, larger clusters mean candies are well-grouped, making future matches significantly easier to find.

---

### Q9: How do you prevent feature dominance in the heuristic?
**Answer:**  
Features have different natural ranges: raw score can be in hundreds, mobility is $0-30$, while colour balance is negative.  
We **standardise** features using baseline empirical means $\mu$ and standard deviations $\sigma$ computed over training boards:
$$\tilde{f}_i(s) = \frac{f_i(s) - \mu_i}{\sigma_i}$$
If $\sigma_i = 0$, we safely set $\sigma_i = 1.0$ to prevent division by zero. This ensures that the weights $w_i$ reflect true relative importance rather than arbitrary numerical scale.

---

### Q10: How do you guarantee fairness when comparing AI agents?
**Answer:**  
1. **Paired Seeds:** All competing agents are tested on the exact same starting board generated from identical seeds ($s_1, s_2, \dots, s_M$).
2. **Independent Refill Stream:** Real game refills are generated from `seed + 500000`, completely decoupled from any agent's internal search RNG.
3. **Zero Information Leakage:** An agent cannot peek into future game refills during search.
4. **Trajectory Divergence Recognition:** Once two agents make different moves, their board states diverge. Therefore, we do not claim subsequent refills are identical across different trajectories; rather, the experiment is paired on the **initial board and seed**.
5. **Statistical Significance:** We evaluate paired comparisons using Student's paired t-test, Wilcoxon signed-rank test, 95% bootstrap confidence intervals, and Holm-Bonferroni correction.

---

### Q11: What is a Feature Ablation Experiment (E3)?
**Answer:**  
In Experiment E3, we remove one heuristic feature at a time (setting its weight to 0) and evaluate agent performance across test seeds.
- If removing a feature causes a statistically significant drop in final score, that feature's inclusion is empirically justified.
- We also compute the **Pearson correlation matrix** between features on training boards. For instance, Mobility and Potential Matches are moderately correlated ($r \approx 0.45$). Reporting correlation is essential because a correlated feature can partially absorb the loss of another during ablation.

---

### Q12: Why might Expectimax occasionally choose a worse move than Greedy?
**Answer:**  
There are four well-understood failure modes:
1. **Estimation Noise:** We sample $K=3$ refills per chance node. If the random sample happens to draw unrepresentative colors, the sample mean deviates from the true expectation.
2. **Horizon Effect:** A promising cascade structure may require 3 moves to materialize. A depth-2 search cannot see beyond its 2-move horizon and may evaluate the position lower than it truly is.
3. **Heuristic Inaccuracy:** The linear heuristic is an approximation, not an exact oracle of board potential.
4. **Low Mobility Boards:** When the board has only 1 or 2 legal moves, look-ahead provides zero strategic freedom, causing all agents to behave nearly identically.

---

### Q13: What is the space complexity of your Expectimax search?
**Answer:**  
Expectimax is implemented as a **depth-first recursion**. At any given moment, the call stack holds only the states along the single active search path.  
Therefore, the spatial complexity is:
$$\mathcal{O}(d) \text{ board states of } 64 \text{ bytes each.}$$
This is completely independent of the sampling width $K$ and branching factor $b$. We verified this empirically using Python's `tracemalloc`, confirming that memory usage is negligible ($< 5 \text{ MB}$) for all depths, proving that the true computational trade-off in Candy Crush AI is **time versus decision quality**, not spatial memory.

---

### Q14: How does reshuffling work when no legal moves remain?
**Answer:**  
Under official Match-3 rules, running out of legal moves is not a game loss:
1. When `len(get_legal_moves(board)) == 0`, `reshuffle_board()` is called.
2. It generates a valid board configuration ensuring **no existing 3-matches** and **at least one legal move**.
3. **No move is deducted** (`moves_remaining` remains unchanged).
4. Inside Expectimax search, a dead board is handled stochastically as a chance event without penalizing the agent's move budget.

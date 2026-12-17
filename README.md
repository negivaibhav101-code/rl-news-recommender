# RL News Recommender: Tabular Q-Learning on a Synthetic User Simulator

A reinforcement-learning recommendation system built from scratch in NumPy. The users and clicks are **simulated, not real user data**: a synthetic simulator with 3 user archetypes × 5 content domains, where each recommendation produces a Bernoulli click with a fixed, known probability. Recommendation is framed as an episodic MDP, solved with tabular Q-learning under an annealed ε-greedy schedule, and checked by a convergence-tested suite that compares the learned values against the simulator's known ground truth.

The point of this repo is not "Q-learning works" — that has been known since Watkins (1989). The point is engineering rigor: the main results are asserted by tests with tolerances sized from sampling theory, and every result is replicated across 5 independent seeds. Some settings are derived and some are chosen:

- **Derived:** the ε decay rate (solved from the start value, the floor and the episode budget) and the convergence-test tolerances (sized from the sample-mean standard error).
- **Chosen:** ε start (1.0) and floor (0.05), 5,000 training episodes, 10 steps per episode, 1,000 evaluation episodes, 5 seeds, and the baseline margins the tests require (≥15% over Greedy, ≥50% of the oracle–random gap over Random).

## Results (5 seeds; numbers from `run_output.txt` — reproduce with `python train_and_evaluate.py`)

| Policy | Held-out CTR (mean ± std) | Gap to oracle (0.7500 − CTR) |
|---|---|---|
| **Q-learning (ours)** | **0.7509 ± 0.0032** | −0.0009 (sampling noise) |
| Greedy baseline | 0.4124 ± 0.1121 | 0.3376 |
| Random baseline | 0.2952 ± 0.0023 | 0.4548 |

Relative CTR lift: **+82.1% over Greedy**, **+154.3% over Random**. Greedy is a weak baseline (see [Known limitations](#known-limitations-and-honest-next-steps)), so the +82.1% overstates the gain over a competent method such as UCB1 or Thompson sampling.

The learned policy recovers the ground-truth optimal domain for all 3 archetypes in all 5 seeds (15/15). On each archetype's optimal domain, the learned Q-values match the true click probabilities with a mean absolute error of 0.0014–0.0036 per seed:

```
Learned Q-table (seed 0) vs ground-truth click probabilities:
Tech Enthusiast    | 0.798  0.098  0.145  0.267  0.353   (truth: 0.80 on Tech)
Sports Fan         | 0.147  0.751  0.105  0.302  0.097   (truth: 0.75 on Sports)
Politics Junkie    | 0.206  0.097  0.707  0.141  0.231   (truth: 0.70 on Politics)
```

Note the Greedy baseline's std of 0.1121, about 35 times the Q-learner's 0.0032. That instability *is* the exploration–exploitation lesson: greedy-from-the-start locks onto whichever arm produces the first click and never recovers (seed 2 scored a CTR of 0.2511, below the random baseline's 0.2952).

## Repository structure

```
environment.py        MDP environment: 3 archetypes × 5 domains, Bernoulli clicks,
                      Gym-style reset()/step() → (next_state, reward, done)
agent.py              Tabular Q-learning: ε-greedy, annealed ε (1.0 → 0.05),
                      Robbins–Monro-compliant 1/n learning-rate schedule
baselines.py          Random and pure-Greedy benchmark agents
train_and_evaluate.py Multi-seed (5) orchestration: train 5,000 episodes,
                      evaluate frozen policy on 1,000 held-out sessions
test_convergence.py   11 metric-driven tests (pytest): estimation accuracy,
                      optimal-arm recovery, baseline dominance margins,
                      ε-schedule sanity, multi-seed stability
```

## Design decisions worth interrogating

**Why is this an MDP at all?** Honestly: within a session the state is self-transitioning and rewards are i.i.d. given (state, action), so the current dynamics are formally a *contextual bandit*. The full MDP interface (`step` returning `next_state`/`done`, a γ parameter, terminal-state masking in the Bellman update) is kept deliberately so the identical agent code extends to richer dynamics — user fatigue, interest drift, session-position effects — without rewriting. This is stated up front because it is the first question a competent interviewer asks.

**Why γ = 0?** With i.i.d. rewards, future rewards carry no information about the current action, and γ = 0 makes Q(s, a) converge to E[r | s, a] — the true click probability. Learned Q-values become directly interpretable as predicted CTRs, which is what makes the convergence test exact. With γ > 0 the policy would still be optimal but Q-values would be inflated by a horizon-dependent bootstrap term.

**Why a 1/n learning rate instead of constant α?** Q-learning's convergence guarantee requires the Robbins–Monro step-size conditions (Σαₙ = ∞, Σαₙ² < ∞). Constant α violates the second condition and leaves a persistent variance floor of α·p(1−p)/(2−α); for α = 0.1 and the optimal arms here (p = 0.70–0.80), that is a theoretical std of about 0.09–0.11. The 1/n schedule makes each Q-value the exact sample mean of its observed rewards; constant α remains available via `lr_schedule="constant"` for non-stationary settings where tracking drift matters more than asymptotic exactness. The trade-off is documented in `agent.py` rather than hidden.

**Why derive the ε decay analytically?** The per-episode decay is solved from `ε_start · decayⁿ = ε_floor`, so changing the training budget automatically rescales the schedule. The test suite asserts the schedule reaches the floor at exactly episode 5,000.

**Why separate train and eval CTR?** Training CTR conflates learning quality with exploration cost. Even with a perfect policy, exploring at the 0.05 ε-floor would cost 0.05 × (0.7500 − 0.2967) ≈ 2.3 CTR points, and during training ε stays above the floor until the final episode, so the training CTR is lower still. Held-out evaluation of the frozen greedy policy is the RL analogue of a test set.

**Why do test tolerances look so specific?** Because they are sized from the standard error, not guessed. With ~12,000 samples on each optimal arm, the sample-mean standard error is √(0.8·0.2/12000) ≈ 0.0037; the per-cell assertion of |Q − p| < 0.025 is a >6σ bound — tight enough to catch a sign error in the TD update, loose enough that a false failure is very unlikely.

## Running it

```bash
pip install -r requirements.txt
python train_and_evaluate.py   # multi-seed training + evaluation report
pytest test_convergence.py -v  # 11 convergence/dominance tests
```

On an Apple M3 laptop (Python 3.12, NumPy 2.5), each command finishes in under 5 seconds; no GPU, no frameworks — NumPy only, by design.

## Known limitations and honest next steps

The archetype is fully observable to the agent; in production it would be a noisy segment prediction, which turns this into a POMDP or motivates learned user embeddings. Click probabilities are stationary; real preferences drift (the `lr_schedule="constant"` mode exists for exactly this). The greedy baseline is the textbook strawman — a stronger benchmark would be UCB1 or Thompson sampling, which would likely close much of the gap and is the natural next commit. And with only 15 state–action cells, tabular methods are the *correct* tool here; function approximation would be added complexity with no payoff at this scale.

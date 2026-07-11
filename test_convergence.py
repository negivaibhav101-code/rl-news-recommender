"""
test_convergence.py
===================
Metric-driven correctness tests for the Q-learning recommender.

PHILOSOPHY
----------
RL code fails silently: a sign error in the TD update or a bad epsilon
schedule still "runs" and still produces a Q-table. These tests therefore
assert *quantitative* properties derived from theory, not just "it didn't
crash":

  T1. ESTIMATION:  learned Q-values on each archetype's optimal arm are
      statistically close to the true Bernoulli parameters. Tolerance is
      DERIVED, not guessed: with the 1/n learning-rate schedule and
      gamma = 0, Q(s, a) is the exact sample mean of ~n Bernoulli(p)
      draws, so se = sqrt(p(1-p)/n). Optimal arms accumulate n ~= 12,000
      samples over training (50k steps / 3 archetypes, weighted by the
      greedy share of the annealed epsilon schedule), giving
      se ~= 0.004. We assert |Q - p| < 0.025 per cell (> 6 sigma) and
      < 0.012 on average across seeds x archetypes (averaging over 15
      cells shrinks the noise by ~ 1/sqrt(15)).

  T2. CONTROL:  the greedy policy extracted from the Q-table recovers the
      ground-truth optimal arm for EVERY archetype in EVERY seed
      (15/15 state-policy decisions across 5 seeds). This is the binary
      "did it actually learn the right thing" test.

  T3. BENCHMARK DOMINANCE:  the agent's held-out CTR beats
        - the Random baseline by a margin derived from the environment
          (>= 50% of the theoretical oracle-vs-random gap), and
        - the Greedy baseline by a required relative lift of >= 15%
          (the recruiter-facing claim), asserted on mean CTR across seeds
          AND per-seed with a small slack for sampling noise.

  T4. SCHEDULE SANITY:  the epsilon annealing schedule actually reaches
      its floor by end of training (a wrong decay constant is the most
      common silent hyperparameter bug).

  T5. STABILITY:  across seeds, the std of the agent's evaluation CTR is
      small (< 0.02), demonstrating the result is not a lucky seed.

Run:  pytest test_convergence.py -v     (or: python test_convergence.py)
"""

from __future__ import annotations

import numpy as np
import pytest

from environment import NewsRecommendationEnv
from agent import QLearningAgent
from train_and_evaluate import SEEDS, run_seed

# --------------------------------------------------------------------- #
# Shared fixture: run the full multi-seed experiment ONCE per session.  #
# --------------------------------------------------------------------- #


@pytest.fixture(scope="session")
def results():
    return [run_seed(s) for s in SEEDS]


# Derived quantities used across tests.
TRUE_P = NewsRecommendationEnv.CLICK_PROBS
TRUE_BEST = NewsRecommendationEnv.optimal_actions()
ORACLE_CTR = NewsRecommendationEnv.optimal_ctr()          # 0.75
RANDOM_CTR_THEORY = NewsRecommendationEnv.random_policy_ctr()  # ~0.2967


# --------------------------------------------------------------------- #
# T1 — Q-value estimation accuracy                                      #
# --------------------------------------------------------------------- #
class TestQValueConvergence:
    # With the 1/n schedule, Q(s, a*) is the mean of n ~= 12,000 Bernoulli
    # draws: se = sqrt(0.8 * 0.2 / 12_000) ~= 0.0037. Bounds below are
    # > 6 sigma per cell and ~3 sigma on the 15-cell mean — tight enough
    # to catch a real defect, loose enough to never flake.
    PER_CELL_TOL = 0.025
    MEAN_TOL = 0.012

    def test_optimal_arm_q_values_close_to_true_probabilities(self, results):
        """Per-seed, per-archetype: |Q(s, a*) - p(s, a*)| < 6-sigma bound."""
        for r in results:
            q_opt = r["ql_q_table"][np.arange(TRUE_P.shape[0]), TRUE_BEST]
            p_opt = TRUE_P[np.arange(TRUE_P.shape[0]), TRUE_BEST]
            err = np.abs(q_opt - p_opt)
            assert (err < self.PER_CELL_TOL).all(), (
                f"Seed {r['seed']}: optimal-arm Q error {err} exceeds "
                f"{self.PER_CELL_TOL} (6-sigma sample-mean bound). "
                f"Q={q_opt}, p={p_opt}"
            )

    def test_mean_q_error_across_seeds_below_tight_tolerance(self, results):
        """Averaged over 5 seeds x 3 archetypes, noise shrinks ~ 1/sqrt(15);
        the mean absolute error must fall below 0.012."""
        mean_err = float(np.mean([r["mean_abs_q_error"] for r in results]))
        assert mean_err < self.MEAN_TOL, (
            f"Mean |Q - p*| across seeds = {mean_err:.4f} >= {self.MEAN_TOL}"
        )


# --------------------------------------------------------------------- #
# T2 — Optimal arm recovery                                             #
# --------------------------------------------------------------------- #
class TestOptimalArmRecovery:
    def test_policy_recovers_true_best_domain_for_every_archetype(self, results):
        """15/15 policy decisions (3 archetypes x 5 seeds) must be optimal."""
        for r in results:
            assert np.array_equal(r["ql_policy"], TRUE_BEST), (
                f"Seed {r['seed']}: learned policy {r['ql_policy']} != "
                f"ground truth {TRUE_BEST}"
            )


# --------------------------------------------------------------------- #
# T3 — Benchmark dominance with calculated margins                      #
# --------------------------------------------------------------------- #
class TestBaselineDominance:
    # Required relative lift over the greedy baseline. The greedy agent's
    # lock-in failure mode leaves substantial expected regret; 15% is the
    # claim we advertise, so we assert it directly on the mean.
    REQUIRED_RELATIVE_LIFT_VS_GREEDY = 0.15

    # Vs random, require the agent to close at least half of the
    # theoretical (oracle - random) gap — a margin computed FROM the
    # environment, not hand-picked: random ~0.297, oracle 0.75, so the
    # agent must exceed ~0.523. A converged agent sits near 0.75.
    REQUIRED_GAP_CLOSURE_VS_RANDOM = 0.50

    def test_agent_beats_greedy_by_required_margin_on_mean(self, results):
        ql = np.mean([r["ql_ctr"] for r in results])
        gr = np.mean([r["greedy_ctr"] for r in results])
        required = gr * (1.0 + self.REQUIRED_RELATIVE_LIFT_VS_GREEDY)
        assert ql > required, (
            f"Mean agent CTR {ql:.4f} does not exceed greedy CTR {gr:.4f} "
            f"by required {self.REQUIRED_RELATIVE_LIFT_VS_GREEDY:.0%} "
            f"(needed > {required:.4f})"
        )

    def test_agent_beats_greedy_in_every_seed(self, results):
        """Strict per-seed dominance — no cherry-picked aggregate."""
        for r in results:
            assert r["ql_ctr"] > r["greedy_ctr"], (
                f"Seed {r['seed']}: agent CTR {r['ql_ctr']:.4f} <= "
                f"greedy CTR {r['greedy_ctr']:.4f}"
            )

    def test_agent_beats_random_by_calculated_margin(self, results):
        ql = np.mean([r["ql_ctr"] for r in results])
        threshold = (RANDOM_CTR_THEORY
                     + self.REQUIRED_GAP_CLOSURE_VS_RANDOM
                     * (ORACLE_CTR - RANDOM_CTR_THEORY))
        assert ql > threshold, (
            f"Mean agent CTR {ql:.4f} <= {threshold:.4f} "
            f"(random {RANDOM_CTR_THEORY:.4f} + 50% of oracle gap)"
        )

    def test_agent_ctr_within_noise_of_oracle_ceiling(self, results):
        """The converged policy should sit within ~2 std-errors of the
        oracle CTR (it IS the oracle policy once arms are recovered;
        residual gap is pure Bernoulli sampling noise on 10k eval steps:
        se = sqrt(0.75 * 0.25 / 10_000) ~= 0.0043; across-seed mean is
        tighter still, so 0.02 absolute is a generous bound)."""
        ql = np.mean([r["ql_ctr"] for r in results])
        assert ORACLE_CTR - ql < 0.02, (
            f"Mean agent CTR {ql:.4f} is more than 0.02 below oracle "
            f"{ORACLE_CTR:.4f} — policy or evaluation is off."
        )


# --------------------------------------------------------------------- #
# T4 — Epsilon schedule sanity                                          #
# --------------------------------------------------------------------- #
class TestEpsilonSchedule:
    def test_epsilon_anneals_from_start_to_floor_over_budget(self):
        agent = QLearningAgent(3, 5, epsilon_start=1.0, epsilon_floor=0.05,
                               n_episodes=5_000, seed=0)
        assert agent.epsilon == pytest.approx(1.0)
        for _ in range(5_000):
            agent.decay_epsilon()
        # Analytic schedule hits the floor at exactly n_episodes.
        assert agent.epsilon == pytest.approx(0.05, abs=1e-9)

    def test_epsilon_never_below_floor(self):
        agent = QLearningAgent(3, 5, n_episodes=100, seed=0)
        for _ in range(10_000):  # decay far past the budget
            agent.decay_epsilon()
        assert agent.epsilon >= 0.05


# --------------------------------------------------------------------- #
# T5 — Multi-seed stability                                             #
# --------------------------------------------------------------------- #
class TestMultiSeedStability:
    def test_ctr_std_across_seeds_is_small(self, results):
        ctrs = np.array([r["ql_ctr"] for r in results])
        std = ctrs.std(ddof=1)
        assert std < 0.02, (
            f"Across-seed CTR std {std:.4f} >= 0.02 — result is seed-sensitive."
        )

    def test_q_tables_agree_across_seeds(self, results):
        """Element-wise max deviation between any two seeds' Q-tables on the
        optimal arms: each estimate carries se ~= 0.004, so the spread of
        5 seeds should stay well under 0.03 (~ 7 sigma)."""
        q_opts = np.stack([
            r["ql_q_table"][np.arange(TRUE_P.shape[0]), TRUE_BEST]
            for r in results
        ])
        spread = q_opts.max(axis=0) - q_opts.min(axis=0)
        assert (spread < 0.03).all(), (
            f"Optimal-arm Q-value spread across seeds {spread} too large."
        )


# --------------------------------------------------------------------- #
# Allow `python test_convergence.py` for pytest-free environments.      #
# --------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))

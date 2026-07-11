"""
baselines.py
============
Two benchmark policies that bracket the Q-learning agent:

1.  RandomAgent — the exploration-only extreme. Its CTR equals the mean of
    the click-probability matrix (~0.297 for this environment). Any
    learning agent must clear this bar or something is deeply broken.

2.  GreedyAgent — the exploitation-only extreme. It maintains per-(state,
    action) sample-average estimates and *always* picks the current argmax
    (epsilon = 0 forever). This is the textbook illustration of the
    exploration-exploitation dilemma: with zero-initialized estimates it
    keeps sampling tied-at-zero arms until one produces a click, then
    locks onto that arm permanently — even when it is badly suboptimal
    (e.g., locking onto Science at p = 0.35 for the Tech Enthusiast whose
    best arm pays 0.80). Its expected CTR therefore lands well below the
    oracle, and the *gap between GreedyAgent and the Q-learner isolates
    the value of principled exploration*, which is exactly the claim this
    project needs to demonstrate.

WHY THIS GREEDY VARIANT?
    "Greedy" is ambiguous; we implement greedy-from-the-start with
    pessimistic (zero) initialization and sample-average updates. This is
    the standard bandit-literature strawman (Sutton & Barto, Section 2.2)
    and the fair counterpart to our epsilon-greedy learner: identical
    estimator, identical environment — the ONLY difference is exploration.
    A single-variable ablation is what makes the benchmark meaningful.
"""

from __future__ import annotations

import numpy as np


class RandomAgent:
    """Uniform-random recommendations. Lower benchmark."""

    def __init__(self, n_states: int, n_actions: int, seed: int | None = None):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def choose_action(self, state: int, greedy: bool = False) -> int:
        # `state` and `greedy` ignored by construction — signature kept
        # identical to QLearningAgent so the evaluation loop is agnostic.
        return int(self.rng.integers(self.n_actions))

    def learn(self, *args, **kwargs) -> None:
        pass  # No learning by definition.

    def decay_epsilon(self) -> None:
        pass  # No exploration schedule.


class GreedyAgent:
    """Pure exploitation with incremental sample-average estimates.

    Update rule (exact sample average via incremental form):

        n(s, a)   <- n(s, a) + 1
        Q(s, a)   <- Q(s, a) + (r - Q(s, a)) / n(s, a)

    Action selection: argmax_a Q(s, a) with random tie-breaking, ALWAYS
    (no epsilon). The tie-breaking matters: at initialization all arms are
    tied at 0, so the first few picks are effectively random — until a
    click breaks the tie and the agent commits, correctly or not.
    """

    def __init__(self, n_states: int, n_actions: int, seed: int | None = None):
        self.q_table = np.zeros((n_states, n_actions), dtype=np.float64)
        self.counts = np.zeros((n_states, n_actions), dtype=np.int64)
        self.rng = np.random.default_rng(seed)

    def choose_action(self, state: int, greedy: bool = False) -> int:
        q_row = self.q_table[state]
        best = np.flatnonzero(q_row == q_row.max())
        return int(self.rng.choice(best))

    def learn(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:
        # Incremental sample average — an unbiased estimator of E[r | s, a],
        # same estimand as the Q-learner's EMA. The failure mode is not the
        # estimator; it is the absence of exploration.
        self.counts[state, action] += 1
        n = self.counts[state, action]
        self.q_table[state, action] += (reward - self.q_table[state, action]) / n

    def decay_epsilon(self) -> None:
        pass  # epsilon is identically zero; nothing to decay.

    @property
    def policy(self) -> np.ndarray:
        return self.q_table.argmax(axis=1)

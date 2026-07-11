"""
agent.py
========
Tabular Q-learning agent with epsilon-greedy exploration and an annealing
exploration schedule.

KEY DESIGN DECISIONS (the "why", not just the "what")
-----------------------------------------------------
1.  WHY TABULAR?
    The state-action space is tiny (3 x 5 = 15 cells). Function
    approximation (DQN etc.) here would be résumé-driven over-engineering:
    it adds instability and hyperparameters while removing the ability to
    *prove* convergence against known ground truth. Tabular Q-learning has
    a convergence guarantee (Watkins & Dayan, 1992) under standard
    conditions — we exploit that guarantee in test_convergence.py.

2.  WHY GAMMA = 0 BY DEFAULT?
    Rewards are i.i.d. Bernoulli given (s, a) and the state never changes
    within an episode, so future rewards carry no information about the
    current action's value. With gamma = 0 the Bellman target collapses to
    the immediate reward, and Q(s, a) converges to E[r | s, a] = p[s, a]
    — the true click probability. This makes learned Q-values directly
    interpretable as predicted CTRs (a property product stakeholders love)
    and makes the convergence test exact: |Q - p| -> 0.

    With gamma > 0, Q(s, a) would converge to
        p[s, a] + gamma * (1 - gamma^(H - t)) / (1 - gamma) * max_a' p[s, a']
    (an inflated, horizon-dependent value) — the *policy* would still be
    optimal, but Q-values would no longer equal CTRs. gamma is kept as a
    parameter so the same class works unchanged when the environment gains
    real temporal structure.

3.  WHY EPSILON-GREEDY WITH EXPONENTIAL ANNEALING?
    * epsilon = 1.0 initially: with a zero-initialized table, early greedy
      actions would be arbitrary tie-breaks; pure exploration up front
      spreads samples evenly across all 15 cells.
    * Exponential decay to a floor of 0.05: satisfies the classic
      "greedy in the limit with infinite exploration" (GLIE) intuition —
      exploit more as estimates improve, but never stop exploring
      entirely, so every cell keeps receiving fresh samples and the
      convergence conditions (every (s, a) visited infinitely often)
      remain satisfied.
    * The decay rate is derived analytically from (start, floor,
      n_episodes) rather than hand-tuned, so changing the training budget
      automatically rescales the schedule.

4.  WHY A VISIT-COUNT (1/n) LEARNING-RATE SCHEDULE BY DEFAULT?
    Q-learning's convergence guarantee requires the Robbins-Monro
    conditions on the step size: sum(alpha_n) = inf and
    sum(alpha_n^2) < inf. The per-(s, a) schedule alpha_n = 1/n satisfies
    both, and with gamma = 0 it makes Q(s, a) the exact sample average of
    observed rewards — an unbiased, consistent estimator whose standard
    error shrinks as sqrt(p(1-p)/n) (~0.004 on optimal arms after
    training). This is what lets test_convergence.py assert
    |Q - p| < 0.025 per cell with a margin derived from theory.

    A CONSTANT alpha does NOT satisfy Robbins-Monro (sum alpha^2
    diverges): it yields an exponential moving average with a PERSISTENT
    variance floor of alpha * p(1-p) / (2 - alpha) — std ~= 0.09-0.11 at
    alpha = 0.1. That is the right trade-off in production, where user
    tastes drift and you want to track a moving target, but it is the
    wrong tool for proving convergence against a stationary ground truth.
    (We found this empirically: an early version of this repo used
    alpha = 0.1 and the Q-estimates plateaued ~0.1 away from truth —
    exactly the theoretical noise floor. The fix is documented rather
    than hidden, because the constant-vs-decaying step-size trade-off is
    a standard interview topic.) Both modes are supported via
    `lr_schedule`.
"""

from __future__ import annotations

import numpy as np


class QLearningAgent:
    """Tabular Q-learning with epsilon-greedy exploration.

    Parameters
    ----------
    n_states, n_actions : int
        Dimensions of the Q-table.
    lr_schedule : {"sample_average", "constant"}
        "sample_average" (default): per-(s, a) step size 1/n — satisfies
        Robbins-Monro, converges exactly to E[r | s, a]. Use for
        stationary environments and provable convergence.
        "constant": fixed alpha -> exponential moving average. Use for
        non-stationary/drifting environments; accepts a variance floor.
    alpha : float
        Step size used only when lr_schedule="constant".
    gamma : float
        Discount factor. Defaults to 0.0 — deliberately myopic, because
        rewards in this environment are i.i.d. given (s, a); see module
        docstring, decision #2.
    epsilon_start, epsilon_floor : float
        Annealing schedule endpoints for the exploration rate.
    n_episodes : int
        Training budget; used to derive the per-episode decay rate so the
        schedule hits (approximately) the floor exactly at the end of
        training.
    seed : int | None
        Seed for the agent's *own* RNG (action sampling / tie-breaking),
        kept separate from the environment's RNG for clean ablations.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        lr_schedule: str = "sample_average",
        alpha: float = 0.1,
        gamma: float = 0.0,
        epsilon_start: float = 1.0,
        epsilon_floor: float = 0.05,
        n_episodes: int = 5_000,
        seed: int | None = None,
    ):
        if lr_schedule not in ("sample_average", "constant"):
            raise ValueError(f"Unknown lr_schedule: {lr_schedule!r}")
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr_schedule = lr_schedule
        self.alpha = alpha
        self.gamma = gamma
        # Per-(s, a) visit counts drive the 1/n schedule.
        self.visit_counts = np.zeros((n_states, n_actions), dtype=np.int64)

        self.epsilon = epsilon_start
        self.epsilon_floor = epsilon_floor
        # Solve epsilon_start * decay^n_episodes = epsilon_floor for decay:
        #   decay = (floor / start)^(1 / n_episodes)
        # so the schedule reaches the floor exactly when training ends —
        # no magic constants to keep in sync with the episode budget.
        self.epsilon_decay = (epsilon_floor / epsilon_start) ** (1.0 / n_episodes)

        # Zero initialization. With Bernoulli rewards in [0, 1], zeros are
        # *pessimistic* initial values; exploration is driven by the
        # epsilon schedule, not by optimistic initialization. (Optimistic
        # init is the other classic choice; epsilon-greedy was specified.)
        self.q_table = np.zeros((n_states, n_actions), dtype=np.float64)

        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    # Policy                                                             #
    # ------------------------------------------------------------------ #
    def choose_action(self, state: int, greedy: bool = False) -> int:
        """Epsilon-greedy action selection.

        Parameters
        ----------
        state : int
            Current archetype index.
        greedy : bool
            If True, act purely greedily (used at evaluation time — we
            evaluate the *learned policy*, not the exploration policy, so
            reported CTR is not dragged down by the epsilon floor).
        """
        if not greedy and self.rng.random() < self.epsilon:
            # Explore: uniform over all actions.
            return int(self.rng.integers(self.n_actions))

        # Exploit — with RANDOM tie-breaking. np.argmax alone always
        # returns the first maximal index, which silently biases early
        # learning toward low-index actions. This is a classic subtle bug
        # in tabular RL implementations.
        q_row = self.q_table[state]
        best = np.flatnonzero(q_row == q_row.max())
        return int(self.rng.choice(best))

    # ------------------------------------------------------------------ #
    # Learning                                                           #
    # ------------------------------------------------------------------ #
    def learn(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:
        """One-step Q-learning (off-policy TD(0)) update:

            Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') * (1 - done)
                                           - Q(s, a) ]

        The (1 - done) mask zeroes the bootstrap term at episode
        boundaries — bootstrapping past a terminal state is another
        classic silent bug (it leaks value across unrelated sessions).
        """
        bootstrap = 0.0
        if not done:
            bootstrap = self.gamma * float(self.q_table[next_state].max())

        td_target = reward + bootstrap
        td_error = td_target - self.q_table[state, action]

        # Step size: 1/n (Robbins-Monro, exact convergence) or constant
        # alpha (EMA, tracks drift). See module docstring, decision #4.
        self.visit_counts[state, action] += 1
        if self.lr_schedule == "sample_average":
            step = 1.0 / self.visit_counts[state, action]
        else:
            step = self.alpha

        self.q_table[state, action] += step * td_error

    def decay_epsilon(self) -> None:
        """Anneal epsilon one step (call once per EPISODE, not per step,
        so the schedule is defined in episodes and independent of the
        session length)."""
        self.epsilon = max(self.epsilon_floor, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------ #
    # Introspection                                                      #
    # ------------------------------------------------------------------ #
    @property
    def policy(self) -> np.ndarray:
        """Greedy action per state (the learned recommendation policy)."""
        return self.q_table.argmax(axis=1)

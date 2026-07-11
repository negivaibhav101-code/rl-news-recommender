"""
environment.py
==============
The simulated news-recommendation environment, framed as an episodic MDP.

DESIGN NOTES (read this before the code)
----------------------------------------
1.  PROBLEM FORMULATION
    We model recommendation as an MDP (S, A, P, R, gamma):

        * S  — the user archetype currently in session (3 archetypes).
        * A  — the content domain to recommend (N = 5 domains).
        * R  — Bernoulli click reward: r ~ Bernoulli(p[s, a]), where
               p[s, a] is the archetype's latent click affinity for the
               recommended domain.
        * P  — within a session the archetype is fixed, so the state is
               self-transitioning; a new archetype is drawn at reset().

2.  HONEST FRAMING — "CONTEXTUAL BANDIT WITH MDP SCAFFOLDING"
    Because the state does not change *within* an episode and rewards are
    i.i.d. given (state, action), this problem is formally a *contextual
    bandit* — a degenerate MDP with no temporal credit assignment. We keep
    the full MDP interface (step returns next_state / done) for two reasons:
      (a) it lets the same agent code extend to richer dynamics later
          (e.g., user fatigue, interest drift), and
      (b) it demonstrates the standard Gym-style contract recruiters expect.
    This is stated explicitly rather than hidden, because interviewers
    *will* ask "why is this an MDP?" — and the correct answer is that the
    architecture is MDP-ready while the current dynamics are bandit-like.

3.  WHY BERNOULLI CLICKS?
    Clicks are binary events; a Bernoulli model gives us a *known ground
    truth* p[s, a], which is exactly what makes rigorous convergence
    testing possible (see test_convergence.py: we can assert that learned
    Q-values approach the true probabilities, something impossible with
    real-world logged data).
"""

from __future__ import annotations

import numpy as np


class NewsRecommendationEnv:
    """Episodic news-recommendation environment with latent user archetypes.

    Each episode is one user "session":
      * reset() draws a user archetype uniformly at random.
      * step(action) recommends a content domain, samples a Bernoulli
        click, and advances the session clock.
      * The episode terminates after `session_length` recommendations.

    The archetype index is exposed as the state. In production this would
    be replaced by a learned user embedding or segment ID; here we assume
    the segmentation model upstream is perfect so we can isolate and
    validate the RL component. (Separating concerns like this is how you
    de-risk an RL system before deploying it end-to-end.)
    """

    # ------------------------------------------------------------------ #
    # Ground-truth configuration                                         #
    # ------------------------------------------------------------------ #
    DOMAINS = ["Tech", "Sports", "Politics", "Entertainment", "Science"]
    ARCHETYPES = ["Tech Enthusiast", "Sports Fan", "Politics Junkie"]

    # CLICK_PROBS[s, a] = P(click | archetype s, domain a).
    # Rows: archetypes. Columns: domains (same order as DOMAINS above).
    # These are the *latent* parameters the agent must recover. Each
    # archetype has one clearly dominant domain plus realistic secondary
    # interests, so the optimal policy is unique and testable.
    CLICK_PROBS = np.array(
        [
            #  Tech  Sports  Politics  Entert.  Science
            [0.80,  0.10,   0.15,     0.25,    0.35],   # Tech Enthusiast
            [0.15,  0.75,   0.10,     0.30,    0.10],   # Sports Fan
            [0.20,  0.10,   0.70,     0.15,    0.25],   # Politics Junkie
        ]
    )

    N_STATES = CLICK_PROBS.shape[0]   # 3 archetypes
    N_ACTIONS = CLICK_PROBS.shape[1]  # 5 content domains

    def __init__(self, session_length: int = 10, seed: int | None = None):
        """
        Parameters
        ----------
        session_length : int
            Number of recommendations per user session (episode horizon).
            10 is a realistic "articles seen per visit" figure and gives
            5,000 episodes x 10 steps = 50,000 (s, a, r) samples — ample
            for tabular convergence on a 3x5 table.
        seed : int | None
            Seed for the environment's *own* RNG. The env owns its
            randomness (archetype draws + click sampling) so that agent
            and environment stochasticity can be controlled independently
            — essential for clean multi-seed reproducibility.
        """
        self.session_length = session_length
        self.rng = np.random.default_rng(seed)
        self._state: int | None = None
        self._t: int = 0

    # ------------------------------------------------------------------ #
    # Gym-style API                                                      #
    # ------------------------------------------------------------------ #
    def reset(self) -> int:
        """Start a new session: draw an archetype uniformly at random.

        Returns
        -------
        int
            The initial state (archetype index in [0, N_STATES)).
        """
        self._state = int(self.rng.integers(self.N_STATES))
        self._t = 0
        return self._state

    def step(self, action: int) -> tuple[int, float, bool]:
        """Recommend domain `action` to the current user.

        Returns
        -------
        (next_state, reward, done)
            next_state : int   — archetype index (unchanged within session)
            reward     : float — 1.0 on click, 0.0 otherwise
            done       : bool  — True once the session horizon is reached
        """
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        if not 0 <= action < self.N_ACTIONS:
            raise ValueError(
                f"Action {action} out of range [0, {self.N_ACTIONS})."
            )

        # Bernoulli click draw against the archetype's latent affinity.
        p_click = self.CLICK_PROBS[self._state, action]
        reward = float(self.rng.random() < p_click)

        self._t += 1
        done = self._t >= self.session_length

        # State is self-transitioning within a session: the same user is
        # still in front of the screen. Richer dynamics (fatigue, drift)
        # would modify self._state here — the interface already supports it.
        return self._state, reward, done

    # ------------------------------------------------------------------ #
    # Introspection helpers (used by tests, not by the agent)            #
    # ------------------------------------------------------------------ #
    @classmethod
    def optimal_actions(cls) -> np.ndarray:
        """Ground-truth best domain per archetype (for validation only)."""
        return cls.CLICK_PROBS.argmax(axis=1)

    @classmethod
    def optimal_ctr(cls) -> float:
        """CTR of the oracle policy that always picks the best domain."""
        return float(cls.CLICK_PROBS.max(axis=1).mean())

    @classmethod
    def random_policy_ctr(cls) -> float:
        """Expected CTR of uniform-random recommendations."""
        return float(cls.CLICK_PROBS.mean())

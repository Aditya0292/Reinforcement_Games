"""
rl_agent.py
===========
Core Q-Learning agent used by both Maze Solver and Treasure Hunt.

Implements tabular epsilon-greedy Q-Learning:
    Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]
"""

import random
import numpy as np
from collections import defaultdict


class QLearningAgent:
    """
    Tabular Q-Learning agent.

    Parameters
    ----------
    n_actions  : number of discrete actions (4 for grid: N/E/S/W)
    alpha      : learning rate
    gamma      : discount factor
    epsilon    : initial exploration rate
    epsilon_min: minimum epsilon after decay
    epsilon_decay: multiplicative decay applied after each episode
    """

    def __init__(
        self,
        n_actions: int = 4,
        alpha: float = 0.5,
        gamma: float = 0.9,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.97,
    ):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: state → array of Q-values per action
        self.Q: dict[int, np.ndarray] = defaultdict(
            lambda: np.zeros(self.n_actions, dtype=np.float32)
        )

        # Statistics
        self.episode = 0
        self.total_steps = 0
        self.episode_rewards: list[float] = []
        self.episode_steps: list[int] = []

    # ------------------------------------------------------------------ #
    #  Action selection
    # ------------------------------------------------------------------ #

    def choose_action(self, state: int) -> int:
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)          # explore
        return int(np.argmax(self.Q[state]))                 # exploit

    def best_action(self, state: int) -> int:
        """Pure greedy action (no exploration)."""
        return int(np.argmax(self.Q[state]))

    # ------------------------------------------------------------------ #
    #  Learning update
    # ------------------------------------------------------------------ #

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> float:
        """
        Perform one Q-Learning update and return the TD error.
        """
        q_current = self.Q[state][action]
        if done:
            td_target = reward
        else:
            td_target = reward + self.gamma * np.max(self.Q[next_state])
        td_error = td_target - q_current
        self.Q[state][action] += self.alpha * td_error
        self.total_steps += 1
        return float(td_error)

    # ------------------------------------------------------------------ #
    #  Episode management
    # ------------------------------------------------------------------ #

    def end_episode(self, total_reward: float, steps: int) -> None:
        """Call at the end of each episode to decay epsilon and log stats."""
        self.episode += 1
        self.episode_rewards.append(total_reward)
        self.episode_steps.append(steps)
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def reset_stats(self) -> None:
        """Reset counters (keep Q-table)."""
        self.episode = 0
        self.total_steps = 0
        self.episode_rewards.clear()
        self.episode_steps.clear()
        self.epsilon = 1.0

    def full_reset(self) -> None:
        """Wipe everything — fresh agent."""
        self.Q = defaultdict(lambda: np.zeros(self.n_actions, dtype=np.float32))
        self.reset_stats()

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def q_values(self, state: int) -> np.ndarray:
        return self.Q[state].copy()

    def value_map(self, all_states: list[int]) -> dict[int, float]:
        """Return max Q-value per state (for heatmap rendering)."""
        return {s: float(np.max(self.Q[s])) for s in all_states}

    @property
    def avg_reward_last_n(self) -> float:
        n = min(20, len(self.episode_rewards))
        if n == 0:
            return 0.0
        return float(np.mean(self.episode_rewards[-n:]))

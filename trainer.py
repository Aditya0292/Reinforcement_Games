

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Protocol, Any

from rl_agent import QLearningAgent


# ── Env protocol (both MazeEnv and TreasureEnv satisfy this) ─────────────────

class Env(Protocol):
    def reset(self) -> int: ...
    def step(self, action: int) -> tuple[int, float, bool, dict]: ...
    def free_states(self) -> list[int]: ...
    @property
    def agent_pos(self) -> tuple[int, int]: ...


# ── Result dataclasses ────────────────────────────────────────────────────────

@dataclass
class StepResult:
    state: int
    action: int
    reward: float
    next_state: int
    done: bool
    info: dict[str, Any]
    td_error: float
    q_values: list[float]   # Q-values at current state


@dataclass
class EpisodeResult:
    episode: int
    total_reward: float
    steps: int
    epsilon: float
    info: dict[str, Any]    # final step info


@dataclass
class TrainerStats:
    episodes: list[EpisodeResult] = field(default_factory=list)

    @property
    def best_reward(self) -> float:
        if not self.episodes:
            return float("-inf")
        return max(e.total_reward for e in self.episodes)

    @property
    def avg_last_20(self) -> float:
        recent = self.episodes[-20:]
        if not recent:
            return 0.0
        return sum(e.total_reward for e in recent) / len(recent)

    @property
    def success_rate(self) -> float:
        """Fraction of last 20 episodes with positive total reward."""
        recent = self.episodes[-20:]
        if not recent:
            return 0.0
        return sum(1 for e in recent if e.total_reward > 0) / len(recent)


# ── Trainer ───────────────────────────────────────────────────────────────────

class Trainer:
    """
    Single-step / single-episode controller.

    The GUI calls step() repeatedly (via after() loop).
    Full episodes can be run headlessly via run_episode().
    """

    def __init__(self, env: Env, agent: QLearningAgent):
        self.env = env
        self.agent = agent
        self.stats = TrainerStats()

        self._state: int = env.reset()
        self._ep_reward: float = 0.0
        self._ep_steps: int = 0
        self._ep_info: dict = {}
        self._done: bool = False

    # ------------------------------------------------------------------ #
    #  Single step (for GUI animation)
    # ------------------------------------------------------------------ #

    def step(self) -> tuple[StepResult, EpisodeResult | None]:
        """
        Perform one environment step.
        Returns (StepResult, EpisodeResult|None).
        EpisodeResult is non-None when the episode just ended.
        """
        if self._done:
            self._new_episode()

        action = self.agent.choose_action(self._state)
        next_state, reward, done, info = self.env.step(action)
        td = self.agent.update(self._state, action, reward, next_state, done)
        q_vals = self.agent.q_values(self._state).tolist()

        self._ep_reward += reward
        self._ep_steps += 1
        self._ep_info = info
        self._state = next_state
        self._done = done

        sr = StepResult(
            state=self._state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            info=info,
            td_error=td,
            q_values=q_vals,
        )

        ep_result = None
        if done:
            self.agent.end_episode(self._ep_reward, self._ep_steps)
            ep_result = EpisodeResult(
                episode=self.agent.episode,
                total_reward=self._ep_reward,
                steps=self._ep_steps,
                epsilon=self.agent.epsilon,
                info=self._ep_info,
            )
            self.stats.episodes.append(ep_result)

        return sr, ep_result

    def _new_episode(self) -> None:
        self._state = self.env.reset()
        self._ep_reward = 0.0
        self._ep_steps = 0
        self._ep_info = {}
        self._done = False

    # ------------------------------------------------------------------ #
    #  Headless episode (for fast pre-training)
    # ------------------------------------------------------------------ #

    def run_episode(self) -> EpisodeResult:
        """Run a full episode headlessly and return the result."""
        state = self.env.reset()
        ep_reward = 0.0
        ep_steps = 0
        ep_info: dict = {}
        done = False
        while not done:
            action = self.agent.choose_action(state)
            next_state, reward, done, info = self.env.step(action)
            self.agent.update(state, action, reward, next_state, done)
            state = next_state
            ep_reward += reward
            ep_steps += 1
            ep_info = info
        self.agent.end_episode(ep_reward, ep_steps)
        er = EpisodeResult(
            episode=self.agent.episode,
            total_reward=ep_reward,
            steps=ep_steps,
            epsilon=self.agent.epsilon,
            info=ep_info,
        )
        self.stats.episodes.append(er)
        return er

    # ------------------------------------------------------------------ #
    #  Full reset
    # ------------------------------------------------------------------ #

    def reset_all(self) -> None:
        """Reset agent Q-table, stats, and start a fresh episode."""
        self.agent.full_reset()
        self.stats = TrainerStats()
        self._new_episode()

    # ------------------------------------------------------------------ #
    #  Human play
    # ------------------------------------------------------------------ #

    def human_step(self, action: int) -> tuple[float, bool, dict]:
        """
        Apply a human-chosen action (no Q-learning update).
        Returns (reward, done, info).
        """
        _, reward, done, info = self.env.step(action)
        if done:
            self._done = True
        return reward, done, info

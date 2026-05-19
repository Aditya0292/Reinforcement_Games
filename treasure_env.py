"""
treasure_env.py
===============
Treasure Hunt environment.

Grid layout (ROWS × COLS):
  0 = free cell
  1 = wall
  T = treasure (+10 reward, collectible)
  X = trap     (-15 reward, episode ends)

Agent starts at (0,0). Goal: collect ALL treasures while avoiding traps.

Rewards
-------
  Collect treasure : +10
  Hit trap         : -15  (episode ends)
  Step penalty     :  -0.5
  Hit wall         :  -3   (position unchanged)
  All collected    : +20 bonus
"""

import random
from collections import deque


# ── Constants ────────────────────────────────────────────────────────────────
ROWS, COLS = 10, 10
ACTIONS = 4
DELTAS = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # N E S W
ACTION_NAMES = ["N", "E", "S", "W"]

N_TREASURES = 6
N_TRAPS = 4

REWARD_TREASURE = 10.0
REWARD_TRAP = -15.0
REWARD_STEP = -0.5
REWARD_WALL = -3.0
REWARD_ALL_COLLECTED = 20.0
MAX_STEPS = 300


# ── Helper ───────────────────────────────────────────────────────────────────

def state_id(r: int, c: int) -> int:
    return r * COLS + c


def state_rc(sid: int) -> tuple[int, int]:
    return divmod(sid, COLS)


# ── Environment ──────────────────────────────────────────────────────────────

class TreasureEnv:
    """
    10×10 grid with randomly placed treasures, traps, and walls.
    The agent must collect all treasures to win an episode.
    Stepping on a trap ends the episode immediately.
    """

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.grid: list[list[int]] = []
        self.treasures: list[tuple[int, int]] = []
        self.traps: list[tuple[int, int]] = []
        self._agent: tuple[int, int] = (0, 0)
        self._collected: set[tuple[int, int]] = set()
        self._steps = 0
        self._done = False
        self.generate_level()

    # ------------------------------------------------------------------ #
    #  Level generation
    # ------------------------------------------------------------------ #

    def generate_level(self) -> None:
        """Generate a random navigable grid with treasures and traps."""
        occupied: set[tuple[int, int]] = {(0, 0)}

        # Build wall grid
        g = [[0] * COLS for _ in range(ROWS)]
        for r in range(ROWS):
            for c in range(COLS):
                if (r, c) in occupied:
                    continue
                if self.rng.random() < 0.25:
                    g[r][c] = 1

        # Ensure start is free
        g[0][0] = 0
        g[0][1] = 0
        g[1][0] = 0

        self.grid = g

        # Collect free cells (excluding start)
        free = [
            (r, c)
            for r in range(ROWS) for c in range(COLS)
            if g[r][c] == 0 and (r, c) != (0, 0)
        ]
        self.rng.shuffle(free)

        # Place treasures
        self.treasures = free[:N_TREASURES]
        used = set(self.treasures)

        # Place traps (not overlapping treasures)
        traps_placed = []
        for cell in free[N_TREASURES:]:
            if len(traps_placed) >= N_TRAPS:
                break
            if cell not in used:
                traps_placed.append(cell)
                used.add(cell)
        self.traps = traps_placed

        # BFS-verify at least some treasures are reachable
        reachable = self._reachable_from_start()
        # If no treasures reachable, open a diagonal corridor
        if not any(t in reachable for t in self.treasures):
            for r in range(ROWS):
                self.grid[r][min(r, COLS - 1)] = 0

    def _reachable_from_start(self) -> set[tuple[int, int]]:
        q = deque([(0, 0)])
        vis = {(0, 0)}
        while q:
            r, c = q.popleft()
            for dr, dc in DELTAS:
                nr, nc = r + dr, c + dc
                nb = (nr, nc)
                if 0 <= nr < ROWS and 0 <= nc < COLS and nb not in vis and self.grid[nr][nc] == 0:
                    vis.add(nb)
                    q.append(nb)
        return vis

    # ------------------------------------------------------------------ #
    #  Gym-style interface
    # ------------------------------------------------------------------ #

    def reset(self) -> int:
        self._agent = (0, 0)
        self._collected = set()
        self._steps = 0
        self._done = False
        return state_id(*self._agent)

    def step(self, action: int) -> tuple[int, float, bool, dict]:
        if self._done:
            raise RuntimeError("Episode done — call reset().")

        dr, dc = DELTAS[action]
        r, c = self._agent
        nr, nc = r + dr, c + dc

        reward = REWARD_STEP
        trap_hit = False
        treasure_hit = False

        if nr < 0 or nr >= ROWS or nc < 0 or nc >= COLS or self.grid[nr][nc] == 1:
            # Wall collision — stay in place
            reward = REWARD_WALL
        else:
            self._agent = (nr, nc)
            pos = (nr, nc)

            if pos in self.traps:
                reward += REWARD_TRAP
                self._done = True
                trap_hit = True
            elif pos in self.treasures and pos not in self._collected:
                reward += REWARD_TREASURE
                self._collected.add(pos)
                treasure_hit = True
                if len(self._collected) == len(self.treasures):
                    reward += REWARD_ALL_COLLECTED
                    self._done = True

        self._steps += 1
        if self._steps >= MAX_STEPS:
            self._done = True

        info = {
            "steps": self._steps,
            "collected": len(self._collected),
            "total_treasures": len(self.treasures),
            "trap_hit": trap_hit,
            "treasure_hit": treasure_hit,
            "all_collected": len(self._collected) == len(self.treasures),
            "agent": self._agent,
        }
        return state_id(*self._agent), reward, self._done, info

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    @property
    def agent_pos(self) -> tuple[int, int]:
        return self._agent

    def is_wall(self, r: int, c: int) -> bool:
        return self.grid[r][c] == 1

    def is_treasure(self, r: int, c: int) -> bool:
        return (r, c) in self.treasures

    def is_collected(self, r: int, c: int) -> bool:
        return (r, c) in self._collected

    def is_trap(self, r: int, c: int) -> bool:
        return (r, c) in self.traps

    def free_states(self) -> list[int]:
        return [
            state_id(r, c)
            for r in range(ROWS)
            for c in range(COLS)
            if self.grid[r][c] == 0
        ]

    @property
    def n_collected(self) -> int:
        return len(self._collected)

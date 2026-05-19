

import random
from collections import deque


# ── Constants ────────────────────────────────────────────────────────────────
ROWS, COLS = 10, 10
ACTIONS = 4          # 0=N  1=E  2=S  3=W
DELTAS = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # N E S W
ACTION_NAMES = ["N", "E", "S", "W"]

REWARD_GOAL = 100.0
REWARD_WALL = -5.0
REWARD_STEP = -1.0
MAX_STEPS = 250      # episode timeout


# ── Helper ───────────────────────────────────────────────────────────────────

def state_id(r: int, c: int) -> int:
    """Encode (row, col) → integer state id."""
    return r * COLS + c


def state_rc(sid: int) -> tuple[int, int]:
    return divmod(sid, COLS)


# ── Environment ──────────────────────────────────────────────────────────────

class MazeEnv:
    """
    10×10 random maze environment.

    Maze generation uses iterative DFS (perfect maze), then randomly
    adds extra walls for variety while guaranteeing a path exists.
    """

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.grid: list[list[int]] = []
        self.goal = (ROWS - 1, COLS - 1)
        self._agent: tuple[int, int] = (0, 0)
        self._steps = 0
        self._done = False
        self.generate_maze()

    # ------------------------------------------------------------------ #
    #  Maze generation
    # ------------------------------------------------------------------ #

    def generate_maze(self) -> None:
        """Generate a random navigable maze."""
        # Start all walls
        g = [[1] * COLS for _ in range(ROWS)]

        # DFS carving on even cells (creates perfect maze skeleton)
        visited = [[False] * COLS for _ in range(ROWS)]

        def carve(r: int, c: int) -> None:
            visited[r][c] = True
            dirs = list(DELTAS)
            self.rng.shuffle(dirs)
            for dr, dc in dirs:
                nr, nc = r + dr * 2, c + dc * 2
                if 0 <= nr < ROWS and 0 <= nc < COLS and not visited[nr][nc]:
                    g[r + dr][c + dc] = 0
                    g[nr][nc] = 0
                    carve(nr, nc)

        g[0][0] = 0
        carve(0, 0)

        # Punch extra passages randomly for variety
        for r in range(1, ROWS - 1):
            for c in range(1, COLS - 1):
                if g[r][c] == 1 and self.rng.random() < 0.15:
                    g[r][c] = 0

        # Always ensure start & goal are open
        g[0][0] = 0
        g[ROWS - 1][COLS - 1] = 0

        # Carve a path to goal if DFS failed (common on even grids)
        # We'll just punch a few holes near the goal and start to help BFS
        if not visited[ROWS-1][COLS-1]:
            g[ROWS-1][COLS-2] = 0
            g[ROWS-2][COLS-1] = 0

        # BFS connectivity check; open walls until connected
        self.grid = g
        attempts = 0
        while not self._bfs_reachable((0, 0), self.goal) and attempts < 200:
            # Try to connect islands by opening random walls
            r = self.rng.randint(0, ROWS - 1)
            c = self.rng.randint(0, COLS - 1)
            if self.grid[r][c] == 1:
                self.grid[r][c] = 0
            attempts += 1

    def _bfs_reachable(self, start: tuple, goal: tuple) -> bool:
        q = deque([start])
        vis = {start}
        while q:
            r, c = q.popleft()
            if (r, c) == goal:
                return True
            for dr, dc in DELTAS:
                nb = (r + dr, c + dc)
                if 0 <= nb[0] < ROWS and 0 <= nb[1] < COLS and nb not in vis and self.grid[nb[0]][nb[1]] == 0:
                    vis.add(nb)
                    q.append(nb)
        return False

    # ------------------------------------------------------------------ #
    #  Gym-style interface
    # ------------------------------------------------------------------ #

    def reset(self) -> int:
        """Reset agent to start; return initial state id."""
        self._agent = (0, 0)
        self._steps = 0
        self._done = False
        return state_id(*self._agent)

    def step(self, action: int) -> tuple[int, float, bool, dict]:
        """
        Apply action. Returns (next_state, reward, done, info).
        """
        if self._done:
            raise RuntimeError("Episode done — call reset().")

        dr, dc = DELTAS[action]
        r, c = self._agent
        nr, nc = r + dr, c + dc

        # Wall / boundary check
        if nr < 0 or nr >= ROWS or nc < 0 or nc >= COLS or self.grid[nr][nc] == 1:
            reward = REWARD_WALL
            # Position unchanged
        else:
            self._agent = (nr, nc)
            if self._agent == self.goal:
                reward = REWARD_GOAL
                self._done = True
            else:
                reward = REWARD_STEP

        self._steps += 1
        if self._steps >= MAX_STEPS:
            self._done = True

        info = {
            "steps": self._steps,
            "reached_goal": self._agent == self.goal,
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

    def free_states(self) -> list[int]:
        return [
            state_id(r, c)
            for r in range(ROWS)
            for c in range(COLS)
            if self.grid[r][c] == 0
        ]

    def optimal_path_length(self) -> int:
        """BFS shortest path length (number of steps)."""
        q = deque([(0, 0, 0)])
        vis = {(0, 0)}
        while q:
            r, c, d = q.popleft()
            if (r, c) == self.goal:
                return d
            for dr, dc in DELTAS:
                nb = (r + dr, c + dc)
                if 0 <= nb[0] < ROWS and 0 <= nb[1] < COLS and nb not in vis and self.grid[nb[0]][nb[1]] == 0:
                    vis.add(nb)
                    q.append((nb[0], nb[1], d + 1))
        return -1   # unreachable (shouldn't happen after generation)

"""
grid_canvas.py
==============
Tkinter Canvas-based renderer for the 10×10 RL grid.
Works for both Maze and Treasure environments via a draw callback protocol.
"""

import tkinter as tk
import math
import ui_theme as T
from maze_env import ROWS, COLS


CS = T.CELL_SIZE      # cell size in pixels
CANVAS_W = COLS * CS
CANVAS_H = ROWS * CS

TRAIL_ALPHA_STEPS = 12   # how many trail frames to keep


class GridCanvas(tk.Canvas):
    """
    Canvas that draws the RL grid.

    External code calls the high-level draw_* methods; the canvas
    handles all coordinate math internally.
    """

    def __init__(self, parent, **kw):
        super().__init__(
            parent,
            width=CANVAS_W,
            height=CANVAS_H,
            bg=T.BG,
            bd=0,
            highlightthickness=0,
            **kw,
        )
        # Trail: list of (r, c, intensity 0..1)
        self._trail: list[tuple[int, int, float]] = []
        # Q-heatmap: dict state_id → float (max Q-value)
        self._heatmap: dict[int, float] = {}
        # Grid structure caches
        self._walls: set[tuple[int, int]] = set()
        self._overlays: dict[tuple[int, int], str] = {}  # (r,c) → overlay type

    # ------------------------------------------------------------------ #
    #  Public high-level API
    # ------------------------------------------------------------------ #

    def full_draw(
        self,
        walls: set[tuple[int, int]],
        agent: tuple[int, int],
        overlays: dict[tuple[int, int], str],   # 'goal'|'treasure'|'trap'|'collected'
        heatmap: dict[int, float],
        trail: list[tuple[int, int, float]],
        goal: tuple[int, int] | None = None,
    ) -> None:
        """Redraw the entire grid."""
        self._walls = walls
        self._overlays = overlays
        self._heatmap = heatmap
        self._trail = trail
        self.delete("all")
        self._draw_background()
        self._draw_heatmap()
        self._draw_trail()
        self._draw_cells()
        self._draw_overlays()
        self._draw_agent(agent)
        self._draw_grid_lines()

    # ------------------------------------------------------------------ #
    #  Drawing helpers
    # ------------------------------------------------------------------ #

    def _cell_xy(self, r: int, c: int) -> tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) for cell (r, c)."""
        return c * CS, r * CS, c * CS + CS, r * CS + CS

    def _cell_center(self, r: int, c: int) -> tuple[float, float]:
        return c * CS + CS / 2, r * CS + CS / 2

    def _draw_background(self) -> None:
        self.create_rectangle(0, 0, CANVAS_W, CANVAS_H, fill=T.CELL_FREE, outline="")

    def _draw_heatmap(self) -> None:
        if not self._heatmap:
            return
        vals = list(self._heatmap.values())
        mn, mx = min(vals), max(vals)
        rng = mx - mn if mx != mn else 1.0
        for (state_id, q_max) in self._heatmap.items():
            r, c = divmod(state_id, COLS)
            if (r, c) in self._walls:
                continue
            norm = (q_max - mn) / rng   # 0..1
            x1, y1, x2, y2 = self._cell_xy(r, c)
            if q_max > 0:
                intensity = int(norm * 50)
                color = f"#00{intensity+20:02x}{80:02x}"
            else:
                intensity = int((1 - norm) * 50)
                color = f"#{intensity+30:02x}0010"
            try:
                self.create_rectangle(x1 + 1, y1 + 1, x2 - 1, y2 - 1,
                                      fill=color, outline="")
            except tk.TclError:
                pass

    def _draw_trail(self) -> None:
        for r, c, intensity in self._trail:
            if intensity < 0.05:
                continue
            x1, y1, x2, y2 = self._cell_xy(r, c)
            alpha = int(intensity * 60)
            color = f"#{alpha:02x}0088"   # purple-tinted
            try:
                self.create_rectangle(x1 + 2, y1 + 2, x2 - 2, y2 - 2,
                                      fill=color, outline="")
            except tk.TclError:
                pass

    def _draw_cells(self) -> None:
        for r in range(ROWS):
            for c in range(COLS):
                if (r, c) in self._walls:
                    x1, y1, x2, y2 = self._cell_xy(r, c)
                    self.create_rectangle(
                        x1, y1, x2, y2,
                        fill=T.CELL_WALL, outline=T.BORDER, width=0.5,
                    )

    def _draw_overlays(self) -> None:
        for (r, c), kind in self._overlays.items():
            cx, cy = self._cell_center(r, c)
            x1, y1, x2, y2 = self._cell_xy(r, c)
            if kind == "goal":
                self.create_oval(x1 + 6, y1 + 6, x2 - 6, y2 - 6,
                                 fill=T.AMBER, outline="")
                self.create_text(cx, cy, text="G", fill=T.BG,
                                 font=T.FONT_H2)
            elif kind == "treasure":
                self._draw_diamond(cx, cy, CS // 2 - 7, T.AMBER)
                self.create_text(cx, cy, text="T", fill=T.BG, font=T.FONT_SMALL)
            elif kind == "collected":
                self._draw_diamond(cx, cy, CS // 2 - 9, T.MUTED)
            elif kind == "trap":
                self._draw_x(cx, cy, CS // 2 - 7, T.RED)
                self.create_text(cx, cy - 1, text="!", fill=T.WHITE,
                                 font=T.FONT_H2)
            elif kind == "start":
                self.create_rectangle(x1 + 6, y1 + 6, x2 - 6, y2 - 6,
                                      fill=T.CELL_START, outline=T.BORDER)
                self.create_text(cx, cy, text="S", fill=T.MUTED, font=T.FONT_H2)

    def _draw_agent(self, agent: tuple[int, int]) -> None:
        r, c = agent
        cx, cy = self._cell_center(r, c)
        rad = CS // 2 - 5
        self.create_oval(cx - rad, cy - rad, cx + rad, cy + rad,
                         fill=T.ACCENT, outline=T.BG, width=2)
        self.create_text(cx, cy, text="A", fill=T.BG, font=T.FONT_H2)

    def _draw_grid_lines(self) -> None:
        for r in range(ROWS + 1):
            y = r * CS
            self.create_line(0, y, CANVAS_W, y, fill=T.BG, width=1)
        for c in range(COLS + 1):
            x = c * CS
            self.create_line(x, 0, x, CANVAS_H, fill=T.BG, width=1)

    # ── Shape helpers ─────────────────────────────────────────────────────────

    def _draw_diamond(self, cx: float, cy: float, r: float, color: str) -> None:
        points = [cx, cy - r, cx + r, cy, cx, cy + r, cx - r, cy]
        self.create_polygon(points, fill=color, outline="")

    def _draw_x(self, cx: float, cy: float, r: float, color: str) -> None:
        self.create_rectangle(
            cx - r, cy - r, cx + r, cy + r,
            fill="", outline=color, width=1,
        )

    # ------------------------------------------------------------------ #
    #  Trail management
    # ------------------------------------------------------------------ #

    @staticmethod
    def decay_trail(
        trail: list[tuple[int, int, float]], decay: float = 0.88
    ) -> list[tuple[int, int, float]]:
        """Return a new trail list with intensities decayed. Prune dead entries."""
        return [(r, c, i * decay) for r, c, i in trail if i * decay > 0.05]

    @staticmethod
    def add_to_trail(
        trail: list[tuple[int, int, float]],
        r: int, c: int,
        max_len: int = 30,
    ) -> list[tuple[int, int, float]]:
        trail = [(rr, cc, i) for rr, cc, i in trail if not (rr == r and cc == c)]
        trail.append((r, c, 1.0))
        return trail[-max_len:]

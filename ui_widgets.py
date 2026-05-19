"""
ui_widgets.py
=============
Reusable custom Tkinter widgets used by both game panels.
"""

import tkinter as tk
from tkinter import ttk
import ui_theme as T


# ── Dark-styled button ────────────────────────────────────────────────────────

class DarkButton(tk.Button):
    def __init__(self, parent, text="", command=None, accent=False, danger=False, **kw):
        bg = T.ACCENT if accent else (T.RED if danger else T.SURFACE2)
        fg = T.BG if accent else (T.WHITE if danger else T.TEXT)
        abg = T.SURFACE if not accent and not danger else bg
        super().__init__(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=abg,
            activeforeground=fg,
            relief="flat",
            bd=0,
            font=T.FONT_BTN,
            cursor="hand2",
            pady=4,
            padx=8,
            **kw,
        )
        self.bind("<Enter>", lambda e: self.configure(bg=self._hover_bg(accent, danger)))
        self.bind("<Leave>", lambda e: self.configure(bg=bg))

    @staticmethod
    def _hover_bg(accent, danger):
        if accent:
            return "#00c488"
        if danger:
            return "#cc3344"
        return T.BORDER


# ── Stat display (label + value pair) ────────────────────────────────────────

class StatRow(tk.Frame):
    """A two-column row showing a label and a dynamic value."""

    def __init__(self, parent, label: str, value: str = "—", color: str = T.ACCENT, **kw):
        super().__init__(parent, bg=T.SURFACE2, **kw)
        self.columnconfigure(1, weight=1)
        tk.Label(
            self, text=label, bg=T.SURFACE2, fg=T.MUTED,
            font=T.FONT_LABEL, anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=(6, 4), pady=3)
        self._var = tk.StringVar(value=value)
        self._lbl = tk.Label(
            self, textvariable=self._var,
            bg=T.SURFACE2, fg=color,
            font=T.FONT_MONO_L, anchor="e",
        )
        self._lbl.grid(row=0, column=1, sticky="e", padx=6)

    def set(self, value: str, color: str | None = None) -> None:
        self._var.set(value)
        if color:
            self._lbl.configure(fg=color)


# ── Section header ────────────────────────────────────────────────────────────

class SectionHeader(tk.Label):
    def __init__(self, parent, text: str, **kw):
        super().__init__(
            parent, text=text.upper(),
            bg=T.SURFACE, fg=T.MUTED,
            font=T.FONT_SMALL,
            anchor="w",
            **kw,
        )


# ── Scrollable log ────────────────────────────────────────────────────────────

class LogBox(tk.Frame):
    """Scrollable text log with colour-coded messages."""

    COLORS = {
        "success": T.ACCENT,
        "error":   T.RED,
        "warn":    T.AMBER,
        "info":    T.BLUE,
        "muted":   T.MUTED,
        "default": T.TEXT,
    }

    def __init__(self, parent, height: int = 6, **kw):
        super().__init__(parent, bg=T.SURFACE2, **kw)
        self._text = tk.Text(
            self,
            height=height,
            bg=T.SURFACE2,
            fg=T.TEXT,
            font=T.FONT_SMALL,
            bd=0,
            relief="flat",
            wrap="word",
            state="disabled",
            cursor="arrow",
        )
        sb = tk.Scrollbar(self, orient="vertical", command=self._text.yview,
                          bg=T.BORDER, troughcolor=T.SURFACE2, bd=0)
        self._text.configure(yscrollcommand=sb.set)
        self._text.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        sb.pack(side="right", fill="y")
        # Configure colour tags
        for tag, color in self.COLORS.items():
            self._text.tag_configure(tag, foreground=color)
        self._count = 0

    def log(self, msg: str, kind: str = "default") -> None:
        self._text.configure(state="normal")
        if self._count > 0:
            self._text.insert("end", "\n")
        self._text.insert("end", msg, kind)
        self._text.see("end")
        self._text.configure(state="disabled")
        self._count += 1
        if self._count > 200:
            self._text.configure(state="normal")
            self._text.delete("1.0", "3.0")
            self._text.configure(state="disabled")
            self._count -= 2


# ── Q-Value display ───────────────────────────────────────────────────────────

class QValueDisplay(tk.Frame):
    """Small 2×2 grid showing Q-values for N/E/S/W."""

    DIRS = ["N", "E", "S", "W"]
    LAYOUT = [(0, 1), (1, 2), (2, 1), (1, 0)]   # (row, col) in grid

    def __init__(self, parent, **kw):
        super().__init__(parent, bg=T.SURFACE2, **kw)
        self._labels: list[tk.Label] = []
        for i, (dr, dc) in enumerate(self.LAYOUT):
            lbl = tk.Label(
                self,
                text=f"{self.DIRS[i]}: —",
                bg=T.SURFACE,
                fg=T.MUTED,
                font=T.FONT_SMALL,
                relief="flat",
                pady=2,
                padx=4,
            )
            lbl.grid(row=dr, column=dc, padx=2, pady=2, sticky="nsew")
            self._labels.append(lbl)
        for i in range(3):
            self.grid_rowconfigure(i, weight=1)
            self.grid_columnconfigure(i, weight=1)

    def update_q(self, q_values: list[float]) -> None:
        for i, q in enumerate(q_values[:4]):
            color = T.ACCENT if q > 0.5 else (T.RED if q < -0.5 else T.MUTED)
            self._labels[i].configure(
                text=f"{self.DIRS[i]}: {q:+.1f}",
                fg=color,
                bg=T.SURFACE2 if abs(q) < 0.5 else T.SURFACE,
            )


# ── Slider row ────────────────────────────────────────────────────────────────

class SliderRow(tk.Frame):
    """Label + Scale + value readout."""

    def __init__(self, parent, label: str, from_: float, to: float,
                 initial: float, resolution: float = 0.05,
                 command=None, fmt: str = "{:.2f}", **kw):
        super().__init__(parent, bg=T.SURFACE2, **kw)
        self._fmt = fmt
        self._var = tk.DoubleVar(value=initial)
        self._var.trace_add("write", self._on_change)
        self._cb = command
        tk.Label(self, text=label, bg=T.SURFACE2, fg=T.MUTED,
                 font=T.FONT_LABEL, anchor="w").pack(side="left", padx=(4, 2))
        self._scale = tk.Scale(
            self,
            variable=self._var,
            from_=from_, to=to,
            orient="horizontal",
            resolution=resolution,
            showvalue=False,
            bg=T.SURFACE2, fg=T.ACCENT,
            troughcolor=T.BORDER,
            activebackground=T.ACCENT,
            highlightthickness=0, bd=0,
        )
        self._scale.pack(side="left", padx=2, fill="x", expand=True)
        self._readout = tk.Label(
            self, text=fmt.format(initial),
            bg=T.SURFACE2, fg=T.ACCENT,
            font=T.FONT_MONO, width=6, anchor="e",
        )
        self._readout.pack(side="right", padx=(2, 4))

    def _on_change(self, *_):
        if not hasattr(self, "_readout"):
            return
        v = self._var.get()
        self._readout.configure(text=self._fmt.format(v))
        if self._cb:
            self._cb(v)

    @property
    def value(self) -> float:
        return self._var.get()


# ── Mini reward chart ─────────────────────────────────────────────────────────

class RewardChart(tk.Canvas):
    """
    Tiny canvas that draws a line chart of recent episode rewards.
    Call update_data(rewards_list) to refresh.
    """

    W, H = 230, 80

    def __init__(self, parent, **kw):
        super().__init__(parent, width=self.W, height=self.H,
                         bg=T.SURFACE, bd=0, highlightthickness=0, **kw)
        self._data: list[float] = []

    def update_data(self, rewards: list[float]) -> None:
        self._data = list(rewards[-100:])   # keep last 100
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        W, H = self.W, self.H
        pad = 6
        # Grid lines
        for y_frac in [0.25, 0.5, 0.75]:
            y = pad + (H - 2 * pad) * y_frac
            self.create_line(pad, y, W - pad, y, fill=T.CHART_GRID, dash=(2, 4))

        if len(self._data) < 2:
            self.create_text(W // 2, H // 2, text="No data yet",
                             fill=T.MUTED, font=T.FONT_SMALL)
            return

        mn, mx = min(self._data), max(self._data)
        rng = mx - mn if mx != mn else 1.0

        def to_xy(i, v):
            x = pad + (W - 2 * pad) * i / (len(self._data) - 1)
            y = pad + (H - 2 * pad) * (1 - (v - mn) / rng)
            return x, y

        # Moving average
        N = max(1, len(self._data) // 10)
        avgs = []
        for i in range(len(self._data)):
            window = self._data[max(0, i - N): i + 1]
            avgs.append(sum(window) / len(window))

        # Draw reward line
        pts = [to_xy(i, v) for i, v in enumerate(self._data)]
        if len(pts) >= 2:
            flat = [c for p in pts for c in p]
            self.create_line(*flat, fill=T.CHART_REWARD, width=1, smooth=False)

        # Draw avg line
        avg_pts = [to_xy(i, v) for i, v in enumerate(avgs)]
        if len(avg_pts) >= 2:
            flat = [c for p in avg_pts for c in p]
            self.create_line(*flat, fill=T.CHART_AVG, width=1.5, smooth=True)

        # Zero line
        if mn < 0 < mx:
            _, zy = to_xy(0, 0)
            self.create_line(pad, zy, W - pad, zy, fill=T.MUTED, dash=(3, 3))

        # Labels
        self.create_text(pad + 1, pad + 2, text=f"{mx:.0f}", fill=T.MUTED,
                         font=T.FONT_SMALL, anchor="nw")
        self.create_text(pad + 1, H - pad - 2, text=f"{mn:.0f}", fill=T.MUTED,
                         font=T.FONT_SMALL, anchor="sw")



import tkinter as tk
from tkinter import ttk

import ui_theme as T
from maze_panel import MazePanel
from treasure_panel import TreasurePanel


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Reinforcement Learning Games — Q-Learning")
        self.resizable(True, True)
        self.minsize(900, 700)
        T.apply_dark_theme(self)
        self.configure(bg=T.BG)

        # ── Header ────────────────────────────────────────────────────────
        header = tk.Frame(self, bg=T.SURFACE, pady=8)
        header.pack(fill="x")
        tk.Label(
            header,
            text="⬡  REINFORCEMENT LEARNING GAMES",
            bg=T.SURFACE, fg=T.ACCENT,
            font=("Consolas", 13, "bold"),
        ).pack(side="left", padx=14)
        tk.Label(
            header,
            text="Practical Q-Learning — Maze Solver & Treasure Hunt",
            bg=T.SURFACE, fg=T.MUTED,
            font=("Consolas", 9),
        ).pack(side="left")

        # ── Notebook tabs ─────────────────────────────────────────────────
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure(
            "Dark.TNotebook",
            background=T.BG,
            borderwidth=0,
        )
        style.configure(
            "Dark.TNotebook.Tab",
            background=T.SURFACE2,
            foreground=T.MUTED,
            font=("Consolas", 10, "bold"),
            padding=[16, 6],
            borderwidth=0,
        )
        style.map(
            "Dark.TNotebook.Tab",
            background=[("selected", T.SURFACE), ("active", T.BORDER)],
            foreground=[("selected", T.ACCENT), ("active", T.TEXT)],
        )

        nb = ttk.Notebook(self, style="Dark.TNotebook")
        nb.pack(fill="both", expand=True)

        maze_panel = MazePanel(nb)
        nb.add(maze_panel, text="  🧩  Maze Solver  ")

        treasure_panel = TreasurePanel(nb)
        nb.add(treasure_panel, text="  💎  Treasure Hunt  ")

        # ── Status bar ────────────────────────────────────────────────────
        status = tk.Frame(self, bg=T.SURFACE, pady=4)
        status.pack(fill="x", side="bottom")
        tk.Label(
            status,
            text="Q-Learning: Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') − Q(s,a)]   |   AI mode trains automatically · Human mode: arrow keys / WASD",
            bg=T.SURFACE, fg=T.MUTED,
            font=("Consolas", 8),
        ).pack(side="left", padx=10)

        # Centre window on screen
        self.update_idletasks()
        w = self.winfo_width()
        h = self.winfo_height()
        x = (self.winfo_screenwidth() - w) // 2
        y = (self.winfo_screenheight() - h) // 2
        self.geometry(f"+{x}+{y}")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()

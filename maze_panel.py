

import tkinter as tk
from tkinter import ttk

import ui_theme as T
from ui_widgets import DarkButton, StatRow, SectionHeader, LogBox, QValueDisplay, SliderRow, RewardChart
from grid_canvas import GridCanvas, CANVAS_W, CANVAS_H
from maze_env import MazeEnv, ROWS, COLS, state_id, DELTAS
from rl_agent import QLearningAgent
from trainer import Trainer


# ── Key → action map ─────────────────────────────────────────────────────────
KEY_ACTION = {
    "Up": 0, "w": 0,
    "Right": 1, "d": 1,
    "Down": 2, "s": 2,
    "Left": 3, "a": 3,
}


class MazePanel(tk.Frame):
    """
    Complete UI panel for the Maze Solver RL game.
    Embed this in a Notebook tab or a top-level window.
    """

    TICK_MS_BASE = 60    # milliseconds between AI steps at speed=5

    def __init__(self, parent, **kw):
        super().__init__(parent, bg=T.BG, **kw)
        self._mode = "ai"          # 'ai' | 'human'
        self._running = False
        self._after_id = None
        self._speed = 5            # 1..10
        self._trail: list = []
        self._heatmap: dict = {}
        self._best_steps = None

        self._env: MazeEnv | None = None
        self._agent: QLearningAgent | None = None
        self._trainer: Trainer | None = None

        # Human play state
        self._human_steps = 0
        self._human_reward = 0.0
        self._human_ep = 0

        self._build_ui()
        self._init_game()

    # ------------------------------------------------------------------ #
    #  UI Construction
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        # ── Left: canvas ─────────────────────────────────────────────────
        left = tk.Frame(self, bg=T.SURFACE, pady=T.PAD, padx=T.PAD)
        left.pack(side="left", fill="both", expand=True)

        title_row = tk.Frame(left, bg=T.SURFACE)
        title_row.pack(fill="x", pady=(0, 6))
        tk.Label(title_row, text="MAZE SOLVER", bg=T.SURFACE, fg=T.ACCENT,
                 font=T.FONT_H1).pack(side="left")
        tk.Label(title_row, text="  Q-Learning Agent", bg=T.SURFACE, fg=T.MUTED,
                 font=T.FONT_LABEL).pack(side="left")

        self._canvas = GridCanvas(left)
        self._canvas.pack()

        # Legend
        leg = tk.Frame(left, bg=T.SURFACE)
        leg.pack(fill="x", pady=(6, 0))
        for sym, label, color in [
            ("A", "Agent", T.ACCENT),
            ("G", "Goal", T.AMBER),
            ("█", "Wall", T.SURFACE2),
            ("·", "Trail", T.ACCENT2),
        ]:
            f = tk.Frame(leg, bg=T.SURFACE)
            f.pack(side="left", padx=6)
            tk.Label(f, text=sym, fg=color, bg=T.SURFACE, font=T.FONT_LABEL).pack(side="left")
            tk.Label(f, text=f" {label}", fg=T.MUTED, bg=T.SURFACE, font=T.FONT_SMALL).pack(side="left")

        # Keyboard hint
        kb = tk.Frame(left, bg=T.SURFACE)
        kb.pack(fill="x", pady=(4, 0))
        tk.Label(kb, text="Human keys: ↑↓←→ or WASD", bg=T.SURFACE, fg=T.MUTED,
                 font=T.FONT_SMALL).pack(side="left", padx=2)

        # ── Right: sidebar ────────────────────────────────────────────────
        right = tk.Frame(self, bg=T.SURFACE2, width=T.SIDEBAR_W)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        # Scrollable sidebar
        sb_canvas = tk.Canvas(right, bg=T.SURFACE2, bd=0, highlightthickness=0)
        sb_scroll = tk.Scrollbar(right, orient="vertical", command=sb_canvas.yview)
        self._sb_frame = tk.Frame(sb_canvas, bg=T.SURFACE2)
        
        # Create window and keep ID for resizing
        self._sb_window = sb_canvas.create_window((0, 0), window=self._sb_frame, anchor="nw")
        
        def _on_sb_configure(e):
            # Update scrollregion
            sb_canvas.configure(scrollregion=sb_canvas.bbox("all"))
            # Force frame to fill canvas width
            sb_canvas.itemconfig(self._sb_window, width=e.width)

        sb_canvas.bind("<Configure>", _on_sb_configure)
        sb_canvas.configure(yscrollcommand=sb_scroll.set)
        sb_canvas.pack(side="left", fill="both", expand=True)
        sb_scroll.pack(side="right", fill="y")

        # Mouse wheel support
        def _on_mousewheel(event):
            sb_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        sb_canvas.bind_all("<MouseWheel>", _on_mousewheel)

        s = self._sb_frame   # alias

        # Mode selector
        self._build_section(s, "MODE")
        mode_row = tk.Frame(s, bg=T.SURFACE2)
        mode_row.pack(fill="x", padx=6, pady=2)
        self._ai_btn = DarkButton(mode_row, "AI AGENT", command=lambda: self._set_mode("ai"), accent=True)
        self._ai_btn.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._human_btn = DarkButton(mode_row, "HUMAN", command=lambda: self._set_mode("human"))
        self._human_btn.pack(side="left", fill="x", expand=True)

        # Controls
        self._build_section(s, "CONTROLS")
        ctrl = tk.Frame(s, bg=T.SURFACE2)
        ctrl.pack(fill="x", padx=6, pady=2)
        DarkButton(ctrl, "▶  START / RESET", command=self._start_reset, accent=True).pack(fill="x", pady=2)
        DarkButton(ctrl, "⏸  PAUSE / RESUME", command=self._toggle_pause).pack(fill="x", pady=2)
        DarkButton(ctrl, "⏭  STEP ONCE", command=self._step_once).pack(fill="x", pady=2)
        DarkButton(ctrl, "⚡  FAST TRAIN (100 ep)", command=self._fast_train).pack(fill="x", pady=2)
        DarkButton(ctrl, "🗺  NEW MAZE", command=self._new_maze).pack(fill="x", pady=2)

        # Stats
        self._build_section(s, "STATISTICS")
        self._stat_ep     = self._stat_row(s, "Episode")
        self._stat_steps  = self._stat_row(s, "Steps",   color=T.AMBER)
        self._stat_reward = self._stat_row(s, "Reward")
        self._stat_eps    = self._stat_row(s, "ε Explore", color=T.BLUE)
        self._stat_best   = self._stat_row(s, "Best (steps)")
        self._stat_avg    = self._stat_row(s, "Avg reward (20)")
        self._stat_optim  = self._stat_row(s, "Optimal path", color=T.MUTED)

        # Q-values
        self._build_section(s, "Q-VALUES AT AGENT")
        self._qdisp = QValueDisplay(s)
        self._qdisp.pack(padx=6, pady=4)

        # Reward chart
        self._build_section(s, "REWARD HISTORY")
        self._chart = RewardChart(s)
        self._chart.pack(padx=6, pady=4)
        tk.Label(s, text="— episode   — avg20", bg=T.SURFACE2, fg=T.MUTED,
                 font=T.FONT_SMALL).pack()

        # Hyperparameters
        self._build_section(s, "HYPERPARAMETERS")
        self._sl_alpha = SliderRow(s, "α (LR)", 0.01, 1.0, 0.5,
                                   command=self._on_alpha, fmt="{:.2f}")
        self._sl_alpha.pack(fill="x", padx=6, pady=2)
        self._sl_gamma = SliderRow(s, "γ (discount)", 0.5, 1.0, 0.9,
                                   command=self._on_gamma, fmt="{:.2f}")
        self._sl_gamma.pack(fill="x", padx=6, pady=2)
        self._sl_speed = SliderRow(s, "Speed", 1, 20, 5, resolution=1,
                                   command=self._on_speed, fmt="{:.0f}")
        self._sl_speed.pack(fill="x", padx=6, pady=2)
        self._sl_decay = SliderRow(s, "ε Decay", 0.90, 0.999, 0.97,
                                   resolution=0.001, command=self._on_decay, fmt="{:.3f}")
        self._sl_decay.pack(fill="x", padx=6, pady=2)

        # Log
        self._build_section(s, "EPISODE LOG")
        self._log = LogBox(s, height=7)
        self._log.pack(fill="x", padx=6, pady=4)

        # Bind keyboard for human play (additive to avoid tab conflicts)
        self.bind_all("<KeyPress>", self._on_key, add="+")

    def _build_section(self, parent, title: str) -> None:
        tk.Frame(parent, bg=T.BORDER, height=1).pack(fill="x", pady=(8, 0))
        SectionHeader(parent, title).pack(fill="x", padx=6, pady=(2, 0))

    def _stat_row(self, parent, label: str, color: str = T.ACCENT) -> StatRow:
        row = StatRow(parent, label, color=color)
        row.pack(fill="x", padx=6, pady=1)
        return row

    # ------------------------------------------------------------------ #
    #  Game Initialization
    # ------------------------------------------------------------------ #

    def _init_game(self) -> None:
        self._env = MazeEnv()
        self._agent = QLearningAgent(
            n_actions=4,
            alpha=self._sl_alpha.value if hasattr(self, "_sl_alpha") else 0.5,
            gamma=self._sl_gamma.value if hasattr(self, "_sl_gamma") else 0.9,
            epsilon=1.0,
            epsilon_decay=self._sl_decay.value if hasattr(self, "_sl_decay") else 0.97,
        )
        self._trainer = Trainer(self._env, self._agent)
        self._trail = []
        self._heatmap = {}
        self._best_steps = None
        self._human_steps = 0
        self._human_reward = 0.0
        self._human_ep = 0
        opt = self._env.optimal_path_length()
        self._stat_optim.set(str(opt))
        self._refresh_canvas()
        self._update_stats()
        self._log.log("New maze generated. Press START to train.", "info")

    # ------------------------------------------------------------------ #
    #  Control Handlers
    # ------------------------------------------------------------------ #

    def _start_reset(self) -> None:
        self._stop_loop()
        self._init_game()
        if self._mode == "ai":
            self._running = True
            self._run_loop()
            self._log.log("AI training started.", "success")

    def _toggle_pause(self) -> None:
        if self._mode != "ai":
            return
        if self._running:
            self._stop_loop()
            self._log.log("Paused.", "warn")
        else:
            self._running = True
            self._run_loop()
            self._log.log("Resumed.", "info")

    def _step_once(self) -> None:
        if self._mode != "ai" or self._trainer is None:
            return
        self._stop_loop()
        self._do_ai_step()

    def _fast_train(self) -> None:
        """Run 100 episodes headlessly then resume display."""
        if self._trainer is None:
            return
        self._stop_loop()
        for _ in range(100):
            self._trainer.run_episode()
        self._log.log(f"Fast-trained 100 eps. ε={self._agent.epsilon:.3f}", "success")
        self._chart.update_data(self._agent.episode_rewards)
        self._update_stats()
        # Reset for next displayed episode
        self._trainer._new_episode()
        self._trail = []
        self._refresh_canvas()
        if self._running:
            self._run_loop()

    def _new_maze(self) -> None:
        self._stop_loop()
        self._env.generate_maze()
        opt = self._env.optimal_path_length()
        self._stat_optim.set(str(opt))
        self._trainer = Trainer(self._env, self._agent)
        self._trail = []
        self._refresh_canvas()
        self._log.log("New maze generated (Q-table kept).", "info")
        if self._running and self._mode == "ai":
            self._run_loop()

    def _set_mode(self, mode: str) -> None:
        self._stop_loop()
        self._mode = mode
        self._ai_btn.configure(
            bg=T.ACCENT if mode == "ai" else T.SURFACE2,
            fg=T.BG if mode == "ai" else T.TEXT,
        )
        self._human_btn.configure(
            bg=T.ACCENT if mode == "human" else T.SURFACE2,
            fg=T.BG if mode == "human" else T.TEXT,
        )
        if mode == "human":
            self._log.log("Human mode. Use ↑↓←→ or WASD to move.", "info")
            self._env.reset()
            self._trail = []
            self._human_steps = 0
            self._human_reward = 0.0
            self._refresh_canvas()
        else:
            self._log.log("AI mode.", "info")

    # ------------------------------------------------------------------ #
    #  AI Loop
    # ------------------------------------------------------------------ #

    def _run_loop(self) -> None:
        if not self._running or self._mode != "ai":
            return
        
        # Calculate steps per tick and delay for smoother speed scaling
        if self._speed <= 1:
            steps_per_tick = 1
            delay = 250
        elif self._speed <= 5:
            steps_per_tick = 1
            delay = int(150 / (self._speed / 2)) # 2->150, 5->60
        elif self._speed <= 10:
            steps_per_tick = int(self._speed - 4) # 6->2, 10->6
            delay = 20
        else:
            # Ultra speed: many steps per tick, minimal delay
            steps_per_tick = int(1.5 ** (self._speed - 5))
            delay = 5
            
        for _ in range(steps_per_tick):
            self._do_ai_step()
            
        self._after_id = self.after(delay, self._run_loop)

    def _do_ai_step(self) -> None:
        if self._trainer is None:
            return
        sr, ep_result = self._trainer.step()
        # Update trail
        r, c = self._env.agent_pos
        self._trail = GridCanvas.add_to_trail(self._trail, r, c)
        self._trail = GridCanvas.decay_trail(self._trail)
        # Update heatmap
        self._heatmap = self._agent.value_map(self._env.free_states())
        self._refresh_canvas()
        self._qdisp.update_q(sr.q_values)
        self._update_stats()
        if ep_result:
            self._on_episode_end(ep_result)

    def _on_episode_end(self, ep_result) -> None:
        steps = ep_result.steps
        reward = ep_result.total_reward
        won = ep_result.info.get("reached_goal", False)
        if won:
            if self._best_steps is None or steps < self._best_steps:
                self._best_steps = steps
            self._stat_best.set(str(self._best_steps))
            self._log.log(f"Ep {ep_result.episode}: ✓ Goal in {steps} steps! R={reward:.0f}", "success")
        else:
            self._log.log(f"Ep {ep_result.episode}: ✗ Timeout ({steps} steps) R={reward:.0f}", "error")
        self._chart.update_data(self._agent.episode_rewards)
        self._trail = []

    def _stop_loop(self) -> None:
        self._running = False
        if self._after_id:
            self.after_cancel(self._after_id)
            self._after_id = None

    # ------------------------------------------------------------------ #
    #  Human play
    # ------------------------------------------------------------------ #

    def _on_key(self, event: tk.Event) -> None:
        if not self.winfo_viewable():
            return
        if self._mode != "human" or self._env is None:
            return
        key = event.keysym
        if key not in KEY_ACTION:
            return
        action = KEY_ACTION[key]
        reward, done, info = self._trainer.human_step(action)
        self._human_steps += 1
        self._human_reward += reward
        r, c = self._env.agent_pos
        self._trail = GridCanvas.add_to_trail(self._trail, r, c)
        self._trail = GridCanvas.decay_trail(self._trail)
        self._refresh_canvas()
        self._stat_steps.set(str(self._human_steps))
        self._stat_reward.set(f"{self._human_reward:.1f}")
        if done:
            won = info.get("reached_goal", False)
            if won:
                if self._best_steps is None or self._human_steps < self._best_steps:
                    self._best_steps = self._human_steps
                    self._stat_best.set(str(self._best_steps))
                self._log.log(f"YOU reached goal in {self._human_steps} steps! R={self._human_reward:.1f}", "success")
            else:
                self._log.log(f"Timed out. Steps={self._human_steps}", "error")
            self._human_ep += 1
            self._stat_ep.set(str(self._human_ep))
            self._human_steps = 0
            self._human_reward = 0.0
            self._trail = []
            self._env.reset()
            self._trainer._done = False

    # ------------------------------------------------------------------ #
    #  Canvas refresh
    # ------------------------------------------------------------------ #

    def _refresh_canvas(self) -> None:
        if self._env is None:
            return
        walls = {(r, c) for r in range(ROWS) for c in range(COLS)
                 if self._env.is_wall(r, c)}
        goal = self._env.goal
        overlays: dict = {goal: "goal"}
        self._canvas.full_draw(
            walls=walls,
            agent=self._env.agent_pos,
            overlays=overlays,
            heatmap=self._heatmap,
            trail=self._trail,
            goal=goal,
        )

    # ------------------------------------------------------------------ #
    #  Stats update
    # ------------------------------------------------------------------ #

    def _update_stats(self) -> None:
        if self._agent is None:
            return
        ep = self._agent.episode
        eps = self._agent.epsilon
        avg = self._agent.avg_reward_last_n
        if self._trainer:
            steps = self._trainer._ep_steps
            reward = self._trainer._ep_reward
        else:
            steps = self._human_steps
            reward = self._human_reward
        self._stat_ep.set(str(ep))
        self._stat_steps.set(str(steps))
        self._stat_reward.set(f"{reward:.1f}")
        self._stat_eps.set(f"{eps:.3f}")
        self._stat_avg.set(f"{avg:.1f}")

    # ------------------------------------------------------------------ #
    #  Slider callbacks
    # ------------------------------------------------------------------ #

    def _on_alpha(self, v: float) -> None:
        if self._agent:
            self._agent.alpha = v

    def _on_gamma(self, v: float) -> None:
        if self._agent:
            self._agent.gamma = v

    def _on_speed(self, v: float) -> None:
        self._speed = v

    def _on_decay(self, v: float) -> None:
        if self._agent:
            self._agent.epsilon_decay = v

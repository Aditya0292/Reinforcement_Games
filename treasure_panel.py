"""
treasure_panel.py
=================
Full Tkinter panel for the Treasure Hunt game.
"""

import tkinter as tk

import ui_theme as T
from ui_widgets import DarkButton, StatRow, SectionHeader, LogBox, QValueDisplay, SliderRow, RewardChart
from grid_canvas import GridCanvas, CANVAS_W, CANVAS_H
from treasure_env import TreasureEnv, ROWS, COLS, state_id, DELTAS
from rl_agent import QLearningAgent
from trainer import Trainer


KEY_ACTION = {
    "Up": 0, "w": 0,
    "Right": 1, "d": 1,
    "Down": 2, "s": 2,
    "Left": 3, "a": 3,
}


class TreasurePanel(tk.Frame):
    """Complete UI panel for the Treasure Hunt RL game."""

    TICK_MS_BASE = 60

    def __init__(self, parent, **kw):
        super().__init__(parent, bg=T.BG, **kw)
        self._mode = "ai"
        self._running = False
        self._after_id = None
        self._speed = 5
        self._trail: list = []
        self._heatmap: dict = {}
        self._best_reward = None

        self._env: TreasureEnv | None = None
        self._agent: QLearningAgent | None = None
        self._trainer: Trainer | None = None

        # Human play state
        self._human_reward = 0.0
        self._human_ep = 0
        self._human_treasures = 0
        self._human_done = False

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
        tk.Label(title_row, text="TREASURE HUNT", bg=T.SURFACE, fg=T.AMBER,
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
            ("T", "Treasure +10", T.AMBER),
            ("!", "Trap  -15", T.RED),
            ("█", "Wall", T.SURFACE2),
        ]:
            f = tk.Frame(leg, bg=T.SURFACE)
            f.pack(side="left", padx=5)
            tk.Label(f, text=sym, fg=color, bg=T.SURFACE, font=T.FONT_LABEL).pack(side="left")
            tk.Label(f, text=f" {label}", fg=T.MUTED, bg=T.SURFACE, font=T.FONT_SMALL).pack(side="left")

        # Progress bar for treasures
        prog_frame = tk.Frame(left, bg=T.SURFACE)
        prog_frame.pack(fill="x", pady=(6, 0))
        tk.Label(prog_frame, text="Treasures:", bg=T.SURFACE, fg=T.MUTED,
                 font=T.FONT_SMALL).pack(side="left", padx=(2, 4))
        self._gem_labels: list[tk.Label] = []
        for i in range(6):
            lbl = tk.Label(prog_frame, text="◆", fg=T.BORDER, bg=T.SURFACE,
                           font=("Consolas", 12))
            lbl.pack(side="left", padx=1)
            self._gem_labels.append(lbl)

        kb = tk.Frame(left, bg=T.SURFACE)
        kb.pack(fill="x", pady=(4, 0))
        tk.Label(kb, text="Human keys: ↑↓←→ or WASD", bg=T.SURFACE, fg=T.MUTED,
                 font=T.FONT_SMALL).pack(side="left", padx=2)

        # ── Right: sidebar ────────────────────────────────────────────────
        right = tk.Frame(self, bg=T.SURFACE2, width=T.SIDEBAR_W)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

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

        s = self._sb_frame

        # Mode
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
        DarkButton(ctrl, "🗺  NEW LEVEL", command=self._new_level).pack(fill="x", pady=2)

        # Stats
        self._build_section(s, "STATISTICS")
        self._stat_ep        = self._stat_row(s, "Episode")
        self._stat_reward    = self._stat_row(s, "Episode Reward")
        self._stat_treasures = self._stat_row(s, "Treasures", color=T.AMBER)
        self._stat_eps       = self._stat_row(s, "ε Explore", color=T.BLUE)
        self._stat_best      = self._stat_row(s, "Best Reward")
        self._stat_avg       = self._stat_row(s, "Avg reward (20)")
        self._stat_success   = self._stat_row(s, "Win rate (20)", color=T.ACCENT2)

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

        # Reward table
        self._build_section(s, "REWARD TABLE")
        rt = tk.Frame(s, bg=T.SURFACE2)
        rt.pack(fill="x", padx=6, pady=4)
        for label, val, color in [
            ("Collect treasure", "+10", T.AMBER),
            ("All collected bonus", "+20", T.ACCENT),
            ("Hit trap",  "-15", T.RED),
            ("Hit wall",   "-3", T.RED),
            ("Each step", "-0.5", T.MUTED),
        ]:
            row = tk.Frame(rt, bg=T.SURFACE2)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=label, bg=T.SURFACE2, fg=T.MUTED,
                     font=T.FONT_SMALL, anchor="w").pack(side="left")
            tk.Label(row, text=val, bg=T.SURFACE2, fg=color,
                     font=T.FONT_MONO, anchor="e").pack(side="right")

        # Log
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
        self._env = TreasureEnv()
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
        self._best_reward = None
        self._human_reward = 0.0
        self._human_ep = 0
        self._human_treasures = 0
        self._human_done = False
        self._update_gem_bar(0)
        self._refresh_canvas()
        self._update_stats()
        self._log.log("New level generated. Press START to train.", "info")

    # ------------------------------------------------------------------ #
    #  Controls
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
        if self._trainer is None:
            return
        self._stop_loop()
        for _ in range(100):
            self._trainer.run_episode()
        self._log.log(f"Fast-trained 100 eps. ε={self._agent.epsilon:.3f}", "success")
        self._chart.update_data(self._agent.episode_rewards)
        self._update_stats()
        self._trainer._new_episode()
        self._trail = []
        self._refresh_canvas()
        if self._running:
            self._run_loop()

    def _new_level(self) -> None:
        self._stop_loop()
        self._env.generate_level()
        self._trainer = Trainer(self._env, self._agent)
        self._trail = []
        self._refresh_canvas()
        self._log.log("New level generated (Q-table kept).", "info")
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
            self._log.log("Human mode. Collect 💎 treasures, avoid 💀 traps!", "info")
            self._env.reset()
            self._trail = []
            self._human_reward = 0.0
            self._human_treasures = 0
            self._human_done = False
            self._update_gem_bar(0)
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
        r, c = self._env.agent_pos
        self._trail = GridCanvas.add_to_trail(self._trail, r, c)
        self._trail = GridCanvas.decay_trail(self._trail)
        self._heatmap = self._agent.value_map(self._env.free_states())
        collected = self._env.n_collected
        self._update_gem_bar(collected)
        self._refresh_canvas()
        self._qdisp.update_q(sr.q_values)
        self._update_stats()
        if ep_result:
            self._on_episode_end(ep_result)

    def _on_episode_end(self, ep_result) -> None:
        r = ep_result.total_reward
        info = ep_result.info
        won = info.get("all_collected", False)
        trap = info.get("trap_hit", False)
        n_col = info.get("collected", 0)
        total = info.get("total_treasures", 6)
        if self._best_reward is None or r > self._best_reward:
            self._best_reward = r
            self._stat_best.set(f"{r:.1f}")
        if won:
            self._log.log(f"Ep {ep_result.episode}: ✓ ALL treasures! R={r:.1f}", "success")
        elif trap:
            self._log.log(f"Ep {ep_result.episode}: 💀 Trap! {n_col}/{total} T. R={r:.1f}", "error")
        else:
            self._log.log(f"Ep {ep_result.episode}: ✗ Timeout {n_col}/{total} T. R={r:.1f}", "warn")
        self._chart.update_data(self._agent.episode_rewards)
        self._trail = []
        self._update_gem_bar(0)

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
        if self._mode != "human" or self._env is None or self._human_done:
            return
        key = event.keysym
        if key not in KEY_ACTION:
            return
        action = KEY_ACTION[key]
        reward, done, info = self._trainer.human_step(action)
        self._human_reward += reward
        r, c = self._env.agent_pos
        self._trail = GridCanvas.add_to_trail(self._trail, r, c)
        self._trail = GridCanvas.decay_trail(self._trail)
        if info.get("treasure_hit"):
            self._human_treasures += 1
            self._update_gem_bar(self._human_treasures)
            self._log.log(f"💎 Treasure! +10 ({self._human_treasures}/6)", "success")
        self._refresh_canvas()
        self._stat_reward.set(f"{self._human_reward:.1f}")
        self._stat_treasures.set(str(self._human_treasures))
        if done:
            won = info.get("all_collected", False)
            trap = info.get("trap_hit", False)
            if won:
                self._log.log(f"✓ YOU collected all treasures! R={self._human_reward:.1f}", "success")
            elif trap:
                self._log.log(f"💀 Trap! Game over. R={self._human_reward:.1f}", "error")
            else:
                self._log.log("Timeout.", "warn")
            self._human_ep += 1
            self._stat_ep.set(str(self._human_ep))
            self._human_done = True
            self._log.log("Press START/RESET to play again.", "info")

    # ------------------------------------------------------------------ #
    #  Canvas refresh
    # ------------------------------------------------------------------ #

    def _refresh_canvas(self) -> None:
        if self._env is None:
            return
        walls = {(r, c) for r in range(ROWS) for c in range(COLS)
                 if self._env.is_wall(r, c)}
        overlays: dict = {}
        for (r, c) in self._env.treasures:
            if self._env.is_collected(r, c):
                overlays[(r, c)] = "collected"
            else:
                overlays[(r, c)] = "treasure"
        for (r, c) in self._env.traps:
            overlays[(r, c)] = "trap"
        self._canvas.full_draw(
            walls=walls,
            agent=self._env.agent_pos,
            overlays=overlays,
            heatmap=self._heatmap,
            trail=self._trail,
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
        sr = self._trainer.stats.success_rate if self._trainer else 0.0
        if self._trainer:
            reward = self._trainer._ep_reward
            col = self._env.n_collected if self._env else 0
        else:
            reward = self._human_reward
            col = self._human_treasures
        self._stat_ep.set(str(ep))
        self._stat_reward.set(f"{reward:.1f}")
        self._stat_treasures.set(str(col))
        self._stat_eps.set(f"{eps:.3f}")
        self._stat_avg.set(f"{avg:.1f}")
        self._stat_success.set(f"{sr*100:.0f}%")

    def _update_gem_bar(self, n: int) -> None:
        for i, lbl in enumerate(self._gem_labels):
            lbl.configure(fg=T.AMBER if i < n else T.BORDER)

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

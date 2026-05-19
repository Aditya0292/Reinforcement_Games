# RL Games — Practical Reinforcement Learning
### Maze Solver & Treasure Hunt with Q-Learning

Two fully playable RL games built in pure Python with a Tkinter GUI.
Both games use **tabular Q-Learning** — a model-free RL algorithm that
learns an optimal policy by updating a Q-table of state-action values.

---

## Project Structure

```
rl_games/
├── main.py            ← Entry point — run this
│
├── rl_agent.py        ← Core Q-Learning agent (shared by both games)
├── trainer.py         ← Step/episode controller (wires agent ↔ env)
│
├── maze_env.py        ← Maze Solver environment
├── treasure_env.py    ← Treasure Hunt environment
│
├── ui_theme.py        ← Dark theme colors & fonts
├── ui_widgets.py      ← Reusable Tkinter widgets
├── grid_canvas.py     ← Grid renderer (Canvas)
├── maze_panel.py      ← Maze Solver full UI panel
└── treasure_panel.py  ← Treasure Hunt full UI panel
```

---

## Setup & Run

### Requirements
- Python 3.10+
- `tkinter` (usually bundled with Python)
- `numpy`

### Install dependencies
```bash
pip install numpy
```

### Run
```bash
cd rl_games
python main.py
```

---

## Game 1 — Maze Solver

**Goal:** Navigate from (0,0) to the goal G at (9,9) in minimum steps.

| Cell | Reward |
|------|--------|
| Reach goal | +100 |
| Hit wall | -5 |
| Each step | -1 |

**Q-Learning update:**
```
Q(s,a) ← Q(s,a) + α [100 + γ·max Q(s',a') − Q(s,a)]
```

The green heatmap overlay shows learned max-Q values.
After ~100 episodes, the agent reliably finds near-optimal paths.

---

## Game 2 — Treasure Hunt

**Goal:** Collect all 6 💎 treasures while avoiding 4 💀 traps.

| Event | Reward |
|-------|--------|
| Collect treasure | +10 |
| All collected (bonus) | +20 |
| Hit trap | -15 (episode ends) |
| Hit wall | -3 |
| Each step | -0.5 |

---

## Controls

| Action | Key |
|--------|-----|
| Move up | ↑ or W |
| Move right | → or D |
| Move down | ↓ or S |
| Move left | ← or A |

---

## Hyperparameters (adjustable via sliders)

| Parameter | Symbol | Default | Effect |
|-----------|--------|---------|--------|
| Learning rate | α | 0.50 | How fast Q-values update |
| Discount factor | γ | 0.90 | How much future rewards matter |
| Speed | — | 5 | Steps per animation tick |
| Epsilon decay | — | 0.97 | Exploration → exploitation rate |

---

## Q-Learning Algorithm

```python
# Each step:
action = ε-greedy(Q[state])          # explore or exploit
next_state, reward, done = env.step(action)
td_target = reward + γ * max(Q[next_state])
Q[state][action] += α * (td_target - Q[state][action])
# Each episode end:
ε = max(ε_min, ε * ε_decay)          # reduce exploration
```

---

## Features

- **AI Agent mode** — Watch Q-Learning train in real time
- **Human Play mode** — Challenge the AI yourself
- **Live Q-value display** — N/E/S/W values at the agent's position
- **Reward history chart** — Episode reward + 20-episode moving average
- **Fast Train** — 100 headless episodes in one click
- **New Maze / New Level** — Fresh environment, same Q-table
- **Fully tunable** — α, γ, speed, ε-decay via sliders

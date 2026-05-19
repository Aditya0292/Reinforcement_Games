"""
ui_theme.py
===========
Centralized color palette and font settings for the Tkinter UI.
Dark cyberpunk theme consistent across both game panels.
"""

# ── Palette ───────────────────────────────────────────────────────────────────
BG        = "#0d0f14"   # app background
SURFACE   = "#161a22"   # panel surface
SURFACE2  = "#1e2430"   # sidebar / deeper surface
BORDER    = "#2a3040"   # border / separator
ACCENT    = "#00e5a0"   # primary accent (green)
ACCENT2   = "#7b61ff"   # secondary accent (purple)
RED       = "#ff4757"   # danger / trap
AMBER     = "#ffa502"   # warning / goal / treasure
BLUE      = "#1e90ff"   # info / epsilon display
TEXT      = "#e8eaf0"   # primary text
MUTED     = "#6b7489"   # secondary text
SUCCESS   = "#2ecc71"   # success green (charts)
WHITE     = "#ffffff"

# ── Grid cell colors ──────────────────────────────────────────────────────────
CELL_FREE    = "#111520"
CELL_WALL    = "#1e2430"
CELL_GOAL    = AMBER
CELL_AGENT   = ACCENT
CELL_TRAP    = RED
CELL_TREASURE= AMBER
CELL_TRAIL   = "#7b61ff"     # trail tint
CELL_HOT     = "#00402d"   # positive Q heatmap tint (dark green)
CELL_COLD    = "#401116"   # negative Q heatmap tint (dark red)
CELL_START   = "#2a3040"

# ── Chart colors ──────────────────────────────────────────────────────────────
CHART_REWARD = ACCENT
CHART_AVG    = AMBER
CHART_STEPS  = BLUE
CHART_BG     = SURFACE
CHART_GRID   = BORDER

# ── Fonts ─────────────────────────────────────────────────────────────────────
FONT_TITLE  = ("Consolas", 11, "bold")
FONT_LABEL  = ("Consolas", 9)
FONT_MONO   = ("Consolas", 9)
FONT_MONO_L = ("Consolas", 10)
FONT_LARGE  = ("Consolas", 14, "bold")
FONT_SMALL  = ("Consolas", 8)
FONT_H1     = ("Consolas", 13, "bold")
FONT_H2     = ("Consolas", 10, "bold")
FONT_BTN    = ("Consolas", 9, "bold")

# ── Sizing ────────────────────────────────────────────────────────────────────
CELL_SIZE   = 40    # grid cell in pixels (canvas)
PAD         = 8     # standard padding
PAD2        = 14    # larger padding
BTN_H       = 28    # button height
SIDEBAR_W   = 280   # sidebar width in pixels

# ── Tkinter widget styles ─────────────────────────────────────────────────────

def apply_dark_theme(root) -> None:
    """Apply global dark theme to a Tk root."""
    root.configure(bg=BG)
    try:
        root.tk_setPalette(
            background=BG,
            foreground=TEXT,
            activeBackground=SURFACE2,
            activeForeground=ACCENT,
            selectBackground=ACCENT2,
            selectForeground=WHITE,
            highlightBackground=BG,
            highlightColor=BORDER,
        )
    except Exception:
        pass

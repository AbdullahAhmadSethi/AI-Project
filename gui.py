"""
Candy Crush AI — Cosmic Planetary Edition GUI (P10 Technical Report Theme)
Course: CS272 - Artificial Intelligence (NUST SEECS)
Project Group (P10): Look-Ahead Move Selection in a Match-3 Game

This GUI seamlessly integrates with the existing backend without modifying any
game logic, heuristic calculations, or agent implementations.

Visual Identity (Matched to P10 Technical Report):
  - Obsidian Black (#111113), Deep Charcoal (#1A1A1D / #222226),
    Report Crimson Red (#D91E2A), and Crisp Pure White (#FFFFFF).
  - Toggleable P10 Report Light mode (White paper + Jet Black + Crimson Red).
  - Hand-crafted Vector Planetary Pieces:
      0: Sol (Golden Sun with rotating corona rays)
      1: Mars (Crimson planet with craters & polar cap)
      2: Terra (Ocean blue & emerald Earth with cloud wisps)
      3: Saturn (Champagne ringed gas giant with 3D tilted rings)
      4: Neptune (Cosmic amethyst ice giant with orbiting moonlet)
      5: Jade Exoplanet (Emerald world for 6-color mode)

Animations & Effects:
  - 60 FPS smooth swap slides, illegal swap shake, match flash, shockwave rings,
    starburst cosmic particles, and smooth ease-out gravity & refill drops.
  - Twinkling deep-space starfield backdrop & animated planetary details.
  - Touch/hover block color transitions + pulsing orbital selection reticle.
  - Multi-flash blinking neon-crimson light feedback on every button click.
  - Smooth score counter roll-up & progress bar interpolation.
  - Animated 'YOU WIN!' banner rising smoothly from bottom to top of screen.
  - Dramatic 'YOU LOST' crimson overlay when out of moves.
"""

import math
import random
import threading
from typing import List, Tuple, Optional, Dict, Any

import tkinter as tk
from tkinter import ttk
import numpy as np

# IMPORT EXISTING BACKEND (STRICTLY UNCHANGED)
from config import (
    BOARD_ROWS,
    BOARD_COLS,
    NUM_COLORS,
    DEFAULT_MAX_MOVES,
    POINTS_PER_CANDY,
    DEFAULT_EXPECTIMAX_DEPTH,
    DEFAULT_CHANCE_SAMPLES_K,
    DEFAULT_BEAM_WIDTH_N,
    DEFAULT_MC_ROLLOUTS,
    GameConfig,
)
from game.board import create_board
from game.state import GameState, Move
from game.mechanics import (
    get_legal_moves,
    is_legal_swap,
    detect_matches,
    apply_gravity_and_refill,
    reshuffle_board,
)
from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent, GreedyHeuristicAgent
from agents.expectimax_agent import ExpectimaxAgent
from agents.monte_carlo_agent import MonteCarloRolloutAgent
from agents.heuristic import evaluate_board, extract_raw_features


# ==============================================================================
# SOUND SYSTEM (PURE PYTHON / WINDOWS WINSOUND IN BACKGROUND THREADS)
# ==============================================================================
class SoundManager:
    """Provides non-blocking audio feedback on Windows without external packages."""
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._has_winsound = False
        try:
            import winsound
            self._winsound = winsound
            self._has_winsound = True
        except ImportError:
            self._has_winsound = False

    def _play_async(self, func):
        if not self.enabled or not self._has_winsound:
            return
        threading.Thread(target=func, daemon=True).start()

    def play_click(self):
        def _f():
            try:
                self._winsound.Beep(920, 28)
            except Exception:
                pass
        self._play_async(_f)

    def play_select(self):
        def _f():
            try:
                self._winsound.Beep(540, 38)
            except Exception:
                pass
        self._play_async(_f)

    def play_swap(self):
        def _f():
            try:
                self._winsound.Beep(620, 42)
                self._winsound.Beep(780, 42)
            except Exception:
                pass
        self._play_async(_f)

    def play_illegal(self):
        def _f():
            try:
                self._winsound.Beep(240, 100)
            except Exception:
                pass
        self._play_async(_f)

    def play_match(self, cascade_level: int = 1):
        def _f():
            try:
                freq = min(1900, 720 + cascade_level * 180)
                self._winsound.Beep(freq, 60)
                self._winsound.Beep(int(freq * 1.25), 80)
            except Exception:
                pass
        self._play_async(_f)

    def play_win(self):
        def _f():
            try:
                for n in (523, 659, 784, 1046, 1318):
                    self._winsound.Beep(n, 95)
            except Exception:
                pass
        self._play_async(_f)

    def play_lose(self):
        def _f():
            try:
                for n in (440, 392, 330, 262):
                    self._winsound.Beep(n, 125)
            except Exception:
                pass
        self._play_async(_f)


# ==============================================================================
# COLOR THEMES MATCHING THE P10 TECHNICAL REPORT DOCS
# ==============================================================================
THEMES: Dict[str, Dict[str, Any]] = {
    "P10 Report Dark (Default)": {
        "name": "P10 Report Dark (Default)",
        "is_light": False,
        "bg_root": "#111113",          # Cover page top obsidian
        "bg_panel": "#1A1A1D",         # Cover page lower charcoal
        "bg_card": "#222227",          # Elevated matte charcoal card
        "border_card": "#34343C",      # Subtle architectural border
        "bg_grid": "#0B0B0E",          # Deep-space obsidian backdrop
        "bg_cell": "#16161B",          # Inactive tile
        "bg_cell_hover": "#2A181C",    # Crimson-tinted hover/touch block
        "bg_cell_select": "#47141C",   # Active touched block crimson glow
        "border_grid": "#27272F",      # Subtle grid hairline
        "accent_primary": "#D91E2A",   # Report signature crimson red
        "accent_glow": "#FF4D58",      # Bright crimson blink / pulse
        "accent_red": "#D91E2A",       # Crimson alert
        "accent_red_dark": "#8F141C",  # Deep crimson button fill
        "accent_red_bar": "#D91E2A",   # Page 1 bracket & bar red
        "text_primary": "#FFFFFF",     # Pure crisp white
        "text_secondary": "#C2C5CC",   # Report body silver-gray
        "text_dim": "#7D828D",         # Muted caption gray
        "gold": "#F4C430",             # Solar gold (stars / combos)
        "star_color": "#D4D7DF",       # Deep-space starfield specks
        "banner_bg": "#151518",
        "lose_bg": "#190B0E",
        "planets": [
            {"name": "Sol",     "primary": "#FFB703", "secondary": "#FB8500", "highlight": "#FFF1B8", "halo": "#7A4B00", "kind": "sun"},
            {"name": "Mars",    "primary": "#D91E2A", "secondary": "#8C1219", "highlight": "#FF7A85", "halo": "#5C0D12", "kind": "mars"},
            {"name": "Terra",   "primary": "#2575FC", "secondary": "#123C8C", "highlight": "#89C2FF", "halo": "#13346B", "kind": "earth"},
            {"name": "Saturn",  "primary": "#E9C46A", "secondary": "#B5834B", "highlight": "#FFF0C2", "halo": "#5E4722", "kind": "saturn"},
            {"name": "Neptune", "primary": "#8B5CF6", "secondary": "#4C1D95", "highlight": "#D4BBFF", "halo": "#38186E", "kind": "neptune"},
            {"name": "Jade",    "primary": "#10B981", "secondary": "#047857", "highlight": "#99F6D8", "halo": "#084D37", "kind": "jade"},
        ],
    },
    "P10 Report Editorial Light": {
        "name": "P10 Report Editorial Light",
        "is_light": True,
        "bg_root": "#F2F3F5",          # Crisp academic paper gray
        "bg_panel": "#FFFFFF",         # Pure white card surface
        "bg_card": "#FFFFFF",          # Pure white container
        "border_card": "#D4D7DD",      # Report table border
        "bg_grid": "#131316",          # Jet-black cosmic viewport (contrasts planets!)
        "bg_cell": "#1C1C22",          # Charcoal space slot
        "bg_cell_hover": "#2E1A1E",    # Crimson-tinted hover slot
        "bg_cell_select": "#4D161E",   # Active touched crimson slot
        "border_grid": "#2C2C34",      # Grid lines
        "accent_primary": "#C81E2B",   # Report interior crimson heading
        "accent_glow": "#FF4D58",      # Bright crimson highlight
        "accent_red": "#C81E2B",
        "accent_red_dark": "#141416",  # Report jet-black table header style
        "accent_red_bar": "#C81E2B",
        "text_primary": "#141416",     # Jet-black report ink
        "text_secondary": "#4A4E57",   # Charcoal body text
        "text_dim": "#767B86",         # Subtle slate caption
        "gold": "#D97706",             # Deep amber-gold for white paper readability
        "star_color": "#DCE0E8",
        "banner_bg": "#141416",
        "lose_bg": "#1A0A0D",
        "planets": [
            {"name": "Sol",     "primary": "#FFB703", "secondary": "#FB8500", "highlight": "#FFF1B8", "halo": "#7A4B00", "kind": "sun"},
            {"name": "Mars",    "primary": "#D91E2A", "secondary": "#8C1219", "highlight": "#FF7A85", "halo": "#5C0D12", "kind": "mars"},
            {"name": "Terra",   "primary": "#2575FC", "secondary": "#123C8C", "highlight": "#89C2FF", "halo": "#13346B", "kind": "earth"},
            {"name": "Saturn",  "primary": "#E9C46A", "secondary": "#B5834B", "highlight": "#FFF0C2", "halo": "#5E4722", "kind": "saturn"},
            {"name": "Neptune", "primary": "#8B5CF6", "secondary": "#4C1D95", "highlight": "#D4BBFF", "halo": "#38186E", "kind": "neptune"},
            {"name": "Jade",    "primary": "#10B981", "secondary": "#047857", "highlight": "#99F6D8", "halo": "#084D37", "kind": "jade"},
        ],
    },
}


# ==============================================================================
# PARTICLE, SHOCKWAVE & ANIMATION HELPER CLASSES
# ==============================================================================
class Particle:
    """Explosion spark or cosmic star particle spawned upon planet match."""
    def __init__(self, x: float, y: float, color: str, glow: str, is_star: bool = False):
        self.x = x
        self.y = y
        self.color = color
        self.glow = glow
        self.is_star = is_star
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(2.8, 8.8)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed - 2.2
        self.gravity = 0.22
        self.alpha = 1.0
        self.fade_rate = random.uniform(0.035, 0.07)
        self.size = random.uniform(3.2, 7.0)

    def update(self) -> bool:
        self.x += self.vx
        self.y += self.vy
        self.vy += self.gravity
        self.alpha -= self.fade_rate
        self.size = max(0.5, self.size - 0.10)
        return self.alpha > 0


class ShockwaveRing:
    """Expanding circular shockwave emitted when a match clears."""
    def __init__(self, x: float, y: float, color: str, max_radius: float = 95.0):
        self.x = x
        self.y = y
        self.color = color
        self.radius = 12.0
        self.max_radius = max_radius
        self.age = 0
        self.lifespan = 20

    def update(self) -> bool:
        self.age += 1
        t = self.age / self.lifespan
        # Ease-out radius expansion
        ease = 1.0 - (1.0 - t) ** 2
        self.radius = 12.0 + (self.max_radius - 12.0) * ease
        return self.age < self.lifespan

    @property
    def width(self) -> float:
        t = self.age / self.lifespan
        return max(1.0, 4.0 * (1.0 - t))


class FloatingText:
    """Animated combo text popup ('SUPERNOVA x3! +180')."""
    def __init__(self, x: float, y: float, text: str, color: str, size: int = 15):
        self.x = x
        self.y = y
        self.text = text
        self.color = color
        self.size = size
        self.alpha = 1.0
        self.vy = -2.3
        self.lifespan = 52
        self.age = 0

    def update(self) -> bool:
        self.y += self.vy
        self.vy *= 0.95
        self.age += 1
        if self.age > self.lifespan * 0.5:
            self.alpha = max(0.0, 1.0 - (self.age - self.lifespan * 0.5) / (self.lifespan * 0.5))
        return self.age < self.lifespan


class BackgroundStar:
    """Subtle twinkling cosmic star in the board backdrop."""
    def __init__(self, nx: float, ny: float):
        self.nx = nx  # Normalized 0..1 coordinates
        self.ny = ny
        self.phase = random.uniform(0, 2 * math.pi)
        self.speed = random.uniform(0.04, 0.11)
        self.base_r = random.uniform(0.8, 2.0)


class WinBannerAnimation:
    """
    Celebratory Win banner moving smoothly from bottom of screen to top of screen.
    """
    def __init__(self, canvas_width: int, canvas_height: int, score: int, target: int, stars: int):
        self.w = canvas_width
        self.h = canvas_height
        self.score = score
        self.target = target
        self.stars = stars
        # Starts below bottom edge of screen
        self.y = canvas_height + 170
        self.target_y = canvas_height * 0.34
        self.vy = -8.5
        self.state = "rising"  # "rising", "settled", "floating_up_to_top"
        self.settle_timer = 0
        self.confetti: List[Particle] = []
        self._spawn_confetti(40)

    def _spawn_confetti(self, count: int):
        colors = ["#D91E2A", "#FFFFFF", "#F4C430", "#2575FC", "#8B5CF6"]
        for _ in range(count):
            cx = random.uniform(40, max(100, self.w - 40))
            cy = random.uniform(self.y - 80, self.y + 120)
            col = random.choice(colors)
            p = Particle(cx, cy, col, col, is_star=(random.random() < 0.4))
            p.vy = random.uniform(-5.0, 0.5)
            p.fade_rate = random.uniform(0.015, 0.032)
            self.confetti.append(p)

    def update(self) -> bool:
        if self.state == "rising":
            self.y += self.vy
            if self.y <= self.target_y:
                self.y = self.target_y
                self.state = "settled"
                self.settle_timer = 0
                self._spawn_confetti(45)
        elif self.state == "settled":
            self.settle_timer += 1
            if self.settle_timer % 12 == 0:
                self._spawn_confetti(8)
            self.y = self.target_y + math.sin(self.settle_timer * 0.08) * 6
        elif self.state == "floating_up_to_top":
            self.y -= 7.0
            if self.y < -300:
                return False

        self.confetti = [p for p in self.confetti if p.update()]
        return True

    def dismiss(self):
        self.state = "floating_up_to_top"


# ==============================================================================
# MAIN CANDY CRUSH GUI APPLICATION
# ==============================================================================
class CandyCrushGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Candy Crush AI — Cosmic P10 Report Edition [CS272]")
        self.root.geometry("1280x880")
        self.root.minsize(1160, 780)

        # Theme & Sound (Starts directly in the P10 Report Dark theme)
        self.current_theme_name = "P10 Report Dark (Default)"
        self.theme = THEMES[self.current_theme_name]
        self.sound = SoundManager(enabled=True)

        # Game Configuration
        self.config = GameConfig(
            rows=BOARD_ROWS,
            cols=BOARD_COLS,
            num_colors=NUM_COLORS,
            max_moves=DEFAULT_MAX_MOVES,
            points_per_candy=POINTS_PER_CANDY,
            expectimax_depth=DEFAULT_EXPECTIMAX_DEPTH,
            chance_samples_k=DEFAULT_CHANCE_SAMPLES_K,
            beam_width_n=DEFAULT_BEAM_WIDTH_N,
            mc_rollouts=DEFAULT_MC_ROLLOUTS,
        )

        # Target Score & Star Milestones
        self.target_score = 1000
        self.star_thresholds = (500, 1000, 1500)

        # Game State
        self.seed = random.randint(100, 99999)
        self.rng_board = np.random.default_rng(self.seed)
        self.rng_refill = np.random.default_rng(self.seed + 500000)

        initial_board = create_board(self.config.rows, self.config.cols, self.config.num_colors, self.rng_board)
        self.state = GameState(board=initial_board, moves_remaining=self.config.max_moves, score=0)
        self.displayed_score = 0.0

        # History for Undo
        self.history: List[Tuple[np.ndarray, int, int]] = []

        # Interaction, Selection & Swipe Drag
        self.selected_cell: Optional[Tuple[int, int]] = None
        self.hovered_cell: Optional[Tuple[int, int]] = None
        self.drag_start_coords: Optional[Tuple[int, int]] = None
        self.drag_start_cell: Optional[Tuple[int, int]] = None
        self.ai_hint_move: Optional[Move] = None
        self.ai_hint_meta: Dict[str, Any] = {}

        # AI Agent Instances
        self._init_agents()
        self.current_agent_key = "Expectimax (Depth 2)"

        # Animation State Variables
        self.anim_state = "IDLE"  # "IDLE", "SWAPPING", "REVERTING", "FLASHING", "GRAVITY_DROP"
        self.anim_step = 0
        self.anim_max_steps = 10
        self.swap_anim_move: Optional[Move] = None
        self.anim_cleared_mask: Optional[np.ndarray] = None
        self.fall_start_rows: Optional[np.ndarray] = None  # Exact starting row for smooth gravity drop
        self.current_cascade_wave = 0
        self.turn_score_acc = 0

        # Visual Effects
        self.particles: List[Particle] = []
        self.shockwaves: List[ShockwaveRing] = []
        self.floating_texts: List[FloatingText] = []
        self.stars_bg: List[BackgroundStar] = [
            BackgroundStar(random.uniform(0.02, 0.98), random.uniform(0.02, 0.98))
            for _ in range(55)
        ]
        self.win_banner: Optional[WinBannerAnimation] = None
        self.show_lost_overlay = False

        # Pulse / Animation Timer
        self.pulse_timer = 0

        # Auto-play
        self.is_autoplay = False
        self.autoplay_speed_ms = 450

        # Build UI Components
        self._setup_styles()
        self._build_layout()
        self._update_telemetry()

        # Canvas Dimensions & Grid Geometry
        self.board_margin = 26
        self.cell_size = 64
        self.cell_gap = 6

        # Mouse & Touch Bindings
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        # Start 60 FPS Animation Loop
        self._animation_loop()

    # --------------------------------------------------------------------------
    # AGENT INITIALIZATION
    # --------------------------------------------------------------------------
    def _init_agents(self):
        """Instantiates all baseline and search agents without modifying backend."""
        self.agents = {
            "Expectimax (Depth 2)": ExpectimaxAgent(
                depth=2,
                chance_samples_k=self.config.chance_samples_k,
                beam_width_n=self.config.beam_width_n,
                seed=self.seed + 1000,
                num_colors=self.config.num_colors,
                points_per_candy=self.config.points_per_candy,
            ),
            "Expectimax (Depth 3)": ExpectimaxAgent(
                depth=3,
                chance_samples_k=self.config.chance_samples_k,
                beam_width_n=self.config.beam_width_n,
                seed=self.seed + 2000,
                num_colors=self.config.num_colors,
                points_per_candy=self.config.points_per_candy,
            ),
            "Greedy Immediate Score": GreedyAgent(
                seed=self.seed + 3000,
                points_per_candy=self.config.points_per_candy,
            ),
            "Greedy + Heuristic (1-Step)": GreedyHeuristicAgent(
                seed=self.seed + 4000,
                k_samples=self.config.chance_samples_k,
                num_colors=self.config.num_colors,
                points_per_candy=self.config.points_per_candy,
            ),
            "Monte Carlo Rollouts": MonteCarloRolloutAgent(
                num_rollouts=self.config.mc_rollouts,
                seed=self.seed + 5000,
                num_colors=self.config.num_colors,
                points_per_candy=self.config.points_per_candy,
            ),
            "Random Legal Move": RandomAgent(seed=self.seed + 6000),
        }

    # --------------------------------------------------------------------------
    # STYLES & LAYOUT (BUILT WITH CLEAN THEME RE-APPLICATION SUPPORT)
    # --------------------------------------------------------------------------
    def _setup_styles(self):
        self.root.configure(bg=self.theme["bg_root"])
        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.style.configure(
            "TCombobox",
            fieldbackground=self.theme["bg_panel"],
            background=self.theme["bg_card"],
            foreground=self.theme["text_primary"],
            darkcolor=self.theme["border_card"],
            lightcolor=self.theme["border_card"],
            arrowcolor=self.theme["accent_primary"],
            bordercolor=self.theme["border_card"],
        )
        self.style.map(
            "TCombobox",
            fieldbackground=[("readonly", self.theme["bg_panel"])],
            foreground=[("readonly", self.theme["text_primary"])],
            selectbackground=[("readonly", self.theme["bg_panel"])],
            selectforeground=[("readonly", self.theme["text_primary"])],
        )

    def _build_layout(self):
        self.main_container = tk.Frame(self.root, bg=self.theme["bg_root"])
        self.main_container.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)

        self._build_left_arena()
        self._build_right_dashboard()

    def _rebuild_ui_for_theme(self):
        """Cleanly rebuilds widget colors when switching between P10 Dark and Light themes."""
        log_backup = self.log_text.get("1.0", tk.END)
        status_backup = self.status_text.cget("text")
        insight_backup = self.lbl_ai_insight.cget("text")

        self.main_container.destroy()
        self._setup_styles()
        self._build_layout()

        # Rebind canvas events
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        # Restore dynamic text states
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.insert(tk.END, log_backup.strip() + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

        self.lbl_ai_insight.config(text=insight_backup)
        self._update_status(status_backup)
        self._update_score_ui()
        self._update_telemetry()

    def _build_left_arena(self):
        """Builds the planetary board, P10 report-styled header, and action footer."""
        self.left_frame = tk.Frame(self.main_container, bg=self.theme["bg_root"])
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        # Top Bar inspired by Page 1 Cover of Technical Report (P10)
        self.header_frame = tk.Frame(
            self.left_frame,
            bg=self.theme["bg_panel"],
            highlightbackground=self.theme["border_card"],
            highlightthickness=1,
        )
        self.header_frame.pack(fill=tk.X, pady=(0, 8))

        # Crimson Red Top Accent Bar (from Page 1 & Interior Running Header)
        self.red_top_bar = tk.Frame(self.header_frame, bg=self.theme["accent_red_bar"], height=4)
        self.red_top_bar.pack(fill=tk.X, side=tk.TOP)

        self.header_inner = tk.Frame(self.header_frame, bg=self.theme["bg_panel"])
        self.header_inner.pack(fill=tk.BOTH, expand=True, padx=14, pady=8)

        # Left Title Stack (Matching Cover Page Typography)
        title_stack = tk.Frame(self.header_inner, bg=self.theme["bg_panel"])
        title_stack.pack(side=tk.LEFT)

        title_row = tk.Frame(title_stack, bg=self.theme["bg_panel"])
        title_row.pack(anchor="w")
        # Short crimson bar accent from Page 1
        tk.Frame(title_row, bg=self.theme["accent_primary"], width=22, height=4).pack(side=tk.LEFT, padx=(0, 10))
        self.logo_label = tk.Label(
            title_row,
            text="CANDY CRUSH AI",
            font=("Segoe UI Black", 16, "bold"),
            fg=self.theme["text_primary"],
            bg=self.theme["bg_panel"],
        )
        self.logo_label.pack(side=tk.LEFT)

        self.subtitle_label = tk.Label(
            title_row,
            text="PLANETARY LOOK-AHEAD ENGINE  ·  P10",
            font=("Segoe UI", 9, "bold"),
            fg=self.theme["accent_primary"],
            bg=self.theme["bg_panel"],
        )
        self.subtitle_label.pack(side=tk.LEFT, padx=(10, 0), pady=(2, 0))

        # Pulsing Status LED & Label
        self.status_container = tk.Frame(
            self.header_inner,
            bg=self.theme["bg_root"] if not self.theme["is_light"] else "#F3F4F6",
            highlightbackground=self.theme["border_card"],
            highlightthickness=1,
            padx=10,
            pady=4,
        )
        self.status_container.pack(side=tk.RIGHT)

        led_bg = self.status_container.cget("bg")
        self.led_canvas = tk.Canvas(self.status_container, width=14, height=14, bg=led_bg, highlightthickness=0)
        self.led_canvas.pack(side=tk.LEFT, padx=(0, 6))

        self.status_text = tk.Label(
            self.status_container,
            text="READY FOR MOVE",
            font=("Segoe UI", 9, "bold"),
            fg=self.theme["accent_primary"],
            bg=led_bg,
        )
        self.status_text.pack(side=tk.LEFT)

        # Main Cosmic Game Canvas
        self.canvas_frame = tk.Frame(
            self.left_frame,
            bg=self.theme["bg_panel"],
            highlightbackground=self.theme["border_card"],
            highlightthickness=1,
        )
        self.canvas_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(
            self.canvas_frame,
            bg=self.theme["bg_grid"],
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # Footer Quick Controls
        self.footer_frame = tk.Frame(
            self.left_frame,
            bg=self.theme["bg_panel"],
            highlightbackground=self.theme["border_card"],
            highlightthickness=1,
        )
        self.footer_frame.pack(fill=tk.X, pady=(8, 0))

        btn_bg = "#2A2A31" if not self.theme["is_light"] else "#EAECEF"
        self.btn_undo = self._create_blink_button(
            self.footer_frame, "↩ UNDO MOVE", btn_bg, self.theme["text_primary"], self.on_undo
        )
        self.btn_undo.pack(side=tk.LEFT, padx=6, pady=6)

        self.btn_reshuffle = self._create_blink_button(
            self.footer_frame, "🔀 RESHUFFLE", btn_bg, self.theme["text_primary"], self.on_reshuffle
        )
        self.btn_reshuffle.pack(side=tk.LEFT, padx=6, pady=6)

        self.btn_clear_hint = self._create_blink_button(
            self.footer_frame, "✕ CLEAR HINT", btn_bg, self.theme["text_secondary"], self.on_clear_hint
        )
        self.btn_clear_hint.pack(side=tk.LEFT, padx=6, pady=6)

        audio_txt = "🔊 AUDIO: ON" if self.sound.enabled else "🔇 AUDIO: OFF"
        self.sound_btn = self._create_blink_button(
            self.footer_frame, audio_txt, btn_bg, self.theme["accent_primary"], self.toggle_sound
        )
        self.sound_btn.pack(side=tk.RIGHT, padx=6, pady=6)

    def _build_right_dashboard(self):
        """Builds the score progress card, control action buttons, AI settings, and telemetry."""
        self.right_frame = tk.Frame(self.main_container, bg=self.theme["bg_root"], width=460)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)
        self.right_frame.pack_propagate(False)

        self._build_score_card()
        self._build_action_buttons_card()
        self._build_ai_card()
        self._build_log_card()

    def _build_score_card(self):
        card = tk.Frame(
            self.right_frame,
            bg=self.theme["bg_card"],
            highlightbackground=self.theme["border_card"],
            highlightthickness=1,
        )
        card.pack(fill=tk.X, pady=(0, 8))

        # Subtle top crimson stripe matching report table header
        tk.Frame(card, bg=self.theme["accent_primary"], height=3).pack(fill=tk.X)

        top_row = tk.Frame(card, bg=self.theme["bg_card"])
        top_row.pack(fill=tk.X, padx=14, pady=(10, 2))

        score_box = tk.Frame(top_row, bg=self.theme["bg_card"])
        score_box.pack(side=tk.LEFT)
        tk.Label(
            score_box, text="CURRENT SCORE", font=("Segoe UI", 8, "bold"),
            fg=self.theme["text_dim"], bg=self.theme["bg_card"]
        ).pack(anchor="w")
        self.lbl_score = tk.Label(
            score_box, text=f"{int(self.displayed_score)}", font=("Segoe UI Black", 22, "bold"),
            fg=self.theme["text_primary"], bg=self.theme["bg_card"]
        )
        self.lbl_score.pack(anchor="w")

        moves_box = tk.Frame(top_row, bg=self.theme["bg_card"])
        moves_box.pack(side=tk.RIGHT)
        tk.Label(
            moves_box, text="MOVES REMAINING", font=("Segoe UI", 8, "bold"),
            fg=self.theme["text_dim"], bg=self.theme["bg_card"]
        ).pack(anchor="e")
        self.lbl_moves = tk.Label(
            moves_box, text=f"{self.state.moves_remaining}", font=("Segoe UI Black", 22, "bold"),
            fg=self.theme["accent_primary"], bg=self.theme["bg_card"]
        )
        self.lbl_moves.pack(anchor="e")

        # Star Rating & Target Progress Bar
        prog_row = tk.Frame(card, bg=self.theme["bg_card"])
        prog_row.pack(fill=tk.X, padx=14, pady=(4, 10))

        star_header = tk.Frame(prog_row, bg=self.theme["bg_card"])
        star_header.pack(fill=tk.X)
        self.lbl_target = tk.Label(
            star_header, text=f"TARGET: {self.target_score} PTS",
            font=("Segoe UI", 8, "bold"), fg=self.theme["text_secondary"], bg=self.theme["bg_card"]
        )
        self.lbl_target.pack(side=tk.LEFT)
        self.lbl_stars = tk.Label(
            star_header, text="☆☆☆", font=("Segoe UI", 13),
            fg=self.theme["gold"], bg=self.theme["bg_card"]
        )
        self.lbl_stars.pack(side=tk.RIGHT)

        trough_col = "#121216" if not self.theme["is_light"] else "#E5E7EB"
        self.progress_canvas = tk.Canvas(prog_row, height=12, bg=trough_col, highlightthickness=0)
        self.progress_canvas.pack(fill=tk.X, pady=(4, 0))

    def _build_action_buttons_card(self):
        """Action Buttons with crimson/white blinking light feedback."""
        card = tk.Frame(
            self.right_frame,
            bg=self.theme["bg_card"],
            highlightbackground=self.theme["border_card"],
            highlightthickness=1,
        )
        card.pack(fill=tk.X, pady=(0, 8))

        header = tk.Frame(card, bg=self.theme["bg_card"])
        header.pack(fill=tk.X, padx=14, pady=(8, 4))
        tk.Label(
            header, text="GAME & AI ACTIONS", font=("Segoe UI", 9, "bold"),
            fg=self.theme["accent_primary"], bg=self.theme["bg_card"]
        ).pack(side=tk.LEFT)

        grid_btn = tk.Frame(card, bg=self.theme["bg_card"])
        grid_btn.pack(fill=tk.X, padx=14, pady=(0, 10))

        sec_btn_bg = "#2A2A31" if not self.theme["is_light"] else "#EAECEF"

        # Row 1: AI Step & AI Hint
        r1 = tk.Frame(grid_btn, bg=self.theme["bg_card"])
        r1.pack(fill=tk.X, pady=3)
        self.btn_ai_step = self._create_blink_button(
            r1, "⚡ AI STEP", self.theme["accent_red_dark"], "#FFFFFF", self.on_ai_step
        )
        self.btn_ai_step.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_ai_hint = self._create_blink_button(
            r1, "💡 AI HINT", sec_btn_bg, self.theme["accent_primary"], self.on_ai_hint
        )
        self.btn_ai_hint.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # Row 2: Auto-Play & Restart
        r2 = tk.Frame(grid_btn, bg=self.theme["bg_card"])
        r2.pack(fill=tk.X, pady=3)
        ap_text = "⏸ PAUSE" if self.is_autoplay else "▶ AUTO-PLAY"
        ap_bg = self.theme["accent_primary"] if self.is_autoplay else sec_btn_bg
        ap_fg = "#FFFFFF" if self.is_autoplay else self.theme["gold"]
        self.btn_autoplay = self._create_blink_button(
            r2, ap_text, ap_bg, ap_fg, self.toggle_autoplay
        )
        self.btn_autoplay.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_restart = self._create_blink_button(
            r2, "🔄 RESTART", sec_btn_bg, self.theme["text_primary"], self.on_restart
        )
        self.btn_restart.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # Row 3: Speed Slider & Theme Switcher
        r3 = tk.Frame(grid_btn, bg=self.theme["bg_card"])
        r3.pack(fill=tk.X, pady=(6, 0))

        tk.Label(
            r3, text="AI SPEED:", font=("Segoe UI", 8, "bold"),
            fg=self.theme["text_dim"], bg=self.theme["bg_card"]
        ).pack(side=tk.LEFT)
        self.speed_slider = tk.Scale(
            r3,
            from_=100,
            to=1200,
            orient=tk.HORIZONTAL,
            showvalue=False,
            bg=self.theme["bg_card"],
            fg=self.theme["accent_primary"],
            troughcolor="#121216" if not self.theme["is_light"] else "#E5E7EB",
            highlightthickness=0,
            command=self._on_speed_changed,
        )
        self.speed_slider.set(self.autoplay_speed_ms)
        self.speed_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        self.btn_theme = self._create_blink_button(
            r3, "🎨 DOC THEME", sec_btn_bg, self.theme["text_secondary"], self.on_switch_theme
        )
        self.btn_theme.pack(side=tk.RIGHT)

    def _build_ai_card(self):
        """Displays AI Agent Selector and Live Heuristic Telemetry."""
        card = tk.Frame(
            self.right_frame,
            bg=self.theme["bg_card"],
            highlightbackground=self.theme["border_card"],
            highlightthickness=1,
        )
        card.pack(fill=tk.X, pady=(0, 8))

        inner = tk.Frame(card, bg=self.theme["bg_card"])
        inner.pack(fill=tk.X, padx=14, pady=10)

        hdr = tk.Frame(inner, bg=self.theme["bg_card"])
        hdr.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            hdr, text="ACTIVE AI AGENT", font=("Segoe UI", 8, "bold"),
            fg=self.theme["text_dim"], bg=self.theme["bg_card"]
        ).pack(side=tk.LEFT)

        self.agent_combo = ttk.Combobox(
            inner,
            values=list(self.agents.keys()),
            state="readonly",
            font=("Segoe UI", 9),
        )
        self.agent_combo.set(self.current_agent_key)
        self.agent_combo.pack(fill=tk.X, pady=(0, 8))
        self.agent_combo.bind("<<ComboboxSelected>>", self._on_agent_changed)

        # Telemetry Grid styled like P10 Report Tables
        telem_bg = "#141418" if not self.theme["is_light"] else "#F7F8FA"
        telem_grid = tk.Frame(
            inner, bg=telem_bg, padx=10, pady=8,
            highlightbackground=self.theme["border_card"], highlightthickness=1
        )
        telem_grid.pack(fill=tk.X)

        t_row1 = tk.Frame(telem_grid, bg=telem_bg)
        t_row1.pack(fill=tk.X, pady=2)
        tk.Label(t_row1, text="Mobility m(s):", font=("Segoe UI", 8), fg=self.theme["text_secondary"], bg=telem_bg).pack(side=tk.LEFT)
        self.lbl_telem_mob = tk.Label(t_row1, text="--", font=("Segoe UI", 8, "bold"), fg=self.theme["text_primary"], bg=telem_bg)
        self.lbl_telem_mob.pack(side=tk.RIGHT)

        t_row2 = tk.Frame(telem_grid, bg=telem_bg)
        t_row2.pack(fill=tk.X, pady=2)
        tk.Label(t_row2, text="Potential Matches p(s):", font=("Segoe UI", 8), fg=self.theme["text_secondary"], bg=telem_bg).pack(side=tk.LEFT)
        self.lbl_telem_pot = tk.Label(t_row2, text="--", font=("Segoe UI", 8, "bold"), fg=self.theme["text_primary"], bg=telem_bg)
        self.lbl_telem_pot.pack(side=tk.RIGHT)

        t_row3 = tk.Frame(telem_grid, bg=telem_bg)
        t_row3.pack(fill=tk.X, pady=2)
        tk.Label(t_row3, text="Heuristic Eval H(s):", font=("Segoe UI", 8), fg=self.theme["text_secondary"], bg=telem_bg).pack(side=tk.LEFT)
        self.lbl_telem_h = tk.Label(t_row3, text="--", font=("Segoe UI", 8, "bold"), fg=self.theme["accent_primary"], bg=telem_bg)
        self.lbl_telem_h.pack(side=tk.RIGHT)

        self.lbl_ai_insight = tk.Label(
            inner,
            text="AI insight: Ready to calculate optimal planetary alignment.",
            font=("Segoe UI", 8, "italic"),
            fg=self.theme["text_dim"],
            bg=self.theme["bg_card"],
            wraplength=410,
            justify=tk.LEFT,
        )
        self.lbl_ai_insight.pack(fill=tk.X, pady=(6, 0))

    def _build_log_card(self):
        """Displays scrolling feed of moves, cascades, and quick FX preview buttons."""
        card = tk.Frame(
            self.right_frame,
            bg=self.theme["bg_card"],
            highlightbackground=self.theme["border_card"],
            highlightthickness=1,
        )
        card.pack(fill=tk.BOTH, expand=True)

        hdr = tk.Frame(card, bg=self.theme["bg_card"])
        hdr.pack(fill=tk.X, padx=14, pady=(8, 4))
        tk.Label(
            hdr, text="MOVE FEED & CASCADES", font=("Segoe UI", 8, "bold"),
            fg=self.theme["text_dim"], bg=self.theme["bg_card"]
        ).pack(side=tk.LEFT)

        viva_box = tk.Frame(hdr, bg=self.theme["bg_card"])
        viva_box.pack(side=tk.RIGHT)

        fx_bg = "#2A2A31" if not self.theme["is_light"] else "#EAECEF"
        btn_test_win = tk.Button(
            viva_box, text="★ WIN FX", font=("Segoe UI", 7, "bold"),
            bg=fx_bg, fg=self.theme["gold"], bd=0, padx=5, pady=2, cursor="hand2",
            command=self._trigger_win,
        )
        btn_test_win.pack(side=tk.LEFT, padx=2)

        btn_test_lose = tk.Button(
            viva_box, text="💀 LOSE FX", font=("Segoe UI", 7, "bold"),
            bg=fx_bg, fg=self.theme["accent_red"], bd=0, padx=5, pady=2, cursor="hand2",
            command=self._trigger_lose,
        )
        btn_test_lose.pack(side=tk.LEFT, padx=2)

        log_bg = "#141418" if not self.theme["is_light"] else "#F7F8FA"
        self.log_text = tk.Text(
            card,
            bg=log_bg,
            fg=self.theme["text_secondary"],
            font=("Consolas", 8),
            height=5,
            bd=0,
            highlightthickness=1,
            highlightbackground=self.theme["border_card"],
            padx=8,
            pady=6,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 10))
        self.log_text.insert(tk.END, "Cosmic board initialized. Align 3+ planets or click AI Step!\n")
        self.log_text.config(state=tk.DISABLED)

    # --------------------------------------------------------------------------
    # BUTTON BLINKING LIGHT FEEDBACK IMPLEMENTATION
    # --------------------------------------------------------------------------
    def _create_blink_button(self, parent, text: str, bg_color: str, fg_color: str, command) -> tk.Button:
        """Wraps button clicks with rapid crimson-and-white blinking light feedback."""
        btn = tk.Button(
            parent,
            text=text,
            bg=bg_color,
            fg=fg_color,
            font=("Segoe UI", 9, "bold"),
            activebackground=self.theme["accent_primary"],
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            padx=10,
            pady=6,
        )

        def _on_click():
            self.sound.play_click()
            self._blink_button(btn, bg_color, fg_color, command)

        btn.config(command=_on_click)

        def _enter(e):
            if btn["state"] != tk.DISABLED:
                btn.config(highlightbackground=self.theme["accent_primary"], highlightthickness=1)

        def _leave(e):
            btn.config(highlightthickness=0)

        btn.bind("<Enter>", _enter)
        btn.bind("<Leave>", _leave)
        return btn

    def _blink_button(self, btn: tk.Button, orig_bg: str, orig_fg: str, callback):
        """Flashes button in bright white and report crimson 3 times before running callback."""
        flashes = [
            ("#FFFFFF", "#111113", 35),
            (orig_bg, orig_fg, 35),
            (self.theme["accent_primary"], "#FFFFFF", 35),
            (orig_bg, orig_fg, 35),
        ]

        def _step(idx):
            if idx < len(flashes):
                bg, fg, delay = flashes[idx]
                try:
                    btn.config(bg=bg, fg=fg)
                except Exception:
                    pass
                self.root.after(delay, lambda: _step(idx + 1))
            else:
                try:
                    btn.config(bg=orig_bg, fg=orig_fg)
                except Exception:
                    pass
                if callback:
                    callback()

        _step(0)

    # --------------------------------------------------------------------------
    # CANVAS INTERACTION: TOUCH & HOVER COLOR CHANGE & SWIPE GESTURES
    # --------------------------------------------------------------------------
    def _get_grid_geometry(self, cw: int, ch: int) -> Tuple[int, int]:
        grid_w = self.config.cols * (self.cell_size + self.cell_gap) - self.cell_gap
        grid_h = self.config.rows * (self.cell_size + self.cell_gap) - self.cell_gap
        return (cw - grid_w) // 2, (ch - grid_h) // 2

    def _get_cell_at_coords(self, x: int, y: int) -> Optional[Tuple[int, int]]:
        cw = self.canvas.winfo_width() or 560
        ch = self.canvas.winfo_height() or 560
        offset_x, offset_y = self._get_grid_geometry(cw, ch)

        r = (y - offset_y) // (self.cell_size + self.cell_gap)
        c = (x - offset_x) // (self.cell_size + self.cell_gap)
        if 0 <= r < self.config.rows and 0 <= c < self.config.cols:
            return (int(r), int(c))
        return None

    def _on_canvas_motion(self, event):
        if self.anim_state != "IDLE":
            return
        cell = self._get_cell_at_coords(event.x, event.y)
        if cell != self.hovered_cell:
            self.hovered_cell = cell

    def _on_canvas_leave(self, event):
        self.hovered_cell = None

    def _on_canvas_press(self, event):
        if self.win_banner and self.win_banner.state == "settled":
            self.win_banner.dismiss()
            return

        if self.anim_state != "IDLE" or self.state.is_terminal:
            return

        cell = self._get_cell_at_coords(event.x, event.y)
        self.drag_start_coords = (event.x, event.y)
        self.drag_start_cell = cell

        if cell is not None:
            r, c = cell
            planet_name = self.theme["planets"][self.state.board[r, c] % len(self.theme["planets"])]["name"]
            if self.selected_cell is None:
                self.selected_cell = (r, c)
                self.sound.play_select()
                self._update_status(f"LOCKED {planet_name.upper()} ({r},{c}) — TAP OR SWIPE ADJACENT")
            else:
                r1, c1 = self.selected_cell
                r2, c2 = r, c
                move = Move(r1, c1, r2, c2)
                if (r1, c1) == (r2, c2):
                    self.selected_cell = None
                    self._update_status("READY FOR MOVE")
                elif move.is_adjacent():
                    self.selected_cell = None
                    self._initiate_player_swap(move)
                else:
                    self.selected_cell = (r, c)
                    self.sound.play_select()
                    self._update_status(f"LOCKED {planet_name.upper()} ({r},{c}) — TAP OR SWIPE ADJACENT")

    def _on_canvas_drag(self, event):
        if self.anim_state != "IDLE" or self.drag_start_coords is None or self.drag_start_cell is None:
            return

        sx, sy = self.drag_start_coords
        dx = event.x - sx
        dy = event.y - sy
        threshold = 26

        r1, c1 = self.drag_start_cell
        if abs(dx) > threshold or abs(dy) > threshold:
            if abs(dx) > abs(dy):
                target_cell = (r1, c1 + 1) if dx > 0 else (r1, c1 - 1)
            else:
                target_cell = (r1 + 1, c1) if dy > 0 else (r1 - 1, c1)

            r2, c2 = target_cell
            if 0 <= r2 < self.config.rows and 0 <= c2 < self.config.cols:
                move = Move(r1, c1, r2, c2)
                self.selected_cell = None
                self.drag_start_coords = None
                self.drag_start_cell = None
                self._initiate_player_swap(move)

    def _on_canvas_release(self, event):
        self.drag_start_coords = None

    # --------------------------------------------------------------------------
    # MOVE EXECUTION & CASCADE PIPELINE (STRICTLY USING BACKEND MECHANICS)
    # --------------------------------------------------------------------------
    def _initiate_player_swap(self, move: Move):
        self.sound.play_swap()
        self.swap_anim_move = move
        self.anim_step = 0
        self.anim_max_steps = 9
        self.ai_hint_move = None

        if is_legal_swap(self.state.board, move):
            self.history.append((self.state.board.copy(), self.state.moves_remaining, self.state.score))
            self.anim_state = "SWAPPING"
        else:
            self.sound.play_illegal()
            self.anim_state = "REVERTING"
            self._update_status("INVALID ORBIT SWAP — REVERTING", is_alert=True)

    def _execute_board_swap(self, move: Move):
        self.state.board[move.r1, move.c1], self.state.board[move.r2, move.c2] = (
            self.state.board[move.r2, move.c2],
            self.state.board[move.r1, move.c1],
        )

    def _start_cascade_resolution(self):
        self.current_cascade_wave = 1
        self.turn_score_acc = 0
        self._check_and_process_matches()

    def _check_and_process_matches(self):
        cleared_mask = detect_matches(self.state.board)
        num_cleared = int(np.sum(cleared_mask))

        if num_cleared > 0:
            self.anim_cleared_mask = cleared_mask
            wave_score = self.config.points_per_candy * num_cleared * self.current_cascade_wave
            self.turn_score_acc += wave_score
            self.state.score += wave_score

            self.sound.play_match(self.current_cascade_wave)
            self._spawn_match_particles(cleared_mask)

            center_x, center_y = self._get_mask_centroid(cleared_mask)
            self.shockwaves.append(ShockwaveRing(center_x, center_y, self.theme["accent_glow"], max_radius=110.0))

            if self.current_cascade_wave == 1:
                badge_text = f"+{wave_score}"
                badge_col = self.theme["text_primary"]
            elif self.current_cascade_wave == 2:
                badge_text = f"SOLAR FLARE! x2 +{wave_score}"
                badge_col = self.theme["gold"]
            elif self.current_cascade_wave == 3:
                badge_text = f"NOVA CASCADE! x3 +{wave_score}"
                badge_col = self.theme["accent_glow"]
            else:
                badge_text = f"SUPERNOVA! x{self.current_cascade_wave} +{wave_score}"
                badge_col = self.theme["gold"]

            self.floating_texts.append(FloatingText(center_x, center_y, badge_text, badge_col, size=16))

            self.anim_state = "FLASHING"
            self.anim_step = 0
            self.anim_max_steps = 8
        else:
            self._finish_turn()

    def _compute_gravity_fall_map(self, old_board: np.ndarray, cleared_mask: np.ndarray) -> np.ndarray:
        """
        Computes the exact starting row index for every cell on the post-gravity board
        so survivors slide down smoothly from their old row and newly refilled planets
        drop smoothly from above the top of the grid.
        """
        rows, cols = old_board.shape
        start_rows = np.zeros((rows, cols), dtype=float)
        for c in range(cols):
            survivor_rows = [r for r in range(rows) if not cleared_mask[r, c]]
            num_empty = rows - len(survivor_rows)
            for new_r in range(num_empty):
                # Enter smoothly from above row 0
                start_rows[new_r, c] = float(new_r - num_empty - 0.6)
            for idx, old_r in enumerate(survivor_rows):
                start_rows[num_empty + idx, c] = float(old_r)
        return start_rows

    def _finish_turn(self):
        self.state.moves_remaining -= 1
        self.anim_state = "IDLE"
        self._log_move(self.current_cascade_wave - 1, self.turn_score_acc)

        if not self.state.is_terminal and len(get_legal_moves(self.state.board)) == 0:
            self._log(">> No legal alignments remaining! Reshuffling galaxy...")
            self.state.board = reshuffle_board(self.state.board, self.config.num_colors, self.rng_refill)
            self.sound.play_swap()

        self._update_telemetry()
        self._update_score_ui()

        if self.state.score >= self.target_score and not self.win_banner:
            self._trigger_win()
        elif self.state.is_terminal:
            if self.state.score >= self.target_score:
                self._trigger_win()
            else:
                self._trigger_lose()
        else:
            self._update_status("READY FOR MOVE")
            if self.is_autoplay and not self.state.is_terminal:
                self.root.after(self.autoplay_speed_ms, self._autoplay_tick)

    # --------------------------------------------------------------------------
    # WIN & LOSE CELEBRATIONS
    # --------------------------------------------------------------------------
    def _trigger_win(self):
        self.sound.play_win()
        stars = 1
        if self.state.score >= self.star_thresholds[2]:
            stars = 3
        elif self.state.score >= self.star_thresholds[1]:
            stars = 2

        cw = self.canvas.winfo_width() or 560
        ch = self.canvas.winfo_height() or 560
        self.win_banner = WinBannerAnimation(cw, ch, self.state.score, self.target_score, stars)
        self._update_status("★ SYSTEM ALIGNED — YOU WIN! ★", is_win=True)
        self._log("★ VICTORY! Target score achieved!")

    def _trigger_lose(self):
        self.sound.play_lose()
        self.show_lost_overlay = True
        self._update_status("OUT OF MOVES — YOU LOST!", is_alert=True)
        self._log(f"Game Over! Final score: {self.state.score} / Target: {self.target_score}.")

    # --------------------------------------------------------------------------
    # AI INTEGRATION (HINT, STEP, AUTOPLAY)
    # --------------------------------------------------------------------------
    def on_ai_hint(self):
        if self.anim_state != "IDLE" or self.state.is_terminal:
            return

        agent = self.agents[self.current_agent_key]
        self._update_status(f"AI COMPUTING ({agent.name})...")
        self.root.update_idletasks()

        move, meta = agent.select_move(self.state)
        if move is not None:
            self.ai_hint_move = move
            self.ai_hint_meta = meta
            exp = meta.get("explanation", "Optimal look-ahead planetary swap")
            self.lbl_ai_insight.config(
                text=f"AI Suggestion: Swap ({move.r1},{move.c1}) ↔ ({move.r2},{move.c2}) | {exp}"
            )
            self._update_status(f"HINT: SWAP ({move.r1},{move.c1}) ↔ ({move.r2},{move.c2})")
            self.sound.play_select()
        else:
            self._update_status("NO LEGAL MOVES FOR AI")

    def on_ai_step(self):
        if self.anim_state != "IDLE" or self.state.is_terminal:
            return

        agent = self.agents[self.current_agent_key]
        self._update_status(f"{agent.name.upper()} SEARCHING...")
        self.root.update_idletasks()

        move, meta = agent.select_move(self.state)
        if move is not None:
            self._initiate_player_swap(move)
            exp = meta.get("explanation", "")
            if exp:
                self.lbl_ai_insight.config(text=f"{agent.name}: {exp}")
        else:
            self._update_status("NO LEGAL MOVES AVAILABLE")

    def toggle_autoplay(self):
        self.is_autoplay = not self.is_autoplay
        sec_btn_bg = "#2A2A31" if not self.theme["is_light"] else "#EAECEF"
        if self.is_autoplay:
            self.btn_autoplay.config(text="⏸ PAUSE", bg=self.theme["accent_primary"], fg="#FFFFFF")
            self._update_status("AUTO-PLAY RUNNING")
            self._autoplay_tick()
        else:
            self.btn_autoplay.config(text="▶ AUTO-PLAY", bg=sec_btn_bg, fg=self.theme["gold"])
            self._update_status("AUTO-PLAY PAUSED")

    def _autoplay_tick(self):
        if not self.is_autoplay or self.state.is_terminal or self.anim_state != "IDLE":
            return
        self.on_ai_step()

    def _on_speed_changed(self, val):
        self.autoplay_speed_ms = int(val)

    def _on_agent_changed(self, event):
        self.current_agent_key = self.agent_combo.get()
        self._update_status(f"AGENT SET TO {self.current_agent_key.upper()}")

    # --------------------------------------------------------------------------
    # GAME CONTROL: RESTART, UNDO, RESHUFFLE, THEME
    # --------------------------------------------------------------------------
    def on_restart(self):
        self.seed = random.randint(100, 99999)
        self.rng_board = np.random.default_rng(self.seed)
        self.rng_refill = np.random.default_rng(self.seed + 500000)

        initial_board = create_board(self.config.rows, self.config.cols, self.config.num_colors, self.rng_board)
        self.state = GameState(board=initial_board, moves_remaining=self.config.max_moves, score=0)
        self.displayed_score = 0.0
        self.history.clear()

        self.selected_cell = None
        self.hovered_cell = None
        self.ai_hint_move = None
        self.win_banner = None
        self.show_lost_overlay = False
        self.fall_start_rows = None
        self.anim_state = "IDLE"

        self._init_agents()
        self._update_score_ui()
        self._update_telemetry()
        self._update_status("NEW GALAXY GENERATED — READY")
        self._log(f"Game restarted with Seed #{self.seed}.")

    def on_undo(self):
        if not self.history or self.anim_state != "IDLE":
            return
        prev_board, prev_moves, prev_score = self.history.pop()
        self.state.board = prev_board.copy()
        self.state.moves_remaining = prev_moves
        self.state.score = prev_score
        self.displayed_score = float(prev_score)

        self.win_banner = None
        self.show_lost_overlay = False
        self.selected_cell = None
        self.ai_hint_move = None

        self._update_score_ui()
        self._update_telemetry()
        self._update_status("MOVE UNDONE")
        self.sound.play_swap()
        self._log("Move undone.")

    def on_reshuffle(self):
        if self.anim_state != "IDLE":
            return
        self.state.board = reshuffle_board(self.state.board, self.config.num_colors, self.rng_refill)
        self.sound.play_swap()
        self._update_telemetry()
        self._update_status("PLANETS RESHUFFLED")
        self._log("Board reshuffled.")

    def on_clear_hint(self):
        self.ai_hint_move = None
        self._update_status("HINT CLEARED")

    def toggle_sound(self):
        self.sound.enabled = not self.sound.enabled
        state_str = "ON" if self.sound.enabled else "OFF"
        icon = "🔊" if self.sound.enabled else "🔇"
        self.sound_btn.config(text=f"{icon} AUDIO: {state_str}")

    def on_switch_theme(self):
        theme_names = list(THEMES.keys())
        idx = (theme_names.index(self.current_theme_name) + 1) % len(theme_names)
        self.current_theme_name = theme_names[idx]
        self.theme = THEMES[self.current_theme_name]
        self._rebuild_ui_for_theme()
        self._update_status(f"THEME: {self.current_theme_name.upper()}")

    # --------------------------------------------------------------------------
    # PARTICLES & HELPERS
    # --------------------------------------------------------------------------
    def _spawn_match_particles(self, mask: np.ndarray):
        rows, cols = mask.shape
        cw = self.canvas.winfo_width() or 560
        ch = self.canvas.winfo_height() or 560
        offset_x, offset_y = self._get_grid_geometry(cw, ch)

        for r in range(rows):
            for c in range(cols):
                if mask[r, c]:
                    val = self.state.board[r, c]
                    p_def = self.theme["planets"][val % len(self.theme["planets"])]
                    col = p_def["primary"]
                    glow = p_def["highlight"]

                    px = offset_x + c * (self.cell_size + self.cell_gap) + self.cell_size / 2
                    py = offset_y + r * (self.cell_size + self.cell_gap) + self.cell_size / 2

                    for i in range(14):
                        self.particles.append(Particle(px, py, col, glow, is_star=(i % 3 == 0)))

    def _get_mask_centroid(self, mask: np.ndarray) -> Tuple[float, float]:
        pts = np.argwhere(mask)
        cw = self.canvas.winfo_width() or 560
        ch = self.canvas.winfo_height() or 560
        offset_x, offset_y = self._get_grid_geometry(cw, ch)

        if len(pts) == 0:
            return (cw / 2, ch / 2)
        avg_r = float(np.mean(pts[:, 0]))
        avg_c = float(np.mean(pts[:, 1]))
        cx = offset_x + avg_c * (self.cell_size + self.cell_gap) + self.cell_size / 2
        cy = offset_y + avg_r * (self.cell_size + self.cell_gap) + self.cell_size / 2
        return (cx, cy)

    # --------------------------------------------------------------------------
    # 60 FPS MAIN ANIMATION LOOP
    # --------------------------------------------------------------------------
    def _animation_loop(self):
        self._update_animation_state()
        self._draw_board()
        self._update_led_pulse()
        self.root.after(16, self._animation_loop)

    def _update_animation_state(self):
        # Smooth score roll-up animation
        if abs(self.displayed_score - self.state.score) > 0.5:
            self.displayed_score += (self.state.score - self.displayed_score) * 0.22
            if abs(self.state.score - self.displayed_score) <= 0.8:
                self.displayed_score = float(self.state.score)
            self._update_score_ui()

        if self.anim_state == "SWAPPING":
            self.anim_step += 1
            if self.anim_step >= self.anim_max_steps:
                self._execute_board_swap(self.swap_anim_move)
                self.swap_anim_move = None
                self._start_cascade_resolution()

        elif self.anim_state == "REVERTING":
            self.anim_step += 1
            if self.anim_step >= self.anim_max_steps:
                self.swap_anim_move = None
                self.anim_state = "IDLE"
                self._update_status("READY FOR MOVE")

        elif self.anim_state == "FLASHING":
            self.anim_step += 1
            if self.anim_step >= self.anim_max_steps:
                # Compute exact fall origins before mutating board via backend
                self.fall_start_rows = self._compute_gravity_fall_map(self.state.board, self.anim_cleared_mask)
                self.state.board = apply_gravity_and_refill(
                    self.state.board, self.anim_cleared_mask, self.config.num_colors, self.rng_refill
                )
                self.anim_cleared_mask = None
                self.anim_state = "GRAVITY_DROP"
                self.anim_step = 0
                self.anim_max_steps = 11

        elif self.anim_state == "GRAVITY_DROP":
            self.anim_step += 1
            if self.anim_step >= self.anim_max_steps:
                self.fall_start_rows = None
                self.current_cascade_wave += 1
                self._check_and_process_matches()

        # Update Particles, Shockwaves & Floating Text
        self.particles = [p for p in self.particles if p.update()]
        self.shockwaves = [s for s in self.shockwaves if s.update()]
        self.floating_texts = [ft for ft in self.floating_texts if ft.update()]

        if self.win_banner:
            active = self.win_banner.update()
            if not active:
                self.win_banner = None

    def _update_led_pulse(self):
        self.pulse_timer += 1
        pulse = (math.sin(self.pulse_timer * 0.12) + 1.0) * 0.5

        self.led_canvas.delete("all")
        if self.anim_state != "IDLE":
            color = self.theme["gold"]
        elif self.is_autoplay:
            color = self.theme["accent_glow"]
        else:
            color = self.theme["accent_primary"]

        r = 3.8 + pulse * 2.2
        self.led_canvas.create_oval(7 - r, 7 - r, 7 + r, 7 + r, fill=color, outline="")

    # --------------------------------------------------------------------------
    # CANVAS DRAWING ENGINE (P10 COSMIC PLANETARY RENDERER)
    # --------------------------------------------------------------------------
    def _draw_board(self):
        self.canvas.delete("all")
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()

        if cw <= 1 or ch <= 1:
            return

        # 0. Draw Twinkling Deep-Space Starfield
        for star in self.stars_bg:
            twinkle = (math.sin(self.pulse_timer * star.speed + star.phase) + 1.0) * 0.5
            r = star.base_r * (0.55 + 0.65 * twinkle)
            sx = star.nx * cw
            sy = star.ny * ch
            col = "#FFFFFF" if twinkle > 0.72 else self.theme["star_color"]
            self.canvas.create_oval(sx - r, sy - r, sx + r, sy + r, fill=col, outline="")

        # Dynamically scale cell size
        avail_w = cw - self.board_margin * 2
        avail_h = ch - self.board_margin * 2
        size_candidate = min(avail_w // self.config.cols, avail_h // self.config.rows) - self.cell_gap
        self.cell_size = max(48, min(70, size_candidate))

        grid_w = self.config.cols * (self.cell_size + self.cell_gap) - self.cell_gap
        grid_h = self.config.rows * (self.cell_size + self.cell_gap) - self.cell_gap
        offset_x = (cw - grid_w) // 2
        offset_y = (ch - grid_h) // 2

        # Draw Page-1 Signature Crimson Corner Brackets around the Board Frame
        pad = 10
        brk = 26
        fx1, fy1 = offset_x - pad, offset_y - pad
        fx2, fy2 = offset_x + grid_w + pad, offset_y + grid_h + pad
        bcol = self.theme["accent_primary"]
        # Top-left bracket
        self.canvas.create_line(fx1, fy1 + brk, fx1, fy1, fx1 + brk, fy1, fill=bcol, width=2)
        # Top-right bracket
        self.canvas.create_line(fx2 - brk, fy1, fx2, fy1, fx2, fy1 + brk, fill=bcol, width=2)
        # Bottom-left bracket
        self.canvas.create_line(fx1, fy2 - brk, fx1, fy2, fx1 + brk, fy2, fill=bcol, width=2)
        # Bottom-right bracket
        self.canvas.create_line(fx2 - brk, fy2, fx2, fy2, fx2, fy2 - brk, fill=bcol, width=2)

        # 1. Draw Grid Tiles with Touch & Hover Transitions
        for r in range(self.config.rows):
            for c in range(self.config.cols):
                x = offset_x + c * (self.cell_size + self.cell_gap)
                y = offset_y + r * (self.cell_size + self.cell_gap)

                is_selected = (self.selected_cell == (r, c))
                is_hovered = (self.hovered_cell == (r, c))

                if is_selected:
                    cell_bg = self.theme["bg_cell_select"]
                    border_col = self.theme["accent_glow"]
                    border_w = 2
                elif is_hovered:
                    cell_bg = self.theme["bg_cell_hover"]
                    border_col = self.theme["accent_primary"]
                    border_w = 1
                else:
                    cell_bg = self.theme["bg_cell"]
                    border_col = self.theme["border_grid"]
                    border_w = 1

                self._draw_rounded_rect(
                    x, y, x + self.cell_size, y + self.cell_size,
                    radius=10, fill=cell_bg, outline=border_col, width=border_w
                )

                # Pulsing selection orbital reticle
                if is_selected:
                    pulse = (math.sin(self.pulse_timer * 0.25) + 1.0) * 0.5
                    ring_expand = pulse * 3.0
                    self._draw_rounded_rect(
                        x - ring_expand, y - ring_expand,
                        x + self.cell_size + ring_expand, y + self.cell_size + ring_expand,
                        radius=12, fill="", outline=self.theme["accent_glow"], width=2
                    )

        # 2. Draw Planets (Including Swap Interpolation & Smooth Gravity Drops)
        for r in range(self.config.rows):
            for c in range(self.config.cols):
                val = self.state.board[r, c]
                cx = offset_x + c * (self.cell_size + self.cell_gap) + self.cell_size / 2
                target_cy = offset_y + r * (self.cell_size + self.cell_gap) + self.cell_size / 2
                cy = target_cy

                # Smooth ease-out bounce gravity drop interpolation
                if self.anim_state == "GRAVITY_DROP" and self.fall_start_rows is not None:
                    start_r = self.fall_start_rows[r, c]
                    if start_r < r:
                        t = min(1.0, self.anim_step / self.anim_max_steps)
                        # Smooth ease-out with slight bounce feel at landing
                        ease = 1.0 - (1.0 - t) ** 3
                        start_cy = offset_y + start_r * (self.cell_size + self.cell_gap) + self.cell_size / 2
                        cy = start_cy + (target_cy - start_cy) * ease

                # Swap / Revert animation interpolation
                if self.anim_state in ["SWAPPING", "REVERTING"] and self.swap_anim_move:
                    m = self.swap_anim_move
                    t = self.anim_step / self.anim_max_steps
                    # Smooth cubic ease
                    ease_t = 1.0 - (1.0 - t) ** 2
                    if self.anim_state == "REVERTING":
                        ease_t = math.sin(t * math.pi) * 0.45

                    if (r, c) == (m.r1, m.c1):
                        tx = offset_x + m.c2 * (self.cell_size + self.cell_gap) + self.cell_size / 2
                        ty = offset_y + m.r2 * (self.cell_size + self.cell_gap) + self.cell_size / 2
                        cx += (tx - cx) * ease_t
                        cy += (ty - cy) * ease_t
                    elif (r, c) == (m.r2, m.c2):
                        tx = offset_x + m.c1 * (self.cell_size + self.cell_gap) + self.cell_size / 2
                        ty = offset_y + m.r1 * (self.cell_size + self.cell_gap) + self.cell_size / 2
                        cx += (tx - cx) * ease_t
                        cy += (ty - cy) * ease_t

                is_flashing = (self.anim_cleared_mask is not None and self.anim_cleared_mask[r, c])
                is_active = (self.selected_cell == (r, c)) or (self.hovered_cell == (r, c))
                scale = 1.08 if self.selected_cell == (r, c) else (1.04 if self.hovered_cell == (r, c) else 1.0)
                if is_active and self.anim_state == "IDLE":
                    cy += math.sin(self.pulse_timer * 0.16 + c) * 1.5

                self._draw_planet(cx, cy, val, is_flashing, scale=scale, cell_seed=(r * 8 + c))

        # 3. Draw AI Hint Trajectory
        if self.ai_hint_move and self.anim_state == "IDLE":
            self._draw_ai_hint(offset_x, offset_y)

        # 4. Draw Expanding Match Shockwaves
        for sw in self.shockwaves:
            self.canvas.create_oval(
                sw.x - sw.radius, sw.y - sw.radius, sw.x + sw.radius, sw.y + sw.radius,
                fill="", outline=sw.color, width=int(sw.width)
            )

        # 5. Draw Particles (Circles & 4-Point Cosmic Stars)
        for p in self.particles:
            if p.is_star:
                s = p.size * 1.3
                pts = [
                    p.x, p.y - s,
                    p.x + s * 0.3, p.y - s * 0.3,
                    p.x + s, p.y,
                    p.x + s * 0.3, p.y + s * 0.3,
                    p.x, p.y + s,
                    p.x - s * 0.3, p.y + s * 0.3,
                    p.x - s, p.y,
                    p.x - s * 0.3, p.y - s * 0.3,
                ]
                self.canvas.create_polygon(pts, fill=p.glow, outline=p.color, width=1)
            else:
                self.canvas.create_oval(
                    p.x - p.size, p.y - p.size, p.x + p.size, p.y + p.size,
                    fill=p.color, outline=p.glow, width=1
                )

        # 6. Draw Floating Combo Texts
        for ft in self.floating_texts:
            # Drop shadow for crisp readability
            self.canvas.create_text(
                ft.x + 1, ft.y + 1, text=ft.text,
                fill="#000000", font=("Segoe UI Black", ft.size, "bold")
            )
            self.canvas.create_text(
                ft.x, ft.y, text=ft.text,
                fill=ft.color, font=("Segoe UI Black", ft.size, "bold")
            )

        # 7. Draw Animated Win Banner
        if self.win_banner:
            self._draw_win_banner()

        # 8. Draw Lose Overlay
        if self.show_lost_overlay:
            self._draw_lose_overlay(cw, ch)

    def _draw_planet(
        self,
        cx: float,
        cy: float,
        color_idx: int,
        is_flashing: bool,
        scale: float = 1.0,
        cell_seed: int = 0,
    ):
        """Renders rich multi-layered vector planets with atmospheric glow, surface features, and rings."""
        p_def = self.theme["planets"][color_idx % len(self.theme["planets"])]
        primary = p_def["primary"]
        secondary = p_def["secondary"]
        highlight = p_def["highlight"]
        halo = p_def["halo"]
        kind = p_def["kind"]

        rad = ((self.cell_size - 16) / 2) * scale

        if is_flashing:
            flash_pulse = 1.12 + 0.08 * math.sin(self.anim_step * 1.1)
            rad *= flash_pulse
            self.canvas.create_oval(
                cx - rad - 5, cy - rad - 5, cx + rad + 5, cy + rad + 5,
                fill=highlight, outline="#FFFFFF", width=2
            )
            self.canvas.create_oval(
                cx - rad * 0.7, cy - rad * 0.7, cx + rad * 0.7, cy + rad * 0.7,
                fill="#FFFFFF", outline=""
            )
            return

        # Soft atmospheric outer halo
        self.canvas.create_oval(
            cx - rad - 3, cy - rad - 3, cx + rad + 3, cy + rad + 3,
            fill="", outline=halo, width=3
        )

        # Special back-half ring for Saturn (drawn BEFORE planet sphere)
        if kind == "saturn":
            rw = rad * 1.48
            rh = rad * 0.42
            self.canvas.create_arc(
                cx - rw, cy - rh, cx + rw, cy + rh,
                start=0, extent=180, style=tk.ARC,
                outline="#F4DFB0", width=4
            )
            self.canvas.create_arc(
                cx - rw * 0.85, cy - rh * 0.78, cx + rw * 0.85, cy + rh * 0.78,
                start=0, extent=180, style=tk.ARC,
                outline="#C49A6C", width=2
            )

        # Special animated corona rays for Sol (Sun)
        if kind == "sun":
            rot = self.pulse_timer * 0.03 + cell_seed * 0.2
            num_rays = 8
            for i in range(num_rays):
                ang = rot + i * (2 * math.pi / num_rays)
                r_in = rad * 1.02
                r_out = rad * (1.26 if i % 2 == 0 else 1.16)
                x1 = cx + math.cos(ang) * r_in
                y1 = cy + math.sin(ang) * r_in
                x2 = cx + math.cos(ang) * r_out
                y2 = cy + math.sin(ang) * r_out
                self.canvas.create_line(x1, y1, x2, y2, fill=highlight, width=2, capstyle=tk.ROUND)

        # Planet Base Sphere (Shaded Shadow Side + Lit Inner Core)
        self.canvas.create_oval(
            cx - rad, cy - rad, cx + rad, cy + rad,
            fill=secondary, outline="#070709", width=1
        )
        # Lit Hemisphere offset slightly toward top-left
        self.canvas.create_oval(
            cx - rad * 0.96, cy - rad * 0.96, cx + rad * 0.76, cy + rad * 0.76,
            fill=primary, outline=""
        )

        # Planet-Specific Surface Artistry
        if kind == "sun":
            # Radiant inner core
            self.canvas.create_oval(
                cx - rad * 0.58, cy - rad * 0.58, cx + rad * 0.36, cy + rad * 0.36,
                fill=highlight, outline=""
            )
        elif kind == "mars":
            # Polar ice cap at north pole
            self.canvas.create_arc(
                cx - rad * 0.55, cy - rad * 0.95, cx + rad * 0.55, cy - rad * 0.35,
                start=20, extent=140, style=tk.CHORD, fill="#FFE5E7", outline=""
            )
            # Craters
            self.canvas.create_oval(
                cx - rad * 0.42, cy - rad * 0.08, cx - rad * 0.10, cy + rad * 0.24,
                fill="#7D1017", outline="#FF6B75", width=1
            )
            self.canvas.create_oval(
                cx + rad * 0.14, cy + rad * 0.18, cx + rad * 0.38, cy + rad * 0.42,
                fill="#7D1017", outline=""
            )
        elif kind == "earth":
            # Emerald continents
            self.canvas.create_oval(
                cx - rad * 0.56, cy - rad * 0.42, cx - rad * 0.04, cy + rad * 0.12,
                fill="#2EC4B6", outline=""
            )
            self.canvas.create_oval(
                cx + rad * 0.04, cy - rad * 0.12, cx + rad * 0.54, cy + rad * 0.46,
                fill="#10B981", outline=""
            )
            # White cloud wisps
            self.canvas.create_line(
                cx - rad * 0.45, cy - rad * 0.48, cx + rad * 0.28, cy - rad * 0.48,
                fill="#FFFFFF", width=2, capstyle=tk.ROUND
            )
            self.canvas.create_line(
                cx - rad * 0.20, cy + rad * 0.35, cx + rad * 0.42, cy + rad * 0.35,
                fill="#E0F2FE", width=2, capstyle=tk.ROUND
            )
        elif kind == "saturn":
            # Atmospheric cloud bands
            self.canvas.create_line(
                cx - rad * 0.78, cy - rad * 0.26, cx + rad * 0.78, cy - rad * 0.26,
                fill="#F7E3AF", width=2
            )
            self.canvas.create_line(
                cx - rad * 0.78, cy + rad * 0.24, cx + rad * 0.78, cy + rad * 0.24,
                fill="#A67443", width=2
            )
        elif kind == "neptune":
            # Swirling cosmic storm bands & bright moonlet
            self.canvas.create_arc(
                cx - rad * 0.7, cy - rad * 0.3, cx + rad * 0.7, cy + rad * 0.35,
                start=190, extent=160, style=tk.ARC, outline=highlight, width=2
            )
            self.canvas.create_oval(
                cx - rad * 0.38, cy + rad * 0.06, cx - rad * 0.06, cy + rad * 0.28,
                fill="#C4B5FD", outline=""
            )
            # Orbiting tiny moonlet
            moon_ang = self.pulse_timer * 0.06 + cell_seed
            mx = cx + math.cos(moon_ang) * (rad * 1.18)
            my = cy + math.sin(moon_ang) * (rad * 0.55)
            self.canvas.create_oval(mx - 2.6, my - 2.6, mx + 2.6, my + 2.6, fill="#EDE9FE", outline="")
        elif kind == "jade":
            # Emerald atmospheric bands
            self.canvas.create_arc(
                cx - rad * 0.65, cy - rad * 0.35, cx + rad * 0.65, cy + rad * 0.35,
                start=200, extent=140, style=tk.ARC, outline=highlight, width=2
            )

        # Specular Rim Gloss on Upper-Left
        self.canvas.create_arc(
            cx - rad + 2, cy - rad + 2, cx + rad - 2, cy + rad - 2,
            start=105, extent=65, style=tk.ARC,
            outline=highlight, width=2
        )

        # Front-half ring for Saturn (drawn OVER planet sphere for 3D depth)
        if kind == "saturn":
            rw = rad * 1.48
            rh = rad * 0.42
            self.canvas.create_arc(
                cx - rw, cy - rh, cx + rw, cy + rh,
                start=180, extent=180, style=tk.ARC,
                outline="#F4DFB0", width=4
            )
            self.canvas.create_arc(
                cx - rw * 0.85, cy - rh * 0.78, cx + rw * 0.85, cy + rh * 0.78,
                start=180, extent=180, style=tk.ARC,
                outline="#C49A6C", width=2
            )

    def _draw_rounded_rect(self, x1, y1, x2, y2, radius=8, **kwargs):
        points = [
            x1 + radius, y1,
            x2 - radius, y1,
            x2, y1,
            x2, y1 + radius,
            x2, y2 - radius,
            x2, y2,
            x2 - radius, y2,
            x1 + radius, y2,
            x1, y2,
            x1, y2 - radius,
            x1, y1 + radius,
            x1, y1,
        ]
        return self.canvas.create_polygon(points, smooth=True, **kwargs)

    def _draw_ai_hint(self, offset_x: int, offset_y: int):
        """Draws pulsing crimson/white trajectory indicating AI look-ahead swap."""
        m = self.ai_hint_move
        x1 = offset_x + m.c1 * (self.cell_size + self.cell_gap) + self.cell_size / 2
        y1 = offset_y + m.r1 * (self.cell_size + self.cell_gap) + self.cell_size / 2
        x2 = offset_x + m.c2 * (self.cell_size + self.cell_gap) + self.cell_size / 2
        y2 = offset_y + m.r2 * (self.cell_size + self.cell_gap) + self.cell_size / 2

        pulse = (math.sin(self.pulse_timer * 0.22) + 1.0) * 0.5
        line_w = 3 + pulse * 2.5

        self.canvas.create_line(
            x1, y1, x2, y2,
            fill="#FFFFFF", width=int(line_w) + 2, dash=(5, 3), arrow=tk.BOTH
        )
        self.canvas.create_line(
            x1, y1, x2, y2,
            fill=self.theme["accent_glow"], width=int(line_w), dash=(5, 3), arrow=tk.BOTH
        )

        for r, c in [(m.r1, m.c1), (m.r2, m.c2)]:
            bx = offset_x + c * (self.cell_size + self.cell_gap)
            by = offset_y + r * (self.cell_size + self.cell_gap)
            self._draw_rounded_rect(
                bx - 1, by - 1, bx + self.cell_size + 1, by + self.cell_size + 1,
                radius=10, fill="", outline=self.theme["accent_glow"], width=2
            )

    def _draw_win_banner(self):
        """Victory banner rising smoothly from bottom of screen to top."""
        wb = self.win_banner
        cw = self.canvas.winfo_width()
        cy = wb.y

        for p in wb.confetti:
            if p.is_star:
                s = p.size * 1.2
                pts = [p.x, p.y - s, p.x + s * 0.3, p.y - s * 0.3, p.x + s, p.y, p.x + s * 0.3, p.y + s * 0.3, p.x, p.y + s, p.x - s * 0.3, p.y + s * 0.3, p.x - s, p.y, p.x - s * 0.3, p.y - s * 0.3]
                self.canvas.create_polygon(pts, fill=p.color, outline="")
            else:
                self.canvas.create_oval(
                    p.x - p.size, p.y - p.size, p.x + p.size, p.y + p.size,
                    fill=p.color, outline=""
                )

        bw = min(470, cw - 40)
        bh = 174
        bx1 = (cw - bw) / 2
        by1 = cy - bh / 2
        bx2 = bx1 + bw
        by2 = by1 + bh

        self._draw_rounded_rect(bx1, by1, bx2, by2, radius=14, fill=self.theme["banner_bg"], outline=self.theme["accent_primary"], width=3)
        self._draw_rounded_rect(bx1 + 5, by1 + 5, bx2 - 5, by2 - 5, radius=10, fill="", outline="#FFFFFF", width=1)

        star_str = "★" * wb.stars + "☆" * (3 - wb.stars)
        self.canvas.create_text(cw / 2, cy - 46, text=star_str, fill=self.theme["gold"], font=("Segoe UI", 24, "bold"))
        self.canvas.create_text(cw / 2, cy - 10, text="SYSTEM ALIGNED — YOU WIN!", fill="#FFFFFF", font=("Segoe UI Black", 18, "bold"))
        self.canvas.create_text(cw / 2, cy + 24, text=f"FINAL SCORE: {wb.score}  |  TARGET: {wb.target}", fill=self.theme["accent_glow"], font=("Segoe UI", 11, "bold"))
        self.canvas.create_text(cw / 2, cy + 56, text="[ TAP ANYWHERE ON BOARD TO DISMISS ]", fill="#B0B5C0", font=("Segoe UI", 9))

    def _draw_lose_overlay(self, cw: int, ch: int):
        """Ominous crimson game-over overlay when out of moves."""
        bw = min(450, cw - 40)
        bh = 164
        bx1 = (cw - bw) / 2
        by1 = (ch - bh) / 2
        bx2 = bx1 + bw
        by2 = by1 + bh

        self._draw_rounded_rect(bx1, by1, bx2, by2, radius=14, fill=self.theme["lose_bg"], outline=self.theme["accent_red"], width=3)
        self.canvas.create_text(cw / 2, ch / 2 - 42, text="OUT OF MOVES — YOU LOST!", fill=self.theme["accent_glow"], font=("Segoe UI Black", 18, "bold"))
        diff = max(0, self.target_score - self.state.score)
        self.canvas.create_text(cw / 2, ch / 2 - 5, text=f"Score: {self.state.score}  |  Needed: {diff} more points for Target", fill="#D0D4DC", font=("Segoe UI", 10))
        self.canvas.create_text(cw / 2, ch / 2 + 36, text="Click 🔄 RESTART to generate a fresh cosmic board!", fill="#FFFFFF", font=("Segoe UI", 9, "bold"))

    # --------------------------------------------------------------------------
    # UI & TELEMETRY UPDATES
    # --------------------------------------------------------------------------
    def _update_score_ui(self):
        self.lbl_score.config(text=f"{int(round(self.displayed_score))}")
        self.lbl_moves.config(text=f"{self.state.moves_remaining}")

        if self.state.moves_remaining <= 5:
            self.lbl_moves.config(fg=self.theme["accent_glow"])
        else:
            self.lbl_moves.config(fg=self.theme["accent_primary"])

        stars = 0
        if self.state.score >= self.star_thresholds[2]:
            stars = 3
        elif self.state.score >= self.star_thresholds[1]:
            stars = 2
        elif self.state.score >= self.star_thresholds[0]:
            stars = 1
        self.lbl_stars.config(text="★" * stars + "☆" * (3 - stars))

        self.progress_canvas.delete("all")
        pw = self.progress_canvas.winfo_width() or 380
        ratio = min(1.0, max(0.0, self.displayed_score / float(self.target_score)))
        fill_w = pw * ratio
        if fill_w > 0:
            self.progress_canvas.create_rectangle(0, 0, fill_w, 12, fill=self.theme["accent_primary"], outline="")

    def _update_telemetry(self):
        try:
            feats = extract_raw_features(self.state.board, self.config.num_colors)
            h_val = evaluate_board(self.state.board, num_colors=self.config.num_colors)
            self.lbl_telem_mob.config(text=f"{feats['mobility']} moves")
            self.lbl_telem_pot.config(text=f"{feats['potential_matches']} setups")
            self.lbl_telem_h.config(text=f"{h_val:.2f}")
        except Exception:
            pass

    def _update_status(self, text: str, is_alert: bool = False, is_win: bool = False):
        self.status_text.config(text=text)
        if is_win:
            self.status_text.config(fg=self.theme["gold"])
        elif is_alert:
            self.status_text.config(fg=self.theme["accent_glow"])
        else:
            self.status_text.config(fg=self.theme["accent_primary"])

    def _log_move(self, cascades: int, score_turn: int):
        self._log(
            f"Move #{self.config.max_moves - self.state.moves_remaining:02d} | Score: +{score_turn:03d} | Cascades: {cascades} wave(s)"
        )

    def _log(self, msg: str):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)


# ==============================================================================
# MAIN LAUNCHER
# ==============================================================================
def main():
    root = tk.Tk()
    CandyCrushGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

"""
demo/demo.py
UAV Secure Communication — Matplotlib FuncAnimation Live Demo
(v2 — movable user, eve, and drone start positions — click-to-place only)

Layout:
┌─────────────────────────────────┬────────────────────────┐
│   2-D SECRECY HEATMAP           │  LIVE METRICS PANEL    │
│   UAV ◆ trail | User ▲ | Eve ✕  │  Secrecy / SNR / Info  │
├─────────────────────────────────┼────────────────────────┤
│   Secrecy rate timeline         │  User vs Eve SNR bars  │
└─────────────────────────────────┴────────────────────────┘
  Row A │ [▶Play] [⏭Step] [↺Reset]  Speed ──●──  [Policy radio]
  Row B │ [📍 User] [📍 Eve] [📍 Drone XY]  [✕ Clear]
        │   click a mode button, then click the map to place that node

Usage:
  python demo/train_and_save.py   ← first time only
  python demo/demo.py             ← launch
"""

import sys, os, pickle, time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.widgets   import Button, Slider, RadioButtons
import matplotlib.patches as mpatches

# ── Project root on sys.path ──────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from deepmimo_sim import (ENV_X_MIN, ENV_X_MAX, ENV_Y_MIN, ENV_Y_MAX,
                           UAV_Z_MIN, UAV_Z_MAX)
from environment  import UAVSecureEnv, N_ACTIONS
from ml_models    import DQNAgent, SecrecyRatePredictor
from optimizer    import (random_policy, fixed_policy,
                          state_based_greedy_policy_factory,
                          oracle_greedy_policy_factory)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD SAVED DATA
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "saved", "demo_data.pkl")
if not os.path.exists(DATA_PATH):
    sys.exit(
        "\n[ERROR] demo_data.pkl not found.\n"
        "  Run:  python demo/train_and_save.py   first.\n"
    )

print("Loading demo data ...", end=" ", flush=True)
with open(DATA_PATH, "rb") as f:
    dd = pickle.load(f)
print("done.")

dataset   = dd["dataset"]
predictor = dd["predictor"]
cfg       = dd["config"]
hm        = dd["heatmap"]
xx, yy, heat = hm["xx"], hm["yy"], hm["heat"]

# ─────────────────────────────────────────────────────────────────────────────
# REBUILD ENVIRONMENT + AGENT
# ─────────────────────────────────────────────────────────────────────────────
env = UAVSecureEnv(dataset, max_steps=cfg["MAX_STEPS"], seed=cfg["SEED"] + 99)

agent = DQNAgent(
    state_dim=UAVSecureEnv.STATE_DIM, n_actions=N_ACTIONS,
    lr=5e-4, gamma=0.95,
    eps_start=0.0, eps_end=0.0, eps_decay=1,
    seed=cfg["SEED"],
)
agent.online.layers = dd["agent_layers"]
agent.target.copy_weights_from(agent.online)

# ─────────────────────────────────────────────────────────────────────────────
# POLICY REGISTRY
# ─────────────────────────────────────────────────────────────────────────────
def dqn_policy(state):
    return agent.select_action(state, greedy=True)

greedy_policy = state_based_greedy_policy_factory(env, predictor)
oracle_policy = oracle_greedy_policy_factory(env)

POLICIES = {
    "DQN (Ours)":    dqn_policy,
    "Greedy":        greedy_policy,
    "Oracle Greedy": oracle_policy,
    "Random":        random_policy,
    "Fixed Hover":   fixed_policy,
}
POLICY_NAMES = list(POLICIES.keys())

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────────────────────────────────────
BG_DARK       = "#0d1117"
BG_PANEL      = "#161b22"
BG_WIDGET     = "#21262d"
BG_BTN_ACTIVE = "#1c3a6e"
BORDER        = "#30363d"

C_UAV         = "#58a6ff"
C_TRAIL       = "#388bfd"
C_USER        = "#56d364"
C_EVE         = "#f85149"
C_SEC         = "#e3b341"
C_TEXT        = "#c9d1d9"
C_MUTED       = "#8b949e"
C_DRONE_START = "#b392f0"

POLICY_COLORS = {
    "DQN (Ours)":    C_UAV,
    "Greedy":        "#3fb950",
    "Oracle Greedy": "#f78166",
    "Random":        "#d29922",
    "Fixed Hover":   "#8b949e",
}

# ─────────────────────────────────────────────────────────────────────────────
# DEMO STATE
# ─────────────────────────────────────────────────────────────────────────────
class DemoState:
    def __init__(self):
        # Playback
        self.paused      = True
        self.policy_name = POLICY_NAMES[0]
        self.step_delay  = 0.8
        self.last_step_t = 0.0

        # Dataset indices for user / eve
        self.user_idx = cfg["USER_IDX_TEST"]
        self.eve_idx  = cfg["EVE_IDX_TEST"]

        # Movable positions (initialised from dataset defaults)
        self.start_pos = np.array([300., 220., 55.], dtype=np.float32)
        self.user_pos  = dataset.user_positions[cfg["USER_IDX_TEST"]].copy()
        self.eve_pos   = dataset.eve_positions[cfg["EVE_IDX_TEST"]].copy()

        # Placement mode: None | 'user' | 'eve' | 'drone'
        self.place_mode = None


        # Episode state
        self.episode   = 0
        self.step_num  = 0
        self.obs_state = None
        self.done      = True

        # Stall detection — forces movement when the drone gets stuck
        self.stall_count    = 0      # consecutive steps with no displacement
        self.STALL_THRESH   = 3      # override policy after this many stalls
        self.prev_pos       = None   # position at previous step

        # Per-episode history
        self.sec_hist   = []
        self.snr_u_hist = []
        self.snr_e_hist = []
        self.pos_hist   = []

        # Latest metric snapshot
        self.sec   = 0.0
        self.snr_u = 0.0
        self.snr_e = 0.0
        self.pos   = self.start_pos.copy()

ds = DemoState()


# ─────────────────────────────────────────────────────────────────────────────
# ANTI-STALL HELPER: pick the action that moves the drone toward the user
# ─────────────────────────────────────────────────────────────────────────────
from environment import ACTIONS as _ENV_ACTIONS

def _action_toward_user():
    """Return the action index that makes the most progress toward the user,
    avoiding the eavesdropper when possible.  Never returns hover (6).

    Scoring:
      - Primary: minimise distance to user
      - Hard repulsion: inside EVE_SAFE_RADIUS the penalty ramps steeply,
        forcing the drone to arc around Eve rather than fly through her.
    """
    EVE_SAFE_RADIUS = 50.0               # metres — keep at least this far from Eve

    uav   = env.uav_pos.copy()
    user  = ds.user_pos.copy()
    eve   = ds.eve_pos.copy()

    best_a, best_score = 0, -np.inf
    for a in range(len(_ENV_ACTIONS)):
        if a == 6:                       # skip hover — we WANT movement
            continue
        trial = uav + _ENV_ACTIONS[a]
        trial[0] = np.clip(trial[0], ENV_X_MIN + 1, ENV_X_MAX - 1)
        trial[1] = np.clip(trial[1], ENV_Y_MIN + 1, ENV_Y_MAX - 1)
        trial[2] = np.clip(trial[2], UAV_Z_MIN,     UAV_Z_MAX)
        moved = trial - uav
        if np.linalg.norm(moved) < 0.1:  # boundary clamp ate the move
            continue

        d_user_new = np.linalg.norm(user[:2] - trial[:2])
        d_eve_new  = np.linalg.norm(eve[:2]  - trial[:2])

        # ── Attraction toward user ──
        score = -d_user_new

        # ── Eve repulsion ──
        # Strong penalty inside the safety radius (ramps up as drone nears Eve)
        if d_eve_new < EVE_SAFE_RADIUS:
            score -= (EVE_SAFE_RADIUS - d_eve_new) * 8.0
        # Softer continuous preference to stay away from Eve everywhere
        score += 0.4 * d_eve_new

        if score > best_score:
            best_score, best_a = score, a
    return best_a

# ─────────────────────────────────────────────────────────────────────────────
# POSITION HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _apply_positions_to_dataset():
    """
    Write ds.user_pos and ds.eve_pos into the dataset arrays so that
    every subsequent env.get_channels() call uses the new coordinates.
    This is the bridge between the interactive demo UI and the channel model.
    """
    dataset.user_positions[ds.user_idx] = ds.user_pos.copy()
    dataset.eve_positions[ds.eve_idx]   = ds.eve_pos.copy()


def _update_start_marker():
    """Move the purple star / dashed ring on the map to the current start_pos."""
    start_scat.set_offsets([[ds.start_pos[0], ds.start_pos[1]]])
    start_ring.set_center((ds.start_pos[0], ds.start_pos[1]))


# ─────────────────────────────────────────────────────────────────────────────
# EPISODE MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────
def reset_episode():
    """
    Start a fresh episode using the current movable positions.
    Order:
      1. Push user_pos / eve_pos into the dataset (channel model picks these up)
      2. env.reset() to randomise internal RNG and assign user/eve indices
      3. Override UAV start position with ds.start_pos
      4. Rebuild state at overridden start
      5. Clear per-episode history buffers
    """
    _apply_positions_to_dataset()
    ds.obs_state = env.reset(user_idx=ds.user_idx, eve_idx=ds.eve_idx)
    env.uav_pos  = ds.start_pos.copy()
    ds.obs_state = env._build_state()
    ds.done      = False
    ds.step_num  = 0
    ds.episode  += 1
    ds.stall_count = 0
    ds.prev_pos    = ds.start_pos.copy()
    ds.sec_hist.clear()
    ds.snr_u_hist.clear()
    ds.snr_e_hist.clear()
    ds.pos_hist.clear()
    ds.pos = ds.start_pos.copy()


def do_step():
    """Execute one environment step and record metrics.

    Anti-stall logic: if the policy produces no displacement for
    STALL_THRESH consecutive steps, override with a move-toward-user
    action so the drone always keeps moving.
    """
    pol    = POLICIES[ds.policy_name]
    action = pol(ds.obs_state)

    # ── Anti-stall override ──────────────────────────────────────────────
    # Detect if the drone didn't actually move (hover or boundary clamp)
    if ds.prev_pos is not None:
        displacement = np.linalg.norm(env.uav_pos - ds.prev_pos)
        if displacement < 0.5:          # essentially didn't move
            ds.stall_count += 1
        else:
            ds.stall_count = 0

    if action == 6 or ds.stall_count >= ds.STALL_THRESH:
        action = _action_toward_user()
        ds.stall_count = 0              # reset after forced move
    # ─────────────────────────────────────────────────────────────────────

    ds.prev_pos = env.uav_pos.copy()    # save position BEFORE step
    ds.obs_state, _, ds.done, m = env.step(action)

    ds.step_num += 1
    ds.sec   = m["secrecy_rate"]
    ds.snr_u = m["snr_user_db"]
    ds.snr_e = m["snr_eve_db"]
    ds.pos   = env.uav_pos.copy()

    ds.sec_hist.append(ds.sec)
    ds.snr_u_hist.append(ds.snr_u)
    ds.snr_e_hist.append(ds.snr_e)
    ds.pos_hist.append(ds.pos.copy())


reset_episode()   # Prime before window opens

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE & AXES
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": BG_DARK,
    "axes.facecolor":   BG_PANEL,
    "axes.edgecolor":   BORDER,
    "axes.labelcolor":  C_TEXT,
    "xtick.color":      C_MUTED,
    "ytick.color":      C_MUTED,
    "text.color":       C_TEXT,
    "grid.color":       BORDER,
    "grid.alpha":       0.5,
})

fig = plt.figure(figsize=(17, 11.5), facecolor=BG_DARK)
fig.canvas.manager.set_window_title("UAV Secure Comm — Live Demo  (v2: movable positions)")

# Bottom 0.26 of the figure is reserved for widget controls (2 rows)
plt.subplots_adjust(left=0.04, right=0.98, top=0.94, bottom=0.26)

gs = gridspec.GridSpec(
    2, 2, figure=fig,
    width_ratios=[2.4, 1],
    height_ratios=[2.2, 1],
    hspace=0.38, wspace=0.28,
)
ax_map  = fig.add_subplot(gs[0, 0])
ax_info = fig.add_subplot(gs[0, 1])
ax_sec  = fig.add_subplot(gs[1, 0])
ax_snr  = fig.add_subplot(gs[1, 1])

# ─────────────────────────────────────────────────────────────────────────────
# AX_MAP — heatmap + all dynamic markers
# ─────────────────────────────────────────────────────────────────────────────
cf = ax_map.contourf(xx, yy, heat, levels=35, cmap="RdYlGn", alpha=0.72)
cbar = fig.colorbar(cf, ax=ax_map, pad=0.01, shrink=0.92)
cbar.set_label("Secrecy Rate (bits/s/Hz)", color=C_MUTED, fontsize=8)
cbar.ax.yaxis.set_tick_params(color=C_MUTED)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=C_MUTED, fontsize=7)

# Street outlines
for patch in [
    mpatches.Rectangle((0, 200), 600, 40, fill=False, edgecolor=BORDER,
                        linestyle="--", linewidth=0.8, alpha=0.45),
    mpatches.Rectangle((280, 0), 40, 440, fill=False, edgecolor=BORDER,
                        linestyle="--", linewidth=0.8, alpha=0.45),
]:
    ax_map.add_patch(patch)

ax_map.set_xlim(ENV_X_MIN, ENV_X_MAX)
ax_map.set_ylim(ENV_Y_MIN, ENV_Y_MAX)
ax_map.set_xlabel("X (m)", fontsize=9)
ax_map.set_ylabel("Y (m)", fontsize=9)
ax_map.set_title("UAV Secure Communication — Live Demo", fontsize=12,
                 color=C_TEXT, pad=7, fontweight="bold")
ax_map.grid(False)

# -- Drone start marker (purple star + dashed ring, updated by click-to-place) --
start_scat = ax_map.scatter(
    ds.start_pos[0], ds.start_pos[1],
    s=180, marker="*", color=C_DRONE_START, zorder=5,
    edgecolors="white", linewidths=0.6, alpha=0.85,
    label="Drone start",
)
start_ring = plt.Circle(
    (ds.start_pos[0], ds.start_pos[1]), 14,
    color=C_DRONE_START, fill=False, linewidth=1.2,
    linestyle="--", alpha=0.55, zorder=4,
)
ax_map.add_patch(start_ring)

# -- User marker (movable green triangle) --
user_scat = ax_map.scatter(
    ds.user_pos[0], ds.user_pos[1],
    marker="^", s=230, color=C_USER, zorder=6,
    edgecolors="white", linewidths=0.8, label="User (Bob)",
)

# -- Eve marker (movable red cross) --
eve_scat = ax_map.scatter(
    ds.eve_pos[0], ds.eve_pos[1],
    marker="X", s=230, color=C_EVE, zorder=6,
    edgecolors="white", linewidths=0.8, label="Eve",
)

# -- Live drone (diamond, moves every step) --
drone_scat = ax_map.scatter(
    ds.start_pos[0], ds.start_pos[1],
    s=260, marker="D", color=C_UAV, zorder=8,
    edgecolors="white", linewidths=1.2,
)
drone_ring = plt.Circle(
    (ds.start_pos[0], ds.start_pos[1]), 12,
    color=C_SEC, fill=False, linewidth=1.8, alpha=0.8, zorder=7,
)
ax_map.add_patch(drone_ring)

# -- Flight trail --
trail_line, = ax_map.plot([], [], color=C_TRAIL, linewidth=1.8, alpha=0.65, zorder=4)

# -- Altitude annotation (top-left corner of map) --
alt_ann = ax_map.text(
    0.02, 0.97, f"Alt: {ds.start_pos[2]:.0f} m",
    transform=ax_map.transAxes, va="top", fontsize=8, color=C_UAV,
    bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_PANEL,
              edgecolor=C_UAV, alpha=0.85),
)

# -- Placement mode cursor hint (bottom-left of map, shown when a mode is active) --
map_hint = ax_map.text(
    0.02, 0.03, "",
    transform=ax_map.transAxes, va="bottom", fontsize=8, color=C_DRONE_START,
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_DARK,
              edgecolor=C_DRONE_START, alpha=0.0),
)

ax_map.legend(loc="upper right", fontsize=8,
              facecolor=BG_PANEL, edgecolor=BORDER, labelcolor=C_TEXT)

# ─────────────────────────────────────────────────────────────────────────────
# AX_INFO — live metrics text panel
# ─────────────────────────────────────────────────────────────────────────────
ax_info.set_xticks([]); ax_info.set_yticks([])
for sp in ax_info.spines.values():
    sp.set_edgecolor(BORDER)
ax_info.set_title("Live Metrics", color=C_TEXT, fontsize=10, pad=7, fontweight="bold")

def _t(ax, x, y, txt, **kw):
    return ax.text(x, y, txt, transform=ax.transAxes, ha="center", va="center", **kw)

_t(ax_info, 0.5, 0.95, "Episode",       color=C_MUTED, fontsize=8)
_t(ax_info, 0.5, 0.86, "Step",          color=C_MUTED, fontsize=8)
_t(ax_info, 0.5, 0.77, "Policy",        color=C_MUTED, fontsize=8)
ax_info.axhline(0.70, color=BORDER, linewidth=0.8, xmin=0.1, xmax=0.9)
_t(ax_info, 0.5, 0.65, "SECRECY RATE", color=C_MUTED, fontsize=7,
   fontweight="bold", fontstyle="italic")
ax_info.axhline(0.43, color=BORDER, linewidth=0.8, xmin=0.1, xmax=0.9)
_t(ax_info, 0.5, 0.40, "bits / s / Hz", color=C_MUTED, fontsize=7)
ax_info.axhline(0.33, color=BORDER, linewidth=0.8, xmin=0.1, xmax=0.9)

mt = {}
mt["episode"] = _t(ax_info, 0.5, 0.91, "1",
                   color=C_TEXT, fontsize=11, fontweight="bold")
mt["step"]    = _t(ax_info, 0.5, 0.82, f"0 / {cfg['MAX_STEPS']}",
                   color=C_TEXT, fontsize=11)
mt["policy"]  = _t(ax_info, 0.5, 0.73, POLICY_NAMES[0],
                   color=C_UAV, fontsize=10, fontweight="bold")
mt["sec"]     = _t(ax_info, 0.5, 0.55, "0.000",
                   color=C_SEC, fontsize=28, fontweight="bold")
mt["snr_u"]   = _t(ax_info, 0.5, 0.28, "User SNR:  -- dB",
                   color=C_USER, fontsize=10)
mt["snr_e"]   = _t(ax_info, 0.5, 0.20, "Eve  SNR:  -- dB",
                   color=C_EVE, fontsize=10)
mt["adv"]     = _t(ax_info, 0.5, 0.12, "Advantage: -- dB",
                   color=C_TEXT, fontsize=9)
mt["status"]  = _t(ax_info, 0.5, 0.04, "PAUSED",
                   color="#d29922", fontsize=9, fontweight="bold")

# ─────────────────────────────────────────────────────────────────────────────
# AX_SEC — secrecy rate timeline
# ─────────────────────────────────────────────────────────────────────────────
ax_sec.set_title("Secrecy Rate per Step", fontsize=9, color=C_TEXT, pad=5)
ax_sec.set_xlabel("Step", fontsize=8)
ax_sec.set_ylabel("bits/s/Hz", fontsize=8)
ax_sec.set_xlim(0, cfg["MAX_STEPS"])
ax_sec.set_ylim(0, 6)
ax_sec.grid(True, linewidth=0.5)

sec_line,      = ax_sec.plot([], [], color=C_SEC, linewidth=2, zorder=3)
sec_dot        = ax_sec.scatter([], [], s=50, color=C_SEC, zorder=4)
sec_mean_line  = ax_sec.axhline(0, color=C_SEC, linewidth=0.8, linestyle="--",
                                 alpha=0.45, zorder=2)
sec_mean_text  = ax_sec.text(0.98, 0.97, "", transform=ax_sec.transAxes,
                              ha="right", va="top", fontsize=7, color=C_SEC, alpha=0.7)
_sec_fill_ref  = [None]

# ─────────────────────────────────────────────────────────────────────────────
# AX_SNR — SNR bar chart
# ─────────────────────────────────────────────────────────────────────────────
ax_snr.set_title("SNR Comparison", fontsize=9, color=C_TEXT, pad=5)
ax_snr.set_ylabel("dB", fontsize=8)
ax_snr.set_ylim(-10, 60)
ax_snr.set_xticks([0, 1])
ax_snr.set_xticklabels(["User\n(Bob)", "Eve"], fontsize=8)
ax_snr.grid(True, axis="y", linewidth=0.5)
snr_bars = ax_snr.bar([0, 1], [0, 0], color=[C_USER, C_EVE],
                       edgecolor="white", linewidth=0.6, width=0.55)
snr_txts = [
    ax_snr.text(0, 0.5, "0.0 dB", ha="center", va="bottom",
                color=C_TEXT, fontsize=9, fontweight="bold"),
    ax_snr.text(1, 0.5, "0.0 dB", ha="center", va="bottom",
                color=C_TEXT, fontsize=9, fontweight="bold"),
]

# ─────────────────────────────────────────────────────────────────────────────
# WIDGET AXES — 2 rows in the bottom margin
#
#  Row A  y=0.200  [Play] [Step] [Reset]  Speed          Policy radio (tall)
#  Row B  y=0.100  [User] [Eve] [Drone XY] [Clear]
# ─────────────────────────────────────────────────────────────────────────────
AH = 0.040

# Row A — playback controls + speed
AY = 0.200
ax_btn_play  = fig.add_axes([0.040, AY,        0.090, AH])
ax_btn_step  = fig.add_axes([0.140, AY,        0.090, AH])
ax_btn_reset = fig.add_axes([0.240, AY,        0.090, AH])
ax_spd       = fig.add_axes([0.355, AY+0.005,  0.220, AH-0.010])

# Row B — placement mode buttons
BY = 0.100
BH = 0.042
ax_btn_pu = fig.add_axes([0.040, BY, 0.115, BH])
ax_btn_pe = fig.add_axes([0.168, BY, 0.115, BH])
ax_btn_pd = fig.add_axes([0.296, BY, 0.145, BH])
ax_btn_cl = fig.add_axes([0.455, BY, 0.090, BH])

# Policy radio (right side, spans both rows)
ax_radio  = fig.add_axes([0.620, 0.085, 0.355, 0.175])

for ax in [ax_btn_play, ax_btn_step, ax_btn_reset,
           ax_btn_pu, ax_btn_pe, ax_btn_pd, ax_btn_cl, ax_radio]:
    ax.set_facecolor(BG_WIDGET)

# -- Build widgets --
btn_play  = Button(ax_btn_play,  "Play",  color=BG_WIDGET, hovercolor="#2d3139")
btn_step  = Button(ax_btn_step,  "Step",  color=BG_WIDGET, hovercolor="#2d3139")
btn_reset = Button(ax_btn_reset, "Reset", color=BG_WIDGET, hovercolor="#2d3139")
for b in (btn_play, btn_step, btn_reset):
    b.label.set_color(C_TEXT); b.label.set_fontsize(10)

spd_slider = Slider(ax_spd, "Speed (s/step)",
                    valmin=0.1, valmax=2.5,
                    valinit=ds.step_delay, valstep=0.1, color=C_UAV)
spd_slider.label.set_color(C_MUTED);    spd_slider.label.set_fontsize(8)
spd_slider.valtext.set_color(C_UAV);    spd_slider.valtext.set_fontsize(8)

btn_pu = Button(ax_btn_pu, "Place User",      color=BG_WIDGET, hovercolor="#2d3139")
btn_pe = Button(ax_btn_pe, "Place Eve",       color=BG_WIDGET, hovercolor="#2d3139")
btn_pd = Button(ax_btn_pd, "Place Drone XY",  color=BG_WIDGET, hovercolor="#2d3139")
btn_cl = Button(ax_btn_cl, "Clear",           color=BG_WIDGET, hovercolor="#2d3139")
for b in (btn_pu, btn_pe, btn_pd, btn_cl):
    b.label.set_color(C_TEXT); b.label.set_fontsize(9)

radio = RadioButtons(ax_radio, POLICY_NAMES, active=0, activecolor=C_UAV)
for lbl in radio.labels:
    lbl.set_color(C_TEXT); lbl.set_fontsize(9)
ax_radio.text(0.5, 1.02, "Policy", transform=ax_radio.transAxes,
              ha="center", fontsize=8, color=C_MUTED)

# Mode indicator (figure-level text, sits below the mode buttons)
mode_label = fig.text(
    0.04, 0.075,
    "Click a 'Place' button above, then click the map to move that node.",
    fontsize=8, color=C_MUTED, va="top",
)

# ─────────────────────────────────────────────────────────────────────────────
# PLACEMENT MODE HELPERS
# ─────────────────────────────────────────────────────────────────────────────
_MODE_BUTTONS = {'user': btn_pu, 'eve': btn_pe, 'drone': btn_pd}
_MODE_COLORS  = {'user': C_USER, 'eve': C_EVE,  'drone': C_DRONE_START}
_MODE_HINTS   = {
    'user':  "PLACING USER -- left-click map",
    'eve':   "PLACING EVE  -- left-click map",
    'drone': "PLACING DRONE XY -- left-click map",
}

def _set_place_mode(mode):
    """Toggle placement mode and sync all visual feedback."""
    ds.place_mode = mode
    col = _MODE_COLORS.get(mode, C_MUTED)

    # Highlight the active mode button, dim the others
    for m, btn in _MODE_BUTTONS.items():
        btn.ax.set_facecolor(BG_BTN_ACTIVE if m == mode else BG_WIDGET)

    # Update figure-level mode label
    if mode is not None:
        mode_label.set_text(f"  {_MODE_HINTS[mode]}  ")
        mode_label.set_color(col)
    else:
        mode_label.set_text(
            "Click a 'Place' button above, then click the map to move that node."
        )
        mode_label.set_color(C_MUTED)

    # Show / hide the in-map cursor hint
    if mode is not None:
        map_hint.set_text(f"  {_MODE_HINTS[mode]}  ")
        map_hint.get_bbox_patch().set_alpha(0.85)
        map_hint.get_bbox_patch().set_edgecolor(col)
        map_hint.set_color(col)
    else:
        map_hint.set_text("")
        map_hint.get_bbox_patch().set_alpha(0.0)

    fig.canvas.draw_idle()


# ─────────────────────────────────────────────────────────────────────────────
# MAP CLICK HANDLER
# ─────────────────────────────────────────────────────────────────────────────
def on_map_click(event):
    """
    Left-click on ax_map while a placement mode is active:
      - 'user'  → move User (Bob) to clicked position, reset episode
      - 'eve'   → move Eve to clicked position, reset episode
      - 'drone' → move drone start XY to clicked position, reset episode
    Auto-clears the placement mode after each successful placement.
    """
    if event.inaxes is not ax_map:      return
    if event.button != 1:               return
    if ds.place_mode is None:           return
    if event.xdata is None:             return

    x = float(np.clip(event.xdata, ENV_X_MIN + 5, ENV_X_MAX - 5))
    y = float(np.clip(event.ydata, ENV_Y_MIN + 5, ENV_Y_MAX - 5))

    if ds.place_mode == 'user':
        ds.user_pos = np.array([x, y, 1.5], dtype=np.float32)
        user_scat.set_offsets([[x, y]])
        reset_episode()
        _refresh_plots()

    elif ds.place_mode == 'eve':
        ds.eve_pos = np.array([x, y, 1.5], dtype=np.float32)
        eve_scat.set_offsets([[x, y]])
        reset_episode()
        _refresh_plots()

    elif ds.place_mode == 'drone':
        ds.start_pos[0] = x
        ds.start_pos[1] = y
        _update_start_marker()
        reset_episode()
        _refresh_plots()

    # Auto-clear mode so the user does not accidentally move the node again
    _set_place_mode(None)
    fig.canvas.draw_idle()

fig.canvas.mpl_connect('button_press_event', on_map_click)

# ─────────────────────────────────────────────────────────────────────────────
# WIDGET CALLBACKS
# ─────────────────────────────────────────────────────────────────────────────

# -- Playback --
def cb_play_pause(event):
    ds.paused = not ds.paused
    if ds.paused:
        btn_play.label.set_text("Play")
        mt["status"].set_text("PAUSED")
        mt["status"].set_color("#d29922")
    else:
        btn_play.label.set_text("Pause")
        mt["status"].set_text("RUNNING")
        mt["status"].set_color(C_USER)
        if ds.done:
            reset_episode()

def cb_step(event):
    if ds.done:
        reset_episode()
    if not ds.done:
        do_step()
        _refresh_plots()

def cb_reset(event):
    reset_episode()
    _refresh_plots()

def cb_speed(val):
    ds.step_delay = val

def cb_policy(label):
    ds.policy_name = label
    mt["policy"].set_text(label)
    mt["policy"].set_color(POLICY_COLORS.get(label, C_TEXT))
    trail_line.set_color(POLICY_COLORS.get(label, C_TRAIL))
    drone_scat.set_facecolors([POLICY_COLORS.get(label, C_UAV)])
    reset_episode()
    _refresh_plots()

btn_play.on_clicked(cb_play_pause)
btn_step.on_clicked(cb_step)
btn_reset.on_clicked(cb_reset)
spd_slider.on_changed(cb_speed)
radio.on_clicked(cb_policy)

# -- Placement mode buttons (each toggles its own mode on/off) --
def cb_mode_user(event):
    _set_place_mode(None if ds.place_mode == 'user'  else 'user')

def cb_mode_eve(event):
    _set_place_mode(None if ds.place_mode == 'eve'   else 'eve')

def cb_mode_drone(event):
    _set_place_mode(None if ds.place_mode == 'drone' else 'drone')

def cb_mode_clear(event):
    _set_place_mode(None)

btn_pu.on_clicked(cb_mode_user)
btn_pe.on_clicked(cb_mode_eve)
btn_pd.on_clicked(cb_mode_drone)
btn_cl.on_clicked(cb_mode_clear)

_set_place_mode(None)   # Initialise mode display

# ─────────────────────────────────────────────────────────────────────────────
# PLOT REFRESH — syncs all visual elements to DemoState
# ─────────────────────────────────────────────────────────────────────────────
def _refresh_plots():
    pos     = ds.pos
    pol_col = POLICY_COLORS.get(ds.policy_name, C_UAV)

    # Map: live drone
    drone_scat.set_offsets([[pos[0], pos[1]]])
    drone_ring.set_center((pos[0], pos[1]))
    alt_ann.set_text(f"Alt: {pos[2]:.0f} m")

    # Map: flight trail
    if len(ds.pos_hist) >= 2:
        trail_line.set_data([p[0] for p in ds.pos_hist],
                            [p[1] for p in ds.pos_hist])
    else:
        trail_line.set_data([], [])

    # Info panel
    mt["episode"].set_text(str(ds.episode))
    mt["step"].set_text(f"{ds.step_num} / {cfg['MAX_STEPS']}")
    mt["sec"].set_text(f"{ds.sec:.3f}")
    if   ds.sec >= 2.0: mt["sec"].set_color("#56d364")
    elif ds.sec >= 0.5: mt["sec"].set_color(C_SEC)
    else:               mt["sec"].set_color(C_EVE)

    mt["snr_u"].set_text(f"User SNR:  {ds.snr_u:+.1f} dB")
    mt["snr_e"].set_text(f"Eve  SNR:  {ds.snr_e:+.1f} dB")
    adv = ds.snr_u - ds.snr_e
    mt["adv"].set_text(f"Advantage: {adv:+.1f} dB")
    mt["adv"].set_color(C_USER if adv > 0 else C_EVE)

    # Secrecy timeline
    n = len(ds.sec_hist)
    if n > 0:
        xs = list(range(n))
        sec_line.set_data(xs, ds.sec_hist)
        sec_dot.set_offsets([[n - 1, ds.sec_hist[-1]]])
        if _sec_fill_ref[0] is not None:
            _sec_fill_ref[0].remove()
        _sec_fill_ref[0] = ax_sec.fill_between(
            xs, ds.sec_hist, alpha=0.15, color=pol_col, zorder=2,
        )
        mean_sec = float(np.mean(ds.sec_hist))
        sec_mean_line.set_ydata([mean_sec, mean_sec])
        sec_mean_text.set_text(f"mean {mean_sec:.2f}")
        ax_sec.set_ylim(0, max(max(ds.sec_hist) * 1.25, 1.5))
    else:
        sec_line.set_data([], [])
        sec_dot.set_offsets(np.empty((0, 2)))

    # SNR bars
    u_h = max(ds.snr_u, 0);  e_h = max(ds.snr_e, 0)
    snr_bars[0].set_height(u_h);  snr_bars[1].set_height(e_h)
    snr_txts[0].set_position((0, u_h + 0.6))
    snr_txts[1].set_position((1, e_h + 0.6))
    snr_txts[0].set_text(f"{ds.snr_u:.1f} dB")
    snr_txts[1].set_text(f"{ds.snr_e:.1f} dB")
    ax_snr.set_ylim(min(ds.snr_u, ds.snr_e, -5) - 3,
                    max(u_h, e_h, 10) + 12)


# ─────────────────────────────────────────────────────────────────────────────
# ANIMATION LOOP
# ─────────────────────────────────────────────────────────────────────────────
def animate(_frame):
    now = time.time()
    if not ds.paused:
        if ds.done:
            reset_episode()
            ds.last_step_t = now
        elif (now - ds.last_step_t) >= ds.step_delay:
            do_step()
            ds.last_step_t = now
            if ds.done:
                ds.paused = True
                btn_play.label.set_text("Play")
                mt["status"].set_text("Episode done")
                mt["status"].set_color("#ce93d8")
    _refresh_plots()
    return []

# ─────────────────────────────────────────────────────────────────────────────
# LAUNCH
# ─────────────────────────────────────────────────────────────────────────────
print("\nControls:")
print("  Play / Pause        toggle auto-stepping")
print("  Step                single-step while paused")
print("  Reset               restart episode from current start position")
print("  Speed slider        seconds per step (0.1 - 2.5)")
print("  Place User          click button then click map to move User (Bob)")
print("  Place Eve           click button then click map to move Eve")
print("  Place Drone XY      click button then click map to set drone start XY")
print("  Clear               cancel placement mode")
print("  Policy radio        switch agent policy live\n")

anim = FuncAnimation(
    fig, animate,
    interval=80,
    blit=False,
    cache_frame_data=False,
)

plt.show()
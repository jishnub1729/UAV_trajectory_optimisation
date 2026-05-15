"""
demo_headless.py
UAV Secure Communication — Headless Python API for MATLAB Integration

This module provides a clean, Matplotlib-free interface to the UAV secure
communication simulation. Designed to be imported by MATLAB's pyenv bridge.

Usage from MATLAB:
    py.importlib.import_module('demo_headless');
    py.demo_headless.reset_episode();
    result = py.demo_headless.do_step();
"""

import sys, os, pickle
import numpy as np

# ── Project root on sys.path ─────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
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
    raise FileNotFoundError(
        f"demo_data.pkl not found at {DATA_PATH}.\n"
        "  Run:  python train_and_save.py   first."
    )

print("[Headless] Loading demo data ...", end=" ", flush=True)
with open(DATA_PATH, "rb") as f:
    dd = pickle.load(f)
print("done.")

dataset   = dd["dataset"]
predictor = dd["predictor"]
cfg       = dd["config"]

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
# DEMO STATE
# ─────────────────────────────────────────────────────────────────────────────
class DemoState:
    def __init__(self):
        self.policy_name = POLICY_NAMES[0]
        self.user_idx = cfg["USER_IDX_TEST"]
        self.eve_idx  = cfg["EVE_IDX_TEST"]

        self.start_pos = np.array([300., 220., 55.], dtype=np.float32)
        self.user_pos  = dataset.user_positions[cfg["USER_IDX_TEST"]].copy()
        self.eve_pos   = dataset.eve_positions[cfg["EVE_IDX_TEST"]].copy()

        self.episode   = 0
        self.step_num  = 0
        self.obs_state = None
        self.done      = True

        self.stall_count  = 0
        self.STALL_THRESH = 3
        self.prev_pos     = None

        self.sec_hist   = []
        self.snr_u_hist = []
        self.snr_e_hist = []
        self.pos_hist   = []

        self.sec   = 0.0
        self.sec_raw = 0.0
        self.snr_u = 0.0
        self.snr_e = 0.0
        self.dist_bob = 0.0
        self.dist_eve = 0.0
        self.goal_reached = False
        self.pos   = self.start_pos.copy()

ds = DemoState()

# ─────────────────────────────────────────────────────────────────────────────
# ANTI-STALL HELPER
# ─────────────────────────────────────────────────────────────────────────────
from environment import ACTIONS as _ENV_ACTIONS

def _action_toward_user():
    """Return the action index that moves drone toward user, avoiding eve."""
    EVE_SAFE_RADIUS = 50.0
    uav  = env.uav_pos.copy()
    user = ds.user_pos.copy()
    eve  = ds.eve_pos.copy()

    best_a, best_score = 0, -np.inf
    for a in range(len(_ENV_ACTIONS)):
        if a == 6:
            continue
        trial = uav + _ENV_ACTIONS[a]
        trial[0] = np.clip(trial[0], ENV_X_MIN + 1, ENV_X_MAX - 1)
        trial[1] = np.clip(trial[1], ENV_Y_MIN + 1, ENV_Y_MAX - 1)
        trial[2] = np.clip(trial[2], UAV_Z_MIN,     UAV_Z_MAX)
        moved = trial - uav
        if np.linalg.norm(moved) < 0.1:
            continue
        d_user_new = np.linalg.norm(user[:2] - trial[:2])
        d_eve_new  = np.linalg.norm(eve[:2]  - trial[:2])
        score = -d_user_new
        if d_eve_new < EVE_SAFE_RADIUS:
            score -= (EVE_SAFE_RADIUS - d_eve_new) * 8.0
        score += 0.4 * d_eve_new
        if score > best_score:
            best_score, best_a = score, a
    return best_a


# ─────────────────────────────────────────────────────────────────────────────
# INTERNAL HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _apply_positions_to_dataset():
    """Write current positions into the dataset arrays."""
    dataset.user_positions[ds.user_idx] = ds.user_pos.copy()
    dataset.eve_positions[ds.eve_idx]   = ds.eve_pos.copy()


# ─────────────────────────────────────────────────────────────────────────────
# EPISODE MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────
def reset_episode():
    """Start a fresh episode using the current movable positions."""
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
    ds.pos   = ds.start_pos.copy()
    ds.sec   = 0.0
    ds.snr_u = 0.0
    ds.snr_e = 0.0


def do_step():
    """Execute one environment step. Returns state dict (native Python types).

    Anti-stall logic: if the policy produces no displacement for
    STALL_THRESH consecutive steps, override with a move-toward-user action.
    """
    if ds.done:
        return get_state()

    pol    = POLICIES[ds.policy_name]
    action = pol(ds.obs_state)

    # Anti-stall override
    if ds.prev_pos is not None:
        displacement = np.linalg.norm(env.uav_pos - ds.prev_pos)
        if displacement < 0.5:
            ds.stall_count += 1
        else:
            ds.stall_count = 0

    if action == 6 or ds.stall_count >= ds.STALL_THRESH:
        action = _action_toward_user()
        ds.stall_count = 0

    ds.prev_pos = env.uav_pos.copy()
    ds.obs_state, _, ds.done, m = env.step(action)

    ds.step_num += 1
    ds.sec   = float(m.get("secrecy_rate_pos", max(m["secrecy_rate"], 0.0)))
    ds.sec_raw = float(m["secrecy_rate"])         # unclamped (can be negative)
    ds.snr_u = float(m["snr_user_db"])
    ds.snr_e = float(m["snr_eve_db"])
    ds.dist_bob = float(m.get("dist_bob", 0.0))
    ds.dist_eve = float(m.get("dist_eve", 0.0))
    ds.goal_reached = bool(m.get("goal_reached", False))
    ds.pos   = env.uav_pos.copy()

    ds.sec_hist.append(ds.sec)
    ds.snr_u_hist.append(ds.snr_u)
    ds.snr_e_hist.append(ds.snr_e)
    ds.pos_hist.append([float(ds.pos[0]), float(ds.pos[1]), float(ds.pos[2])])

    return get_state()


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API — returns native Python types for clean MATLAB conversion
# ─────────────────────────────────────────────────────────────────────────────

def get_state():
    """Return dict with all current metrics (all values are float/int/str)."""
    return {
        "pos_x":        float(ds.pos[0]),
        "pos_y":        float(ds.pos[1]),
        "pos_z":        float(ds.pos[2]),
        "secrecy_rate":     float(ds.sec),
        "secrecy_rate_raw": float(ds.sec_raw),
        "snr_user_db":  float(ds.snr_u),
        "snr_eve_db":   float(ds.snr_e),
        "dist_bob":     float(ds.dist_bob),
        "dist_eve":     float(ds.dist_eve),
        "goal_reached": int(ds.goal_reached),
        "step_num":     int(ds.step_num),
        "episode":      int(ds.episode),
        "done":         int(ds.done),          # 0 or 1 for MATLAB
        "policy_name":  str(ds.policy_name),
        "max_steps":    int(cfg["MAX_STEPS"]),
        "user_x":       float(ds.user_pos[0]),
        "user_y":       float(ds.user_pos[1]),
        "user_z":       float(ds.user_pos[2]),
        "eve_x":        float(ds.eve_pos[0]),
        "eve_y":        float(ds.eve_pos[1]),
        "eve_z":        float(ds.eve_pos[2]),
        "start_x":      float(ds.start_pos[0]),
        "start_y":      float(ds.start_pos[1]),
        "start_z":      float(ds.start_pos[2]),
    }


def get_trajectory():
    """Return flight trail as dict of three flat lists {x, y, z}."""
    if not ds.pos_hist:
        return {"x": [], "y": [], "z": []}
    xs = [p[0] for p in ds.pos_hist]
    ys = [p[1] for p in ds.pos_hist]
    zs = [p[2] for p in ds.pos_hist]
    return {"x": xs, "y": ys, "z": zs}


def get_history():
    """Return metric history as dict of flat lists."""
    return {
        "secrecy":  list(ds.sec_hist),
        "snr_user": list(ds.snr_u_hist),
        "snr_eve":  list(ds.snr_e_hist),
    }


def set_policy(name):
    """Switch the active policy. Returns 1 on success, 0 on failure."""
    name = str(name)
    if name in POLICIES:
        ds.policy_name = name
        return 1
    return 0


def set_user_pos(x, y):
    """Move User (Bob) to new XY and reset episode."""
    ds.user_pos = np.array([float(x), float(y), 1.5], dtype=np.float32)
    reset_episode()


def set_eve_pos(x, y, z=1.5):
    """Move Eve to new XYZ and reset episode."""
    ds.eve_pos = np.array([float(x), float(y), float(z)], dtype=np.float32)
    reset_episode()


def set_drone_start(x, y, z):
    """Set UAV starting position and reset episode."""
    ds.start_pos = np.array([float(x), float(y), float(z)], dtype=np.float32)
    reset_episode()


def get_policy_names():
    """Return list of available policy name strings."""
    return POLICY_NAMES


def get_env_bounds():
    """Return environment spatial limits as dict of floats."""
    return {
        "x_min": float(ENV_X_MIN), "x_max": float(ENV_X_MAX),
        "y_min": float(ENV_Y_MIN), "y_max": float(ENV_Y_MAX),
        "z_min": float(UAV_Z_MIN), "z_max": float(UAV_Z_MAX),
    }


def get_max_steps():
    """Return max steps per episode as int."""
    return int(cfg["MAX_STEPS"])


# ── Prime the first episode on module load ────────────────────────────────────
reset_episode()
print("[Headless] Backend ready. Waiting for MATLAB commands.")

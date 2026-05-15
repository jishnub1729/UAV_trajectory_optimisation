"""
demo/train_and_save.py
Runs the full training pipeline (same as main.py) and saves everything the
live demo needs to disk — so the demo can load instantly without retraining.

Saves to demo/saved/:
  demo_data.pkl  —  dataset, predictor, DQN weights, heatmap, config
"""

import sys, os, pickle, time
import numpy as np

# Allow imports from the project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from deepmimo_sim import DeepMIMODataset
from environment  import UAVSecureEnv, N_ACTIONS
from ml_models    import DQNAgent, SecrecyRatePredictor
from optimizer    import build_supervised_dataset, compute_secrecy_heatmap

# ── Hyperparameters (keep in sync with main.py) ───────────────────────────────
N_USERS       = 80
N_EVES        = 20
MAX_STEPS     = 100
DQN_EPISODES  = 1500
SUPERVISED_N  = 1000
USER_IDX_TEST = 12
EVE_IDX_TEST  = 5
HEATMAP_Z     = 55.0
HEATMAP_GRID  = 25      # Slightly finer grid for demo visuals (25×25 = 625 pts)
SEED          = 42

SAVE_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(SAVE_DIR, exist_ok=True)

np.random.seed(SEED)

print("=" * 65)
print("  UAV Demo — Training & Saving")
print("=" * 65)

# ── 1. Dataset ────────────────────────────────────────────────────────────────
print("\n[1/5] Initialising DeepMIMO dataset …")
dataset = DeepMIMODataset(n_users=N_USERS, n_eves=N_EVES, seed=SEED)

# ── 2. Supervised predictor ───────────────────────────────────────────────────
print("\n[2/5] Training secrecy-rate predictor …")
env_pre = UAVSecureEnv(dataset, max_steps=MAX_STEPS, seed=SEED)
X, y    = build_supervised_dataset(env_pre, n_samples=SUPERVISED_N, seed=7)
predictor = SecrecyRatePredictor()
predictor.fit(X, y)

# ── 3. DQN training ───────────────────────────────────────────────────────────
print(f"\n[3/5] Training DQN agent ({DQN_EPISODES} episodes) …")
env_train = UAVSecureEnv(dataset, max_steps=MAX_STEPS, seed=SEED + 1)
agent = DQNAgent(
    state_dim          = UAVSecureEnv.STATE_DIM,
    n_actions          = N_ACTIONS,
    lr                 = 5e-4,
    gamma              = 0.95,
    eps_start          = 1.0,
    eps_end            = 0.05,
    eps_decay          = 2500,
    target_update_freq = 150,
    batch_size         = 64,
    buffer_size        = 15_000,
    seed               = SEED,
)
t0 = time.time()
agent.train(env_train, n_episodes=DQN_EPISODES, verbose=True)
print(f"  Done in {time.time()-t0:.1f}s")

# ── 4. Heatmap ────────────────────────────────────────────────────────────────
print(f"\n[4/5] Computing secrecy-rate heatmap ({HEATMAP_GRID}² grid) …")
env_hm = UAVSecureEnv(dataset, max_steps=MAX_STEPS, seed=SEED + 99)
xx, yy, heat = compute_secrecy_heatmap(
    env_hm, USER_IDX_TEST, EVE_IDX_TEST,
    z_fixed=HEATMAP_Z, grid_n=HEATMAP_GRID
)

# ── 5. Save everything ────────────────────────────────────────────────────────
print("\n[5/5] Saving demo data …")
demo_data = {
    "dataset":      dataset,
    "predictor":    predictor,
    "agent_layers": agent.online.layers,   # List of [W, b] pairs — all we need
    "heatmap":      {"xx": xx, "yy": yy, "heat": heat, "z": HEATMAP_Z},
    "config": {
        "N_USERS":       N_USERS,
        "N_EVES":        N_EVES,
        "MAX_STEPS":     MAX_STEPS,
        "SEED":          SEED,
        "USER_IDX_TEST": USER_IDX_TEST,
        "EVE_IDX_TEST":  EVE_IDX_TEST,
    },
}

save_path = os.path.join(SAVE_DIR, "demo_data.pkl")
with open(save_path, "wb") as f:
    pickle.dump(demo_data, f)

print(f"  Saved -> {save_path}")
print("\n[OK] Run  python demo/demo.py  to launch the live demo.")

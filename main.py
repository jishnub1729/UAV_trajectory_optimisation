"""
main.py
UAV Trajectory Optimisation for Secure Wireless Communication
  — Full simulation pipeline using the DeepMIMO dataset framework —

Steps:
  1. Initialise DeepMIMO O1 scenario dataset
  2. Build supervised dataset → train SecrecyRatePredictor (sklearn MLP)
  3. Train DQN agent in the UAV secure-comms environment
  4. Run all four policies (DQN / Greedy / Random / Fixed) on a test episode
  5. Compute secrecy-rate heatmap
  6. Generate all visualisations
  7. Print summary table
"""

import sys, os, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from deepmimo_sim import DeepMIMODataset
from environment  import UAVSecureEnv, N_ACTIONS
from ml_models    import DQNAgent, SecrecyRatePredictor
from optimizer    import (build_supervised_dataset, run_trajectory,
                          compute_secrecy_heatmap,
                          random_policy, fixed_policy,
                          state_based_greedy_policy_factory,
                          oracle_greedy_policy_factory)
from visualizer   import plot_all


# ─────────────────────────────────────────────────────────────────────────────
# Hyper-parameters
# ─────────────────────────────────────────────────────────────────────────────
N_USERS          = 80
N_EVES           = 20
MAX_STEPS        = 100
DQN_EPISODES     = 1500
SUPERVISED_N     = 1000
USER_IDX_TEST    = 12
EVE_IDX_TEST     = 5
HEATMAP_Z        = 55.0
HEATMAP_GRID     = 15
SEED             = 42

np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("  UAV Secure Communication — DeepMIMO Simulation Framework")
print("=" * 65)

# ── 1. Dataset ────────────────────────────────────────────────────────────────
print("\n[1/7] Loading DeepMIMO O1 scenario …")
dataset = DeepMIMODataset(n_users=N_USERS, n_eves=N_EVES, seed=SEED)

# ── 2. Supervised Predictor ───────────────────────────────────────────────────
print("\n[2/7] Building supervised dataset for Secrecy-Rate Predictor …")
env_pre = UAVSecureEnv(dataset, max_steps=MAX_STEPS, seed=SEED)
X, y    = build_supervised_dataset(env_pre, n_samples=SUPERVISED_N, seed=7)

predictor = SecrecyRatePredictor()
predictor.fit(X, y)

# Quick sanity check
y_pred = predictor.predict(X[:20])
r2     = float(1 - np.sum((y[:20] - y_pred)**2) / (np.sum((y[:20] - y[:20].mean())**2) + 1e-9))
print(f"  Predictor R² on first 20 train samples: {r2:.3f}")

# ── 3. DQN Training ───────────────────────────────────────────────────────────
print(f"\n[3/7] Training DQN agent ({DQN_EPISODES} episodes) …")
env_train = UAVSecureEnv(dataset, max_steps=MAX_STEPS, seed=SEED + 1)
agent     = DQNAgent(
    state_dim         = UAVSecureEnv.STATE_DIM,
    n_actions         = N_ACTIONS,
    lr                = 5e-4,
    gamma             = 0.95,
    eps_start         = 1.0,
    eps_end           = 0.05,
    eps_decay         = 2500,
    target_update_freq= 150,
    batch_size        = 64,
    buffer_size       = 15_000,
    seed              = SEED,
)
t0            = time.time()
train_result  = agent.train(env_train, n_episodes=DQN_EPISODES, verbose=True)
print(f"  Training time: {time.time() - t0:.1f}s")

# ── 4. Run test trajectories ──────────────────────────────────────────────────
print(f"\n[4/7] Running test trajectories (user={USER_IDX_TEST}, eve={EVE_IDX_TEST}) …")
env_test = UAVSecureEnv(dataset, max_steps=MAX_STEPS, seed=SEED + 99)

# Fix a shared start position so comparison is fair
env_test.reset(user_idx=USER_IDX_TEST, eve_idx=EVE_IDX_TEST)
start_pos = np.array([300.0, 220.0, 55.0], dtype=np.float32)

def dqn_policy(state):
    return agent.select_action(state, greedy=True)

# Fair comparison: uses same state representation and predictor as DQN
greedy_policy        = state_based_greedy_policy_factory(env_test, predictor)
# Upper-bound reference: has oracle access to exact secrecy metrics
oracle_greedy_policy = oracle_greedy_policy_factory(env_test)

policies = {
    "dqn":          dqn_policy,
    "greedy":       greedy_policy,
    "greedy_oracle": oracle_greedy_policy,
    "random":       random_policy,
    "fixed":        fixed_policy,
}

all_results = {}
for name, pol in policies.items():
    r = run_trajectory(env_test, pol,
                       user_idx=USER_IDX_TEST, eve_idx=EVE_IDX_TEST,
                       start_pos=start_pos.copy())
    all_results[name] = r
    print(f"  {name:10s}  mean_sec={r['secrecy_rates'].mean():.3f}  "
          f"mean_user_rate={r['rate_user'].mean()/1e9:.3f} Gbps")

all_results["user_idx"] = USER_IDX_TEST
all_results["eve_idx"]  = EVE_IDX_TEST

# ── 5. Secrecy heatmap ────────────────────────────────────────────────────────
print(f"\n[5/7] Computing secrecy-rate heatmap (z={HEATMAP_Z} m, grid={HEATMAP_GRID}²) …")
xx, yy, heat = compute_secrecy_heatmap(
    env_test, USER_IDX_TEST, EVE_IDX_TEST,
    z_fixed=HEATMAP_Z, grid_n=HEATMAP_GRID)

# ── 6. Visualisations ─────────────────────────────────────────────────────────
print("\n[6/7] Generating visualisations …")
fig_paths = plot_all(
    train_result, predictor,
    all_results, dataset,
    xx, yy, heat,
    USER_IDX_TEST, EVE_IDX_TEST, HEATMAP_Z,
)

# ── 7. Summary table ──────────────────────────────────────────────────────────
print("\n[7/7] Performance Summary")
print("─" * 84)
print(f"{'Policy':<22} {'Mean Sec. Rate':>16} {'Mean User Rate':>16} {'Mean Eve Rate':>16}")
print(f"{'':22} {'(bits/s/Hz)':>16} {'(Gbps)':>16} {'(Gbps)':>16}")
print("─" * 84)
labels_map = {
    "dqn":           ("DQN (Ours)",              "✓ Fair"),
    "greedy":        ("Greedy (State-based)",     "✓ Fair"),
    "greedy_oracle": ("Greedy (Oracle)*",         "Reference"),
    "random":        ("Random Walk",              "✓ Baseline"),
    "fixed":         ("Fixed Hover",              "✓ Baseline"),
}
for name in ["dqn", "greedy", "greedy_oracle", "random", "fixed"]:
    r = all_results[name]
    label, status = labels_map[name]
    ms  = r["secrecy_rates"].mean()
    mru = r["rate_user"].mean() / 1e9
    mre = r["rate_eve"].mean()  / 1e9
    print(f"{label:<22} {ms:>16.4f} {mru:>16.4f} {mre:>16.4f}  {status}")
print("─" * 84)
print("* Oracle greedy has access to perfect metrics — for reference only.")

# Improvement over fixed baseline
dqn_sec   = all_results["dqn"]["secrecy_rates"].mean()
fixed_sec = all_results["fixed"]["secrecy_rates"].mean()
if fixed_sec > 0:
    improvement = (dqn_sec - fixed_sec) / fixed_sec * 100
    print(f"\nDQN improvement over Fixed: {improvement:+.1f}%")

print(f"\nAll figures saved to: {os.path.join(os.path.dirname(__file__), 'results')}/")
print("Done ✓")

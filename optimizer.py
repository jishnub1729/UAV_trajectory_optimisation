"""
optimizer.py
Trajectory optimisation strategies:
  1. DQN-based (trained agent)
  2. State-based greedy (fair baseline — uses same information as DQN)
  3. Oracle greedy (upper-bound reference — has perfect metric access)
  4. Random walk (baseline)
  5. Fixed hover (baseline)
  6. Dataset construction for the supervised predictor
"""

import numpy as np
from environment import UAVSecureEnv, ACTIONS, N_ACTIONS
from ml_models  import DQNAgent, SecrecyRatePredictor
from deepmimo_sim import ENV_X_MIN, ENV_X_MAX, ENV_Y_MIN, ENV_Y_MAX, UAV_Z_MIN, UAV_Z_MAX


# ─────────────────────────────────────────────────────────────────────────────
# Baseline policies
# ─────────────────────────────────────────────────────────────────────────────

def random_policy(_state: np.ndarray) -> int:
    """Uniformly random action."""
    return int(np.random.randint(N_ACTIONS))


def fixed_policy(_state: np.ndarray) -> int:
    """Always hover (action 6)."""
    return 6


def greedy_policy_factory(env: UAVSecureEnv):
    """Alias for oracle_greedy_policy_factory (kept for backwards compatibility)."""
    return oracle_greedy_policy_factory(env)


def state_based_greedy_policy_factory(env: UAVSecureEnv,
                                       predictor: SecrecyRatePredictor):
    """
    Returns a **fair** greedy policy that evaluates all neighbours using the
    trained SecrecyRatePredictor — the exact same information source and
    representation (clipped channel features, normalised position) that the
    DQN agent receives.  This enables a fair apples-to-apples comparison
    between the learned DQN policy and the greedy heuristic.
    """
    def greedy_state(state: np.ndarray) -> int:
        pos0 = env.uav_pos.copy()
        best_a, best_r = 6, -np.inf
        for a in range(N_ACTIONS):
            trial = pos0 + ACTIONS[a]
            trial = np.clip(trial,
                            [ENV_X_MIN, ENV_Y_MIN, UAV_Z_MIN],
                            [ENV_X_MAX, ENV_Y_MAX, UAV_Z_MAX])
            env.uav_pos = trial.astype(np.float32)
            trial_state = env._build_state()          # same representation as DQN
            pred_sec = float(predictor.predict(trial_state.reshape(1, -1))[0])
            if pred_sec > best_r:
                best_r, best_a = pred_sec, a
        env.uav_pos = pos0  # restore
        return best_a
    return greedy_state


def oracle_greedy_policy_factory(env: UAVSecureEnv):
    """
    Returns an oracle greedy policy that evaluates all neighbours by calling
    ``env._compute_metrics()`` directly, giving it exact secrecy-rate values
    for every candidate action.

    **Upper-bound reference only** — this policy has perfect metric access
    that is unavailable to any deployed agent (including the DQN).  Use
    ``state_based_greedy_policy_factory`` for a fair comparison.
    """
    def greedy_oracle(state: np.ndarray) -> int:
        pos0   = env.uav_pos.copy()
        best_a, best_r = 6, -np.inf
        for a in range(N_ACTIONS):
            # Temporarily move
            trial = pos0 + ACTIONS[a]
            trial = np.clip(trial,
                            [ENV_X_MIN, ENV_Y_MIN, UAV_Z_MIN],
                            [ENV_X_MAX, ENV_Y_MAX, UAV_Z_MAX])
            env.uav_pos = trial.astype(np.float32)
            m = env._compute_metrics()
            if m["secrecy_rate"] > best_r:
                best_r, best_a = m["secrecy_rate"], a
        env.uav_pos = pos0  # restore
        return best_a
    return greedy_oracle


# ─────────────────────────────────────────────────────────────────────────────
# Dataset builder for the supervised predictor
# ─────────────────────────────────────────────────────────────────────────────

def build_supervised_dataset(env: UAVSecureEnv,
                              n_samples: int = 3000,
                              seed: int = 7) -> tuple:
    """
    Randomly sample (UAV position, user, eavesdropper) triplets and
    compute the resulting secrecy rate.  Returns (X, y).
    """
    rng = np.random.default_rng(seed)
    from deepmimo_sim import (ENV_X_MIN, ENV_X_MAX, ENV_Y_MIN, ENV_Y_MAX,
                               UAV_Z_MIN, UAV_Z_MAX)
    from environment import matched_filter_snr, secrecy_rate
    from deepmimo_sim import dbm_to_watts, TX_POWER_DBM, NOISE_DBM

    tx_w = dbm_to_watts(TX_POWER_DBM)
    n0_w = dbm_to_watts(NOISE_DBM)

    X, y = [], []
    print(f"[Optimizer] Building supervised dataset ({n_samples} samples) …")
    for i in range(n_samples):
        uav = np.array([
            rng.uniform(ENV_X_MIN + 10, ENV_X_MAX - 10),
            rng.uniform(ENV_Y_MIN + 10, ENV_Y_MAX - 10),
            rng.uniform(UAV_Z_MIN, UAV_Z_MAX),
        ], dtype=np.float32)
        u_idx = int(rng.integers(0, env.ds.n_users))
        e_idx = int(rng.integers(0, env.ds.n_eves))
        data  = env.ds.get_channels(uav, u_idx, e_idx)

        snr_u = matched_filter_snr(data["H_user"], tx_w, n0_w)
        snr_e = matched_filter_snr(data["H_eve"],  tx_w, n0_w)
        sec   = secrecy_rate(snr_u, snr_e)

        fu = env.ds.channel_features(data["H_user"])
        fe = env.ds.channel_features(data["H_eve"])

        norm_x = (uav[0] - ENV_X_MIN)  / (ENV_X_MAX - ENV_X_MIN)
        norm_y = (uav[1] - ENV_Y_MIN)  / (ENV_Y_MAX - ENV_Y_MIN)
        norm_z = (uav[2] - UAV_Z_MIN)  / (UAV_Z_MAX - UAV_Z_MIN)

        u_pos  = data["user_pos"]
        e_pos  = data["eve_pos"]
        un_x   = (u_pos[0] - ENV_X_MIN) / (ENV_X_MAX - ENV_X_MIN)
        un_y   = (u_pos[1] - ENV_Y_MIN) / (ENV_Y_MAX - ENV_Y_MIN)
        en_x   = (e_pos[0] - ENV_X_MIN) / (ENV_X_MAX - ENV_X_MIN)
        en_y   = (e_pos[1] - ENV_Y_MIN) / (ENV_Y_MAX - ENV_Y_MIN)

        row = np.concatenate([[norm_x, norm_y, norm_z],
                               fu, fe,
                               [un_x, un_y, en_x, en_y]])
        X.append(row)
        y.append(sec)

        if (i + 1) % 500 == 0:
            print(f"  … {i+1}/{n_samples}")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Trajectory runner:  execute policy and collect full metrics
# ─────────────────────────────────────────────────────────────────────────────

def run_trajectory(env: UAVSecureEnv, policy_fn,
                   user_idx: int = 0, eve_idx: int = 0,
                   start_pos: np.ndarray = None) -> dict:
    """
    Run one full episode with the given policy.
    Returns a dict of trajectory arrays and per-step metrics.
    """
    state = env.reset(user_idx=user_idx, eve_idx=eve_idx)
    if start_pos is not None:
        env.uav_pos = start_pos.copy()
        state = env._build_state()

    done     = False
    steps    = []
    positions = [env.uav_pos.copy()]

    while not done:
        action          = policy_fn(state)
        state, rew, done, m = env.step(action)
        m["action"]     = action
        m["reward"]     = rew
        steps.append(m)
        positions.append(env.uav_pos.copy())

    traj = np.array(positions)
    return {
        "trajectory":    traj,
        "secrecy_rates": np.array([s["secrecy_rate"]  for s in steps]),
        "rate_user":     np.array([s["rate_user_bps"] for s in steps]),
        "rate_eve":      np.array([s["rate_eve_bps"]  for s in steps]),
        "snr_user_db":   np.array([s["snr_user_db"]   for s in steps]),
        "snr_eve_db":    np.array([s["snr_eve_db"]    for s in steps]),
        "rewards":       np.array([s["reward"]        for s in steps]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Secrecy-rate heatmap builder (for visualiser)
# ─────────────────────────────────────────────────────────────────────────────

def compute_secrecy_heatmap(env: UAVSecureEnv,
                             user_idx: int, eve_idx: int,
                             z_fixed: float = 50.0,
                             grid_n: int = 30) -> tuple:
    """
    Compute secrecy rate on a 2D (x, y) grid at fixed altitude z_fixed.
    Returns (xx, yy, heat) for imshow / contourf.
    """
    from deepmimo_sim import (ENV_X_MIN, ENV_X_MAX, ENV_Y_MIN, ENV_Y_MAX,
                               dbm_to_watts, TX_POWER_DBM, NOISE_DBM)
    from environment  import matched_filter_snr, secrecy_rate

    tx_w = dbm_to_watts(TX_POWER_DBM)
    n0_w = dbm_to_watts(NOISE_DBM)

    xs = np.linspace(ENV_X_MIN + 10, ENV_X_MAX - 10, grid_n)
    ys = np.linspace(ENV_Y_MIN + 10, ENV_Y_MAX - 10, grid_n)
    xx, yy = np.meshgrid(xs, ys)
    heat   = np.zeros_like(xx)

    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            uav = np.array([x, y, z_fixed], dtype=np.float32)
            d   = env.ds.get_channels(uav, user_idx, eve_idx)
            su  = matched_filter_snr(d["H_user"], tx_w, n0_w)
            se  = matched_filter_snr(d["H_eve"],  tx_w, n0_w)
            heat[i, j] = secrecy_rate(su, se)

    return xx, yy, heat

"""
environment.py
UAV secure-communication environment.
Models the UAV as a movable 3D transmitter; computes SNR, achievable rate,
and secrecy rate for a legitimate user in the presence of an eavesdropper.

Reward = R_sec + R_dist + R_alt - P_eve - P_step + B_goal
  R_sec   : unclamped secrecy rate (can go negative = security breach)
  R_dist  : reward for reducing distance to Bob (direction incentive)
  R_alt   : altitude advantage reward (climbing away from Eve)
  P_eve   : inverse-square penalty near Eve (gravity-well effect)
  P_step  : small per-step cost (prevents infinite hovering)
  B_goal  : massive one-time bonus when UAV reaches Bob (early termination)
"""

import numpy as np
from deepmimo_sim import (
    DeepMIMODataset, dbm_to_watts, TX_POWER_DBM, NOISE_DBM,
    NUM_ANTENNAS, NUM_SUBCARRIERS, BANDWIDTH_HZ,
    ENV_X_MIN, ENV_X_MAX, ENV_Y_MIN, ENV_Y_MAX,
    UAV_Z_MIN, UAV_Z_MAX
)

TX_POWER_W  = dbm_to_watts(TX_POWER_DBM)
NOISE_W     = dbm_to_watts(NOISE_DBM)

# ─────────────────────────────────────────────────────────────────────────────
# Reward-shaping constants
# ─────────────────────────────────────────────────────────────────────────────
EVE_DANGER_RADIUS  = 50.0    # metres — visual red sphere in MATLAB
EVE_PENALTY_GATE   = 200.0   # metres — penalty is ZERO beyond this distance
EVE_PENALTY_K      = 80000.0 # inverse-square scaling factor K:  P_eve = K / d^2
GOAL_RADIUS        = 25.0    # metres — episode ends when UAV is this close to Bob
SECRECY_REWARD_RANGE = 300.0 # metres — secrecy reward only awarded within this range of Bob
STEP_PENALTY       = -0.02   # per-step cost to discourage long arcing paths
GOAL_BONUS         = 100.0   # one-time reward for reaching Bob
ALT_ADV_SCALE      = 0.02    # scaling factor for altitude advantage reward
REVERSAL_PENALTY  = -2.0    # penalty for undoing previous action (anti-chatter)
STAG_WINDOW       = 4      # steps without progress before stagnation penalty
STAG_PENALTY_RATE = -0.7    # penalty multiplier per stagnation window

# Opposite action pairs: {action_idx: opposite_action_idx}
#   0(+x)<->1(-x),  2(+y)<->3(-y),  4(+z)<->5(-z),  6(hover) has no opposite
ACTION_OPPOSITES  = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}

# Discrete action space: +/-x, +/-y, +/-z, hover
STEP_M      = 15.0    # metres per action step
ACTIONS     = np.array([
    [ STEP_M,      0,      0],   # 0: +x
    [-STEP_M,      0,      0],   # 1: -x
    [     0,  STEP_M,      0],   # 2: +y
    [     0, -STEP_M,      0],   # 3: -y
    [     0,      0,  STEP_M],   # 4: +z (ascend)
    [     0,      0, -STEP_M],   # 5: -z (descend)
    [     0,      0,      0],   # 6: hover
], dtype=np.float32)
N_ACTIONS   = len(ACTIONS)


# ─────────────────────────────────────────────────────────────────────────────
# Communication metrics
# ─────────────────────────────────────────────────────────────────────────────

def matched_filter_snr(H: np.ndarray, tx_power_w: float,
                       noise_w: float) -> float:
    """
    SNR using maximum-ratio transmission (MRT) beamforming.
    Averaged over subcarriers: SNR = (P/K*N0) sum_k ||h_k||^2
    """
    snr_sum = 0.0
    for k in range(NUM_SUBCARRIERS):
        hk  = H[:, k]
        snr_sum += (tx_power_w / (NUM_SUBCARRIERS * noise_w)) * \
                   float(np.real(hk.conj() @ hk))
    return snr_sum

def achievable_rate(snr: float) -> float:
    """Shannon capacity (bits/s/Hz)."""
    return float(BANDWIDTH_HZ * np.log2(1.0 + max(snr, 0.0)))

def secrecy_rate(snr_user: float, snr_eve: float) -> float:
    """Physical-layer secrecy rate (bits/s/Hz).

    NOT clamped to zero — negative values indicate a security breach
    where Eve's link is stronger than Bob's.  This lets the DQN agent
    perceive the severity of insecure positions.
    """
    return float(
        np.log2(1.0 + max(snr_user, 0.0)) -
        np.log2(1.0 + max(snr_eve,  0.0))
    )

def secrecy_rate_clamped(snr_user: float, snr_eve: float) -> float:
    """Clamped secrecy rate for display purposes (non-negative)."""
    return max(secrecy_rate(snr_user, snr_eve), 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# UAV Environment  (gym-compatible interface)
# ─────────────────────────────────────────────────────────────────────────────

class UAVSecureEnv:
    """
    Episodic RL environment for UAV secure communication.

    State  : [uav_x, uav_y, uav_z (normalised),           3
              channel_features_user (6),                     6
              channel_features_eve (6),                      6
              user_x, user_y (normalised),                   2
              eve_x,  eve_y  (normalised),                   2
              rel_eve_x, rel_eve_y, rel_eve_z (normalised),  3
              last_action_normalised]                         1
                                                       Total: 23-dim

    Action : discrete, 7 choices (see ACTIONS)
    Reward : R_sec + R_dist + R_alt - P_eve - P_step - P_rev - P_stag + B_goal
    """

    STATE_DIM = 23   # 22 + 1 last-action index (normalised)

    def __init__(self, dataset: DeepMIMODataset,
                 max_steps: int = 100, seed: int = 0):
        self.ds        = dataset
        self.max_steps = max_steps
        self.rng       = np.random.default_rng(seed)

        # Will be set on reset()
        self.uav_pos   : np.ndarray = np.zeros(3)
        self.user_idx  : int = 0
        self.eve_idx   : int = 0
        self.step_count: int = 0

        # Distance tracking for direction reward
        self._prev_dist_bob: float = 0.0
        self._prev_dist_eve: float = 0.0

        # Anti-oscillation tracking
        self._last_action: int = 6          # default: hover (no opposite)
        self._stag_counter: int = 0         # stagnation window counter
        self._min_dist_bob_window: float = np.inf  # best dist in current window
        self._window_step: int = 0          # steps within current window

        # Trajectory log (reset each episode)
        self.trajectory: list = []
        self.metrics_log: list = []

        # Pre-compute environment normalization constants
        self._x_range = ENV_X_MAX - ENV_X_MIN
        self._y_range = ENV_Y_MAX - ENV_Y_MIN
        self._z_range = UAV_Z_MAX - UAV_Z_MIN

    # ── Normalisation helpers ─────────────────────────────────────────────────
    def _norm_pos(self, pos: np.ndarray) -> np.ndarray:
        return np.array([
            (pos[0] - ENV_X_MIN) / self._x_range,
            (pos[1] - ENV_Y_MIN) / self._y_range,
            (pos[2] - UAV_Z_MIN) / self._z_range,
        ], dtype=np.float32)

    # ── State builder ─────────────────────────────────────────────────────────
    def _build_state(self) -> np.ndarray:
        data  = self.ds.get_channels(self.uav_pos, self.user_idx, self.eve_idx)
        f_u   = self.ds.channel_features(data["H_user"])
        f_e   = self.ds.channel_features(data["H_eve"])

        uav_n  = self._norm_pos(self.uav_pos)
        user_n = self._norm_pos(data["user_pos"])[:2]
        eve_n  = self._norm_pos(data["eve_pos"])[:2]

        # Clip channel features to reasonable range for stability
        f_u = np.clip(f_u, -10, 10)
        f_e = np.clip(f_e, -10, 10)

        # Relative 3D vector from UAV to Eve (normalised by env dimensions)
        # Gives the DQN spatial awareness to steer away proactively
        # Clipped to [-1, 1] to prevent overpowering other state features
        eve_pos = data["eve_pos"]
        rel_eve = np.array([
            (self.uav_pos[0] - eve_pos[0]) / self._x_range,
            (self.uav_pos[1] - eve_pos[1]) / self._y_range,
            (self.uav_pos[2] - eve_pos[2]) / self._z_range,
        ], dtype=np.float32)
        rel_eve = np.clip(rel_eve, -1.0, 1.0)

        # Last action (normalised to [0, 1] range)
        last_act_norm = np.array([self._last_action / (N_ACTIONS - 1)],
                                dtype=np.float32)

        state = np.concatenate([uav_n, f_u, f_e, user_n, eve_n, rel_eve,
                                last_act_norm])
        return state.astype(np.float32)

    # ── Distance helpers ──────────────────────────────────────────────────────
    def _dist_to_bob(self) -> float:
        """3D Euclidean distance from UAV to Bob (User)."""
        bob_pos = self.ds.user_positions[self.user_idx]
        return float(np.linalg.norm(self.uav_pos - bob_pos))

    def _dist_to_eve(self) -> float:
        """3D Euclidean distance from UAV to Eve."""
        eve_pos = self.ds.eve_positions[self.eve_idx]
        return float(np.linalg.norm(self.uav_pos - eve_pos))

    # ── Metrics ───────────────────────────────────────────────────────────────
    def _compute_metrics(self) -> dict:
        data    = self.ds.get_channels(self.uav_pos, self.user_idx, self.eve_idx)
        snr_u   = matched_filter_snr(data["H_user"], TX_POWER_W, NOISE_W)
        snr_e   = matched_filter_snr(data["H_eve"],  TX_POWER_W, NOISE_W)
        rate_u  = achievable_rate(snr_u)
        rate_e  = achievable_rate(snr_e)
        sec     = secrecy_rate(snr_u, snr_e)        # unclamped (can be negative)
        sec_c   = max(sec, 0.0)                      # clamped for display
        d_bob   = self._dist_to_bob()
        d_eve   = self._dist_to_eve()
        return {
            "snr_user_db":      10 * np.log10(snr_u + 1e-12),
            "snr_eve_db":       10 * np.log10(snr_e  + 1e-12),
            "rate_user_bps":    rate_u,
            "rate_eve_bps":     rate_e,
            "secrecy_rate":     sec,        # unclamped — used for reward
            "secrecy_rate_pos": sec_c,      # clamped   — used for display
            "uav_pos":          self.uav_pos.copy(),
            "dist_bob":         d_bob,
            "dist_eve":         d_eve,
        }

    # ── reset() ───────────────────────────────────────────────────────────────
    def reset(self, user_idx: int = None, eve_idx: int = None) -> np.ndarray:
        # Random start inside the environment
        self.uav_pos = np.array([
            self.rng.uniform(ENV_X_MIN + 50, ENV_X_MAX - 50),
            self.rng.uniform(ENV_Y_MIN + 50, ENV_Y_MAX - 50),
            self.rng.uniform(UAV_Z_MIN + 10, UAV_Z_MAX - 10),
        ], dtype=np.float32)

        self.user_idx   = user_idx if user_idx is not None \
                          else int(self.rng.integers(0, self.ds.n_users))
        self.eve_idx    = eve_idx  if eve_idx  is not None \
                          else int(self.rng.integers(0, self.ds.n_eves))
        self.step_count = 0
        self.trajectory  = [self.uav_pos.copy()]
        self.metrics_log = []

        # Initialise distance tracking for direction & altitude rewards
        self._prev_dist_bob = self._dist_to_bob()
        self._prev_dist_eve = self._dist_to_eve()

        # Reset anti-oscillation state
        self._last_action = 6               # hover (neutral)
        self._stag_counter = 0
        self._min_dist_bob_window = self._prev_dist_bob
        self._window_step = 0

        return self._build_state()

    # ── step() ────────────────────────────────────────────────────────────────
    def step(self, action: int):
        """Execute one step with Hard-Avoidance + Anti-Oscillation reward:

            Reward = R_sec + R_dist + R_alt - P_eve - P_step
                     - P_rev - P_stag + B_goal

        Anti-oscillation additions:
          - P_rev:  -2.0 if action is exact opposite of last action
          - P_stag: -0.5 * counter, grows when no progress over 5-step window
        """
        delta         = ACTIONS[action]
        new_pos       = self.uav_pos + delta

        # Boundary clamping + penalty
        boundary_hit  = False
        new_pos[0]    = np.clip(new_pos[0], ENV_X_MIN + 1, ENV_X_MAX - 1)
        new_pos[1]    = np.clip(new_pos[1], ENV_Y_MIN + 1, ENV_Y_MAX - 1)
        new_pos[2]    = np.clip(new_pos[2], UAV_Z_MIN,     UAV_Z_MAX)
        if not np.allclose(new_pos, self.uav_pos + delta):
            boundary_hit = True

        self.uav_pos  = new_pos
        self.step_count += 1
        self.trajectory.append(self.uav_pos.copy())

        m       = self._compute_metrics()
        self.metrics_log.append(m)

        # ── Clipped Penalty Field + Anti-Oscillation Reward ─────────────────

        # 1. Secrecy reward — UNCLAMPED (negative = security breach)
        curr_dist_bob = m["dist_bob"]
        R_sec = m["secrecy_rate"]

        # 2. Direction reward: positive when closing distance to Bob
        R_dist = (self._prev_dist_bob - curr_dist_bob) * 0.25
        self._prev_dist_bob = curr_dist_bob

        # 3. Eve penalty: gated hard wall + inverse-square
        curr_dist_eve = m["dist_eve"]
        P_eve = 0.0
        if curr_dist_eve < EVE_DANGER_RADIUS:
            d_safe = max(curr_dist_eve, 1.0)
            P_eve = -(60.0 + (EVE_PENALTY_K / (d_safe * d_safe)))
        elif curr_dist_eve <= EVE_PENALTY_GATE:
            d_safe = max(curr_dist_eve, 1.0)
            P_eve = -EVE_PENALTY_K / (d_safe * d_safe)

        # 4. Altitude advantage: reward for increasing 3D distance from Eve
        R_alt = (curr_dist_eve - self._prev_dist_eve) * ALT_ADV_SCALE
        self._prev_dist_eve = curr_dist_eve

        # 5. Step penalty: constant cost per step
        P_step = STEP_PENALTY

        # 6. Reversal penalty: punish undoing the previous action
        P_rev = 0.0
        if REVERSAL_PENALTY != 0 and action in ACTION_OPPOSITES:
            if ACTION_OPPOSITES[action] == self._last_action:
                P_rev = REVERSAL_PENALTY

        # 7. Stagnation penalty: grows when no progress toward Bob
        self._window_step += 1
        self._min_dist_bob_window = min(self._min_dist_bob_window,
                                        curr_dist_bob)
        P_stag = 0.0
        if self._window_step >= STAG_WINDOW:
            # Check if drone reduced its best distance in this window
            if self._min_dist_bob_window >= (self._prev_dist_bob + 1.0):
                # No meaningful progress — increase stagnation counter
                self._stag_counter += 1
            else:
                # Made progress — reset counter
                self._stag_counter = max(0, self._stag_counter - 1)
            P_stag = STAG_PENALTY_RATE * self._stag_counter
            # Reset window
            self._window_step = 0
            self._min_dist_bob_window = curr_dist_bob

        # 8. Goal bonus: massive reward for reaching Bob
        B_goal = 0.0
        goal_reached = (curr_dist_bob < GOAL_RADIUS)
        if goal_reached:
            B_goal = GOAL_BONUS

        # 9. Boundary penalty
        P_boundary = -0.5 if boundary_hit else 0.0

        # Total reward
        reward = (R_sec + R_dist + R_alt + P_eve + P_step
                  + P_rev + P_stag + B_goal + P_boundary)

        # Update action memory
        self._last_action = action

        # ── Termination check ─────────────────────────────────────────────
        done = goal_reached or (self.step_count >= self.max_steps)

        # Add reward components to metrics for diagnostics
        m["goal_reached"]  = goal_reached
        m["reward_sec"]    = R_sec
        m["reward_dist"]   = R_dist
        m["reward_alt"]    = R_alt
        m["penalty_eve"]   = P_eve
        m["penalty_step"]  = P_step
        m["penalty_rev"]   = P_rev
        m["penalty_stag"]  = P_stag
        m["bonus_goal"]    = B_goal

        state = self._build_state()
        return state, float(reward), done, m

    # ── Evaluate a full trajectory ────────────────────────────────────────────
    def evaluate_policy(self, policy_fn, n_episodes: int = 20) -> dict:
        """Run n_episodes with policy_fn(state)->action; return aggregate stats."""
        all_sec, all_rate, all_traj = [], [], []
        for ep in range(n_episodes):
            s = self.reset()
            done = False
            ep_sec, ep_rate = [], []
            while not done:
                a = policy_fn(s)
                s, _, done, m = self.step(a)
                ep_sec.append(m["secrecy_rate"])
                ep_rate.append(m["rate_user_bps"])
            all_sec.append(np.mean(ep_sec))
            all_rate.append(np.mean(ep_rate))
            all_traj.append(np.array(self.trajectory))
        return {
            "mean_secrecy":   float(np.mean(all_sec)),
            "std_secrecy":    float(np.std(all_sec)),
            "mean_rate_bps":  float(np.mean(all_rate)),
            "trajectories":   all_traj,
        }

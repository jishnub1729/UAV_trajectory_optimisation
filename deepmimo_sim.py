"""
deepmimo_sim.py  –  Vectorised DeepMIMO-inspired channel simulator (O1 scenario)
"""
import numpy as np

# ── Physical constants ────────────────────────────────────────────────────────
FREQ_HZ         = 28e9
SPEED_LIGHT     = 3e8
WAVELENGTH      = SPEED_LIGHT / FREQ_HZ
TX_POWER_DBM    = 30.0
NOISE_DBM       = -90.0
BANDWIDTH_HZ    = 500e6
NUM_ANTENNAS    = 8
NUM_PATHS_MAX   = 3
NUM_SUBCARRIERS = 16

ENV_X_MIN, ENV_X_MAX = 0.0,  600.0
ENV_Y_MIN, ENV_Y_MAX = 0.0,  440.0
UAV_Z_MIN, UAV_Z_MAX = 20.0, 100.0

ETA_LOS, ETA_NLOS   = 1.0, 20.0
A_LOS,   B_LOS      = 9.61, 0.16

_k_vec = np.arange(NUM_SUBCARRIERS, dtype=np.float32)
_n_vec = np.arange(NUM_ANTENNAS,    dtype=np.float32)

# ── Helpers ───────────────────────────────────────────────────────────────────
def dbm_to_watts(dbm): return 10 ** ((dbm - 30) / 10)

def fspl_db(d):
    d = max(float(d), 0.1)
    return 20*np.log10(d) + 20*np.log10(FREQ_HZ) + 20*np.log10(4*np.pi/SPEED_LIGHT)

def los_prob(elev_deg):
    th = max(float(elev_deg), 0.1)
    return 1.0 / (1.0 + A_LOS * np.exp(-B_LOS * (th - A_LOS)))

def a2g_loss_db(uav, gnd):
    """Probabilistic LoS/NLoS Air-to-Ground path loss (ITU / Al-Hourani model).

    PL = P_LoS * PL_LoS + (1 - P_LoS) * PL_NLoS

    where PL_LoS = FSPL + η_LoS and PL_NLoS = FSPL + η_NLoS.
    Returns (expected_pl_db, is_los_sample).
    """
    d  = float(np.linalg.norm(uav - gnd))
    dh = float(np.linalg.norm(uav[:2] - gnd[:2]))
    el = float(np.degrees(np.arctan2(abs(uav[2]-gnd[2]), dh + 1e-6)))
    p  = los_prob(el)

    # Individual LoS and NLoS path losses
    fspl    = fspl_db(d)
    pl_los  = fspl + ETA_LOS
    pl_nlos = fspl + ETA_NLOS

    # Probabilistic expected path loss (linear domain average)
    pl_los_lin  = 10 ** (pl_los  / 10)
    pl_nlos_lin = 10 ** (pl_nlos / 10)
    pl_expected_lin = p * pl_los_lin + (1 - p) * pl_nlos_lin
    pl_expected_db  = 10 * np.log10(pl_expected_lin + 1e-30)

    # Binary LoS sample (used for Rician-K factor in channel build)
    is_los = (np.random.rand() < p)

    return pl_expected_db, is_los

def build_channel(uav, gnd, rng):
    """Vectorised M×K channel matrix build (fast path).

    Uses the probabilistic expected path loss for power scaling,
    and the binary LoS sample for Rician-K fading model selection.
    """
    diff   = gnd - uav
    dist   = float(np.linalg.norm(diff))
    pl_db, is_los = a2g_loss_db(uav, gnd)
    pl_lin = 10 ** (pl_db / 10)

    phi_az = float(np.degrees(np.arctan2(diff[1], diff[0])))
    H      = np.zeros((NUM_ANTENNAS, NUM_SUBCARRIERS), dtype=np.complex64)

    for ell in range(NUM_PATHS_MAX):
        az_l = phi_az + rng.normal(0, 5.0)
        if is_los and ell == 0:
            kR   = 10.0
            g    = np.sqrt(kR/(kR+1)) + rng.standard_normal()/np.sqrt(2*(kR+1)) \
                   + 1j*rng.standard_normal()/np.sqrt(2*(kR+1))
        else:
            g    = (rng.standard_normal() + 1j*rng.standard_normal()) / np.sqrt(2)
        rho_l = g * np.sqrt(1.0 / (pl_lin * NUM_PATHS_MAX))

        theta_l = rng.uniform(0, 2*np.pi)
        tau_l   = dist/SPEED_LIGHT + rng.uniform(0, 20e-9)

        # Steering vector (M,)
        a = (1/np.sqrt(NUM_ANTENNAS)) * np.exp(
            1j * np.pi * _n_vec * np.sin(np.radians(az_l))
        ).astype(np.complex64)

        # Phase per subcarrier (K,)
        phases = theta_l + 2*np.pi * _k_vec/NUM_SUBCARRIERS * tau_l * BANDWIDTH_HZ
        contrib = rho_l * np.exp(1j * phases).astype(np.complex64)  # (K,)

        H += np.outer(a, contrib)   # (M,K)

    return H

def channel_features(H):
    mag  = np.abs(H)
    svs  = np.linalg.svd(H, compute_uv=False)
    return np.array([
        mag.mean(), mag.std(),
        np.angle(H).mean(),
        float(np.linalg.norm(H, 'fro')),
        float(svs[0]),
        float(np.sum(svs > 1e-4)),
    ], dtype=np.float32)

# ── Dataset ───────────────────────────────────────────────────────────────────
class DeepMIMODataset:
    def __init__(self, n_users=80, n_eves=20, seed=42):
        self.rng      = np.random.default_rng(seed)
        self.n_users  = n_users
        self.n_eves   = n_eves
        self.user_positions = self._place_users(n_users)
        self.eve_positions  = self._place_eves(n_eves)
        print(f"[DeepMIMO] {n_users} users, {n_eves} eavesdroppers")

    def _place_users(self, n):
        pos, n1 = [], int(n*0.6)
        xs = self.rng.uniform(15, 565, n1);  ys = self.rng.uniform(200, 240, n1)
        pos += [[x,y,1.5] for x,y in zip(xs,ys)]
        n2  = n - n1
        xs2 = self.rng.uniform(280, 320, n2); ys2 = self.rng.uniform(10, 430, n2)
        pos += [[x,y,1.5] for x,y in zip(xs2,ys2)]
        return np.array(pos, dtype=np.float32)

    def _place_eves(self, n):
        xs = self.rng.uniform(20, 580, n)
        ys = self.rng.uniform(20, 420, n)
        return np.column_stack([xs, ys, np.full(n, 1.5)]).astype(np.float32)

    def get_channels(self, uav_pos, user_idx, eve_idx):
        seed_val = int(abs(uav_pos[0]*7 + uav_pos[1]*3 + uav_pos[2])) \
                   ^ (user_idx*7919) ^ (eve_idx*6271)
        rng = np.random.default_rng(seed_val & 0xFFFFFFFF)
        Hu  = build_channel(uav_pos, self.user_positions[user_idx], rng)
        He  = build_channel(uav_pos, self.eve_positions[eve_idx],   rng)
        return {"H_user": Hu, "H_eve": He,
                "user_pos": self.user_positions[user_idx],
                "eve_pos":  self.eve_positions[eve_idx]}

    @staticmethod
    def channel_features(H):
        return channel_features(H)

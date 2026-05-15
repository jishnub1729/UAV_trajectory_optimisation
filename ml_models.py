"""
ml_models.py
1. SecrecyRatePredictor  – sklearn MLP that learns the mapping
   (UAV pos + channel features) → secrecy rate.
2. DQNAgent              – Deep Q-Network implemented in pure NumPy
   (no PyTorch/TensorFlow required).
"""

import numpy as np
from collections import deque
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


# ═════════════════════════════════════════════════════════════════════════════
# 1.  Secrecy-Rate Predictor  (supervised learning with sklearn MLP)
# ═════════════════════════════════════════════════════════════════════════════

class SecrecyRatePredictor:
    """
    Supervised MLP that predicts secrecy rate from:
      [uav_x, uav_y, uav_z,
       channel_features_user (6), channel_features_eve (6),
       user_x, user_y, eve_x, eve_y]   →  secrecy_rate (scalar)

    Used to build an 'oracle map' of secrecy-rate hot-spots and to
    provide a warm-start value function for the trajectory planner.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = MLPRegressor(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=42,
            verbose=False,
        )
        self.is_fitted = False
        self.train_losses: list = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        self.is_fitted = True
        self.train_losses = list(self.model.loss_curve_)
        print(f"[Predictor] Trained on {len(X)} samples | "
              f"Final loss: {self.model.loss_curve_[-1]:.4f} | "
              f"Iters: {self.model.n_iter_}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Predictor not fitted yet.")
        Xs = self.scaler.transform(X.reshape(-1, X.shape[-1]) if X.ndim == 1
                                    else X)
        return self.model.predict(Xs)


# ═════════════════════════════════════════════════════════════════════════════
# 2.  Pure-NumPy Neural Network (used inside DQN)
# ═════════════════════════════════════════════════════════════════════════════

def _relu(x):
    return np.maximum(0.0, x)

def _relu_grad(x):
    return (x > 0).astype(np.float32)

class NumpyMLP:
    """
    Simple fully-connected network: Linear→ReLU→Linear→ReLU→Linear
    trained with stochastic gradient descent + Adam optimiser.
    """

    def __init__(self, layer_sizes: list, lr: float = 1e-3, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            scale = np.sqrt(2.0 / fan_in)
            W = rng.normal(0, scale, (fan_out, fan_in)).astype(np.float32)
            b = np.zeros(fan_out, dtype=np.float32)
            self.layers.append([W, b])

        # Adam state
        self.lr = lr
        self.t  = 0
        self.b1, self.b2, self.eps = 0.9, 0.999, 1e-8
        self.m  = [[np.zeros_like(W), np.zeros_like(b)] for W, b in self.layers]
        self.v  = [[np.zeros_like(W), np.zeros_like(b)] for W, b in self.layers]

    def forward(self, x: np.ndarray) -> tuple:
        """Returns (output, list of pre-activations and activations)."""
        acts = [x]
        zs   = []
        for i, (W, b) in enumerate(self.layers):
            z = W @ acts[-1] + b
            zs.append(z)
            if i < len(self.layers) - 1:
                acts.append(_relu(z))
            else:
                acts.append(z)          # linear output
        return acts[-1], (zs, acts)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Batch prediction (N × input_dim → N × output_dim)."""
        out = []
        for x in X:
            y, _ = self.forward(x)
            out.append(y)
        return np.array(out)

    def backward(self, x: np.ndarray, target: np.ndarray,
                 mask: np.ndarray = None) -> float:
        """One sample backprop; returns scalar loss."""
        y, (zs, acts) = self.forward(x)
        delta = (y - target)
        if mask is not None:
            delta *= mask
        loss = 0.5 * float(np.sum(delta ** 2))

        self.t += 1
        dout = delta
        for i in reversed(range(len(self.layers))):
            W, b = self.layers[i]
            if i < len(self.layers) - 1:
                dout *= _relu_grad(zs[i])
            dW = np.outer(dout, acts[i])
            db = dout.copy()

            # Adam update
            self.m[i][0] = self.b1 * self.m[i][0] + (1 - self.b1) * dW
            self.m[i][1] = self.b1 * self.m[i][1] + (1 - self.b1) * db
            self.v[i][0] = self.b2 * self.v[i][0] + (1 - self.b2) * dW**2
            self.v[i][1] = self.b2 * self.v[i][1] + (1 - self.b2) * db**2
            mh_W = self.m[i][0] / (1 - self.b1**self.t)
            mh_b = self.m[i][1] / (1 - self.b1**self.t)
            vh_W = self.v[i][0] / (1 - self.b2**self.t)
            vh_b = self.v[i][1] / (1 - self.b2**self.t)

            W -= self.lr * mh_W / (np.sqrt(vh_W) + self.eps)
            b -= self.lr * mh_b / (np.sqrt(vh_b) + self.eps)
            self.layers[i] = [W, b]

            if i > 0:
                dout = W.T @ dout
        return loss

    def copy_weights_from(self, other: "NumpyMLP") -> None:
        self.layers = [[W.copy(), b.copy()] for W, b in other.layers]


# ═════════════════════════════════════════════════════════════════════════════
# 3.  DQN Agent
# ═════════════════════════════════════════════════════════════════════════════

class ReplayBuffer:
    def __init__(self, capacity: int = 10_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, float(r), s2, float(done)))

    def sample(self, n: int):
        idx  = np.random.choice(len(self.buf), n, replace=False)
        batch = [self.buf[i] for i in idx]
        S, A, R, S2, D = zip(*batch)
        return (np.array(S,  dtype=np.float32),
                np.array(A,  dtype=np.int32),
                np.array(R,  dtype=np.float32),
                np.array(S2, dtype=np.float32),
                np.array(D,  dtype=np.float32))

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    """
    Double DQN with experience replay (pure-NumPy backend).

    Architecture: 19 → 256 → 128 → 64 → N_ACTIONS (7)
    """

    def __init__(self, state_dim: int, n_actions: int,
                 lr: float = 5e-4, gamma: float = 0.95,
                 eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay: int = 3000,
                 target_update_freq: int = 200,
                 batch_size: int = 64,
                 buffer_size: int = 15_000,
                 seed: int = 42):

        self.n_actions   = n_actions
        self.gamma       = gamma
        self.batch_size  = batch_size
        self.target_freq = target_update_freq

        # Epsilon schedule
        self.eps         = eps_start
        self.eps_end     = eps_end
        self.eps_decay   = eps_decay
        self.steps_done  = 0

        layers = [state_dim, 256, 128, 64, n_actions]
        self.online = NumpyMLP(layers, lr=lr, seed=seed)
        self.target = NumpyMLP(layers, lr=lr, seed=seed)
        self.target.copy_weights_from(self.online)

        self.replay   = ReplayBuffer(buffer_size)
        self.update_count = 0
        self.losses: list = []

        np.random.seed(seed)

    # ── Epsilon-greedy action selection ───────────────────────────────────────
    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy:
            self.eps = self.eps_end + (1.0 - self.eps_end) * \
                       np.exp(-self.steps_done / self.eps_decay)
            self.steps_done += 1
        if (not greedy) and (np.random.rand() < self.eps):
            return int(np.random.randint(self.n_actions))
        q, _ = self.online.forward(state.astype(np.float32))
        # Fix tie-breaking bias: choose randomly among actions with the max Q-value
        return int(np.random.choice(np.flatnonzero(q == q.max())))

    # ── Store transition ──────────────────────────────────────────────────────
    def store(self, s, a, r, s2, done):
        self.replay.push(s, a, r, s2, done)

    # ── Learn from replay buffer ──────────────────────────────────────────────
    def learn(self) -> float:
        if len(self.replay) < self.batch_size:
            return 0.0

        S, A, R, S2, D = self.replay.sample(self.batch_size)
        total_loss = 0.0

        # Compute Double-DQN targets
        q_next_online = self.online.predict(S2)          # N × A
        best_actions  = np.argmax(q_next_online, axis=1) # N
        q_next_target = self.target.predict(S2)          # N × A
        q_next_val    = q_next_target[np.arange(len(S2)), best_actions]

        for i in range(self.batch_size):
            target_q, _ = self.online.forward(S[i])
            td_target    = R[i] + self.gamma * q_next_val[i] * (1 - D[i])
            target_q     = target_q.copy()
            mask         = np.zeros(self.n_actions, dtype=np.float32)
            mask[A[i]]   = 1.0
            target_q[A[i]] = td_target
            loss = self.online.backward(S[i], target_q, mask=None)
            total_loss += loss

        self.update_count += 1
        if self.update_count % self.target_freq == 0:
            self.target.copy_weights_from(self.online)

        avg_loss = total_loss / self.batch_size
        self.losses.append(avg_loss)
        return avg_loss

    # ── Training loop ─────────────────────────────────────────────────────────
    def train(self, env, n_episodes: int = 300,
              learn_every: int = 6,
              verbose: bool = True) -> dict:
        rewards_history, secrecy_history = [], []

        for ep in range(n_episodes):
            state = env.reset()
            done  = False
            ep_reward, ep_sec = 0.0, []
            step  = 0

            while not done:
                action = self.select_action(state)
                s2, reward, done, m = env.step(action)
                self.store(state, action, reward, s2, done)
                ep_reward += reward
                ep_sec.append(m["secrecy_rate"])
                state = s2
                step += 1
                if step % learn_every == 0:
                    self.learn()

            rewards_history.append(ep_reward)
            secrecy_history.append(float(np.mean(ep_sec)))

            if verbose and (ep + 1) % 50 == 0:
                recent_sec = np.mean(secrecy_history[-50:])
                print(f"  [DQN] Ep {ep+1:4d}/{n_episodes} | "
                      f"eps={self.eps:.3f} | "
                      f"Avg sec rate={recent_sec:.3f} b/s/Hz | "
                      f"Buffer={len(self.replay)}")

        return {"rewards": rewards_history, "secrecy": secrecy_history}

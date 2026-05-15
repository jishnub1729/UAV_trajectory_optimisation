"""
visualizer.py
Produces all publication-quality figures for the UAV secure-communication
simulation framework.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import os

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Colour palette
C_DQN           = "#2196F3"
C_GREEDY        = "#4CAF50"
C_GREEDY_ORACLE = "#FF5722"
C_RANDOM        = "#FF9800"
C_FIXED         = "#9E9E9E"
C_USER          = "#1565C0"
C_EVE           = "#C62828"
C_UAV           = "#6A1B9A"


# ─────────────────────────────────────────────────────────────────────────────
def _save(fig, name):
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [VIZ] Saved {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
def plot_training_curve(train_result: dict, out="training_curve.png"):
    """DQN training: episode reward + rolling secrecy rate."""
    sec = np.array(train_result["secrecy"])
    rwd = np.array(train_result["rewards"])
    n   = len(sec)
    xs  = np.arange(1, n + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle("DQN Training Progress", fontsize=14, fontweight="bold")

    def smooth(a, w=20):
        return np.convolve(a, np.ones(w) / w, mode="valid")

    # ── Secrecy rate ──
    ax = axes[0]
    ax.plot(xs, sec, alpha=0.25, color=C_DQN, linewidth=0.8)
    sw = smooth(sec, 20)
    ax.plot(np.arange(20, n + 1), sw, color=C_DQN, linewidth=2,
            label="Smoothed (w=20)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean Secrecy Rate (bits/s/Hz)")
    ax.set_title("Secrecy Rate per Episode")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Cumulative reward ──
    ax = axes[1]
    ax.plot(xs, rwd, alpha=0.25, color=C_GREEDY, linewidth=0.8)
    sw2 = smooth(rwd, 20)
    ax.plot(np.arange(20, n + 1), sw2, color=C_GREEDY, linewidth=2,
            label="Smoothed (w=20)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative Episode Reward")
    ax.set_title("Episode Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return _save(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
def plot_predictor_loss(predictor, out="predictor_loss.png"):
    """Supervised MLP training loss curve."""
    loss = predictor.train_losses
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(loss, color=C_DQN, linewidth=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Secrecy-Rate Predictor Training Loss")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return _save(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
def plot_trajectory_3d(results: dict, dataset, out="trajectory_3d.png"):
    """
    3D visualisation of the four policy trajectories plus user/eve positions.
    """
    from deepmimo_sim import ENV_X_MIN, ENV_X_MAX, ENV_Y_MIN, ENV_Y_MAX

    fig = plt.figure(figsize=(14, 9))
    ax  = fig.add_subplot(111, projection="3d")

    labels = {
        "DQN (Ours)":          (results["dqn"],           C_DQN,           2.5),
        "Greedy (State-based)": (results["greedy"],        C_GREEDY,        1.5),
        "Greedy (Oracle)*":    (results["greedy_oracle"],  C_GREEDY_ORACLE, 1.5),
        "Random Walk":         (results["random"],         C_RANDOM,        1.0),
        "Fixed Hover":         (results["fixed"],          C_FIXED,         1.0),
    }

    for label, (res, col, lw) in labels.items():
        traj = res["trajectory"]
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                color=col, linewidth=lw, label=label, alpha=0.85)
        ax.scatter(*traj[0],  marker="o", s=60,  color=col, zorder=5)
        ax.scatter(*traj[-1], marker="*", s=120, color=col, zorder=5)

    # User and eavesdropper
    u_pos = dataset.user_positions[results["user_idx"]]
    e_pos = dataset.eve_positions[results["eve_idx"]]
    ax.scatter(*u_pos, marker="^", s=200, color=C_USER, zorder=6,
               label="Legitimate User")
    ax.scatter(*e_pos, marker="x", s=200, color=C_EVE,  zorder=6,
               linewidths=3, label="Eavesdropper")

    # Environment box outline
    corners_x = [ENV_X_MIN, ENV_X_MAX, ENV_X_MAX, ENV_X_MIN, ENV_X_MIN]
    corners_y = [ENV_Y_MIN, ENV_Y_MIN, ENV_Y_MAX, ENV_Y_MAX, ENV_Y_MIN]
    ax.plot(corners_x, corners_y, [0]*5, "k--", alpha=0.2, linewidth=0.8)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Altitude (m)")
    ax.set_title("UAV Trajectories in 3D Space\n(○=start, ★=end  |  *Oracle has perfect metric access)", fontsize=12)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return _save(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
def plot_secrecy_rates_timeline(results: dict, out="secrecy_timeline.png"):
    """Per-step secrecy rate for all policies on one plot."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=False)

    # ── Top: Secrecy rate over time ──
    ax = axes[0]
    styles = {
        "DQN (Ours)":          (results["dqn"],          C_DQN,           "-",  2.5),
        "Greedy (State-based)": (results["greedy"],        C_GREEDY,        "--", 1.8),
        "Greedy (Oracle)*":    (results["greedy_oracle"], C_GREEDY_ORACLE, "--", 1.8),
        "Random Walk":         (results["random"],        C_RANDOM,        ":",  1.5),
        "Fixed Hover":         (results["fixed"],         C_FIXED,         "-.", 1.5),
    }
    for label, (res, col, ls, lw) in styles.items():
        s = res["secrecy_rates"]
        ax.plot(s, color=col, linestyle=ls, linewidth=lw, label=label)
    ax.set_ylabel("Secrecy Rate (bits/s/Hz)")
    ax.set_title("Secrecy Rate Over Flight Steps\n(*Oracle has perfect metric access — reference only)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Step")

    # ── Bottom: User vs Eve SNR for DQN ──
    ax = axes[1]
    r = results["dqn"]
    steps = np.arange(len(r["snr_user_db"]))
    ax.plot(steps, r["snr_user_db"], color=C_USER, linewidth=2,
            label="User SNR (dB)")
    ax.plot(steps, r["snr_eve_db"],  color=C_EVE,  linewidth=2,
            linestyle="--", label="Eve SNR (dB)")
    ax.fill_between(steps, r["snr_user_db"], r["snr_eve_db"],
                    where=(np.array(r["snr_user_db"]) > np.array(r["snr_eve_db"])),
                    alpha=0.2, color=C_USER, label="Secrecy advantage")
    ax.set_xlabel("Step")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("User vs. Eavesdropper SNR  [DQN Policy]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return _save(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
def plot_comparison_bar(results: dict, out="comparison_bar.png"):
    """Bar chart comparison of mean secrecy rate and mean user data rate."""
    labels  = ["DQN\n(Ours)", "Greedy\n(State-based)", "Greedy\n(Oracle)*",
               "Random\nWalk", "Fixed\nHover"]
    keys    = ["dqn", "greedy", "greedy_oracle", "random", "fixed"]
    colors  = [C_DQN, C_GREEDY, C_GREEDY_ORACLE, C_RANDOM, C_FIXED]

    mean_sec  = [results[k]["secrecy_rates"].mean()     for k in keys]
    mean_rate = [results[k]["rate_user"].mean() / 1e9   for k in keys]
    mean_eve  = [results[k]["rate_eve"].mean()  / 1e9   for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Policy Comparison Summary\n"
        "(*Oracle greedy has perfect metric access — reference only)",
        fontsize=13, fontweight="bold")

    # Secrecy rate
    ax = axes[0]
    bars = ax.bar(labels, mean_sec, color=colors, edgecolor="k", linewidth=0.7)
    for bar, v in zip(bars, mean_sec):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v:.2f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean Secrecy Rate (bits/s/Hz)")
    ax.set_title("Secrecy Rate")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, max(mean_sec) * 1.25)

    # User data rate
    ax = axes[1]
    bars = ax.bar(labels, mean_rate, color=colors, edgecolor="k", linewidth=0.7)
    for bar, v in zip(bars, mean_rate):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.005, f"{v:.2f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean User Rate (Gbps)")
    ax.set_title("Legitimate User Data Rate")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, max(mean_rate) * 1.25)

    # Eavesdropper rate
    ax = axes[2]
    bars = ax.bar(labels, mean_eve, color=colors, edgecolor="k", linewidth=0.7, alpha=0.7)
    for bar, v in zip(bars, mean_eve):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.005, f"{v:.2f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean Eve Rate (Gbps)")
    ax.set_title("Eavesdropper Data Rate (lower=better)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, max(mean_eve) * 1.4)

    fig.tight_layout()
    return _save(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
def plot_secrecy_heatmap(xx, yy, heat, traj_dqn, dataset,
                          user_idx, eve_idx, z_fixed,
                          out="secrecy_heatmap.png"):
    """2D secrecy-rate heatmap with DQN trajectory overlay."""
    from deepmimo_sim import ENV_X_MIN, ENV_X_MAX, ENV_Y_MIN, ENV_Y_MAX

    fig, ax = plt.subplots(figsize=(11, 7))
    cf = ax.contourf(xx, yy, heat, levels=30, cmap="RdYlGn")
    plt.colorbar(cf, ax=ax, label="Secrecy Rate (bits/s/Hz)")

    # DQN trajectory projection onto z-plane
    t = traj_dqn
    ax.plot(t[:, 0], t[:, 1], color=C_DQN, linewidth=2,
            label="DQN trajectory (projected)", zorder=4)
    ax.scatter(t[0,  0], t[0,  1], color=C_DQN, s=80,  marker="o", zorder=5)
    ax.scatter(t[-1, 0], t[-1, 1], color=C_DQN, s=120, marker="*", zorder=5)

    # User and Eve
    u = dataset.user_positions[user_idx]
    e = dataset.eve_positions[eve_idx]
    ax.scatter(u[0], u[1], marker="^", s=250, color=C_USER, zorder=6,
               edgecolors="white", linewidths=1.5, label="User")
    ax.scatter(e[0], e[1], marker="X", s=250, color=C_EVE,  zorder=6,
               edgecolors="white", linewidths=1.5, label="Eve")

    # Street outlines
    street_h = mpatches.Rectangle((0, 200), 600, 40,
                                    fill=False, edgecolor="gray",
                                    linestyle="--", linewidth=1, alpha=0.5)
    street_v = mpatches.Rectangle((280, 0), 40, 440,
                                    fill=False, edgecolor="gray",
                                    linestyle="--", linewidth=1, alpha=0.5)
    ax.add_patch(street_h)
    ax.add_patch(street_v)

    ax.set_xlim(ENV_X_MIN, ENV_X_MAX)
    ax.set_ylim(ENV_Y_MIN, ENV_Y_MAX)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"Secrecy-Rate Landscape (z = {z_fixed} m)  |  DeepMIMO O1 Scenario")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return _save(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
def plot_altitude_profile(results: dict, out="altitude_profile.png"):
    """Altitude over time for all policies."""
    fig, ax = plt.subplots(figsize=(11, 4))
    styles = {
        "DQN (Ours)":          (results["dqn"],          C_DQN,           "-",  2.5),
        "Greedy (State-based)": (results["greedy"],        C_GREEDY,        "--", 1.8),
        "Greedy (Oracle)*":    (results["greedy_oracle"], C_GREEDY_ORACLE, "--", 1.8),
        "Random Walk":         (results["random"],        C_RANDOM,        ":",  1.5),
        "Fixed Hover":         (results["fixed"],         C_FIXED,         "-.", 1.5),
    }
    for label, (res, col, ls, lw) in styles.items():
        z = res["trajectory"][:, 2]
        ax.plot(z, color=col, linestyle=ls, linewidth=lw, label=label)
    ax.set_xlabel("Step")
    ax.set_ylabel("UAV Altitude (m)")
    ax.set_title("UAV Altitude Profile Over Trajectory")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 110)
    fig.tight_layout()
    return _save(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
def plot_cumulative_secrecy(results: dict, out="cumulative_secrecy.png"):
    """Cumulative secrecy rate over steps."""
    fig, ax = plt.subplots(figsize=(10, 5))
    styles = {
        "DQN (Ours)":          (results["dqn"],          C_DQN,           "-",  2.5),
        "Greedy (State-based)": (results["greedy"],        C_GREEDY,        "--", 1.8),
        "Greedy (Oracle)*":    (results["greedy_oracle"], C_GREEDY_ORACLE, "--", 1.8),
        "Random Walk":         (results["random"],        C_RANDOM,        ":",  1.5),
        "Fixed Hover":         (results["fixed"],         C_FIXED,         "-.", 1.5),
    }
    for label, (res, col, ls, lw) in styles.items():
        cum = np.cumsum(res["secrecy_rates"])
        ax.plot(cum, color=col, linestyle=ls, linewidth=lw, label=label)
    ax.set_xlabel("Step")
    ax.set_ylabel("Cumulative Secrecy Rate (bits/s/Hz)")
    ax.set_title("Cumulative Secrecy Capacity Over Flight Duration\n"
                 "(*Oracle greedy has perfect metric access — reference only)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return _save(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
def plot_all(train_result, predictor, results, dataset,
             xx, yy, heat, user_idx, eve_idx, z_fixed=50.0):
    paths = {}
    print("\n[VIZ] Generating figures …")
    paths["training"]    = plot_training_curve(train_result)
    paths["pred_loss"]   = plot_predictor_loss(predictor)
    paths["traj_3d"]     = plot_trajectory_3d(results, dataset)
    paths["timeline"]    = plot_secrecy_rates_timeline(results)
    paths["comparison"]  = plot_comparison_bar(results)
    paths["heatmap"]     = plot_secrecy_heatmap(
        xx, yy, heat, results["dqn"]["trajectory"],
        dataset, user_idx, eve_idx, z_fixed)
    paths["altitude"]    = plot_altitude_profile(results)
    paths["cumulative"]  = plot_cumulative_secrecy(results)
    print(f"[VIZ] All figures saved to {RESULTS_DIR}/")
    return paths

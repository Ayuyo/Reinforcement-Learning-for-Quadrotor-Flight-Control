import os
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from rate_tracking_env import RateTrackingEnv


# ============================================================
# Configuration
# ============================================================

MODEL_PATH = "ppo_rate_full_final.zip"   # change if needed
OUTPUT_ROOT = "results_ppo_eval"

STEP_TIME = 2.0
EPISODE_LEN_SEC = 8.0
FIXED_CMD = 1.0

AXES = ["wx", "wy", "wz"]

# steady-state window for post-step metrics
STEADY_START = 3.0
STEADY_END = 8.0

# optional visual rollout
GUI = True


# ============================================================
# Helpers
# ============================================================

def make_output_dir(root: str) -> Path:
    timestamp = datetime.now().strftime("%m.%d.%Y_%H.%M.%S")
    out_dir = Path(root) / f"ppo-rate-eval-{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def compute_tracking_metrics(
    t: np.ndarray,
    w_measured: np.ndarray,
    w_command: np.ndarray,
    steady_start: float,
    steady_end: float | None,
) -> dict:
    if steady_end is None:
        mask = t >= steady_start
    else:
        mask = (t >= steady_start) & (t <= steady_end)

    w_ss = w_measured[mask]
    cmd_ss = w_command[mask]
    err_ss = w_ss - cmd_ss

    mean_w = float(np.mean(w_ss))
    mean_err = float(np.mean(err_ss))
    rms_err = float(np.sqrt(np.mean(err_ss ** 2)))
    mae_err = float(np.mean(np.abs(err_ss)))
    rms_about_mean = float(np.sqrt(np.mean((w_ss - mean_w) ** 2)))

    return {
        "mean_w": mean_w,
        "mean_err": mean_err,
        "rms_err": rms_err,
        "mae_err": mae_err,
        "rms_about_mean": rms_about_mean,
    }


def save_tracking_plot(
    save_path: Path,
    t: np.ndarray,
    w_measured: np.ndarray,
    w_command: np.ndarray,
    axis: str,
    step_time: float,
    steady_start: float,
    steady_end: float | None,
) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(t, w_measured, label=f"{axis}(t) measured")
    plt.plot(t, w_command, linestyle="--", label=f"{axis} command")
    plt.axvline(step_time, linestyle=":", label="Step time")

    end_for_span = t[-1] if steady_end is None else steady_end
    plt.axvspan(steady_start, end_for_span, alpha=0.2, label="Steady window")

    plt.xlabel("Time (s)")
    plt.ylabel("Angular rate (rad/s)")
    plt.title(f"PPO Rate Tracking — {axis.upper()}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ============================================================
# Main evaluation logic
# ============================================================

def evaluate_single_axis(
    model: PPO,
    axis: str,
    fixed_cmd: float,
    episode_len_sec: float,
    gui: bool,
    out_dir: Path,
) -> dict:
    env = RateTrackingEnv(
        gui=gui,
        command_mode="single_axis_step",
        fixed_axis=axis,
        fixed_cmd=fixed_cmd,
        episode_len_sec=episode_len_sec,
    )

    obs, info = env.reset()

    # per-step logs
    log_rows = []

    done = False
    step_idx = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Pull full simulator state directly from the env
        state = env._getDroneStateVector(0)

        # State layout from BaseAviary / CtrlAviary:
        # pos(3), quat(4), rpy(3), vel(3), ang_v(3), last_action(4)
        pos = state[0:3]
        rpy = state[7:10]
        vel = state[10:13]
        ang_v = state[13:16]
        rpm = state[16:20]

        current_time = step_idx / env.CTRL_FREQ
        cmd = env._current_command()

        log_rows.append(
            {
                "time": current_time,
                "x": pos[0],
                "y": pos[1],
                "z": pos[2],
                "roll": rpy[0],
                "pitch": rpy[1],
                "yaw": rpy[2],
                "vx": vel[0],
                "vy": vel[1],
                "vz": vel[2],
                "wx": ang_v[0],
                "wy": ang_v[1],
                "wz": ang_v[2],
                "cmd_wx": cmd[0],
                "cmd_wy": cmd[1],
                "cmd_wz": cmd[2],
                "policy_a0": float(action[0]),
                "policy_a1": float(action[1]),
                "policy_a2": float(action[2]),
                "policy_a3": float(action[3]),
                "rpm0": rpm[0],
                "rpm1": rpm[1],
                "rpm2": rpm[2],
                "rpm3": rpm[3],
                "reward": float(reward),
            }
        )

        step_idx += 1

    env.close()

    df = pd.DataFrame(log_rows)

    # Save raw rollout CSV
    csv_path = out_dir / f"ppo_eval_{axis}.csv"
    df.to_csv(csv_path, index=False)

    # Extract main signal for this axis
    measured = df[axis].to_numpy()
    command = df[f"cmd_{axis}"].to_numpy()
    time = df["time"].to_numpy()

    # Metrics
    metrics = compute_tracking_metrics(
        t=time,
        w_measured=measured,
        w_command=command,
        steady_start=STEADY_START,
        steady_end=STEADY_END,
    )

    # Plot
    plot_path = out_dir / f"ppo_rate_tracking_{axis}.png"
    save_tracking_plot(
        save_path=plot_path,
        t=time,
        w_measured=measured,
        w_command=command,
        axis=axis,
        step_time=STEP_TIME,
        steady_start=STEADY_START,
        steady_end=STEADY_END,
    )

    print(f"\n===== PPO Step Evaluation: {axis.upper()} =====")
    print(f"Saved CSV  → {csv_path}")
    print(f"Saved plot → {plot_path}")
    print(f"mean_w        = {metrics['mean_w']:.4f}")
    print(f"mean_err      = {metrics['mean_err']:.4f}")
    print(f"rms_err       = {metrics['rms_err']:.4f}")
    print(f"mae_err       = {metrics['mae_err']:.4f}")
    print(f"rms_about_mean= {metrics['rms_about_mean']:.4f}")

    return {
        "axis": axis,
        "cmd": fixed_cmd,
        **metrics,
    }


def main():
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Could not find trained model: {MODEL_PATH}\n"
            "Check the filename/path and try again."
        )

    out_dir = make_output_dir(OUTPUT_ROOT)
    print(f"Loading PPO model from: {model_path}")
    print(f"Saving evaluation outputs to: {out_dir}")

    model = PPO.load(str(model_path))

    rows = []
    for axis in AXES:
        row = evaluate_single_axis(
            model=model,
            axis=axis,
            fixed_cmd=FIXED_CMD,
            episode_len_sec=EPISODE_LEN_SEC,
            gui=GUI,
            out_dir=out_dir,
        )
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_csv = out_dir / "ppo_tracking_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n===== PPO Steady-State Tracking Metrics =====")
    print("axis | cmd | mean_w | mean_err | rms_err | mae_err | rms_about_mean")
    for _, r in summary_df.iterrows():
        print(
            f"{r['axis']:>3} | "
            f"{r['cmd']:>3.1f} | "
            f"{r['mean_w']:>6.3f} | "
            f"{r['mean_err']:>8.3f} | "
            f"{r['rms_err']:>7.3f} | "
            f"{r['mae_err']:>7.3f} | "
            f"{r['rms_about_mean']:>14.3f}"
        )

    print(f"\nSaved summary → {summary_csv}")


if __name__ == "__main__":
    main()
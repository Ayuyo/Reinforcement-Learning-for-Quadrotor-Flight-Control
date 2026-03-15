import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

paths = {
    "wx": r"results/save-flight-pid-02.25.2026_08.03.18/wx0.csv",
    "wy": r"results/save-flight-pid-02.25.2026_08.04.59/wy0.csv",
    "wz": r"results/save-flight-pid-02.25.2026_08.05.52/wz0.csv",
}

# commanded rate for each run (rad/s)
cmd = {"wx": 1.0, "wy": 1.0, "wz": 1.0}

STEP_TIME = 2.0
STEADY_START = 3.0   # seconds (ignore 2-3s transient)
STEADY_END = 12.0    # or None

os.makedirs("plots_angular", exist_ok=True)

rows = []

for axis, path in paths.items():
    df = pd.read_csv(path)
    t = df.iloc[:, 0].values
    w = df.iloc[:, 1].values

    # build commanded signal: 0 before step, cmd after step
    w_cmd = np.where(t < STEP_TIME, 0.0, cmd[axis])
    err = w - w_cmd

    # steady-state window
    if STEADY_END is None:
        mask_ss = t >= STEADY_START
    else:
        mask_ss = (t >= STEADY_START) & (t <= STEADY_END)

    w_ss = w[mask_ss]
    err_ss = err[mask_ss]
    wcmd_ss = w_cmd[mask_ss]

    # metrics
    mean_w_ss = np.mean(w_ss)
    mean_err_ss = np.mean(err_ss)              # steady-state bias (should be ~0 if tracking)
    rms_err_ss = np.sqrt(np.mean(err_ss**2))   # main tracking metric
    mae_err_ss = np.mean(np.abs(err_ss))       # robust alternative metric

    # oscillation energy around mean (optional, diagnostic)
    rms_about_mean = np.sqrt(np.mean((w_ss - mean_w_ss)**2))

    rows.append((axis, cmd[axis], mean_w_ss, mean_err_ss, rms_err_ss, mae_err_ss, rms_about_mean))

    # plot: measured vs commanded
    plt.figure(figsize=(9,4))
    plt.plot(t, w, label=f"{axis}(t) measured")
    plt.plot(t, w_cmd, linestyle="--", label=f"{axis} command")
    plt.axvline(STEP_TIME, linestyle=":", label="Step time")
    plt.axvspan(STEADY_START, STEADY_END if STEADY_END else t[-1],
                alpha=0.2, label="Steady window")
    plt.xlabel("Time (s)")
    plt.ylabel("Angular rate (rad/s)")
    plt.title(f"PID Rate Tracking — {axis.upper()}")
    plt.grid(True)
    plt.legend()

    out = f"plots_angular/pid_rate_tracking_{axis}.png"
    plt.savefig(out, dpi=150)
    plt.close()

print("\n===== Steady-State Tracking Metrics (after step) =====")
print("axis | cmd | mean_w | mean_err | rms_err | mae_err | rms_about_mean")
for axis, c, mean_w, mean_err, rms_err, mae_err, rms_am in rows:
    print(f"{axis:>3} | {c:>3.1f} | {mean_w:>6.3f} | {mean_err:>8.3f} | {rms_err:>7.3f} | {mae_err:>7.3f} | {rms_am:>14.3f}")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

paths = {
    "wx": r"results/save-flight-pid-02.25.2026_08.03.18/wx0.csv",
    "wy": r"results/save-flight-pid-02.25.2026_08.04.59/wy0.csv",
    "wz": r"results/save-flight-pid-02.25.2026_08.05.52/wz0.csv",
}

STEP_TIME = 2.0

# Choose a window AFTER the initial transient to measure "steady-state oscillations"
STEADY_START = 3.0   # seconds (relative to t=0)
STEADY_END   = 12.0  # seconds (or None to use end)

os.makedirs("plots_angular", exist_ok=True)

results = []

for axis, path in paths.items():
    df = pd.read_csv(path)
    t = df.iloc[:, 0].values
    w = df.iloc[:, 1].values  # rad/s

    # --- steady-state window mask ---
    if STEADY_END is None:
        mask_ss = t >= STEADY_START
    else:
        mask_ss = (t >= STEADY_START) & (t <= STEADY_END)

    w_ss = w[mask_ss]

    # --- oscillation metrics ---
    mean_ss = np.mean(w_ss)
    p2p_ss = np.max(w_ss) - np.min(w_ss)          # peak-to-peak
    amp_ss = 0.5 * p2p_ss                         # amplitude
    rms_ss = np.sqrt(np.mean((w_ss - mean_ss)**2))  # RMS around mean ("vibration energy")

    results.append((axis, mean_ss, amp_ss, p2p_ss, rms_ss))

    # --- plot ---
    plt.figure(figsize=(8,4))
    plt.plot(t, w, label=f"{axis}(t)")
    plt.axvline(STEP_TIME, linestyle="--", label="Step time")
    plt.axvspan(STEADY_START, STEADY_END if STEADY_END else t[-1],
                alpha=0.2, label="Steady window")

    plt.xlabel("Time (s)")
    plt.ylabel("Angular rate (rad/s)")
    plt.title(f"PID Angular Rate — {axis.upper()} (with steady window)")
    plt.grid(True)
    plt.legend()

    out = f"plots_angular/pid_rate_metrics_{axis}_steady.png"
    plt.savefig(out, dpi=150)
    plt.close()

# ---- print table ----
print("\n===== Steady-State Oscillation Metrics =====")
print("axis | mean(rad/s) | amp(rad/s) | p2p(rad/s) | rms_about_mean(rad/s)")
for axis, mean_ss, amp_ss, p2p_ss, rms_ss in results:
    print(f"{axis:>3} | {mean_ss:>10.4f} | {amp_ss:>9.4f} | {p2p_ss:>9.4f} | {rms_ss:>17.4f}")
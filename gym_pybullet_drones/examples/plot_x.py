import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ---- FILES TO ANALYZE ----
# paths = {
#     "x": r"results/save-flight-pid-02.24.2026_16.53.26/x0.csv",
#     "y": r"results/save-flight-pid-02.24.2026_18.27.50/y0.csv",
#     "z": r"results/save-flight-pid-02.24.2026_18.31.27/z0.csv",
# }

# angular plots
paths = {
    "x": r"results/save-flight-pid-02.25.2026_08.03.18/wx0.csv",
    "y": r"results/save-flight-pid-02.25.2026_08.04.59/wy0.csv",
    "z": r"results/save-flight-pid-02.25.2026_08.05.52/wz0.csv",
}

STEP_TIME = 2.0

# folder to save plots
# os.makedirs("plots", exist_ok=True)

os.makedirs("plots_angular", exist_ok=True)

# ---- LOOP OVER AXES ----
for axis, path in paths.items():

    print(f"\n===== Analyzing {axis.upper()} axis =====")

    df = pd.read_csv(path)

    # t = df.iloc[:, 0].values
    # pos = df.iloc[:, 1].values

    t = df.iloc[:, 0].values
    rate = df.iloc[:, 1].values  # angular rate (rad/s)

    # analyze after step
    mask = t >= STEP_TIME
    t_step = t[mask] - STEP_TIME
    # pos_step = pos[mask]
    rate_step = rate[mask]

    # # final value
    # final_value = np.mean(pos_step[-200:])

    # steady-state value
    final_value = np.mean(rate_step[-200:])

    # # rise time (10–90%)
    # x10 = 0.1 * final_value
    # x90 = 0.9 * final_value

    # rise time (10–90%)
    r10 = 0.1 * final_value
    r90 = 0.9 * final_value

    # t10 = t_step[np.where(pos_step >= x10)[0][0]]
    # t90 = t_step[np.where(pos_step >= x90)[0][0]]
    # rise_time = t90 - t10

    t10 = t_step[np.where(rate_step >= r10)[0][0]]
    t90 = t_step[np.where(rate_step >= r90)[0][0]]
    rise_time = t90 - t10

    # # overshoot
    # peak = np.max(pos_step)
    # overshoot = (peak - final_value) / final_value * 100

    # overshoot
    peak = np.max(rate_step)
    overshoot = (peak - final_value) / final_value * 100

    # # settling time (±2%)
    # band = 0.02 * final_value
    # within = np.abs(pos_step - final_value) < band

    # settling time (±2%)
    band = 0.02 * abs(final_value)
    within = np.abs(rate_step - final_value) < band

    settling_time = None
    for i in range(len(within)):
        if np.all(within[i:]):
            settling_time = t_step[i]
            break

    # ---- PRINT RESULTS ----
    print(f"Final value: {final_value:.4f}")
    print(f"Rise time: {rise_time:.4f} s")
    print(f"Overshoot: {overshoot:.2f} %")
    if settling_time is None:
        print("Settling time: did not settle")
    else:
        print(f"Settling time: {settling_time:.4f} s")

    # ---- PLOT ----
    plt.figure(figsize=(8,4))
    # plt.plot(t, pos, label=f"{axis}(t)")
    plt.plot(t, rate, label=f"{axis}(t)")
    plt.axvline(STEP_TIME, linestyle="--", label="Step time")
    plt.xlabel("Time (s)")
    # plt.ylabel("Position (m)")
    plt.ylabel("Angular rate (rad/s)")
    # plt.title(f"PID Step Response — {axis.upper()} Axis")
    plt.title(f"PID Angular Rate Step Response — {axis.upper()}")
    plt.legend()
    plt.grid(True)

    # save plot
    # save_path = f"plots/pid_step_{axis}.png"
    save_path = f"plots_angular/pid_rate_{axis}.png"
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"Saved plot → {save_path}")
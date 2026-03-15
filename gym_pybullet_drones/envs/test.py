import pandas as pd

df = pd.read_csv("results_ppo_eval\ppo-rate-eval-03.10.2026_16.56.18\ppo_eval_wx.csv")

print("max time:", df["time"].max())
print("cmd values:", df["cmd_wx"].unique())
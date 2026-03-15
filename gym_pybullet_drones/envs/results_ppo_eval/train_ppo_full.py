from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from rate_tracking_env import RateTrackingEnv

# ---------- Stage 1: single-axis random training ----------
env = Monitor(
    RateTrackingEnv(
        gui=False,
        command_mode="random_single_axis",
        episode_len_sec=8.0,
    )
)

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=1e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.0,
    verbose=1,
)

model.learn(total_timesteps=300_000)
model.save("ppo_rate_full_stage1")

env.close()

# ---------- Stage 2: continue same model on full 3D commands ----------
env = Monitor(
    RateTrackingEnv(
        gui=False,
        command_mode="random_vector",
        episode_len_sec=8.0,
    )
)

model = PPO.load("ppo_rate_full_stage1", env=env)
model.learn(total_timesteps=400_000)
model.save("ppo_rate_full_final")

env.close()
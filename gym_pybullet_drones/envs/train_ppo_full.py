from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from rate_tracking_env import RateTrackingEnv


def make_env(command_mode: str, episode_len_sec: float):
    """Factory for vectorised environment creation."""
    def _init():
        env = RateTrackingEnv(
            gui=False,
            command_mode=command_mode,
            episode_len_sec=episode_len_sec,
        )
        return Monitor(env)
    return _init


if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Stage 1 — single-axis commands, learn to hover + track one axis at a time
    # -----------------------------------------------------------------------
    # 4 parallel envs: keeps wall-clock time reasonable while giving PPO more
    # diverse rollout data per update (critical when episodes are ~10s long).
    N_ENVS = 4

    env = SubprocVecEnv([
        make_env("random_single_axis", episode_len_sec=10.0)
        for _ in range(N_ENVS)
    ])

    model = PPO(
        "MlpPolicy",
        env,
        # Higher n_steps means each update sees more of each episode.
        # With 10s episodes (480 steps) and 4 envs, 2048 gives ~1 full
        # episode worth of data per env per update — good for credit assignment.
        n_steps=2048,
        batch_size=256,         # larger batch → more stable value function updates
        n_epochs=10,
        learning_rate=3e-4,     # standard PPO lr; 1e-4 was too slow for this task
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,         # small entropy bonus encourages exploration early on
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
    )

    model.learn(total_timesteps=3_000_000)
    model.save("ppo_rate_stage1")
    env.close()

    print("Stage 1 complete.")

    # # -----------------------------------------------------------------------
    # # Stage 2 — full 3D random vector commands, generalise across all axes
    # # -----------------------------------------------------------------------
    # env = SubprocVecEnv([
    #     make_env("random_vector", episode_len_sec=10.0)
    #     for _ in range(N_ENVS)
    # ])
    #
    # model = PPO.load("ppo_rate_stage1", env=env)
    #
    # # Reduce entropy coef: policy should already be reasonable, exploit more now
    # model.ent_coef = 0.001
    #
    # model.learn(total_timesteps=3_000_000)
    # model.save("ppo_rate_full_final")
    # env.close()
    #
    # print("Stage 2 complete. Final model saved to ppo_rate_full_final.zip")

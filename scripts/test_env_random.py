import numpy as np

from e2e_rl_v2v.env.hybrid_env import HybridEnvConfig, HybridRFVLCEnv, ACTION_NAMES

env = HybridRFVLCEnv(
    HybridEnvConfig(
        scenario="balanced",
        episode_length=20,
        seed=42,
    )
)

obs, info = env.reset(seed=42)
print("Initial obs:", obs)
print("Initial info:", info)

rng = np.random.default_rng(0)

done = False
while not done:
    action = int(rng.integers(0, 3))
    obs, reward, terminated, truncated, info = env.step(action)

    print(
        f"t={info['t']:02d} "
        f"action={ACTION_NAMES[action]} "
        f"ack={info['ack']:.0f} "
        f"p={info['success_prob']:.3f} "
        f"E={info['cost_energy']:.1f} "
        f"obs={obs}"
    )

    done = terminated or truncated

print("\nEpisode summary:")
print("TDR:", info["episode_tdr"])
print("Mean energy:", info["episode_mean_energy"])
print("Action counts:", info["episode_action_counts"])
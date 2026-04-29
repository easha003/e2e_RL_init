from __future__ import annotations

from collections import Counter

from e2e_rl_v2v.env.hybrid_env import HybridEnvConfig, HybridRFVLCEnv, ACTION_NAMES
from e2e_rl_v2v.baselines.predictive import (
    ThresholdBeliefPolicy,
    BestLinkPolicy,
    ConditionalDUPPolicy,
)


SCENARIOS = [
    "rf_good",
    "vlc_good",
    "complementary",
    "correlated_blockage",
    "balanced",
]


POLICIES = {
    "threshold_belief": ThresholdBeliefPolicy,
    "best_link": BestLinkPolicy,
    "conditional_dup": ConditionalDUPPolicy,
}


def run(policy, scenario: str, seed: int = 42, episode_length: int = 1000):
    env = HybridRFVLCEnv(
        HybridEnvConfig(
            scenario=scenario,
            episode_length=episode_length,
            seed=seed,
            rf_lut_path="artifacts/luts/rf_timely_lut.json",
            vlc_lut_path="artifacts/luts/vlc_timely_lut.json",
        )
    )

    obs, _ = env.reset(seed=seed)
    policy.reset()

    counts = Counter()
    done = False
    final_info = None

    while not done:
        action = policy.act(obs)
        counts[ACTION_NAMES[action]] += 1

        obs, reward, terminated, truncated, info = env.step(action)

        if hasattr(policy, "observe"):
            policy.observe(info)

        done = terminated or truncated
        final_info = info

    total = sum(counts.values())

    print(f"    TDR={final_info['episode_tdr']:.3f}, E={final_info['episode_mean_energy']:.3f}")
    for action_name in ["RF", "VLC", "DUP"]:
        frac = counts[action_name] / total
        print(f"      {action_name}: {frac:.3f}")


def main():
    for scenario in SCENARIOS:
        print(f"\nScenario: {scenario}")

        for name, cls in POLICIES.items():
            print(f"  {name}")
            policy = cls()
            run(policy, scenario=scenario)


if __name__ == "__main__":
    main()
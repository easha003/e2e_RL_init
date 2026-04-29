from __future__ import annotations

import numpy as np

from e2e_rl_v2v.env.hybrid_env import HybridEnvConfig, HybridRFVLCEnv
from e2e_rl_v2v.baselines.fixed import (
    RFOnlyPolicy,
    VLCOnlyPolicy,
    AlwaysDUPPolicy,
    RandomPolicy,
)

from e2e_rl_v2v.baselines.predictive import (
    ThresholdBeliefPolicy,
    BestLinkPolicy,
    ConditionalDUPPolicy,
)
from e2e_rl_v2v.baselines.oracle import StaleOraclePolicy


SCENARIOS = [
    "rf_good",
    "vlc_good",
    "complementary",
    "correlated_blockage",
    "balanced",
]


def run_episode(policy, scenario: str, seed: int, episode_length: int = 1000):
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

    done = False
    final_info = None

    while not done:
        if isinstance(policy, StaleOraclePolicy):
            oracle_info = env.get_oracle_info()
            action = policy.act(obs, info=oracle_info)
        else:
            action = policy.act(obs)

        obs, reward, terminated, truncated, info = env.step(action)

        if hasattr(policy, "observe"):
            policy.observe(info)
        done = terminated or truncated
        final_info = info

    return {
        "tdr": final_info["episode_tdr"],
        "mean_energy": final_info["episode_mean_energy"],
        "action_counts": final_info["episode_action_counts"],
    }


def main():
    n_runs = 20
    episode_length = 1000

    for scenario in SCENARIOS:
        print(f"\nScenario: {scenario}")

        policies = {
            "rf_only": RFOnlyPolicy(),
            "vlc_only": VLCOnlyPolicy(),
            "always_dup": AlwaysDUPPolicy(),
            "stale_oracle": StaleOraclePolicy(),
            "threshold_belief": ThresholdBeliefPolicy(),
            "best_link": BestLinkPolicy(),
            "conditional_dup": ConditionalDUPPolicy(),
            "random": RandomPolicy(seed=123),
        }

        for policy_name, policy in policies.items():
            tdrs = []
            energies = []

            for run in range(n_runs):
                seed = 1000 + run

                if policy_name == "random":
                    policy = RandomPolicy(seed=seed)

                result = run_episode(
                    policy=policy,
                    scenario=scenario,
                    seed=seed,
                    episode_length=episode_length,
                )

                tdrs.append(result["tdr"])
                energies.append(result["mean_energy"])

            print(
                f"  {policy_name:12s} "
                f"TDR={np.mean(tdrs):.3f} ± {np.std(tdrs):.3f} | "
                f"E={np.mean(energies):.3f}"
            )


if __name__ == "__main__":
    main()
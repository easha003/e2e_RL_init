from __future__ import annotations

from collections import Counter

from e2e_rl_v2v.env.hybrid_env import HybridEnvConfig, HybridRFVLCEnv, ACTION_DUP
from e2e_rl_v2v.baselines.predictive import ConditionalDUPPolicy


SCENARIOS = [
    "rf_good",
    "vlc_good",
    "complementary",
    "correlated_blockage",
    "balanced",
]


def run_debug(scenario: str, seed: int = 42, episode_length: int = 1000):
    env = HybridRFVLCEnv(
        HybridEnvConfig(
            scenario=scenario,
            episode_length=episode_length,
            seed=seed,
            rf_lut_path="artifacts/luts/rf_timely_lut.json",
            vlc_lut_path="artifacts/luts/vlc_timely_lut.json",
        )
    )

    policy = ConditionalDUPPolicy()
    obs, _ = env.reset(seed=seed)
    policy.reset()

    counts = Counter()
    dup_reasons = Counter()

    done = False
    final_info = None

    while not done:
        scores = policy._belief_scores()

        uncertainty_penalty = 0.5 * (scores["sigma_rf"] + scores["sigma_vlc"]) / 4.0
        effective_p_gate = policy.cfg.p_gate - uncertainty_penalty

        high_uncertainty = (
            scores["sigma_rf"] > policy.cfg.sigma_unc
            or scores["sigma_vlc"] > policy.cfg.sigma_unc
        )

        direct_dup = scores["p_dup"] >= effective_p_gate
        uncertainty_dup = (
            high_uncertainty
            and scores["p_dup"] >= effective_p_gate - policy.cfg.delta_unc
        )

        action = policy.act(obs)

        if action == ACTION_DUP:
            counts["DUP"] += 1

            if direct_dup:
                dup_reasons["direct_gate"] += 1
            elif uncertainty_dup:
                dup_reasons["uncertainty_gate"] += 1
            else:
                dup_reasons["other"] += 1
        else:
            counts["non_DUP"] += 1

        obs, reward, terminated, truncated, info = env.step(action)

        if hasattr(policy, "observe"):
            policy.observe(info)

        done = terminated or truncated
        final_info = info

    total = counts["DUP"] + counts["non_DUP"]

    print(f"\nScenario: {scenario}")
    print(f"  TDR={final_info['episode_tdr']:.3f}, E={final_info['episode_mean_energy']:.3f}")
    print(f"  DUP fraction: {counts['DUP'] / total:.3f}")
    print(f"  non-DUP fraction: {counts['non_DUP'] / total:.3f}")
    print("  DUP reasons:")
    for k, v in dup_reasons.items():
        print(f"    {k}: {v} ({v / max(counts['DUP'], 1):.3f})")


def main():
    for scenario in SCENARIOS:
        run_debug(scenario)


if __name__ == "__main__":
    main()
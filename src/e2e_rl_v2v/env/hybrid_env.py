from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from e2e_rl_v2v.sim.channel import create_channel_simulator, ChannelSimulator
from e2e_rl_v2v.luts.reliability_lut import ReliabilityLUT, dup_success_probability


ACTION_RF = 0
ACTION_VLC = 1
ACTION_DUP = 2

ACTION_NAMES = {
    ACTION_RF: "RF",
    ACTION_VLC: "VLC",
    ACTION_DUP: "DUP",
}


@dataclass
class HybridEnvConfig:
    scenario: str = "balanced"
    episode_length: int = 256
    seed: int = 123

    rf_lut_path: str = "artifacts/luts/rf_timely_lut.json"
    vlc_lut_path: str = "artifacts/luts/vlc_timely_lut.json"

    k_total: int = 2

    energy_rf: float = 2.0
    energy_vlc: float = 0.6
    energy_dup: float = 1.3

    missing_obs_value: float = 0.0
    max_obs_age: float = 50.0


class HybridRFVLCEnv:
    """
    Minimal Gym-like environment for end-to-end RL.

    The agent observes only:
    [rf_obs_value, rf_mask, rf_age,
     vlc_obs_value, vlc_mask, vlc_age,
     prev_action_onehot(3),
     prev_ack]

    The agent does NOT observe:
    - true RF SNR
    - true VLC SNR
    - blockage state
    - predictor belief
    """

    def __init__(self, cfg: HybridEnvConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        self.rf_lut = ReliabilityLUT.from_json(cfg.rf_lut_path)
        self.vlc_lut = ReliabilityLUT.from_json(cfg.vlc_lut_path)

        self.channel: ChannelSimulator | None = None

        self.t = 0
        self.prev_action = ACTION_RF
        self.prev_ack = 0.0

        self.last_rf_obs = cfg.missing_obs_value
        self.last_vlc_obs = cfg.missing_obs_value
        self.rf_age = cfg.max_obs_age
        self.vlc_age = cfg.max_obs_age

        self.cum_success = 0.0
        self.cum_energy = 0.0
        self.action_counts = {ACTION_RF: 0, ACTION_VLC: 0, ACTION_DUP: 0}
  
    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            channel_seed = seed
        else:
            channel_seed = self.cfg.seed

        self.channel = create_channel_simulator(self.cfg.scenario, seed=channel_seed)

        self.t = 0
        self.prev_action = ACTION_RF
        self.prev_ack = 0.0

        self.last_rf_obs = self.cfg.missing_obs_value
        self.last_vlc_obs = self.cfg.missing_obs_value
        self.rf_age = self.cfg.max_obs_age
        self.vlc_age = self.cfg.max_obs_age

        self.cum_success = 0.0
        self.cum_energy = 0.0
        self.action_counts = {ACTION_RF: 0, ACTION_VLC: 0, ACTION_DUP: 0}

        obs = self._make_obs(rf_mask=0.0, vlc_mask=0.0)

        info = {
            "scenario": self.cfg.scenario,
            "t": self.t,
        }

        return obs, info

    def get_oracle_info(self) -> dict[str, float]:
        if self.channel is None:
            raise RuntimeError("Call reset() before get_oracle_info().")

        hidden = self.channel.get_hidden_state()

        return {
            "snr_rf_true": hidden["snr_rf"],
            "snr_vlc_true": hidden["snr_vlc"],
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.channel is None:
            raise RuntimeError("Call reset() before step().")

        if action not in ACTION_NAMES:
            raise ValueError(f"Invalid action {action}. Use 0=RF, 1=VLC, 2=DUP.")

        # 1. Advance hidden channel world.
        snr_rf_true, snr_vlc_true = self.channel.step()

        # 2. Decide which links are used/measured.
        use_rf = action in (ACTION_RF, ACTION_DUP)
        use_vlc = action in (ACTION_VLC, ACTION_DUP)

        rf_meas, vlc_meas = self.channel.measure(
            measure_rf=use_rf,
            measure_vlc=use_vlc,
        )

        # 3. Compute success probability from true hidden SNR + LUT.
        success_prob = self._success_probability(
            action=action,
            snr_rf=snr_rf_true,
            snr_vlc=snr_vlc_true,
        )

        ack = float(self.rng.random() < success_prob)

        # 4. Compute energy cost.
        energy = self._energy(action)

        # 5. Update observation memory.
        rf_mask = 1.0 if rf_meas is not None else 0.0
        vlc_mask = 1.0 if vlc_meas is not None else 0.0

        if rf_meas is not None:
            self.last_rf_obs = float(rf_meas)
            self.rf_age = 0.0
        else:
            self.rf_age = min(self.rf_age + 1.0, self.cfg.max_obs_age)

        if vlc_meas is not None:
            self.last_vlc_obs = float(vlc_meas)
            self.vlc_age = 0.0
        else:
            self.vlc_age = min(self.vlc_age + 1.0, self.cfg.max_obs_age)

        # 6. Update logs.
        self.t += 1
        self.prev_action = action
        self.prev_ack = ack

        self.cum_success += ack
        self.cum_energy += energy
        self.action_counts[action] += 1

        terminated = False
        truncated = self.t >= self.cfg.episode_length

        obs = self._make_obs(rf_mask=rf_mask, vlc_mask=vlc_mask)

        reward = ack  # constrained RL: reward = success only; energy is cost in info

        info = {
            "scenario": self.cfg.scenario,
            "t": self.t,
            "action": action,
            "action_name": ACTION_NAMES[action],
            "ack": ack,
            "success_prob": success_prob,
            "cost_energy": energy,
            "snr_rf_true": snr_rf_true,
            "snr_vlc_true": snr_vlc_true,
            "rf_meas": rf_meas,
            "vlc_meas": vlc_meas,
            "rf_observed": bool(rf_mask),
            "vlc_observed": bool(vlc_mask),
        }

        if truncated:
            info["episode_tdr"] = self.cum_success / self.t
            info["episode_mean_energy"] = self.cum_energy / self.t
            info["episode_action_counts"] = dict(self.action_counts)

        return obs, reward, terminated, truncated, info

    def _make_obs(self, rf_mask: float, vlc_mask: float) -> np.ndarray:
        prev_action_onehot = np.zeros(3, dtype=np.float32)
        prev_action_onehot[self.prev_action] = 1.0

        obs = np.array(
            [
                self.last_rf_obs,
                rf_mask,
                self.rf_age,
                self.last_vlc_obs,
                vlc_mask,
                self.vlc_age,
                prev_action_onehot[0],
                prev_action_onehot[1],
                prev_action_onehot[2],
                self.prev_ack,
            ],
            dtype=np.float32,
        )

        return obs

    def _success_probability(self, action: int, snr_rf: float, snr_vlc: float) -> float:
        if action == ACTION_RF:
            return self.rf_lut.p_timely(snr_rf, k=self.cfg.k_total)

        if action == ACTION_VLC:
            return self.vlc_lut.p_timely(snr_vlc, k=self.cfg.k_total)

        if action == ACTION_DUP:
            p_rf = self.rf_lut.p_timely(snr_rf, k=1)
            p_vlc = self.vlc_lut.p_timely(snr_vlc, k=1)
            return dup_success_probability(p_rf, p_vlc)

        raise ValueError(f"Invalid action: {action}")

    def _energy(self, action: int) -> float:
        if action == ACTION_RF:
            return self.cfg.energy_rf
        if action == ACTION_VLC:
            return self.cfg.energy_vlc
        if action == ACTION_DUP:
            return self.cfg.energy_dup
        raise ValueError(f"Invalid action: {action}")
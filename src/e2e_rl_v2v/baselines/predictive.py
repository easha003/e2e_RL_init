from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from e2e_rl_v2v.env.hybrid_env import ACTION_RF, ACTION_VLC, ACTION_DUP
from e2e_rl_v2v.luts.reliability_lut import ReliabilityLUT, dup_success_probability
from e2e_rl_v2v.baselines.predictor import AR1PerLinkPredictor, AR1PerLinkPredictorConfig


@dataclass
class PredictivePolicyConfig:
    rf_lut_path: str = "artifacts/luts/rf_timely_lut.json"
    vlc_lut_path: str = "artifacts/luts/vlc_timely_lut.json"

    k_total: int = 2
    conf_k: float = 0.8
    hysteresis_margin_prob: float = 0.05
    epsilon: float = 0.02

    threshold_rf: float = 7.0
    threshold_vlc: float = 12.0

    p_gate: float = 0.78
    sigma_unc: float = 3.0
    delta_unc: float = 0.10

    seed: int = 123


class PredictiveBasePolicy:
    name = "PredictiveBase"

    def __init__(
        self,
        cfg: PredictivePolicyConfig | None = None,
        predictor_cfg: AR1PerLinkPredictorConfig | None = None,
    ):
        self.cfg = cfg or PredictivePolicyConfig()
        self.predictor_cfg = predictor_cfg or AR1PerLinkPredictorConfig()

        self.rf_lut = ReliabilityLUT.from_json(self.cfg.rf_lut_path)
        self.vlc_lut = ReliabilityLUT.from_json(self.cfg.vlc_lut_path)

        self.predictor = AR1PerLinkPredictor(self.predictor_cfg)
        self.rng = np.random.default_rng(self.cfg.seed)

        self.prev_action = ACTION_RF

    def reset(self) -> None:
        self.predictor.reset()
        self.prev_action = ACTION_RF

    def observe(self, info: dict) -> None:
        rf_meas = info.get("rf_meas")
        vlc_meas = info.get("vlc_meas")
        self.predictor.update(rf_meas=rf_meas, vlc_meas=vlc_meas)

    def _belief_scores(self) -> dict:
        rf_belief, vlc_belief = self.predictor.predict()

        sigma_rf = float(np.sqrt(max(rf_belief.var, 1e-9)))
        sigma_vlc = float(np.sqrt(max(vlc_belief.var, 1e-9)))

        snr_rf_eff = rf_belief.mu - self.cfg.conf_k * sigma_rf
        snr_vlc_eff = vlc_belief.mu - self.cfg.conf_k * sigma_vlc

        p_rf = self.rf_lut.p_timely(snr_rf_eff, k=self.cfg.k_total)
        p_vlc = self.vlc_lut.p_timely(snr_vlc_eff, k=self.cfg.k_total)

        p_dup_rf = self.rf_lut.p_timely(snr_rf_eff, k=1)
        p_dup_vlc = self.vlc_lut.p_timely(snr_vlc_eff, k=1)
        p_dup = dup_success_probability(p_dup_rf, p_dup_vlc)

        return {
            "mu_rf": rf_belief.mu,
            "mu_vlc": vlc_belief.mu,
            "sigma_rf": sigma_rf,
            "sigma_vlc": sigma_vlc,
            "snr_rf_eff": snr_rf_eff,
            "snr_vlc_eff": snr_vlc_eff,
            "p_rf": p_rf,
            "p_vlc": p_vlc,
            "p_dup": p_dup,
        }

    def _best_link_with_hysteresis(
        self,
        p_rf: float,
        p_vlc: float,
        sigma_rf: float = 0.0,
        sigma_vlc: float = 0.0,
    ) -> int:
        prefer = ACTION_RF if p_rf >= p_vlc else ACTION_VLC

        if self.prev_action in (ACTION_RF, ACTION_VLC):
            margin = abs(p_rf - p_vlc)
            if margin < self.cfg.hysteresis_margin_prob:
                prefer = self.prev_action

        if self.cfg.epsilon > 0.0 and prefer in (ACTION_RF, ACTION_VLC):
            uncertainty = (sigma_rf + sigma_vlc) / 2.0
            explore_prob = self.cfg.epsilon * (
                1.0 + 0.5 * min(uncertainty / 3.0, 1.0)
            )

            if self.rng.random() < explore_prob:
                prefer = ACTION_VLC if prefer == ACTION_RF else ACTION_RF

        return prefer


class ThresholdBeliefPolicy(PredictiveBasePolicy):
    name = "Threshold-Belief"

    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        scores = self._belief_scores()

        rf_ok = scores["mu_rf"] >= self.cfg.threshold_rf
        vlc_ok = scores["mu_vlc"] >= self.cfg.threshold_vlc

        if rf_ok and vlc_ok:
            action = ACTION_VLC if scores["mu_vlc"] >= scores["mu_rf"] else ACTION_RF
        elif rf_ok:
            action = ACTION_RF
        elif vlc_ok:
            action = ACTION_VLC
        else:
            action = ACTION_DUP

        self.prev_action = action
        return action


class BestLinkPolicy(PredictiveBasePolicy):
    name = "Best-Link"

    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        scores = self._belief_scores()

        action = self._best_link_with_hysteresis(
            p_rf=scores["p_rf"],
            p_vlc=scores["p_vlc"],
            sigma_rf=scores["sigma_rf"],
            sigma_vlc=scores["sigma_vlc"],
)

        self.prev_action = action
        return action


class ConditionalDUPPolicy(PredictiveBasePolicy):
    name = "Conditional-DUP"

    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        scores = self._belief_scores()

        uncertainty_penalty = 0.5 * (scores["sigma_rf"] + scores["sigma_vlc"]) / 4.0
        p_gate_eff = self.cfg.p_gate - uncertainty_penalty

        high_uncertainty = (
            scores["sigma_rf"] > self.cfg.sigma_unc
            or scores["sigma_vlc"] > self.cfg.sigma_unc
        )

        use_dup = scores["p_dup"] >= p_gate_eff

        if high_uncertainty and scores["p_dup"] >= p_gate_eff - self.cfg.delta_unc:
            use_dup = True

        if use_dup:
            action = ACTION_DUP
        else:
            action = self._best_link_with_hysteresis(
                p_rf=scores["p_rf"],
                p_vlc=scores["p_vlc"],
                sigma_rf=scores["sigma_rf"],
                sigma_vlc=scores["sigma_vlc"],
)

        self.prev_action = action
        return action
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class LinkBelief:
    mu: float
    var: float


@dataclass
class AR1PerLinkPredictorConfig:
    phi_rf: float = 0.94
    q_rf: float = 0.3
    m_rf: float = 8.0

    phi_vlc: float = 0.88
    q_vlc: float = 0.5
    m_vlc: float = 12.5

    r: float = 0.5

    mu_rf_init: float = 8.0
    var_rf_init: float = 2.0
    mu_vlc_init: float = 12.5
    var_vlc_init: float = 2.0

    blockage_threshold: float = -12.0
    blockage_recovery_rate: float = 0.95
    max_vlc_var: float = 8.0


class AR1PerLinkPredictor:
    """
    Lightweight predictor baseline.

    This belongs only to old baselines.
    The end-to-end RL agent must NOT use this.
    """

    def __init__(self, cfg: AR1PerLinkPredictorConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.rf = LinkBelief(self.cfg.mu_rf_init, self.cfg.var_rf_init)
        self.vlc = LinkBelief(self.cfg.mu_vlc_init, self.cfg.var_vlc_init)

    def predict(self) -> tuple[LinkBelief, LinkBelief]:
        self.rf = LinkBelief(
            mu=self.cfg.m_rf + self.cfg.phi_rf * (self.rf.mu - self.cfg.m_rf),
            var=self.cfg.phi_rf**2 * self.rf.var + self.cfg.q_rf,
        )

        self.vlc = LinkBelief(
            mu=self.cfg.m_vlc + self.cfg.phi_vlc * (self.vlc.mu - self.cfg.m_vlc),
            var=self.cfg.phi_vlc**2 * self.vlc.var + self.cfg.q_vlc,
        )

        return self.rf, self.vlc

    def update(self, rf_meas: float | None, vlc_meas: float | None) -> None:
        if rf_meas is not None:
            self.rf = self._kalman_update(self.rf, rf_meas)

        if vlc_meas is not None:
            self.vlc = self._update_vlc(vlc_meas)

    def _kalman_update(self, belief: LinkBelief, meas: float) -> LinkBelief:
        k_gain = belief.var / (belief.var + self.cfg.r)
        mu = belief.mu + k_gain * (meas - belief.mu)
        var = (1.0 - k_gain) * belief.var
        return LinkBelief(float(mu), float(max(var, 1e-6)))

    def _update_vlc(self, meas: float) -> LinkBelief:
        # If VLC looks blocked, do not fully trust it as ordinary Gaussian SNR.
        if meas <= self.cfg.blockage_threshold + 1.0:
            mu = (
                self.cfg.blockage_recovery_rate * self.cfg.m_vlc
                + (1.0 - self.cfg.blockage_recovery_rate) * self.vlc.mu
            )
            var = min(self.cfg.max_vlc_var, self.vlc.var + 2.0)
            return LinkBelief(float(mu), float(var))

        return self._kalman_update(self.vlc, meas)
from __future__ import annotations

import numpy as np

from e2e_rl_v2v.env.hybrid_env import ACTION_RF, ACTION_VLC, ACTION_DUP
from e2e_rl_v2v.luts.reliability_lut import ReliabilityLUT, dup_success_probability


class StaleOraclePolicy:
    """
    One-step Oracle baseline.

    It uses true hidden SNR from env info/debug state.
    This is NOT realistic for deployment.
    It is only an upper-bound baseline.
    """

    name = "Oracle"

    def __init__(
        self,
        rf_lut_path: str = "artifacts/luts/rf_timely_lut.json",
        vlc_lut_path: str = "artifacts/luts/vlc_timely_lut.json",
        k_total: int = 2,
    ):
        self.rf_lut = ReliabilityLUT.from_json(rf_lut_path)
        self.vlc_lut = ReliabilityLUT.from_json(vlc_lut_path)
        self.k_total = k_total

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        if info is None:
            raise ValueError("OraclePolicy requires info with true SNR values.")

        snr_rf = info["snr_rf_true"]
        snr_vlc = info["snr_vlc_true"]

        p_rf = self.rf_lut.p_timely(snr_rf, k=self.k_total)
        p_vlc = self.vlc_lut.p_timely(snr_vlc, k=self.k_total)

        p_dup_rf = self.rf_lut.p_timely(snr_rf, k=1)
        p_dup_vlc = self.vlc_lut.p_timely(snr_vlc, k=1)
        p_dup = dup_success_probability(p_dup_rf, p_dup_vlc)

        scores = {
            ACTION_RF: p_rf,
            ACTION_VLC: p_vlc,
            ACTION_DUP: p_dup,
        }

        return max(scores, key=scores.get)
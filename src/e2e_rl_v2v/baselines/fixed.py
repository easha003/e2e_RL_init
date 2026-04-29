from __future__ import annotations

import numpy as np

from e2e_rl_v2v.env.hybrid_env import ACTION_RF, ACTION_VLC, ACTION_DUP


class BasePolicy:
    name: str = "base"

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        raise NotImplementedError


class RFOnlyPolicy(BasePolicy):
    name = "RF-Only"

    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        return ACTION_RF


class VLCOnlyPolicy(BasePolicy):
    name = "VLC-Only"

    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        return ACTION_VLC


class AlwaysDUPPolicy(BasePolicy):
    name = "Always-DUP"

    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        return ACTION_DUP


class RandomPolicy(BasePolicy):
    name = "Random"

    def __init__(self, seed: int = 123):
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        return int(self.rng.integers(0, 3))
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ReliabilityLUT:
    p_timely_by_k: dict[int, tuple[np.ndarray, np.ndarray]]

    @classmethod
    def from_json(cls, path: str | Path) -> "ReliabilityLUT":
        path = Path(path)

        with path.open("r") as f:
            data: dict[str, Any] = json.load(f)

        if "tables" not in data:
            raise ValueError(f"Expected key 'tables' in LUT file: {path}")

        p_timely_by_k: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for k_str, table in data["tables"].items():
            k = int(k_str)

            snr_grid = np.asarray(table["snr_grid"], dtype=float)
            probs = np.asarray(table["p_timely"], dtype=float)

            if snr_grid.shape != probs.shape:
                raise ValueError(
                    f"LUT shape mismatch for K={k}: "
                    f"snr_grid shape={snr_grid.shape}, "
                    f"p_timely shape={probs.shape}"
                )

            probs = np.clip(probs, 0.0, 1.0)
            probs = np.maximum.accumulate(probs)

            p_timely_by_k[k] = (snr_grid, probs)

        return cls(p_timely_by_k=p_timely_by_k)

    def p_timely(self, snr_db: float, k: int) -> float:
        if k <= 0:
            return 0.0

        if k not in self.p_timely_by_k:
            raise ValueError(
                f"K={k} not found in LUT. Available K values: "
                f"{sorted(self.p_timely_by_k.keys())}"
            )

        snr_grid, probs = self.p_timely_by_k[k]

        p = np.interp(
            snr_db,
            snr_grid,
            probs,
            left=probs[0],
            right=probs[-1],
        )

        return float(np.clip(p, 0.0, 1.0))


def dup_success_probability(p_rf: float, p_vlc: float) -> float:
    p_rf = float(np.clip(p_rf, 0.0, 1.0))
    p_vlc = float(np.clip(p_vlc, 0.0, 1.0))

    return 1.0 - (1.0 - p_rf) * (1.0 - p_vlc)
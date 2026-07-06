"""2D LiDAR: vectorized ray casting against the world's lidar segment set.

Solves ray-segment intersection for all (beam, segment) pairs at once:
    origin + t * dir = p1 + u * (p2 - p1),  t >= 0, 0 <= u <= 1
using 2D cross products. B beams x S segments stays small (< a few million
pairs) for the world sizes this simulator targets.
"""

from __future__ import annotations

import numpy as np

from waymark_sim.config import LidarConfig
from waymark_sim.core.world_index import WorldGeometryIndex


class Lidar:
    def __init__(self, config: LidarConfig | None = None):
        self.config = config or LidarConfig()
        self._beam_angles = self.config.angles()

    def scan(self, index: WorldGeometryIndex, pose: np.ndarray) -> np.ndarray:
        """Ranges (num_beams,) float32 from `pose` (x, y, yaw). No hit -> range_max."""
        cfg = self.config
        segs = index.lidar_segments
        if segs.shape[0] == 0:
            return np.full(cfg.num_beams, cfg.range_max, dtype=np.float32)

        origin = np.array([pose[0], pose[1]], dtype=np.float64)
        angles = self._beam_angles + float(pose[2])
        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (B, 2)

        p1 = segs[:, 0:2]  # (S, 2)
        e = segs[:, 2:4] - p1  # (S, 2)
        f = p1 - origin  # (S, 2)

        # cross(d_i, e_j), cross(f_j, e_j), cross(f_j, d_i)
        denom = d[:, 0:1] * e[None, :, 1] - d[:, 1:2] * e[None, :, 0]  # (B, S)
        f_cross_e = f[:, 0] * e[:, 1] - f[:, 1] * e[:, 0]  # (S,)
        f_cross_d = f[None, :, 0] * d[:, 1:2] - f[None, :, 1] * d[:, 0:1]  # (B, S)

        with np.errstate(divide="ignore", invalid="ignore"):
            t = f_cross_e[None, :] / denom  # distance along ray
            u = f_cross_d / denom  # position along segment

        valid = (np.abs(denom) > 1e-12) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
        t = np.where(valid, t, np.inf)
        ranges = t.min(axis=1)
        ranges = np.clip(ranges, cfg.range_min, cfg.range_max)
        return ranges.astype(np.float32)

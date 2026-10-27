"""Robot motion with rollback collision handling.

Within one control step the robot integrates `n_substeps` physics substeps of
`dt` each. If a substep would end in collision, the pose rolls back to the
previous substep and the remaining substeps are skipped (velocity zeroed).
`collided` reports whether at least one collision candidate occurred.
"""

from __future__ import annotations

import numpy as np

from waymark_sim.core.kinematics import unicycle_step
from waymark_sim.core.world_index import WorldGeometryIndex


class CollisionChecker:
    def __init__(self, index: WorldGeometryIndex, robot_radius: float):
        self.index = index
        self.robot_radius = robot_radius

    def in_collision(self, pose: np.ndarray) -> bool:
        return self.index.collides_circle(float(pose[0]), float(pose[1]), self.robot_radius)

    def move(
        self,
        pose: np.ndarray,
        v: float,
        omega: float,
        dt: float,
        n_substeps: int = 1,
    ) -> tuple[np.ndarray, bool]:
        current = np.asarray(pose, dtype=np.float64)
        for _ in range(n_substeps):
            candidate = unicycle_step(current, v, omega, dt)
            if self.index.collides_circle(
                float(candidate[0]), float(candidate[1]), self.robot_radius
            ):
                return current, True
            current = candidate
        return current, False


class CollisionEvents:
    """Count blocked-motion encounters; rearm after 5 cm of free displacement.

    Pausing or rotating at the same contact does not create a new encounter.
    This consumes physics collision flags, never LiDAR proximity thresholds.
    """

    def __init__(self) -> None:
        self.count = 0
        self._contact_pose: np.ndarray | None = None

    def update(self, pose: np.ndarray, collided: bool) -> None:
        position = np.asarray(pose)[:2]
        if collided:
            if self._contact_pose is None:
                self.count += 1
            self._contact_pose = position.copy()
        elif self._contact_pose is not None:
            if np.linalg.norm(position - self._contact_pose) >= 0.05:
                self._contact_pose = None

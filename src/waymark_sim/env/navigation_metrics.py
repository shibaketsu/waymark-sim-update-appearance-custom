"""Streaming random-goal navigation metrics, independent of the driving policy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from waymark_sim.core.collision import CollisionEvents
from waymark_sim.core.frames import goal_in_robot_frame
from waymark_sim.core.kinematics import wrap_angle
from waymark_sim.maps.occupancy import OccupancyGrid


class NavigationMetrics:
    def __init__(self, path: Path, settings: dict):
        self.path = path
        self.settings = settings
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Never silently overwrite an earlier experiment.
        with self.path.open("x"):
            pass
        self.current: dict | None = None
        self.reference_path: np.ndarray | None = None
        self.previous_pose = np.zeros(3)
        self.completed = self.successes = self.scored = self.excluded = self.interrupted = 0
        self.spl_sum = 0.0
        self.total_collisions = self.total_collision_steps = 0
        self.recovery_attempts = self.recovery_collisions = 0
        self.recovery_distance = 0.0

    @property
    def mean_spl(self) -> float | None:
        return self.spl_sum / self.scored if self.scored else None

    def start(self, pose, goal, grid: OccupancyGrid, world_id: str, reference_start=None) -> None:
        self.finish("interrupted")
        pose, goal = np.asarray(pose), np.asarray(goal)
        anchor = pose if reference_start is None else np.asarray(reference_start)
        path = grid.astar(anchor[:2], goal[:2])
        length = None
        self.reference_path = None
        if path is not None:
            reference = np.vstack([pose[:2], anchor[:2], path, goal[:2]])
            self.reference_path = reference
            length = float(np.linalg.norm(np.diff(reference, axis=0), axis=1).sum())
        local = goal_in_robot_frame(pose, goal)
        self.previous_pose = pose.copy()
        self.collision_events = CollisionEvents()
        self.current = dict(
            world_id=world_id,
            start_pose=pose.tolist(),
            reference_start_pose=anchor.tolist(),
            goal_pose=goal.tolist(),
            initial_bearing_deg=float(np.rad2deg(np.arctan2(local[1], local[0]))),
            shortest_path_length=length,
            travelled=0.0,
            rotation_radians=0.0,
            steps=0,
            simulation_seconds=0.0,
            collisions=0,
            collision_steps=0,
            collision_seconds=0.0,
            distance_to_goal=float(np.linalg.norm(goal[:2] - pose[:2])),
            exclusion_reason=None if length is not None else "no_reference_path",
        )

    def invalidate(self, reason: str) -> None:
        if self.current is not None:
            self.current["exclusion_reason"] = reason

    def update(self, pose, collision: bool, dt: float) -> None:
        if self.current is None:
            return
        pose = np.asarray(pose)
        self.current["travelled"] += float(np.linalg.norm(pose[:2] - self.previous_pose[:2]))
        self.current["rotation_radians"] += abs(wrap_angle(float(pose[2] - self.previous_pose[2])))
        self.current["steps"] += 1
        self.current["simulation_seconds"] += dt
        self.collision_events.update(pose, collision)
        self.current["collisions"] = self.collision_events.count
        self.current["collision_steps"] += int(collision)
        self.current["collision_seconds"] += dt * int(collision)
        self.current["distance_to_goal"] = float(
            np.linalg.norm(pose[:2] - np.asarray(self.current["goal_pose"][:2]))
        )
        self.previous_pose = pose.copy()

    def finish(self, outcome: str) -> dict | None:
        if self.current is None:
            return None
        row, self.current = self.current, None
        self.total_collisions += row["collisions"]
        self.total_collision_steps += row["collision_steps"]
        row.update(outcome=outcome, success=outcome == "success", spl=None)
        if outcome == "interrupted":
            self.interrupted += 1
        else:
            self.completed += 1
            if row["exclusion_reason"] is None:
                length = row["shortest_path_length"]
                row["spl"] = float(row["success"]) * length / max(length, row["travelled"], 1e-9)
                self.scored += 1
                self.successes += int(row["success"])
                self.spl_sum += row["spl"]
            else:
                self.excluded += 1
        with self.path.open("a") as output:
            output.write(json.dumps(row) + "\n")
        self._save_summary()
        return row

    def record_recovery(self, result: dict) -> None:
        self.recovery_attempts += 1
        self.recovery_distance += result["distance"]
        self.recovery_collisions += result["collisions"]
        with self.path.with_suffix(".recovery.jsonl").open("a") as output:
            output.write(json.dumps({"after_completed": self.completed, **result}) + "\n")
        self._save_summary()

    def _save_summary(self) -> None:
        summary = dict(
            metrics_version=2,
            collisions=self.total_collisions,
            collision_steps=self.total_collision_steps,
            collision_definition=(
                "physics rollback events; rearm after 0.05 m collision-free displacement"
            ),
            recovery_attempts=self.recovery_attempts,
            recovery_distance=self.recovery_distance,
            recovery_collisions=self.recovery_collisions,
            settings=self.settings,
            completed=self.completed,
            successes=self.successes,
            success_rate=self.successes / self.scored if self.scored else None,
            scored=self.scored,
            excluded=self.excluded,
            interrupted=self.interrupted,
            mean_spl=self.mean_spl,
            reference="8-connected A* on robot-radius-inflated grid, with endpoint connectors",
        )
        target = self.path.with_suffix(".summary.json")
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary, indent=2, default=str) + "\n")
        temporary.replace(target)

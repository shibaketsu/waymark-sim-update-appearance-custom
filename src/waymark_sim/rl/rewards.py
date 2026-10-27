"""A fixed A* reference shapes rewards, without leaking into policy inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardWeights:
    progress: float = 2.0
    arrival: float = 20.0
    collision: float = 10.0
    deviation: float = 0.1
    time: float = 0.01
    smoothness: float = 0.005
    timeout: float = 2.0
    path_change: float = 0.5
    path_bending: float = 0.1
    residual_effort: float = 0.02
    travel: float = 0.05


class RouteReference:
    def __init__(self, path: np.ndarray):
        self.path = np.asarray(path, dtype=np.float64)
        if self.path.ndim != 2 or self.path.shape[1] != 2 or len(self.path) < 2:
            raise ValueError("reference path must have shape (N,2) with N>=2")
        self.segments = np.diff(self.path, axis=0)
        self.lengths = np.linalg.norm(self.segments, axis=1)
        self.cumulative = np.r_[0.0, np.cumsum(self.lengths)]

    def distances(self, xy: np.ndarray) -> tuple[float, float]:
        """Remaining arc length plus cross-track distance, and cross-track alone."""
        displacement = np.asarray(xy) - self.path[:-1]
        fractions = np.clip(
            (displacement * self.segments).sum(axis=1) / np.maximum(self.lengths**2, 1e-12),
            0.0,
            1.0,
        )
        projections = self.path[:-1] + fractions[:, None] * self.segments
        distances = np.linalg.norm(projections - xy, axis=1)
        index = int(np.argmin(distances))
        progress = self.cumulative[index] + fractions[index] * self.lengths[index]
        deviation = float(distances[index])
        remaining = float(self.cumulative[-1] - progress + deviation)
        return remaining, deviation


def path_change_cost(previous_path: np.ndarray | None, path: np.ndarray, scale: float) -> float:
    """Compare overlapping future paths in world coordinates at equal arc distances.

    Remove the traversed part of the old path and tolerate 5 cm differences.
    Duplicate waypoints and a newly collapsed (stop) path remain well-defined.
    """
    if previous_path is None:
        return 0.0
    previous = RouteReference(previous_path)
    current = RouteReference(path)
    remaining, deviation = previous.distances(path[0])
    available = max(remaining - deviation, 0.0)
    if available < 1e-8:
        return 0.0
    offset = previous.cumulative[-1] - available
    horizon = min(available, current.cumulative[-1]) if current.cumulative[-1] > 1e-8 else available
    distances = np.linspace(0.0, horizon, 9)[1:]
    old_points = np.column_stack(
        [
            np.interp(offset + distances, previous.cumulative, previous.path[:, axis])
            for axis in range(2)
        ]
    )
    new_points = np.column_stack(
        [np.interp(distances, current.cumulative, current.path[:, axis]) for axis in range(2)]
    )
    differences = np.maximum(np.linalg.norm(new_points - old_points, axis=1) - 0.05, 0.0)
    return min(float(np.mean((differences / scale) ** 2)), 4.0)


def path_bending_cost(path: np.ndarray) -> float:
    segments = np.diff(path, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    segments = segments[lengths > 1e-6]
    lengths = lengths[lengths > 1e-6]
    if len(segments) < 2:
        return 0.0
    directions = segments / lengths[:, None]
    return float(np.mean(1.0 - np.clip(np.sum(directions[:-1] * directions[1:], axis=1), -1, 1)))


def reward_terms(
    previous_remaining: float,
    remaining: float,
    deviation: float,
    collisions: int,
    action_change: float,
    success: bool,
    timeout: bool,
    gamma: float,
    weights: RewardWeights,
    path_change: float = 0.0,
    path_bending: float = 0.0,
    residual_effort: float = 0.0,
    travel: float = 0.0,
) -> dict[str, float]:
    # Phi(s)=-distance. Set terminal potential to zero only on true arrival;
    # time-limit truncations retain it for SAC's bootstrapped value target.
    next_remaining = 0.0 if success else remaining
    return {
        "progress": weights.progress * (previous_remaining - gamma * next_remaining),
        "arrival": weights.arrival * float(success),
        "collision": -weights.collision * collisions,
        "deviation": -weights.deviation * min(deviation**2, 4.0),
        "time": -weights.time,
        "smoothness": -weights.smoothness * action_change,
        "path_change": -weights.path_change * path_change,
        "path_bending": -weights.path_bending * path_bending,
        "residual_effort": -weights.residual_effort * residual_effort,
        "travel": -weights.travel * travel,
        "timeout": -weights.timeout * float(timeout and not success),
    }

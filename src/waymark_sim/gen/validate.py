"""World validation: connectivity and reachability on the inflated GT grid."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from waymark_sim.core.types import World
from waymark_sim.maps.occupancy import OccupancyGrid

INFLATE_MARGIN = 0.05  # extra inflation beyond robot radius for validation
MIN_REACHABLE_FRACTION = 0.90  # of free cells, from spawn


@dataclass
class ValidationResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    reachable_goal_indices: list[int] = field(default_factory=list)
    grid: OccupancyGrid | None = None


def validate_world(world: World, resolution: float = 0.05) -> ValidationResult:
    grid = OccupancyGrid.from_world(world, resolution)
    inflated = grid.inflated(world.robot_radius + INFLATE_MARGIN)
    free = inflated.free_mask()
    reasons: list[str] = []

    if not free.any():
        return ValidationResult(False, ["no free space after inflation"], grid=grid)

    sy, sx = inflated.world_to_grid(np.asarray(world.spawn[:2]))
    if not (0 <= sy < inflated.height and 0 <= sx < inflated.width) or not free[sy, sx]:
        return ValidationResult(False, [f"spawn {world.spawn[:2]} not in free space"], grid=grid)

    labels, _ = ndimage.label(free, structure=np.ones((3, 3), dtype=bool))
    spawn_label = labels[sy, sx]

    reachable_fraction = float((labels == spawn_label).sum()) / float(free.sum())
    if reachable_fraction < MIN_REACHABLE_FRACTION:
        reasons.append(f"only {reachable_fraction:.2f} of free space reachable from spawn")

    reachable_goals: list[int] = []
    for i, goal in enumerate(world.goals):
        gy, gx = inflated.world_to_grid(np.asarray(goal.pose[:2]))
        if 0 <= gy < inflated.height and 0 <= gx < inflated.width and free[gy, gx]:
            if labels[gy, gx] == spawn_label:
                reachable_goals.append(i)
    if not reachable_goals:
        reasons.append("no goal reachable from spawn")

    return ValidationResult(not reasons, reasons, reachable_goals, grid=grid)

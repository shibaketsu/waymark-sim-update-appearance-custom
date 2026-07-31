"""World validation: connectivity and reachability on the inflated GT grid."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from waymark_sim.core.types import World
from waymark_sim.maps.occupancy import OccupancyGrid

INFLATE_MARGIN = 0.05  # extra inflation beyond robot radius for validation
MIN_REACHABLE_FRACTION = 0.90  # of free cells, from spawn
# Goal cells get extra clearance: a goal squeezed into a slot barely wider
# than the robot is reachable on the inflated grid but not reliably trackable
# by pursuit controllers, so such goals are dropped from the episode pool.
GOAL_CLEARANCE_MARGIN = 0.15
# Episodes shorter than this aren't useful for evaluation; measured as actual
# A* path length (not straight-line), since a wall can force a detour.
MIN_START_GOAL_PATH_LENGTH = 3.0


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

    goal_free = grid.inflated(
        world.robot_radius + INFLATE_MARGIN + GOAL_CLEARANCE_MARGIN
    ).free_mask()
    reachable_goals: list[int] = []
    for i, goal in enumerate(world.goals):
        gy, gx = inflated.world_to_grid(np.asarray(goal.pose[:2]))
        if 0 <= gy < inflated.height and 0 <= gx < inflated.width and goal_free[gy, gx]:
            if labels[gy, gx] == spawn_label:
                # Straight-line distance is a lower bound on path length, so a
                # goal that already clears the bar in a straight line needs no
                # A* call; only ambiguous (straight-line-close) goals do.
                dx = goal.pose[0] - world.spawn[0]
                dy = goal.pose[1] - world.spawn[1]
                if dx * dx + dy * dy < MIN_START_GOAL_PATH_LENGTH**2:
                    path_len = inflated.shortest_path_length(world.spawn[:2], goal.pose[:2])
                    if path_len is None or path_len < MIN_START_GOAL_PATH_LENGTH:
                        continue
                reachable_goals.append(i)
    if not reachable_goals:
        reasons.append(f"no goal reachable and >= {MIN_START_GOAL_PATH_LENGTH}m from spawn")

    return ValidationResult(not reasons, reasons, reachable_goals, grid=grid)

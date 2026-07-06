"""Debug artifact: toy world + a short driven trajectory -> out/debug/toy_world.png."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPolygon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from conftest import make_toy_world
from waymark_sim.core.collision import CollisionChecker
from waymark_sim.core.world_index import WorldGeometryIndex, entity_world_polygon


def main() -> None:
    world = make_toy_world()
    index = WorldGeometryIndex(world)
    checker = CollisionChecker(index, world.robot_radius)

    # Drive an arc, then straight into the box to show the rollback stop.
    pose = np.array(world.spawn, dtype=np.float64)
    traj = [pose.copy()]
    for _ in range(30):
        pose, _ = checker.move(pose, v=1.0, omega=0.5, dt=0.05, n_substeps=4)
        traj.append(pose.copy())
    for _ in range(40):
        pose, _ = checker.move(pose, v=1.0, omega=0.0, dt=0.05, n_substeps=4)
        traj.append(pose.copy())
    traj = np.array(traj)

    fig, ax = plt.subplots(figsize=(6, 6))
    for e in world.entities:
        poly = entity_world_polygon(e)
        ax.add_patch(MplPolygon(np.asarray(poly.exterior.coords), color="0.4"))
    ax.plot(traj[:, 0], traj[:, 1], "b.-", ms=3, lw=1, label="trajectory")
    ax.add_patch(plt.Circle(traj[-1, :2], world.robot_radius, color="tab:red", alpha=0.6))
    ax.set_xlim(world.bounds[0] - 0.5, world.bounds[2] + 0.5)
    ax.set_ylim(world.bounds[1] - 0.5, world.bounds[3] + 0.5)
    ax.set_aspect("equal")
    ax.legend()
    out = Path("out/debug")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "toy_world.png", dpi=120)
    print(f"saved {out / 'toy_world.png'}")


if __name__ == "__main__":
    main()

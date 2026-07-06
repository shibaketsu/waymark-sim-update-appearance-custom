"""Export a world's GT occupancy grid as a ROS map_server pair (map.pgm/yaml)."""

from __future__ import annotations

import argparse
from pathlib import Path

from waymark_sim.gen.generate import generate_world
from waymark_sim.maps.occupancy import OccupancyGrid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", default="supermarket")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("out/ros_demo"))
    args = parser.parse_args()

    world = generate_world(args.recipe, args.seed)
    grid = OccupancyGrid.from_world(world, world.config.get("map_resolution", 0.05))
    pgm, yml = grid.save_ros(args.out)
    print(f"saved {pgm} and {yml} ({world.world_id})")


if __name__ == "__main__":
    main()

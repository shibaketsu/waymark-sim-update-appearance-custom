"""Generate one world and save every artifact under out/<world_id>/.

Artifacts: world.yaml, world.json, floor_map.{svg,png}, floor_map_semantic.npz,
map.pgm + map.yaml (ROS map_server), nav_graph.json, floor_map_graph_overlay.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from waymark_sim.core.serialization import save_world, world_to_json
from waymark_sim.gen.generate import generate_world
from waymark_sim.maps.floorplan import FloorMapRenderer
from waymark_sim.maps.navgraph import build_nav_graph, draw_graph_overlay, nav_graph_to_json
from waymark_sim.maps.occupancy import OccupancyGrid


def export_world_artifacts(world, out_root: Path, lang: str = "en") -> Path:
    out = out_root / world.world_id
    out.mkdir(parents=True, exist_ok=True)

    save_world(world, out / "world.yaml")
    (out / "world.json").write_text(world_to_json(world))

    resolution = world.config.get("map_resolution", 0.05)
    grid = OccupancyGrid.from_world(world, resolution)
    grid.save_ros(out, name="map")

    FloorMapRenderer(world, resolution=resolution, lang=lang, draw_markers=True).save(out)

    graph = build_nav_graph(world, grid)
    (out / "nav_graph.json").write_text(json.dumps(nav_graph_to_json(graph), indent=1))
    draw_graph_overlay(world, grid, graph, out / "floor_map_graph_overlay.png")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", default="supermarket")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lang", default="en")
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()

    world = generate_world(args.recipe, args.seed)
    out = export_world_artifacts(world, args.out, lang=args.lang)
    print(f"saved artifacts to {out}")
    print(f"instruction: {world.instruction.texts}")


if __name__ == "__main__":
    main()

"""Batch floor-map previews: recipes x seeds -> tiled PNG under out/floormaps/.

Until M5's FloorMapRenderer lands this draws a simple geometric preview
(entities colored, navigable, spawn/goal markers) straight from the World.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.patches import Polygon as MplPolygon

from waymark_sim.core.world_index import entity_world_polygon
from waymark_sim.gen.generate import generate_world
from waymark_sim.gen.recipes import available_recipes


def draw_world(ax, world) -> None:
    xmin, ymin, xmax, ymax = world.bounds
    ax.add_patch(
        MplPolygon(
            [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], color="#f2efe9", zorder=0
        )
    )
    for spec in world.navigable:
        ax.add_patch(MplPolygon(np.asarray(spec.exterior), color="#ffffff", zorder=1))
    for e in world.entities:
        if not e.flags.floorplan_visible:
            continue
        poly = entity_world_polygon(e, "semantic")
        color = e.color_rgb if e.color_rgb else (0.6, 0.6, 0.6)
        ax.add_patch(
            MplPolygon(np.asarray(poly.exterior.coords), color=color, zorder=2, ec="0.3", lw=0.3)
        )
        if e.is_landmark:
            x, y = e.pose[:2]
            ax.annotate(e.name("en"), (x, y), fontsize=3.5, ha="center", va="center", zorder=4)
    sx, sy = world.spawn[:2]
    ax.add_patch(Circle((sx, sy), world.robot_radius, color="tab:blue", zorder=5))
    gx, gy = world.goal.pose[:2]
    ax.add_patch(Circle((gx, gy), world.goal.radius, color="tab:red", alpha=0.5, zorder=5))
    ax.set_xlim(xmin - 0.5, xmax + 0.5)
    ax.set_ylim(ymin - 0.5, ymax + 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipes", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path("out/floormaps"))
    args = parser.parse_args()

    recipes = args.recipes or available_recipes()
    args.out.mkdir(parents=True, exist_ok=True)
    n = args.seeds
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))

    for recipe in recipes:
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.0))
        axes = np.atleast_1d(axes).ravel()
        for seed in range(n):
            world = generate_world(recipe, seed)
            ax = axes[seed]
            draw_world(ax, world)
            title = world.instruction.texts.get("en", "") if world.instruction else ""
            ax.set_title(f"seed {seed}: {title}", fontsize=5)
        for k in range(n, len(axes)):
            axes[k].axis("off")
        fig.tight_layout()
        out_path = args.out / f"{recipe}_tiles.png"
        fig.savefig(out_path, dpi=170)
        plt.close(fig)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()

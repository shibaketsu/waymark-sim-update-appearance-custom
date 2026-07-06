"""Batch floor-map previews: recipes x seeds -> tiled PNG under out/floormaps/.

Renders each world with FloorMapRenderer (the same code path as
obs["floor_map_rgb"]) and composes the results into one tile image per recipe.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from waymark_sim.gen.generate import generate_world
from waymark_sim.gen.recipes import available_recipes
from waymark_sim.maps.floorplan import FloorMapRenderer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipes", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--lang", default="en")
    parser.add_argument("--out", type=Path, default=Path("out/floormaps"))
    args = parser.parse_args()

    recipes = args.recipes or available_recipes()
    args.out.mkdir(parents=True, exist_ok=True)
    n = args.seeds
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))

    for recipe in recipes:
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.6, rows * 3.4))
        axes = np.atleast_1d(axes).ravel()
        for seed in range(n):
            world = generate_world(recipe, seed)
            result = FloorMapRenderer(
                world, resolution=0.05, lang=args.lang, draw_markers=True
            ).render()
            ax = axes[seed]
            ax.imshow(result.rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            title = world.instruction.texts.get(args.lang, "") if world.instruction else ""
            ax.set_title(f"seed {seed}: {title}", fontsize=5.5)
        for k in range(n, len(axes)):
            axes[k].axis("off")
        fig.tight_layout()
        out_path = args.out / f"{recipe}_tiles.png"
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()

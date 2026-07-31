"""Render preview: viewpoints x camera models grid -> out/render/preview_<recipe>.png."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from waymark_sim.gen.generate import generate_world
from waymark_sim.render.config import QUALITY_LEVELS, RenderConfig
from waymark_sim.render.renderer import Renderer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", default="supermarket")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("out/render"))
    parser.add_argument("--quality", default="high", choices=QUALITY_LEVELS)
    args = parser.parse_args()

    world = generate_world(args.recipe, args.seed)
    pose = np.asarray(world.spawn)
    goal = world.goal

    rows = []
    labels = []
    for model, fov in (("pinhole", 60.0), ("pinhole", 110.0), ("fisheye", 110.0)):
        config = RenderConfig(
            width=480, height=360, front_fov_x_deg=fov, front_model=model, quality=args.quality
        )
        renderer = Renderer(world, config)
        row = [
            renderer.camera_obs("front_rgb", pose, goal),
            renderer.camera_obs("third_rgb", pose, goal),
            renderer.camera_obs("goal_rgb", pose, goal),
            renderer.camera_obs("topdown_rgb", pose, goal),
        ]
        renderer.close()
        rows.append(row)
        name = f"{model} {fov:.0f}°" if model == "pinhole" else f"fisheye ({fov:.0f}° src)"
        labels.append(name)

    cols = ["front", "third person", "goal view", "topdown"]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(4 * len(cols), 3 * len(rows)))
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=11)
            if c == 0:
                ax.set_ylabel(labels[r], fontsize=10)
    fig.suptitle(f"{world.world_id}: {world.instruction.texts['en']}", fontsize=11)
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"preview_{args.recipe}.png"
    fig.savefig(out_path, dpi=130)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()

"""OmniVLA file-based smoke test: one forward pass, printed waypoint chunk.

By default renders a fresh supermarket world for the current/goal images
(which also exercises the EGL-before-CUDA init ordering); pass --image to use
an arbitrary file instead (e.g. the submodule's inference/current_img.jpg).

Usage: pixi run -e omnivla omnivla-smoke [-- --modality language --seed 0]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from waymark_sim.policy.omnivla_adapters import GOAL_MODALITIES, waypoints_action


def build_obs_from_sim(seed: int) -> tuple[dict, dict]:
    from waymark_sim.config import ObsConfig
    from waymark_sim.env import WaymarkEnv
    from waymark_sim.render.config import RenderConfig

    env = WaymarkEnv(
        recipe="supermarket",
        obs_config=ObsConfig(front_rgb=True, goal_rgb=True, instruction=True),
        render_config=RenderConfig(),
        lang="en",
    )
    obs, info = env.reset(seed=seed)
    env.close()
    return obs, info


def build_obs_from_file(path: str, instruction: str) -> tuple[dict, dict]:
    from PIL import Image

    rgb = np.asarray(Image.open(path).convert("RGB"))
    obs = {
        "front_rgb": rgb,
        "goal_rgb": rgb,
        "goal_local": np.array([2.0, 0.0, 0.0], dtype=np.float32),
    }
    return obs, {"instruction": instruction}


def main() -> None:
    # pixi forwards a literal "--" separator into the script args; drop it
    # (no positionals in this parser, so "--" carries no meaning here).
    argv = [a for a in sys.argv[1:] if a != "--"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--modality", default="language", choices=GOAL_MODALITIES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image", default=None, help="use an image file instead of the sim")
    parser.add_argument("--instruction", default="move toward the red vending machine")
    args = parser.parse_args(argv)

    if args.image:
        obs, info = build_obs_from_file(args.image, args.instruction)
    else:
        obs, info = build_obs_from_sim(args.seed)
        print(f"instruction: {info['instruction']}")
        print(f"goal_local:  {obs['goal_local']}")

    from waymark_sim.policy import OmniVLAPolicy

    policy = OmniVLAPolicy(checkpoint=args.checkpoint, goal_modality=args.modality)
    policy.reset(obs, info)
    chunk = policy.predict_waypoints(obs, info)

    import torch

    np.set_printoptions(precision=3, suppress=True)
    print(f"\nwaypoint chunk {chunk.shape} [dx, dy, cos, sin] (0.1 m units):\n{chunk}")
    action = waypoints_action(chunk)
    print(f"\nwaypoints action (m, robot frame):\n{action['waypoints']}")
    assert np.isfinite(chunk).all(), "non-finite model output"
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(f"\npeak CUDA memory: {peak:.1f} GiB")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()

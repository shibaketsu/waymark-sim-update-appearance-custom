"""Separate rear turn performance from SAC/rear handoff loops on matched rear starts."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np

from waymark_sim.core.frames import goal_in_robot_frame
from waymark_sim.policy.sac_policy import load_config, select_control_mode
from waymark_sim.rl.base_policy import make_base_policy
from waymark_sim.rl.env import SACNavigationEnv, make_training_sim
from waymark_sim.rl.rear_policy import RearPolicy


def bearing(sim) -> float:
    goal = goal_in_robot_frame(sim.true_pose, sim.goal.pose)
    return float(np.rad2deg(np.arctan2(goal[1], goal[0])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--mode", choices=("rear", "hybrid", "base"), default="rear")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--residual-max-ratio", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.episodes, args.steps) < 1:
        parser.error("episodes and steps must be positive")
    import torch

    torch.set_num_threads(4)
    config = select_control_mode(load_config(args.checkpoint), "hybrid")
    if args.residual_max_ratio is not None:
        config = replace(
            config,
            residual_max_ratio=(None if args.residual_max_ratio == -1 else args.residual_max_ratio),
        )
    metadata = json.loads(args.checkpoint.with_suffix(".json").read_text())
    assert config.rear_checkpoint is not None
    rear = RearPolicy(config.rear_checkpoint)
    if args.mode == "rear":
        config = replace(config, action_mode="direct", use_image=False)
    config = replace(
        config,
        world_seed_offset=20000,
        world_count=20,
        max_episode_steps=args.steps,
        front_start=False,
    )
    base = make_base_policy(config) if args.mode != "rear" else None
    model = None
    if args.mode == "hybrid":
        from stable_baselines3 import SAC

        model = SAC.load(args.checkpoint, device="cpu")
    sim = make_training_sim(metadata["recipe"], config)
    env = SACNavigationEnv(sim, config, base_policy=base, enable_rear=args.mode != "rear")
    rows = []
    try:
        for episode in range(args.episodes):
            # Identical seeds, positions and goals across modes; bearings span the rear half.
            env.reset(seed=args.seed + episode)
            start, goal = sim.true_pose.copy(), np.array(sim.goal.pose)
            angle = np.deg2rad(100 + (episode * 37) % 161)
            start[2] = np.arctan2(goal[1] - start[1], goal[0] - start[0]) - angle
            obs, _ = env.reset(
                seed=args.seed + episode, options={"start_pose": start, "goal_pose": goal}
            )
            rear.reset()
            trace = []
            initial_bearing = bearing(sim)
            initial_distance = float(np.linalg.norm(start[:2] - goal[:2]))
            turn_sign = 0.0
            for step in range(args.steps):
                before = bearing(sim)
                if args.mode == "rear":
                    if not rear.select(sim):
                        break
                    turn_sign = rear.direction
                    _, _, terminated, truncated, info = sim.step(rear.command(sim))
                    controller = "rear_bc"
                else:
                    action = np.zeros(16, dtype=np.float32)
                    if model is not None:
                        action, _ = model.predict(obs, deterministic=True)
                    obs, _, terminated, truncated, info = env.step(action)
                    controller = info["controller"]
                trace.append(
                    {
                        "step": step,
                        "controller": controller,
                        "before_deg": before,
                        "after_deg": bearing(sim),
                        "distance": float(info["distance_to_goal"]),
                        "collision": bool(info["collision"]),
                        "xy": sim.true_pose[:2].tolist(),
                    }
                )
                if terminated or truncated:
                    break
            switches = sum(a["controller"] != b["controller"] for a, b in pairwise(trace))
            row = {
                "episode": episode,
                "initial_bearing": initial_bearing,
                "final_bearing": bearing(sim),
                "faced_goal": abs(bearing(sim)) <= 60,
                "initial_distance": initial_distance,
                "final_distance": float(np.linalg.norm(sim.true_pose[:2] - goal[:2])),
                "steps": len(trace),
                "switches": switches,
                "rear_steps": sum(t["controller"] == "rear_bc" for t in trace),
                "long_turn": bool(turn_sign * initial_bearing < 0) if args.mode == "rear" else None,
                "collisions": int(info["collision_count"]),
                "success": bool(info["success"]),
                "travelled": float(
                    np.linalg.norm(
                        np.diff(np.vstack([start[:2], *[t["xy"] for t in trace]]), axis=0), axis=1
                    ).sum()
                ),
                "trace": trace,
            }
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "trace"}), flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(
                    {
                        "checkpoint": str(args.checkpoint),
                        "mode": args.mode,
                        "residual_max_ratio": config.residual_max_ratio,
                        "seed": args.seed,
                        "step_limit": args.steps,
                        "episodes": rows,
                    },
                    indent=2,
                )
                + "\n"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()

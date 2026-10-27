"""Train rear-goal waypoint imitation from A* labels without OmniVLA."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from waymark_sim.config import ObsConfig
from waymark_sim.core.frames import world_to_body
from waymark_sim.env import WaymarkEnv
from waymark_sim.env.random_goals import RandomGoalSampler
from waymark_sim.rl.rear_policy import REAR_SCALE, rear_features, rear_network


def collect_examples(recipe: str, count: int, world_count: int, offset: int, seed: int):
    rng = np.random.default_rng(seed)
    sim = WaymarkEnv(recipe=recipe, obs_config=ObsConfig(lidar=False, pose=False))
    inputs, targets = [], []
    try:
        for world in range(world_count):
            sim.reset(seed=offset + world)
            sampler = RandomGoalSampler(sim.get_occupancy_grid(), sim.robot_radius + 0.05)
            for _ in range(count // world_count + int(world < count % world_count)):
                start = sampler.sample(sim.true_pose, rng, 0.51)
                goal = sampler.sample(np.array(start), rng, 2.0, 6.0)
                heading = np.arctan2(goal[1] - start[1], goal[0] - start[0])
                pose = (start[0], start[1], heading + np.pi + rng.uniform(-np.pi / 2, np.pi / 2))
                sim.apply_command({"type": "teleport", "pose": pose})
                sim.apply_command({"type": "set_goal", "pose": goal})
                path = sampler.grid.astar(start[:2], goal[:2])
                if path is None:
                    raise RuntimeError("sampled connected start/goal has no A* path")
                path = np.vstack([start[:2], path, goal[:2]])
                arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
                distances = np.linspace(REAR_SCALE / 8, REAR_SCALE, 8)
                points = np.column_stack(
                    [np.interp(distances, arc, path[:, axis]) for axis in range(2)]
                )
                inputs.append(rear_features(sim))
                targets.append(np.clip(world_to_body(pose, points) / REAR_SCALE, -1, 1).ravel())
    finally:
        sim.close()
    return torch.tensor(np.array(inputs), dtype=torch.float32), torch.tensor(
        np.array(targets), dtype=torch.float32
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", default="supermarket")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--validation-samples", type=int, default=1000)
    parser.add_argument("--world-count", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (
        min(
            args.samples,
            args.validation_samples,
            args.world_count,
            args.epochs,
            args.batch_size,
            args.threads,
        )
        < 1
        or args.world_count > 10000
    ):
        parser.error("sizes must be positive; world-count must not exceed 10000")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = args.out or Path("out/rear_bc") / datetime.now(ZoneInfo("Asia/Tokyo")).strftime(
        "%Y-%m-%d_%H-%M-%S_%f"
    )
    out.mkdir(parents=True, exist_ok=True)
    print(f"Collecting A* demonstrations into {out}", flush=True)
    x, y = collect_examples(args.recipe, args.samples, args.world_count, 0, args.seed)
    vx, vy = collect_examples(args.recipe, args.validation_samples, 4, 10000, args.seed + 1)
    model = rear_network()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_loss = float("inf")
    history = []
    with SummaryWriter(str(out / "logs")) as writer:
        for epoch in range(args.epochs):
            model.train()
            losses = []
            for batch in torch.randperm(len(x)).split(args.batch_size):
                loss = torch.mean((model(x[batch]) - y[batch]) ** 2)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                validation_loss = float(torch.mean((model(vx) - vy) ** 2))
            row = {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "validation_loss": validation_loss,
            }
            history.append(row)
            writer.add_scalar("bc/loss", row["loss"], epoch + 1)
            writer.add_scalar("bc/validation_loss", validation_loss, epoch + 1)
            if validation_loss < best_loss:
                best_loss = validation_loss
                torch.save(
                    {"format": "astar-rear-bc-v1", "state_dict": model.state_dict()},
                    out / "model.pt",
                )
            print(json.dumps(row), flush=True)
    (out / "report.json").write_text(
        json.dumps(
            {"recipe": args.recipe, "samples": args.samples, "seed": args.seed, "history": history},
            indent=2,
        )
        + "\n"
    )
    print(f"Saved best rear imitation model: {out / 'model.pt'}")


if __name__ == "__main__":
    main()

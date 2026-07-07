"""Closed-loop oracle evaluation: recipes x seeds -> success rate / SPL report.

Writes out/eval/report.json and a trajectory PNG for every failed episode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from waymark_sim import runners
from waymark_sim.env import WaymarkEnv
from waymark_sim.gen.recipes import available_recipes


def run_episode(env: WaymarkEnv, policy, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    policy.reset(obs, info)
    spl_ref = info["shortest_path_length"] or 0.0
    traj = [env.true_pose.copy()]
    traveled = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy(obs, info)
        obs, _, terminated, truncated, info = env.step(action)
        traj.append(env.true_pose.copy())
        traveled += float(np.linalg.norm(traj[-1][:2] - traj[-2][:2]))
    success = bool(info["success"])
    spl = spl_ref / max(traveled, spl_ref) if success and spl_ref > 0 else 0.0
    return {
        "seed": seed,
        "success": success,
        "steps": len(traj) - 1,
        "collisions": int(info["collision_count"]),
        "spl": spl,
        "distance_to_goal": float(info["distance_to_goal"]),
        "shortest_path_length": float(spl_ref),
        "trajectory": np.asarray(traj),
        "instruction": info["instruction"],
    }


def save_trajectory_png(env: WaymarkEnv, episode: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    grid = env.get_occupancy_grid()
    fig, ax = plt.subplots(figsize=(9, 9 * grid.height / grid.width))
    xmin, ymin = grid.origin[0], grid.origin[1]
    extent = (xmin, xmin + grid.width * grid.resolution, ymin, ymin + grid.height * grid.resolution)
    ax.imshow(grid.free_mask(), origin="lower", extent=extent, cmap="gray")
    traj = episode["trajectory"]
    ax.plot(traj[:, 0], traj[:, 1], "b.-", ms=2, lw=1)
    ax.plot(*traj[0, :2], "cs", ms=8, label="start")
    goal = env.goal
    ax.add_patch(plt.Circle(goal.pose[:2], goal.radius, color="magenta", alpha=0.5, label="goal"))
    ax.set_title(
        f"seed {episode['seed']}: success={episode['success']} "
        f"steps={episode['steps']} col={episode['collisions']}\n{episode['instruction']}",
        fontsize=9,
    )
    ax.legend(fontsize=7)
    ax.set_aspect("equal")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(
    recipes: list[str],
    n_seeds: int,
    out_dir: Path,
    save_all: bool = False,
    env_factory=None,
    policy_factory=None,
) -> dict:
    """Closed-loop eval; the default factories reproduce the A* oracle setup."""
    # camera=False, lang=None, max_lin_vel=1.0 == the bare WaymarkEnv(recipe=recipe).
    env_factory = env_factory or (lambda recipe: runners.make_env(recipe, camera=False, lang=None))
    policy_factory = policy_factory or (lambda env: runners.make_policy("astar", env=env))
    report: dict = {"recipes": {}}
    for recipe in recipes:
        env = env_factory(recipe)
        policy = policy_factory(env)
        episodes = []
        for seed in range(n_seeds):
            ep = run_episode(env, policy, seed)
            episodes.append(ep)
            status = "ok " if ep["success"] else "FAIL"
            print(
                f"[{recipe} seed {seed:3d}] {status} steps={ep['steps']:4d} "
                f"spl={ep['spl']:.2f} col={ep['collisions']}"
            )
            if save_all or not ep["success"]:
                save_trajectory_png(env, ep, out_dir / recipe / f"seed{seed:04d}.png")
        env.close()
        n = len(episodes)
        report["recipes"][recipe] = {
            "n": n,
            "success_rate": sum(e["success"] for e in episodes) / n,
            "mean_spl": float(np.mean([e["spl"] for e in episodes])),
            "mean_steps": float(np.mean([e["steps"] for e in episodes])),
            "total_collisions": int(sum(e["collisions"] for e in episodes)),
            "failed_seeds": [e["seed"] for e in episodes if not e["success"]],
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipes", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("out/eval"))
    parser.add_argument("--save-all", action="store_true")
    args = parser.parse_args()

    recipes = args.recipes or available_recipes()
    report = evaluate(recipes, args.seeds, args.out, save_all=args.save_all)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["recipes"], indent=2))


if __name__ == "__main__":
    main()

"""Run the sim bridged to ROS 2, optionally driven by a Nav2 oracle.

Typical E2E session (two terminals):

    # 1. export the map and start the bridge (waits for Nav2 for plan/closed_loop)
    pixi run -e ros bridge -- --oracle plan --seed 0

    # 2. start Nav2 against the exported map
    pixi run -e ros nav2

Oracles:
    none        - passthrough: whatever arrives on /cmd_vel drives the robot
    astar       - pure-Python oracle (no Nav2 needed; sanity check)
    plan        - Nav2PlanOracle: Nav2 global path + in-sim pure pursuit (Phase A)
    closed_loop - Nav2ClosedLoopOracle: Nav2 controller publishes /cmd_vel (Phase B)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import rclpy

from waymark_sim.env import WaymarkEnv
from waymark_sim.ros.bridge import SimBridge


def save_path_overlay(env, paths: dict[str, np.ndarray], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    grid = env.get_occupancy_grid()
    fig, ax = plt.subplots(figsize=(9, 9 * grid.height / grid.width))
    xmin, ymin = grid.origin[0], grid.origin[1]
    extent = (xmin, xmin + grid.width * grid.resolution, ymin, ymin + grid.height * grid.resolution)
    ax.imshow(grid.free_mask(), origin="lower", extent=extent, cmap="gray")
    for (label, path), color in zip(
        paths.items(), ("tab:orange", "tab:blue", "tab:green"), strict=False
    ):
        if path is not None and len(path) > 1:
            ax.plot(path[:, 0], path[:, 1], "-", color=color, lw=2, label=label)
    ax.plot(*env.true_pose[:2], "cs", ms=8)
    ax.add_patch(plt.Circle(env.goal.pose[:2], env.goal.radius, color="magenta", alpha=0.5))
    ax.legend()
    ax.set_aspect("equal")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"saved {out_path}")


def main() -> None:
    # pixi forwards a literal "--" separator into the script args; drop it
    # (no positionals in this parser, so "--" carries no meaning here).
    argv = [a for a in sys.argv[1:] if a != "--"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", default="supermarket")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--oracle",
        choices=["none", "astar", "plan", "closed_loop"],
        default=None,
        help="default: closed_loop with --interactive, plan otherwise",
    )
    parser.add_argument("--realtime", type=float, default=1.0, help="0 = run as fast as possible")
    parser.add_argument("--max-steps", type=int, default=2000, help="0 = unlimited")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="keep running after success and wait for new goals "
        "(RViz '2D Goal Pose' publishes /goal_pose); implies --max-steps 0",
    )
    parser.add_argument("--export-map", type=Path, default=Path("out/ros_demo"))
    parser.add_argument("--overlay", type=Path, default=Path("out/ros_demo/path_overlay.png"))
    args = parser.parse_args(argv)
    if args.oracle is None:
        # Interactive sessions default to Nav2's controller driving via
        # /cmd_vel; one-shot episodes keep the lighter plan-only oracle.
        args.oracle = "closed_loop" if args.interactive else "plan"
        print(f"oracle: {args.oracle} (default)")

    env = WaymarkEnv(recipe=args.recipe)
    obs, info = env.reset(seed=args.seed)
    env.get_occupancy_grid().save_ros(args.export_map)
    print(f"exported map to {args.export_map}/map.yaml (start Nav2: pixi run -e ros nav2)")

    rclpy.init()
    bridge = SimBridge(env)

    if args.oracle == "plan":
        from waymark_sim.ros.nav2_plan_oracle import Nav2PlanOracle

        oracle = Nav2PlanOracle(bridge)
    elif args.oracle == "closed_loop":
        from waymark_sim.ros.nav2_cl_oracle import Nav2ClosedLoopOracle

        oracle = Nav2ClosedLoopOracle(bridge)
        if args.realtime <= 0:
            print("closed_loop needs (near) real time; forcing --realtime 1.0")
            args.realtime = 1.0
    elif args.oracle == "astar":
        from waymark_sim.oracle.astar_oracle import AStarOracle

        oracle = AStarOracle(env)
    else:
        oracle = None

    if oracle is not None:
        oracle.reset(obs, info)

    if args.interactive:
        args.max_steps = 0
        if args.realtime <= 0:
            args.realtime = 1.0  # interactive implies (near) real time
        print("interactive mode: set goals via RViz '2D Goal Pose' (/goal_pose); Ctrl-C to stop")

    control_dt = env.sim_config.control_dt
    trajectory = [env.true_pose.copy()]
    t_next = time.monotonic()
    steps = 0
    success = False
    announced = False
    try:
        while args.max_steps <= 0 or steps < args.max_steps:
            bridge.spin_some(0.0)
            action = oracle(obs, info) if oracle is not None else bridge.last_cmd_vel
            obs, _, terminated, truncated, info = bridge.step(action)
            trajectory.append(env.true_pose.copy())
            steps += 1
            if info["success"]:
                success = True
                if not args.interactive:
                    break
                if not announced:
                    print(f"SUCCESS at step {steps} -- waiting for the next goal")
                announced = True
            else:
                announced = False
            if (terminated or truncated) and not args.interactive:
                break
            if args.realtime > 0:
                t_next += control_dt / args.realtime
                time.sleep(max(0.0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        pass

    print(
        f"episode done: success={success} steps={steps} "
        f"collisions={info['collision_count']} d_goal={info['distance_to_goal']:.2f}"
    )

    paths = {"trajectory": np.asarray(trajectory)}
    if oracle is not None and getattr(oracle, "last_path", None) is not None:
        paths["nav2 path"] = oracle.last_path
    sim_astar = (
        env.get_occupancy_grid()
        .inflated(env.robot_radius + 0.05)
        .astar(np.asarray(env.get_world().spawn[:2]), np.asarray(env.goal.pose[:2]))
    )
    paths["sim A*"] = sim_astar
    save_path_overlay(env, paths, args.overlay)

    if hasattr(oracle, "cancel"):
        oracle.cancel()
    bridge.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

"""Interactive browser visualization: teleop, click-to-goal, policy execution.

    pixi run viser                                   # A* oracle (default env)
    pixi run -e omnivla viser-omnivla                # OmniVLA drives
    pixi run -e full viser-nav2                      # Nav2 global plan (start
                                                     #   `pixi run -e full nav2` first)

Modes (GUI dropdown): idle | <policy name> (drives to the current goal) |
teleop (v/omega sliders).

Clicking the floor sets a new goal (facing the approach direction) and
activates the policy. All policies replan on goal change; goals set from
outside (e.g. RViz's 2D Goal Pose via the bridge) are picked up too. The
front camera is shown as a picture-in-picture image and the lidar as a point
cloud (toggle in Control). The Language folder overrides the instruction for
language-conditioned policies. `--record traj.npz` saves poses/actions.
"""

from __future__ import annotations

import argparse
import queue
import sys
import time

import numpy as np

from waymark_sim.config import ObsConfig, SimConfig
from waymark_sim.env import WaymarkEnv
from waymark_sim.viz.viser_app import VizServer

POLICIES = ("astar", "omnivla", "nav2-plan", "nav2-closed")


def make_env(args) -> WaymarkEnv:
    camera = not args.no_camera
    render_config = None
    obs_config = ObsConfig()
    if camera:
        from waymark_sim.render.config import RenderConfig

        obs_config = ObsConfig(front_rgb=True, goal_rgb=True, instruction=True)
        render_config = RenderConfig()
    # OmniVLA is trained/deployed at ~0.3-0.5 m/s (see run_omnivla_eval.py).
    max_lin_vel = 0.5 if args.policy == "omnivla" else 1.0
    return WaymarkEnv(
        recipe=args.recipe,
        obs_config=obs_config,
        render_config=render_config,
        sim_config=SimConfig(max_lin_vel=max_lin_vel),
        lang="en",
    )


def make_policy(args, env: WaymarkEnv):
    """Returns (policy, bridge); bridge is None outside the nav2 policies."""
    if args.policy == "astar":
        from waymark_sim.oracle.astar_oracle import AStarOracle

        return AStarOracle(env), None
    if args.policy == "omnivla":
        from waymark_sim.policy import OmniVLAPolicy

        policy = OmniVLAPolicy(
            checkpoint=args.checkpoint,
            goal_modality=args.goal_modality,
            replan_every=args.replan_every,
        )
        return policy, None
    # nav2-*: embed the ROS bridge in-process (full env: rclpy + viser).
    import rclpy

    from waymark_sim.ros.bridge import SimBridge

    env.get_occupancy_grid().save_ros(args.export_map)
    print(f"exported map to {args.export_map}/map.yaml (start Nav2: pixi run -e full nav2)")
    rclpy.init()
    bridge = SimBridge(env)
    if args.policy == "nav2-plan":
        from waymark_sim.ros.nav2_plan_oracle import Nav2PlanOracle

        return Nav2PlanOracle(bridge), bridge
    from waymark_sim.ros.nav2_cl_oracle import Nav2ClosedLoopOracle

    return Nav2ClosedLoopOracle(bridge), bridge


def policy_path(policy, env: WaymarkEnv, active: bool) -> np.ndarray | None:
    """Path to draw in the viewer for the active policy."""
    if not active:
        return None
    pursuit = getattr(policy, "pursuit", None) or env._pursuit
    if pursuit.path is not None:
        return pursuit.path
    # Nav2ClosedLoopOracle: Nav2's controller drives (no in-sim pursuit);
    # show the last global plan instead.
    return getattr(policy, "last_path", None)


def scan_points(obs: dict, env: WaymarkEnv) -> np.ndarray | None:
    """World-frame lidar hit points (z slightly above the floor)."""
    if "lidar" not in obs:
        return None
    ranges = np.asarray(obs["lidar"], dtype=np.float64)
    cfg = env.lidar_config
    hit = ranges < cfg.range_max * 0.999  # drop no-return beams
    angles = cfg.angle_min + np.arange(len(ranges)) * cfg.angle_increment + env.true_pose[2]
    xy = env.true_pose[:2] + ranges[hit, None] * np.stack(
        [np.cos(angles[hit]), np.sin(angles[hit])], axis=1
    )
    return np.column_stack([xy, np.full(len(xy), 0.15)])


def main() -> None:
    # pixi forwards a literal "--" separator into the script args; drop it
    # (no positionals in this parser, so "--" carries no meaning here).
    argv = [a for a in sys.argv[1:] if a != "--"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", default="supermarket")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--policy", choices=POLICIES, default="astar")
    parser.add_argument("--goal-modality", default="pose", help="OmniVLA goal conditioning")
    parser.add_argument("--checkpoint", default=None, help="OmniVLA checkpoint dir")
    parser.add_argument("--replan-every", type=int, default=2, help="OmniVLA replan period")
    parser.add_argument("--no-camera", action="store_true", help="disable the camera wipe")
    parser.add_argument("--export-map", default="out/ros_demo", help="map dir for Nav2")
    parser.add_argument("--speed", type=float, default=1.0, help="realtime factor")
    parser.add_argument("--record", type=str, default=None)
    parser.add_argument(
        "--max-steps", type=int, default=0, help="exit after N steps (0=run forever)"
    )
    parser.add_argument("--autopilot", action="store_true", help="start with the policy active")
    args = parser.parse_args(argv)

    env = make_env(args)
    obs, info = env.reset(seed=args.seed)
    policy, bridge = make_policy(args, env)
    policy.reset(obs, info)

    viz = VizServer(env, port=args.port, policy_label=args.policy)
    viz.seed_input.value = args.seed
    viz.load_world()
    if args.autopilot:
        viz.mode_dropdown.value = args.policy
    last_goal = tuple(env.goal.pose)

    poses, actions = [], []
    control_dt = env.sim_config.control_dt / max(args.speed, 1e-3)
    steps = 0
    print(f"viser running on http://localhost:{args.port} (policy: {args.policy})")

    try:
        while True:
            if bridge is not None:
                bridge.spin_some(0.0)

            # -- drain viewer commands ----------------------------------------
            while True:
                try:
                    cmd = viz.commands.get_nowait()
                except queue.Empty:
                    break
                if cmd["type"] == "reset":
                    obs, info = env.reset(seed=cmd["seed"])
                    policy.reset(obs, info)
                    viz.load_world()
                    viz.mode_dropdown.value = "idle"
                    last_goal = tuple(env.goal.pose)
                    if bridge is not None:
                        bridge.publish_map()
                    continue
                if cmd["type"] == "set_goal" and cmd["pose"][2] == 0.0:
                    # Click sets no heading: face the approach direction so
                    # goal_rgb / the goal yaw look into the scene naturally.
                    dx = cmd["pose"][0] - env.true_pose[0]
                    dy = cmd["pose"][1] - env.true_pose[1]
                    cmd["pose"][2] = float(np.arctan2(dy, dx))
                env.apply_command(cmd)
                if cmd["type"] == "set_goal":
                    viz.update_goal()
                    viz.mode_dropdown.value = args.policy
                    last_goal = tuple(env.goal.pose)
                elif cmd["type"] == "set_instruction":
                    viz.instruction_md.content = f"**{env._instruction_text() or '(none)'}**"

            # Goals can also change outside the viewer (RViz 2D Goal Pose ->
            # bridge /goal_pose -> env); mirror them and activate the policy.
            if tuple(env.goal.pose) != last_goal:
                last_goal = tuple(env.goal.pose)
                viz.update_goal()
                viz.mode_dropdown.value = args.policy

            # -- pick action ----------------------------------------------------
            mode = viz.mode
            if viz.policy_active:
                action = policy(obs, info)
            elif mode == "teleop":
                action = viz.teleop_action()
            else:
                action = np.zeros(2, dtype=np.float32)

            stepper = bridge.step if bridge is not None else env.step
            obs, _, _terminated, _truncated, info = stepper(action)
            poses.append(env.true_pose)
            if not isinstance(action, dict):
                actions.append(np.asarray(action, dtype=np.float32))
            steps += 1

            # -- update viewer -----------------------------------------------------
            viz.update_robot(env.true_pose)
            viz.update_path(policy_path(policy, env, viz.policy_active))
            viz.update_scan(scan_points(obs, env))
            if "front_rgb" in obs:
                viz.set_camera_image(obs["front_rgb"])
            status = f"{mode} | d_goal={info['distance_to_goal']:.2f} m"
            if info["success"]:
                status += "  SUCCESS"
                if viz.policy_active:
                    viz.mode_dropdown.value = "idle"
            if info["collision"]:
                status += "  COLLISION"
            viz.set_status(status)

            if args.max_steps and steps >= args.max_steps:
                break
            time.sleep(control_dt)
    except KeyboardInterrupt:
        pass
    finally:
        if args.record:
            np.savez_compressed(args.record, poses=np.asarray(poses), actions=np.asarray(actions))
            print(f"saved {args.record} ({len(poses)} steps)")
        if hasattr(policy, "cancel"):
            policy.cancel()
        if bridge is not None:
            import rclpy

            bridge.destroy_node()
            rclpy.shutdown()
        env.close()


if __name__ == "__main__":
    main()

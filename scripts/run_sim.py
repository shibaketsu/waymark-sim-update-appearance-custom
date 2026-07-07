"""Run the simulator with a chosen policy and viewer (composition root).

This wires the three decoupled concerns together: the simulator (WaymarkEnv),
a policy (astar / omnivla / nav2-*), and the viser browser viewer.

    pixi run sim                                     # A* oracle + viser (default env)
    pixi run -e omnivla sim-omnivla                  # OmniVLA drives + viser
    pixi run -e full sim-nav2                        # Nav2 controller + viser (start
                                                     #   `pixi run -e full nav2` first)
    pixi run sim -- --headless --record traj.npz     # no viser, batch capture

The viser browser viewer is on by default; --headless disables it (for
--record or unattended runs). The Nav2 policies additionally run an in-process
ROS bridge (publishes /clock /odom /scan /map /tf); to watch a Nav2 run in
RViz, launch it in another terminal: `pixi run -e ros rviz` (goals set from
either the viser floor click or RViz's 2D Goal Pose stay in sync).

viser modes (GUI dropdown): idle | <policy name> (drives to the goal) | teleop.
Clicking the floor sets a new goal (facing the approach direction) and
activates the policy. All policies replan on goal change; goals set from
outside (RViz's 2D Goal Pose via the bridge) are picked up too. The Language
folder overrides the instruction for language-conditioned policies.
"""

from __future__ import annotations

import argparse
import queue
import sys
import time

import numpy as np

from waymark_sim import runners
from waymark_sim.env import WaymarkEnv

# Policies that steer via Nav2 need the in-process ROS bridge.
NAV2_POLICIES = ("nav2-plan", "nav2-closed")


def policy_path(policy, env: WaymarkEnv, active: bool) -> np.ndarray | None:
    """Path to draw in the viewer for the active policy."""
    if not active:
        return None
    # Policies that own a plan expose it via planned_path; those that emit
    # waypoint actions (OmniVLA) leave it None and rely on the env's pursuit.
    path = policy.planned_path
    return path if path is not None else env.active_path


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
    parser.add_argument("--policy", choices=runners.POLICIES, default="astar")
    parser.add_argument("--headless", action="store_true", help="disable the viser browser viewer")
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

    need_bridge = args.policy in NAV2_POLICIES

    env = runners.make_env(args.recipe, camera=not args.no_camera, policy=args.policy)
    obs, info = env.reset(seed=args.seed)

    bridge = None
    if need_bridge:
        try:
            bridge = runners.setup_ros_bridge(env, args.export_map)
        except ModuleNotFoundError as exc:
            sys.exit(
                f"--policy {args.policy} needs the ros/full pixi env (rclpy not importable: {exc})"
            )

    policy = runners.make_policy(
        args.policy,
        env=env,
        bridge=bridge,
        checkpoint=args.checkpoint,
        goal_modality=args.goal_modality,
        replan_every=args.replan_every,
    )
    policy.reset(obs, info)

    viz = None
    if not args.headless:
        from waymark_sim.viz.viser_app import VizServer

        viz = VizServer(env, port=args.port, policy_label=args.policy)
        viz.seed_input.value = args.seed
        viz.load_world()
        if args.autopilot:
            viz.mode_dropdown.value = args.policy
        print(f"viser running on http://localhost:{args.port} (policy: {args.policy})")
        if bridge is not None:
            print("RViz can attach too: pixi run -e ros rviz (2D Goal Pose to re-goal)")
    else:
        print(f"headless (policy: {args.policy})")
        if bridge is not None:
            print("bridge running; watch in RViz: pixi run -e ros rviz")

    last_goal = tuple(env.goal.pose)
    poses, actions = [], []
    control_dt = env.sim_config.control_dt / max(args.speed, 1e-3)
    steps = 0

    try:
        while True:
            if bridge is not None:
                bridge.spin_some(0.0)

            # -- drain viewer commands (viser only) ---------------------------
            while viz is not None:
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
                if viz is not None:
                    viz.update_goal()
                    viz.mode_dropdown.value = args.policy

            # -- pick action --------------------------------------------------
            if viz is not None:
                active = viz.policy_active
                mode = viz.mode
            else:
                active, mode = True, args.policy  # headless/rviz: always driving

            if active:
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

            # -- update viewer ------------------------------------------------
            status = f"{mode} | d_goal={info['distance_to_goal']:.2f} m"
            if info["success"]:
                status += "  SUCCESS"
                if active and viz is not None:
                    viz.mode_dropdown.value = "idle"
            if info["collision"]:
                status += "  COLLISION"
            if viz is not None:
                viz.update_robot(env.true_pose)
                viz.update_path(policy_path(policy, env, active))
                viz.update_scan(scan_points(obs, env))
                if "front_rgb" in obs:
                    viz.set_camera_image(obs["front_rgb"])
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
        policy.cancel()
        if bridge is not None:
            import rclpy

            bridge.destroy_node()
            rclpy.shutdown()
        env.close()


if __name__ == "__main__":
    main()

"""Run the simulator with a chosen policy and viewer (composition root).

This wires the three decoupled concerns together: the simulator (WaymarkEnv),
a policy (astar / omnivla / nav2-*), and the viser browser viewer.

    pixi run sim                                     # A* oracle + viser (default env)
    pixi run -e omnivla sim-omnivla                  # OmniVLA drives + viser
    pixi run -e omnivla sim-omnivla --goal 5 5 0      # world x/y [m], yaw [rad]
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

import ctypes
import os

# PyOpenGL / pyrender が初期化される前に NVIDIA の EGL 実体ライブラリを直接ロード
try:
    ctypes.CDLL("/lib/x86_64-linux-gnu/libEGL_nvidia.so.0", mode=ctypes.RTLD_GLOBAL)
except Exception:
    pass

os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["__NV_PRIME_RENDER_OFFLOAD"] = "1"
os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"

import argparse
import functools
import queue
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from waymark_sim import runners
from waymark_sim.core.rng import named_rng
from waymark_sim.core.world_index import WorldGeometryIndex
from waymark_sim.env import WaymarkEnv
from waymark_sim.env.navigation_metrics import NavigationMetrics
from waymark_sim.env.random_goals import RandomGoalSampler
from waymark_sim.render.config import QUALITY_LEVELS
from waymark_sim.rl.recovery import recover_from_timeout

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


@functools.lru_cache(maxsize=4)
def _beam_dirs(num_beams: int, angle_min: float, angle_increment: float) -> np.ndarray:
    """Unit beam directions at yaw 0; beam angles are static across steps."""
    angles = angle_min + np.arange(num_beams) * angle_increment
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def scan_points(obs: dict, env: WaymarkEnv) -> np.ndarray | None:
    """World-frame lidar hit points (z slightly above the floor)."""
    if "lidar" not in obs:
        return None
    ranges = np.asarray(obs["lidar"], dtype=np.float64)
    cfg = env.lidar_config
    hit = ranges < cfg.range_max * 0.999  # drop no-return beams
    yaw = env.true_pose[2]
    c, s = np.cos(yaw), np.sin(yaw)
    dirs = _beam_dirs(len(ranges), cfg.angle_min, cfg.angle_increment)[hit]
    xy = env.true_pose[:2] + ranges[hit, None] * (dirs @ np.array([[c, s], [-s, c]]))
    return np.column_stack([xy, np.full(len(xy), 0.15)])


class FpsMeter:
    """Rolling effective loop rate over the last `window` iterations.

    Measures full iteration periods (work + sleep), so under deadline pacing
    a healthy run reads the nominal control rate and dips only when saturated.
    """

    def __init__(self, window: int = 25):
        self._times: deque[float] = deque(maxlen=window)

    def tick(self) -> float | None:
        self._times.append(time.monotonic())
        if len(self._times) < 2:
            return None
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


class LoopTimer:
    """Per-phase wall-clock accounting; one summary line every `report_every` steps."""

    def __init__(self, report_every: int = 25):
        self.report_every = report_every
        self.totals: dict[str, float] = {}
        self.maxima: dict[str, float] = {}
        self._count = 0
        self._t_report = time.monotonic()

    def add(self, phase: str, seconds: float) -> None:
        self.totals[phase] = self.totals.get(phase, 0.0) + seconds
        self.maxima[phase] = max(self.maxima.get(phase, 0.0), seconds)

    def step_done(self) -> None:
        self._count += 1
        if self._count % self.report_every:
            return
        elapsed = time.monotonic() - self._t_report
        parts = " | ".join(
            f"{name} {1e3 * total / self.report_every:.1f}/{1e3 * self.maxima[name]:.0f}"
            for name, total in self.totals.items()
        )
        print(
            f"[timing] {self.report_every / elapsed:.2f} Hz | mean/max ms: {parts}",
            file=sys.stderr,
        )
        self.totals.clear()
        self.maxima.clear()
        self._t_report = time.monotonic()


def main() -> None:
    # pixi forwards a literal "--" separator into the script args; drop it
    # (no positionals in this parser, so "--" carries no meaning here).
    argv = [a for a in sys.argv[1:] if a != "--"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", default="supermarket")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--policy", choices=runners.POLICIES, default="astar")
    parser.add_argument(
        "--goal",
        type=float,
        nargs="+",
        metavar="COORD",
        help="initial world goal: X Y [YAW] (meters/radians, yaw defaults to 0); starts driving",
    )
    parser.add_argument("--headless", action="store_true", help="disable the viser browser viewer")
    parser.add_argument("--goal-modality", default="pose", help="OmniVLA goal conditioning")
    parser.add_argument(
        "--checkpoint", default=None, help="OmniVLA checkpoint dir or SAC model.zip"
    )
    parser.add_argument(
        "--vla-recovery-steps",
        type=int,
        default=5,
        help="OmniVLA scripted reverse steps after contact; 0 for pure-policy comparison",
    )
    parser.add_argument(
        "--sac-recovery-steps",
        type=int,
        default=None,
        help="SAC contact reverse steps; default: saved configuration",
    )
    parser.add_argument("--replan-every", type=int, default=2, help="OmniVLA replan period")
    parser.add_argument(
        "--rear-checkpoint", default=None, help="A*-imitated rear turn skill for SAC"
    )
    parser.add_argument(
        "--control-mode",
        choices=("auto", "residual", "hybrid"),
        default="auto",
        help="SAC controller: saved settings, VLA + SAC only, or rear BC switching",
    )
    parser.add_argument("--no-camera", action="store_true", help="disable the camera wipe")
    parser.add_argument(
        "--quality",
        default="high",
        choices=QUALITY_LEVELS,
        help="render quality preset (fast drops shadows/supersampling/architecture)",
    )
    parser.add_argument("--export-map", default="out/ros_demo", help="map dir for Nav2")
    parser.add_argument("--speed", type=float, default=1.0, help="realtime factor")
    parser.add_argument("--record", type=str, default=None)
    parser.add_argument(
        "--timing",
        action="store_true",
        help="print per-phase loop timings every 25 steps (stderr)",
    )
    parser.add_argument(
        "--pip-hz",
        type=float,
        default=2.0,
        help="viewer front-camera refresh [Hz] when the policy takes no camera obs (0 disables)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=0, help="exit after N steps (0=run forever)"
    )
    parser.add_argument("--autopilot", action="store_true", help="start with the policy active")
    parser.add_argument(
        "--random-goals", action="store_true", help="keep driving to random reachable goals"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=0,
        help="random-goal episode count, including timeouts (0=unlimited)",
    )
    parser.add_argument(
        "--episode-max-steps",
        type=int,
        default=1000,
        help="step limit per episode; random-goal mode advances on timeout",
    )
    parser.add_argument(
        "--goal-min-distance",
        type=float,
        default=2.0,
        help="minimum straight-line distance to a random goal [m] (must exceed 0.5)",
    )
    parser.add_argument(
        "--timeout-recovery",
        choices=("lidar", "none"),
        default="lidar",
        help="between random goals: LiDAR-guided escape after timeout (default), or none",
    )
    parser.add_argument(
        "--independent-goals",
        action="store_true",
        help="reset to the world spawn before each random goal for matched policy comparisons",
    )
    parser.add_argument("--metrics-out", type=Path, help="random-goal per-episode JSONL output")
    args = parser.parse_args(argv)
    if args.goal is not None:
        if len(args.goal) not in (2, 3) or not np.all(np.isfinite(args.goal)):
            parser.error("--goal requires two or three finite numbers: X Y [YAW]")
    if args.independent_goals and not args.random_goals:
        parser.error("--independent-goals requires --random-goals")
    if args.sac_recovery_steps is not None and args.sac_recovery_steps < 0:
        parser.error("--sac-recovery-steps must be nonnegative")
    if args.vla_recovery_steps < 0:
        parser.error("--vla-recovery-steps must be nonnegative")
    if args.metrics_out and not args.random_goals:
        parser.error("--metrics-out requires --random-goals")
    if args.random_goals and args.goal is not None:
        parser.error("--random-goals cannot be combined with --goal")
    if args.episodes < 0 or (args.episodes and not args.random_goals):
        parser.error("--episodes requires --random-goals and a nonnegative count")
    if args.episode_max_steps <= 0:
        parser.error("--episode-max-steps must be positive")
    if not np.isfinite(args.goal_min_distance) or args.goal_min_distance <= 0.5:
        parser.error("--goal-min-distance must be finite and greater than 0.5")
    if args.random_goals and args.policy == "omnivla" and args.goal_modality == "language":
        parser.error("random coordinate goals require a pose or image goal modality")

    if args.policy == "sac":
        from waymark_sim.policy.sac_policy import (
            latest_checkpoint,
            load_config,
            select_control_mode,
        )

        try:
            checkpoint = Path(args.checkpoint) if args.checkpoint else latest_checkpoint()
            if not checkpoint.is_file():
                raise FileNotFoundError(f"SAC checkpoint does not exist: {checkpoint}")
            select_control_mode(load_config(checkpoint), args.control_mode, args.rear_checkpoint)
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error(str(error))
        args.checkpoint = str(checkpoint.resolve())

    need_bridge = args.policy in NAV2_POLICIES

    env = runners.make_env(
        args.recipe,
        camera=not args.no_camera,
        policy=args.policy,
        quality=args.quality,
        max_episode_steps=args.episode_max_steps,
    )
    reset_options = {"goal_pose": args.goal} if args.goal is not None else None
    obs, info = env.reset(seed=args.seed, options=reset_options)
    world_seed = args.seed
    goal_rng = named_rng(args.seed, "random_goals")
    goal_sampler = None
    completed_episodes = 0
    successful_episodes = 0
    metrics = None
    if args.random_goals:
        goal_sampler = RandomGoalSampler(
            env.get_occupancy_grid(), env.robot_radius, WorldGeometryIndex(env.get_world())
        )
        goal_pose = goal_sampler.sample(env.true_pose, goal_rng, args.goal_min_distance)
        obs, info = env.begin_goal_episode(goal_pose)
        metrics_path = args.metrics_out or Path("out/navigation") / (
            datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d_%H-%M-%S_%f") + ".jsonl"
        )
        metrics = NavigationMetrics(metrics_path, vars(args))
        metrics.start(
            env.true_pose,
            env.goal.pose,
            goal_sampler.grid,
            env.get_world().world_id,
            reference_start=goal_sampler.planning_pose(env.true_pose),
        )
        print(f"Navigation metrics: {metrics.path}", flush=True)
        print(f"[episode 1] goal={env.goal.pose}", flush=True)
    if not args.no_camera and args.pip_hz > 0 and "front_rgb" not in obs:
        # Build the render scene now (seconds at high quality); the first
        # on-demand PiP frame would otherwise stall the loop mid-episode.
        env.camera_frame("front_rgb", supersample=1, shadows=False)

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
        vla_recovery_steps=args.vla_recovery_steps,
        sac_recovery_steps=args.sac_recovery_steps,
        rear_checkpoint=args.rear_checkpoint,
        control_mode=args.control_mode,
    )
    policy.reset(obs, info)

    viz = None
    if not args.headless:
        from waymark_sim.viz.viser_app import VizServer

        viz = VizServer(env, port=args.port, policy_label=args.policy, quality=args.quality)
        viz.seed_input.value = args.seed
        viz.load_world()
        if metrics is not None:
            viz.update_reference_path(metrics.reference_path)
        if args.autopilot or args.goal is not None or args.random_goals:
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
    episode_steps = 0
    timer = LoopTimer() if args.timing else None
    fps_meter = FpsMeter()
    pip_period = 1.0 / args.pip_hz if args.pip_hz > 0 else None
    t_pip = 0.0
    t_next = time.monotonic()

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
                    policy.cancel()
                    world_seed = cmd["seed"]
                    obs, info = env.reset(seed=world_seed)
                    if args.random_goals:
                        goal_rng = named_rng(cmd["seed"], "random_goals")
                        goal_sampler = RandomGoalSampler(
                            env.get_occupancy_grid(),
                            env.robot_radius,
                            WorldGeometryIndex(env.get_world()),
                        )
                        completed_episodes = successful_episodes = 0
                        episode_steps = 0
                        goal_pose = goal_sampler.sample(
                            env.true_pose, goal_rng, args.goal_min_distance
                        )
                        obs, info = env.begin_goal_episode(goal_pose)
                        if metrics is not None:
                            metrics.start(
                                env.true_pose,
                                env.goal.pose,
                                goal_sampler.grid,
                                env.get_world().world_id,
                            )
                    policy.reset(obs, info)
                    viz.load_world()
                    viz.mode_dropdown.value = args.policy if args.random_goals else "idle"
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
                if metrics is not None and cmd["type"] in ("teleport", "set_instruction"):
                    metrics.invalidate("manual_intervention")
                env.apply_command(cmd)
                if cmd["type"] == "set_goal":
                    if args.random_goals:
                        policy.cancel()
                        obs, info = env.begin_goal_episode(cmd["pose"])
                        if metrics is not None:
                            metrics.start(
                                env.true_pose,
                                env.goal.pose,
                                goal_sampler.grid,
                                env.get_world().world_id,
                            )
                            metrics.invalidate("manual_goal")
                        policy.reset(obs, info)
                        episode_steps = 0
                    viz.update_goal()
                    viz.mode_dropdown.value = args.policy
                    last_goal = tuple(env.goal.pose)
                elif cmd["type"] == "set_instruction":
                    viz.instruction_md.content = f"**{env._instruction_text() or '(none)'}**"

            # Goals can also change outside the viewer (RViz 2D Goal Pose ->
            # bridge /goal_pose -> env); mirror them and activate the policy.
            if tuple(env.goal.pose) != last_goal:
                last_goal = tuple(env.goal.pose)
                if args.random_goals:
                    policy.cancel()
                    obs, info = env.begin_goal_episode(env.goal.pose)
                    if metrics is not None:
                        metrics.start(
                            env.true_pose,
                            env.goal.pose,
                            goal_sampler.grid,
                            env.get_world().world_id,
                        )
                        metrics.invalidate("external_goal")
                    policy.reset(obs, info)
                    episode_steps = 0
                if viz is not None:
                    viz.update_goal()
                    viz.mode_dropdown.value = args.policy

            # -- pick action --------------------------------------------------
            if viz is not None:
                active = viz.policy_active
                mode = viz.mode
            else:
                active, mode = True, args.policy  # headless/rviz: always driving

            t0 = time.perf_counter()
            if active:
                action = policy(obs, info)
            elif mode == "teleop" and viz is not None:
                action = viz.teleop_action()
            else:
                action = np.zeros(2, dtype=np.float32)
            t1 = time.perf_counter()

            stepper = bridge.step if bridge is not None else env.step
            obs, _, terminated, _truncated, info = stepper(action)
            if metrics is not None:
                if mode == "teleop":
                    metrics.invalidate("manual_intervention")
                if active or mode == "teleop":
                    metrics.update(env.true_pose, info["collision"], env.sim_config.control_dt)
            if active:
                episode_steps += 1
            if args.record:
                poses.append(env.true_pose)
                if not isinstance(action, dict):
                    actions.append(np.asarray(action, dtype=np.float32))
            steps += 1
            t2 = time.perf_counter()

            # -- update viewer ------------------------------------------------
            fps = fps_meter.tick()
            status = f"{mode} | d_goal={info['distance_to_goal']:.2f} m"
            status += f" | collisions={info['collision_events']}"
            if args.random_goals:
                total = str(args.episodes) if args.episodes else "unlimited"
                status += f" | episode {completed_episodes + 1}/{total}"
                if metrics is not None and metrics.mean_spl is not None:
                    status += f" | mean SPL={metrics.mean_spl:.3f}"
            if fps is not None:
                status += f" | {fps:.1f} Hz"
            if info["success"]:
                status += "  SUCCESS"
                if active and viz is not None and not args.random_goals:
                    viz.mode_dropdown.value = "idle"
            if info["collision"]:
                status += "  COLLISION"
            if viz is not None:
                viz.update_robot(env.true_pose)
                viz.update_path(policy_path(policy, env, active))
                if metrics is not None:
                    viz.update_reference_path(metrics.reference_path)
                viz.update_scan(scan_points(obs, env))
                if "front_rgb" in obs:
                    viz.set_camera_image(obs["front_rgb"])
                viz.set_status(status)
            t3 = time.perf_counter()

            # Image-blind policies carry no camera obs; render the viewer's
            # picture-in-picture frame on demand instead -- throttled, only
            # while a browser is attached, and without supersampling or
            # shadows (it is a small preview, not an observation), which
            # keeps the render inside the control period.
            if (
                viz is not None
                and "front_rgb" not in obs
                and pip_period is not None
                and env.render_config is not None
                and viz.has_clients()
                and time.monotonic() - t_pip >= pip_period
            ):
                viz.set_camera_image(env.camera_frame("front_rgb", supersample=1, shadows=False))
                t_pip = time.monotonic()
            t4 = time.perf_counter()

            if timer is not None:
                timer.add("policy", t1 - t0)
                timer.add("step", t2 - t1)
                timer.add("viz", t3 - t2)
                timer.add("pip", t4 - t3)

            reached_step_limit = bool(args.max_steps and steps >= args.max_steps)
            timed_out = episode_steps >= args.episode_max_steps
            if goal_sampler is not None and active and (terminated or timed_out):
                completed_episodes += 1
                successful_episodes += int(terminated)
                outcome = "success" if terminated else "timeout"
                result = metrics.finish(outcome) if metrics is not None else None
                if result is not None:
                    score = "excluded" if result["spl"] is None else f"{result['spl']:.3f}"
                    print(
                        f"[metrics] SPL={score} | mean_SPL={metrics.mean_spl} | "
                        f"shortest={result['shortest_path_length']} m | "
                        f"travelled={result['travelled']:.3f} m",
                        flush=True,
                    )
                print(
                    f"[episode {completed_episodes}] {outcome} | "
                    f"distance={info['distance_to_goal']:.2f} m | "
                    f"steps={episode_steps} | "
                    f"collisions={info['collision_events']} | "
                    f"collision_steps={info['collision_count']} | "
                    f"successes={successful_episodes}/{completed_episodes}",
                    flush=True,
                )
                if reached_step_limit or (args.episodes and completed_episodes >= args.episodes):
                    break
                policy.cancel()
                if (
                    timed_out
                    and not terminated
                    and args.timeout_recovery == "lidar"
                    and not args.independent_goals
                ):
                    recovery_start = env.true_pose.copy()
                    recovery_tick = time.monotonic()

                    def observe_recovery(recovery_obs, recovery_info):
                        nonlocal steps, recovery_tick
                        steps += 1
                        if args.record:
                            poses.append(env.true_pose.copy())
                        if bridge is not None:
                            bridge.spin_some(0.0)
                        if viz is not None:
                            viz.update_robot(env.true_pose)
                            viz.update_path(None)
                            viz.update_scan(scan_points(recovery_obs, env))
                            if "front_rgb" in recovery_obs:
                                viz.set_camera_image(recovery_obs["front_rgb"])
                            viz.set_status("LiDAR timeout recovery | excluded from SPL")
                        recovery_tick += control_dt
                        time.sleep(max(0.0, recovery_tick - time.monotonic()))

                    recovery = recover_from_timeout(
                        env,
                        observe_recovery,
                        stepper=stepper,
                        step_limit=max(0, args.max_steps - steps) if args.max_steps else None,
                        should_stop=lambda: viz is not None and not viz.policy_active,
                    )
                    if metrics is not None:
                        metrics.record_recovery(
                            dict(
                                **recovery,
                                start_pose=recovery_start.tolist(),
                                end_pose=env.true_pose.tolist(),
                            )
                        )
                    print(f"[recovery] {recovery}", flush=True)
                    t_next = time.monotonic()
                    if args.max_steps and steps >= args.max_steps:
                        break
                    if viz is not None and not viz.policy_active:
                        print("Recovery stopped by viewer control.", flush=True)
                        break
                    if recovery["collisions"] or recovery["distance"] < 0.05:
                        print(
                            "Recovery was limited; continuing if the current pose is valid.",
                            flush=True,
                        )
                    try:
                        goal_sampler.planning_pose(env.true_pose)
                    except ValueError as error:
                        print(f"Recovery cannot continue: {error}", flush=True)
                        break
                if args.independent_goals:
                    obs, info = env.reset(seed=world_seed)
                goal_pose = goal_sampler.sample(env.true_pose, goal_rng, args.goal_min_distance)
                obs, info = env.begin_goal_episode(goal_pose)
                if metrics is not None:
                    metrics.start(
                        env.true_pose,
                        env.goal.pose,
                        goal_sampler.grid,
                        env.get_world().world_id,
                        reference_start=goal_sampler.planning_pose(env.true_pose),
                    )
                episode_steps = 0
                policy.reset(obs, info)
                last_goal = tuple(env.goal.pose)
                print(f"[episode {completed_episodes + 1}] goal={env.goal.pose}", flush=True)
                if viz is not None:
                    viz.update_goal()
                    if metrics is not None:
                        viz.update_reference_path(metrics.reference_path)
                    viz.instruction_md.content = f"**{info['instruction']}**"
                    viz.mode_dropdown.value = args.policy
            if reached_step_limit:
                break
            # Deadline pacing (cf. scripts/ros/run_bridge.py): sleep only up to
            # the next control tick instead of adding a fixed delay on top of
            # the work done this iteration.
            t_next += control_dt
            now = time.monotonic()
            if t_next < now - control_dt:
                t_next = now  # more than a period behind: don't burst to catch up
            time.sleep(max(0.0, t_next - now))
            if timer is not None:
                timer.add("sleep", max(0.0, t_next - now))
                timer.step_done()
    except KeyboardInterrupt:
        pass
    finally:
        if metrics is not None:
            metrics.finish("interrupted")
            print(f"Metrics saved: {metrics.path} | mean_SPL={metrics.mean_spl}", flush=True)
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

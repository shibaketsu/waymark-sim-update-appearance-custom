"""Interactive browser visualization: teleop, click-to-goal, oracle execution.

    pixi run viser                 # then open http://localhost:8080
    pixi run viser -- --recipe mall --seed 3

Modes (GUI dropdown):
    idle   - robot stands still
    oracle - A* oracle drives to the current goal (click the floor to set one)
    teleop - v/omega sliders drive the robot

Clicking the floor sets a new goal and switches to oracle mode.
`--record traj.npz` saves poses/actions of the session.
"""

from __future__ import annotations

import argparse
import queue
import time

import numpy as np

from waymark_sim.env import WaymarkEnv
from waymark_sim.oracle.astar_oracle import AStarOracle
from waymark_sim.viz.viser_app import VizServer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", default="supermarket")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--speed", type=float, default=1.0, help="realtime factor")
    parser.add_argument("--record", type=str, default=None)
    parser.add_argument(
        "--max-steps", type=int, default=0, help="exit after N steps (0=run forever)"
    )
    parser.add_argument("--autopilot", action="store_true", help="start in oracle mode")
    args = parser.parse_args()

    env = WaymarkEnv(recipe=args.recipe)
    obs, info = env.reset(seed=args.seed)
    oracle = AStarOracle(env)
    oracle.reset(obs, info)

    viz = VizServer(env, port=args.port)
    viz.seed_input.value = args.seed
    viz.load_world()
    if args.autopilot:
        viz.mode_dropdown.value = "oracle"

    poses, actions = [], []
    control_dt = env.sim_config.control_dt / max(args.speed, 1e-3)
    steps = 0
    print(f"viser running on http://localhost:{args.port}")

    try:
        while True:
            # -- drain viewer commands ----------------------------------------
            while True:
                try:
                    cmd = viz.commands.get_nowait()
                except queue.Empty:
                    break
                if cmd["type"] == "reset":
                    obs, info = env.reset(seed=cmd["seed"])
                    oracle.reset(obs, info)
                    viz.load_world()
                    viz.mode_dropdown.value = "idle"
                else:
                    env.apply_command(cmd)
                    if cmd["type"] == "set_goal":
                        viz.update_goal()
                        viz.mode_dropdown.value = "oracle"

            # -- pick action ----------------------------------------------------
            mode = viz.mode
            if mode == "oracle":
                action = oracle(obs, info)
            elif mode == "teleop":
                action = viz.teleop_action()
            else:
                action = np.zeros(2, dtype=np.float32)

            obs, _, _terminated, _truncated, info = env.step(action)
            poses.append(env.true_pose)
            actions.append(np.asarray(action, dtype=np.float32))
            steps += 1

            # -- update viewer -----------------------------------------------------
            viz.update_robot(env.true_pose)
            viz.update_path(oracle.pursuit.path if mode == "oracle" else None)
            status = f"{mode} | d_goal={info['distance_to_goal']:.2f} m"
            if info["success"]:
                status += "  SUCCESS"
                if mode == "oracle":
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
        env.close()


if __name__ == "__main__":
    main()

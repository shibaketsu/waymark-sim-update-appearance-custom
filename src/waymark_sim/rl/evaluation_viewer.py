"""Observe evaluation control steps in a browser at real-time speed."""

from __future__ import annotations

import time

from waymark_sim.env import WaymarkEnv
from waymark_sim.viz.viser_app import VizServer


class EvaluationViewer:
    def __init__(self, sim: WaymarkEnv, port: int = 8080, quality: str = "high"):
        self.sim = sim
        self.viz = VizServer(
            sim, port=port, policy_label="SAC evaluation", quality=quality, read_only=True
        )
        self.episode = 0
        self.total_episodes = 0
        self.next_tick = 0.0
        self.world_id: str | None = None
        print(f"Open http://localhost:{port} to watch evaluation at 1x speed.", flush=True)

    def _wait_for_client(self) -> None:
        if not self.viz.has_clients():
            self.viz.set_status("Waiting for a browser connection; evaluation is paused")
            while not self.viz.has_clients():
                time.sleep(0.1)
            self.next_tick = time.monotonic()

    def start_episode(self, episode: int, total_episodes: int) -> None:
        self.episode = episode
        self.total_episodes = total_episodes
        world_id = self.sim.get_world().world_id
        if world_id != self.world_id:
            self.viz.load_world()
            self.world_id = world_id
        else:
            self.viz.update_goal()
            self.viz.update_path(None)
            self.viz.update_robot(self.sim.true_pose)
        self._wait_for_client()
        self.next_tick = time.monotonic()

    def before_decision(self) -> None:
        self._wait_for_client()

    def update(self, obs: dict, info: dict) -> None:
        self.viz.update_robot(self.sim.true_pose)
        self.viz.update_path(self.sim.active_path)
        if "front_rgb" in obs:
            self.viz.set_camera_image(obs["front_rgb"])
        status = (
            f"SAC evaluation | episode {self.episode}/{self.total_episodes} | 1x | "
            f"d_goal={info['distance_to_goal']:.2f} m"
        )
        if info["success"]:
            status += " | SUCCESS"
        if info["collision"]:
            status += " | COLLISION"
        if info.get("timeout_recovery"):
            status += " | LiDAR timeout recovery"
        if info.get("controller") == "rear_bc":
            status += " | rear BC turn"
        self.viz.set_status(status)
        self.next_tick += self.sim.sim_config.control_dt
        now = time.monotonic()
        if self.next_tick > now:
            time.sleep(self.next_tick - now)
        else:
            # Do not catch up by bursting through control steps after slow inference.
            self.next_tick = now

    def close(self) -> None:
        self.viz.server.stop()

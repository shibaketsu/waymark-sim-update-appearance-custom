"""Shared env / policy / ROS-bridge construction for the entry-point scripts.

One place for the wiring that used to be copy-pasted across run_sim.py,
run_omnivla_eval.py, run_oracle_eval.py and ros/run_bridge.py. Kept
torch- and ros-free at import time: the omnivla policy, the render config,
and rclpy/SimBridge are all imported lazily so the sim core stays lean and
the default env never pulls torch (cf. policy/__init__.py's lazy __getattr__).
"""

from __future__ import annotations

from waymark_sim.config import ObsConfig, SimConfig
from waymark_sim.env import WaymarkEnv

POLICIES = ("astar", "omnivla", "sac", "nav2-plan", "nav2-closed")


def make_env(
    recipe: str = "supermarket",
    *,
    camera: bool = True,
    policy: str | None = None,
    max_lin_vel: float | None = None,
    lang: str | None = "en",
    quality: str = "high",
    max_episode_steps: int = 1000,
) -> WaymarkEnv:
    """Build a WaymarkEnv.

    camera=True attaches a RenderConfig. OmniVLA consumes front_rgb/goal_rgb;
    SAC consumes front_rgb. Image-blind policies get on-demand viewer frames
    via WaymarkEnv.camera_frame. max_lin_vel defaults to 0.5 for learned
    waypoint policies (their trained/deployed regime; the env's
    waypoint pursuit would otherwise overshoot the ~0.7 m chunk at 1.0 m/s)
    and 1.0 otherwise.
    """
    obs_config = ObsConfig()
    render_config = None
    if camera:
        from waymark_sim.render.config import RenderConfig

        render_config = RenderConfig(quality=quality)
        camera_obs = policy in ("omnivla", "sac")
        obs_config = ObsConfig(front_rgb=camera_obs, goal_rgb=policy == "omnivla", instruction=True)
    if max_lin_vel is None:
        max_lin_vel = 0.5 if policy in ("omnivla", "sac") else 1.0
    return WaymarkEnv(
        recipe=recipe,
        obs_config=obs_config,
        render_config=render_config,
        sim_config=SimConfig(max_lin_vel=max_lin_vel, max_episode_steps=max_episode_steps),
        lang=lang,
    )


def setup_ros_bridge(env: WaymarkEnv, export_map):
    """Export the occupancy grid for Nav2, init rclpy, and wrap env in a
    SimBridge. Lazy ROS import: only reachable in the ros/full envs."""
    import rclpy

    from waymark_sim.ros.bridge import SimBridge

    env.get_occupancy_grid().save_ros(export_map)
    print(f"exported map to {export_map}/map.yaml (start Nav2: pixi run -e full nav2)")
    if not rclpy.ok():
        rclpy.init()
    return SimBridge(env)


def make_policy(
    name: str,
    *,
    env: WaymarkEnv | None = None,
    bridge=None,
    checkpoint=None,
    goal_modality: str = "pose",
    replan_every: int = 2,
    vla_recovery_steps: int = 5,
    sac_recovery_steps: int | None = None,
    rear_checkpoint=None,
    control_mode: str = "auto",
):
    """Construct a policy by name. astar/omnivla take env; nav2-* take bridge.
    Torch (omnivla) and ROS (nav2-*) imports are deferred to call time."""
    if name == "astar":
        from waymark_sim.oracle.astar_oracle import AStarOracle

        return AStarOracle(env)
    if name == "omnivla":
        from waymark_sim.policy import OmniVLAPolicy

        return OmniVLAPolicy(
            checkpoint=checkpoint,
            goal_modality=goal_modality,
            replan_every=replan_every,
            recovery_steps=vla_recovery_steps,
        )
    if name == "sac":
        from waymark_sim.policy.sac_policy import SACWaypointPolicy, latest_checkpoint

        if env is None:
            raise ValueError("SAC needs a simulator environment")
        return SACWaypointPolicy(
            env,
            checkpoint or latest_checkpoint(),
            rear_checkpoint=rear_checkpoint,
            control_mode=control_mode,
            contact_recovery_steps=sac_recovery_steps,
        )
    if name == "nav2-plan":
        from waymark_sim.ros.nav2_plan_oracle import Nav2PlanOracle

        return Nav2PlanOracle(bridge)
    if name == "nav2-closed":
        from waymark_sim.ros.nav2_cl_oracle import Nav2ClosedLoopOracle

        return Nav2ClosedLoopOracle(bridge)
    raise ValueError(f"unknown policy {name!r} (choose from {POLICIES})")

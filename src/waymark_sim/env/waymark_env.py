"""WaymarkEnv: Gymnasium environment over the 2.5D world.

Observation schema (fixed names/formats, subset selected by ObsConfig):
    front_rgb (H,W,3) u8 | lidar (N,) f32 | pose (3,) f32 | goal_local (3,) f32
    goal_rgb / third_rgb / topdown_rgb (H,W,3) u8 | floor_map_rgb (Hm,Wm,3) u8
    floor_map_semantic (C,Hm,Wm) u8 | instruction str | collision {0,1}

Actions: cmd_vel np.ndarray (2,) = (v, omega), or
    {"mode": "waypoints", "waypoints": (K,3) robot frame} followed by the
    built-in pure pursuit for one control period per step.

Static per-episode data (floor_map_meta, nav_graph, shortest_path_length, ...)
is returned in the reset() info dict.
"""

from __future__ import annotations

import string
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, ClassVar

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces

from waymark_sim.config import LidarConfig, ObsConfig, SimConfig
from waymark_sim.core.collision import CollisionChecker, CollisionEvents
from waymark_sim.core.frames import goal_in_robot_frame
from waymark_sim.core.kinematics import wrap_angle
from waymark_sim.core.lidar import Lidar
from waymark_sim.core.types import GoalSpec, World
from waymark_sim.core.world_index import WorldGeometryIndex
from waymark_sim.env.actions import PurePursuit, parse_action
from waymark_sim.gen.generate import generate_world
from waymark_sim.maps.floorplan import FloorMapRenderer, FloorMapResult, semantic_channels
from waymark_sim.maps.navgraph import build_nav_graph, nav_graph_to_json
from waymark_sim.maps.occupancy import OccupancyGrid


@dataclass
class _DerivedWorldData:
    """Everything `_init_world` builds that's a pure function of a `World`
    (+ the env's own fixed settings) -- cached per `world.world_id` so
    revisiting a seed already seen by this env instance skips rebuilding it."""

    index: WorldGeometryIndex
    checker: CollisionChecker
    grid: OccupancyGrid
    inflated: OccupancyGrid
    floor_map: FloorMapResult
    nav_graph: nx.Graph


class WaymarkEnv(gym.Env):
    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        recipe: str = "supermarket",
        config: dict | None = None,
        world: World | None = None,
        sim_config: SimConfig | None = None,
        obs_config: ObsConfig | None = None,
        lidar_config: LidarConfig | None = None,
        render_config=None,  # RenderConfig | None; None = renderer not initialized
        floor_map_resolution: float = 0.05,
        lang: str | None = None,
        world_cache_size: int = 16,
    ):
        super().__init__()
        if sim_config is None:
            sim_config = SimConfig()
        if obs_config is None:
            obs_config = ObsConfig()
        self.recipe = recipe
        self.recipe_config = dict(config or {})
        self._fixed_world = world
        self.sim_config = sim_config
        self.obs_config = obs_config
        self.render_config = render_config
        self.floor_map_resolution = floor_map_resolution
        self.lang = lang
        # Per-instance cache of world_id -> derived geometry/grid/floor-map/nav
        # graph, so resetting back to a seed already seen by this env skips
        # rebuilding them. 0 disables (always rebuild fresh).
        self._world_cache_size = world_cache_size
        self._derived_cache: OrderedDict[str, _DerivedWorldData] = OrderedDict()

        if obs_config.camera_keys_enabled() and render_config is None:
            raise ValueError(
                f"obs keys {obs_config.camera_keys_enabled()} need render_config "
                "(pass waymark_sim.render.RenderConfig())"
            )

        # A probe world fixes observation/space shapes (recipe+config determine bounds).
        self._world = world if world is not None else generate_world(recipe, 0, self.recipe_config)
        self._lidar_config_arg = lidar_config
        self.lidar_config = self._resolve_lidar_config(self._world)
        self.lidar = Lidar(self.lidar_config)
        self._renderer = None
        self._setup_spaces()

        self._episode_count = 0
        self._world_seed: int | None = None
        self._init_world(self._world)

    # -- setup ---------------------------------------------------------------------

    def _resolve_lidar_config(self, world: World) -> LidarConfig:
        if self._lidar_config_arg is not None:
            return self._lidar_config_arg
        range_max = float(world.config.get("lidar_range_max", LidarConfig().range_max))
        return LidarConfig(range_max=range_max)

    def _setup_spaces(self) -> None:
        cfg = self.obs_config
        obs: dict[str, spaces.Space] = {}
        if cfg.lidar:
            obs["lidar"] = spaces.Box(
                0.0, self.lidar_config.range_max, (self.lidar_config.num_beams,), np.float32
            )
        if cfg.pose:
            obs["pose"] = spaces.Box(-np.inf, np.inf, (3,), np.float32)
        if cfg.goal_local:
            obs["goal_local"] = spaces.Box(-np.inf, np.inf, (3,), np.float32)
        if self.render_config is not None:
            h, w = self.render_config.height, self.render_config.width
            for key in cfg.camera_keys_enabled():
                obs[key] = spaces.Box(0, 255, (h, w, 3), np.uint8)
        if cfg.floor_map_rgb or cfg.floor_map_semantic:
            xmin, ymin, xmax, ymax = self._world.bounds
            hm = round((ymax - ymin) / self.floor_map_resolution)
            wm = round((xmax - xmin) / self.floor_map_resolution)
            if cfg.floor_map_rgb:
                obs["floor_map_rgb"] = spaces.Box(0, 255, (hm, wm, 3), np.uint8)
            if cfg.floor_map_semantic:
                c = len(semantic_channels())
                obs["floor_map_semantic"] = spaces.Box(0, 255, (c, hm, wm), np.uint8)
        if cfg.instruction:
            # Printable ASCII charset; Japanese instructions still work as obs
            # values but only English text satisfies strict space containment.
            obs["instruction"] = spaces.Text(max_length=512, charset=frozenset(string.printable))
        if cfg.collision:
            obs["collision"] = spaces.Discrete(2)
        self.observation_space = spaces.Dict(obs)

        sc = self.sim_config
        self.action_space = spaces.Box(
            np.array([-sc.max_lin_vel, -sc.max_ang_vel], dtype=np.float32),
            np.array([sc.max_lin_vel, sc.max_ang_vel], dtype=np.float32),
            dtype=np.float32,
        )

    def _init_world(self, world: World) -> None:
        self._world = world
        self.lidar_config = self._resolve_lidar_config(world)
        self.lidar = Lidar(self.lidar_config)

        cached = self._derived_cache.get(world.world_id) if self._world_cache_size else None
        if cached is None:
            radius = self.sim_config.robot_radius or world.robot_radius
            index = WorldGeometryIndex(world)
            checker = CollisionChecker(index, radius)
            resolution = world.config.get("map_resolution", 0.05)
            grid = OccupancyGrid.from_world(world, resolution)
            inflated = grid.inflated(radius + 0.05)
            floor_map = FloorMapRenderer(
                world,
                resolution=self.floor_map_resolution,
                lang=self.lang or world.config.get("lang", "en"),
            ).render()
            nav_graph = build_nav_graph(world, grid)
            cached = _DerivedWorldData(index, checker, grid, inflated, floor_map, nav_graph)
            if self._world_cache_size:
                self._derived_cache[world.world_id] = cached
                if len(self._derived_cache) > self._world_cache_size:
                    self._derived_cache.popitem(last=False)
        else:
            self._derived_cache.move_to_end(world.world_id)

        self._index = cached.index
        self._checker = cached.checker
        self._grid = cached.grid
        self._inflated = cached.inflated
        self._floor_map = cached.floor_map
        # Hand out an independent copy: callers get this graph via
        # get_nav_graph()/info["nav_graph"] and networkx graphs are mutable,
        # so a caller's edit must never leak into the cache.
        self._nav_graph = cached.nav_graph.copy()
        self._goal: GoalSpec = world.goal
        self._instruction_override: str | None = None
        self._pursuit = PurePursuit(v_max=self.sim_config.max_lin_vel)
        if self._renderer is not None:
            self._renderer.set_world(world)

    # -- gym API ------------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}

        if "world" in options:
            self._init_world(options["world"])
        elif self._fixed_world is not None:
            if self._world is not self._fixed_world:
                self._init_world(self._fixed_world)
        else:
            world_seed = seed if seed is not None else int(self.np_random.integers(2**31 - 1))
            if world_seed != self._world_seed:
                self._init_world(generate_world(self.recipe, world_seed, self.recipe_config))
                self._world_seed = world_seed

        self._pose = np.asarray(self._world.spawn, dtype=np.float64)
        self._goal = self._world.goal
        if "goal_pose" in options:
            self.apply_command({"type": "set_goal", "pose": options["goal_pose"]})
        self._instruction_override = None
        self._steps = 0
        self._collision = False
        self._collision_count = 0
        self._collision_events = CollisionEvents()
        self._episode_count += 1
        self._pursuit.path = None
        # Seeded resets restart the identical episode, so the id must be
        # deterministic in the seed (gymnasium determinism contract).
        ep = 0 if seed is not None else self._episode_count
        self._episode_id = f"{self._world.world_id}-ep{ep:04d}"
        self._spl = self._inflated.shortest_path_length(self._world.spawn[:2], self._goal.pose[:2])

        obs = self._build_obs()
        info = self._build_info()
        info.update(self._reset_info())
        return obs, info

    def step(self, action):
        sc = self.sim_config
        v, w = parse_action(action, self._pose, self._pursuit, sc.max_lin_vel, sc.max_ang_vel)
        self._pose, collided = self._checker.move(self._pose, v, w, sc.dt, sc.frame_skip)
        self._collision = collided
        self._collision_count += int(collided)
        self._collision_events.update(self._pose, collided)
        self._steps += 1

        terminated = self._success()
        truncated = self._steps >= sc.max_episode_steps
        reward = 1.0 if terminated else 0.0
        return self._build_obs(), reward, terminated, truncated, self._build_info()

    def lidar_scan(self) -> np.ndarray:
        """Read a current scan without changing the policy observation schema."""
        return self.lidar.scan(self._index, self._pose)

    def clear_path(self) -> None:
        self._pursuit.path = None

    def begin_goal_episode(self, goal_pose):
        """Start a new coordinate-goal episode at the current robot pose.

        Refresh observations before the next inference and clear all tracking
        and episode counters, without regenerating the map or teleporting.
        """
        self.apply_command({"type": "set_goal", "pose": goal_pose})
        self._instruction_override = "Navigate to the specified goal."
        self._steps = 0
        self._collision = False
        self._collision_count = 0
        self._collision_events = CollisionEvents()
        self._episode_count += 1
        self._episode_id = f"{self._world.world_id}-ep{self._episode_count:04d}"
        self._pursuit.path = None
        self._spl = self._inflated.shortest_path_length(self._pose[:2], self._goal.pose[:2])
        info = self._build_info()
        info.update(self._reset_info())
        return self._build_obs(), info

    def render(self):
        if self.render_config is None:
            raise RuntimeError("render_config not set; construct with render/RenderConfig")
        return self._camera_obs("third_rgb")

    def camera_frame(
        self,
        key: str = "front_rgb",
        *,
        supersample: int | None = None,
        shadows: bool | None = None,
    ):
        """Render a camera image on demand, outside the observation dict.

        For viewers (the viser picture-in-picture) attached to policies that
        take no camera obs: the render happens at the viewer's own rate
        instead of inside every step(). supersample=1, shadows=False renders
        a cheap preview.
        """
        if self.render_config is None:
            raise RuntimeError("render_config not set; construct with render/RenderConfig")
        return self._camera_obs(key, supersample=supersample, shadows=shadows)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # -- commands & accessors ---------------------------------------------------------------

    def apply_command(self, cmd: dict) -> None:
        kind = cmd.get("type")
        if kind == "set_goal":
            x, y, *rest = cmd["pose"]
            yaw = float(rest[0]) if rest else 0.0
            self._goal = GoalSpec(pose=(float(x), float(y), yaw), radius=0.5, entity_id=None)
        elif kind == "teleport":
            x, y, yaw = cmd["pose"]
            self._pose = np.asarray([x, y, yaw], dtype=np.float64)
        elif kind == "set_instruction":
            # Override the generated instruction for the rest of the episode
            # (interactive language goals); empty text restores the original.
            text = str(cmd.get("text", "")).strip()
            self._instruction_override = text or None
        else:
            raise ValueError(f"unknown command type {kind!r}")

    def get_world(self) -> World:
        return self._world

    def get_occupancy_grid(self) -> OccupancyGrid:
        return self._grid

    def get_nav_graph(self):
        if self._nav_graph is None:
            self._nav_graph = build_nav_graph(self._world, self._grid)
        return self._nav_graph

    @property
    def true_pose(self) -> np.ndarray:
        return self._pose.copy()

    @property
    def goal(self) -> GoalSpec:
        return self._goal

    @property
    def robot_radius(self) -> float:
        return self._checker.robot_radius

    @property
    def active_path(self) -> np.ndarray | None:
        """Path the built-in pure pursuit is currently tracking (for viz)."""
        return self._pursuit.path

    # -- internals ------------------------------------------------------------------------------

    def _success(self) -> bool:
        return self._distance_to_goal() <= self._goal.radius

    def _distance_to_goal(self) -> float:
        return float(np.linalg.norm(self._pose[:2] - np.asarray(self._goal.pose[:2])))

    def _floor_map_result(self):
        if self._floor_map is None:
            self._floor_map = FloorMapRenderer(
                self._world,
                resolution=self.floor_map_resolution,
                lang=self.lang or self._world.config.get("lang", "en"),
            ).render()
        return self._floor_map

    def _camera_obs(
        self, key: str, *, supersample: int | None = None, shadows: bool | None = None
    ) -> np.ndarray:
        if self._renderer is None:
            from waymark_sim.render.renderer import Renderer

            self._renderer = Renderer(self._world, self.render_config)
        return self._renderer.camera_obs(
            key, self._pose, self._goal, supersample=supersample, shadows=shadows
        )

    def _build_obs(self) -> dict[str, Any]:
        cfg = self.obs_config
        obs: dict[str, Any] = {}
        if cfg.lidar:
            obs["lidar"] = self.lidar.scan(self._index, self._pose)
        if cfg.pose:
            obs["pose"] = np.array(
                [self._pose[0], self._pose[1], wrap_angle(self._pose[2])], dtype=np.float32
            )
        if cfg.goal_local:
            obs["goal_local"] = goal_in_robot_frame(self._pose, self._goal.pose).astype(np.float32)
        for key in cfg.camera_keys_enabled():
            obs[key] = self._camera_obs(key)
        if cfg.floor_map_rgb:
            obs["floor_map_rgb"] = self._floor_map_result().rgb
        if cfg.floor_map_semantic:
            obs["floor_map_semantic"] = self._floor_map_result().semantic
        if cfg.instruction:
            obs["instruction"] = self._instruction_text()
        if cfg.collision:
            obs["collision"] = int(self._collision)
        return obs

    def _instruction_text(self) -> str:
        if self._instruction_override is not None:
            return self._instruction_override
        ins = self._world.instruction
        if ins is None:
            return ""
        lang = self.lang or ins.lang
        return ins.texts.get(lang, ins.text)

    def _build_info(self) -> dict[str, Any]:
        return {
            "world_id": self._world.world_id,
            "episode_id": self._episode_id,
            "instruction": self._instruction_text(),
            "collision": self._collision,
            "collision_count": self._collision_count,
            "collision_events": self._collision_events.count,
            "true_pose": self._pose.astype(np.float32),
            "success": self._success(),
            "distance_to_goal": self._distance_to_goal(),
            "shortest_path_length": self._spl,
        }

    def _reset_info(self) -> dict[str, Any]:
        graph = self.get_nav_graph()
        fm = self._floor_map_result()
        return {
            "instruction_texts": dict(self._world.instruction.texts)
            if self._world.instruction
            else {},
            "floor_map_meta": fm.meta,
            "nav_graph": graph,
            "nav_graph_json": nav_graph_to_json(graph),
        }

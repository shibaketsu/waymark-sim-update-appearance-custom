# waymark-sim

Lightweight 2.5D simulator for Vision-Language Navigation (VLN) research.

The world's single source of truth is a set of 2D footprints (polygon + height
+ semantics). Collision, 2D LiDAR, the occupancy grid (Nav2), the floor map,
and the 3D render are all derived from the same geometry. Everything is
deterministic in `(recipe, config, seed)` — layout, objects, goal, and the
language instruction.

![floor maps](docs/img/floormaps.png)

## Install

Requires [pixi](https://pixi.sh). Everything (including ROS 2 Jazzy via
RoboStack) installs into project-local environments:

```bash
pixi install          # sim environment (default)
pixi install -e ros   # ROS 2 Jazzy + Nav2 (optional)
```

Never `source /opt/ros/...` together with the ros env; all pixi tasks run
with `clean-env` to shield against a system ROS in the shell.

## Quickstart

```python
from waymark_sim.env import WaymarkEnv
from waymark_sim.config import ObsConfig

env = WaymarkEnv(recipe="supermarket")   # or "mall", "plaza"
obs, info = env.reset(seed=42)
print(info["instruction"])               # "Go to the red vending machine ..."
obs, reward, terminated, truncated, info = env.step([0.5, 0.1])  # (v, omega)
```

- Observations (`ObsConfig` selects the subset): `lidar (N,) f32`,
  `pose (3,) f32`, `goal_local (3,) f32`, `front_rgb/goal_rgb/third_rgb/`
  `topdown_rgb (H,W,3) u8` (needs `render_config=RenderConfig()`),
  `floor_map_rgb`, `floor_map_semantic (C,Hm,Wm)`, `instruction`, `collision`.
- Actions: `np.array([v, omega])`, or waypoint mode
  `{"mode": "waypoints", "waypoints": (K,3) robot frame}` (built-in pure pursuit).
- Reset info additionally carries `shortest_path_length`, `floor_map_meta`,
  `nav_graph` (networkx) / `nav_graph_json`, `instruction_texts` (en/ja).

## Tasks

| task | description |
| --- | --- |
| `pixi run check-hooks` | format check + lint + full test suite |
| `pixi run test` / `format` / `lint` | individual dev tasks |
| `pixi run gen-maps` | floor-map tiles for all recipes/seeds -> `out/floormaps/` |
| `pixi run gen-world` | one world -> every artifact under `out/<world_id>/` |
| `pixi run oracle-eval` | closed-loop A* oracle eval (success rate / SPL) |
| `pixi run render-preview` | camera preview grid (pinhole/wide/fisheye x 4 views) |
| `pixi run viser` | browser viewer: teleop, click-to-goal, oracle |
| `pixi run -e ros test-ros` | ROS conversion/bridge tests |
| `pixi run -e ros nav2` | minimal Nav2 stack (map_server+planner+controller) |
| `pixi run -e ros bridge` | sim<->ROS bridge, `--oracle plan\|closed_loop\|astar` |
| `pixi run -e ros nav2-eval` | batch Nav2 closed-loop eval (fresh stack per seed) |
| `pixi run -e omnivla omnivla-download` | fetch OmniVLA checkpoint (~16 GB) |
| `pixi run -e omnivla omnivla-smoke` | load the 7B model, one forward pass |
| `pixi run -e omnivla omnivla-eval` | closed-loop OmniVLA eval (success rate / SPL) |
| `pixi run -e omnivla test-omnivla` | OmniVLA GPU integration tests |

## ROS 2 / Nav2 (oracle policies)

The sim core never depends on ROS. `SimBridge` publishes `/clock /odom /tf
/scan /map` (ground-truth TF, no SLAM/amcl) and subscribes `/cmd_vel`.

```bash
# terminal 1: bridge (exports the map first, then waits for Nav2)
pixi run -e ros bridge     # defaults: --oracle plan --seed 0

# terminal 2: Nav2 against the exported GT map
pixi run -e ros nav2
```

- **Phase A** `--oracle plan`: path from Nav2's planner, tracked in-sim.
- **Phase B** `--oracle closed_loop`: Nav2's RegulatedPurePursuit controller
  publishes `/cmd_vel` (FollowPath action; no bt_navigator needed).

ROS tasks pin `ROS_DOMAIN_ID=42` to stay isolated from other ROS stacks on
the machine.

## OmniVLA policy

[OmniVLA](https://github.com/NHirose/OmniVLA) (7B, OpenVLA-OFT-based) runs as
a drop-in policy with the same `policy(obs, info) -> action` protocol as the
oracles. It consumes `front_rgb` (+ `goal_rgb` / `instruction` / `goal_local`
depending on the goal modality) and returns `waypoints` actions tracked by the
env's pure pursuit. Needs a >=20 GB GPU (bf16, ~15 GiB peak).

```bash
git submodule update --init          # third_party/OmniVLA (code, unmodified)
pixi install -e omnivla              # torch 2.2 + moojink transformers fork
pixi run -e omnivla omnivla-download # checkpoints/omnivla-original (~16 GB)
pixi run -e omnivla omnivla-smoke    # one forward pass, prints the chunk
pixi run -e omnivla omnivla-eval -- --recipes supermarket mall plaza \
    --seeds 10 --goal-modality language   # or image|pose|language+pose|image+pose
```

```python
from waymark_sim.policy import OmniVLAPolicy

policy = OmniVLAPolicy(goal_modality="language", replan_every=4)
obs, info = env.reset(seed=0)
policy.reset(obs, info)
action = policy(obs, info)   # {"mode": "waypoints", "waypoints": (8, 3)}
```

The submodule is never pip-installed: `waymark_sim.policy._prismatic_loader`
imports only the inference-path leaf modules of `prismatic` (skipping the
package `__init__`s that would pull tensorflow/dlimp/wandb). The checkpoint
path resolves as explicit arg > `WAYMARK_OMNIVLA_CHECKPOINT` >
`checkpoints/omnivla-original`.

## Layout

```
src/waymark_sim/
  core/    world model, kinematics, collision (rollback), lidar, frames, YAML
  gen/     asset catalog, recipes (supermarket/mall/plaza), validation,
           instruction generation (en/ja, always unambiguous)
  maps/    occupancy grid + A*, floor map (SVG/PNG/semantic), nav graph
           (recipe hint + skeleton fallback), ROS map export
  env/     gymnasium env, pure pursuit action mode
  oracle/  policy protocol, A* + pure pursuit oracle
  render/  pyrender/EGL: first/third/topdown, wide + fisheye approximation
  viz/     viser browser viewer
  ros/     bridge, conversions, Nav2 plan / closed-loop oracles
```

Notable environment pins (see comments in `pixi.toml`): `numpy<2` in the sim
env for pyrender, a `pyopengl==3.1.6` dependency override (pyrender pins a
py3.12-incompatible 3.1.0), and conda `libopengl` so EGL and GL resolve
through the same glvnd dispatch.

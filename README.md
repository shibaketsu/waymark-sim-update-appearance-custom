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
pixi install            # sim environment (default)
pixi install -e ros     # ROS 2 Jazzy + Nav2 (optional)
pixi install -e omnivla # + PyTorch / OmniVLA (optional)
pixi install -e full    # everything in one env: viser + render + torch + ROS 2
```

Never `source /opt/ros/...` together with the ros env; all pixi tasks run
with `clean-env` to shield against a system ROS in the shell.

Optional but recommended — fetch the CC0 textured mesh assets (Kenney /
Poly Haven, ~40 MB) that replace the procedural prisms for shelves, fridges,
vending machines, plants, trees, statues, benches, etc.:

```bash
pixi run fetch-assets   # -> src/waymark_sim/assets/meshes/ (git-ignored)
```

Without them everything still works — entities fall back to the procedural
textures. The catalog lives in `src/waymark_sim/assets/meshes/manifest.yaml`;
collision/LiDAR/nav always use the 2D footprints, assets only change visuals.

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
| `pixi run fetch-assets` | download + normalize CC0 mesh assets (`--only CAT`, `--force`) |
| `pixi run sim` | sim + A* oracle + viser (`--policy ...`, `--headless` for batch) |
| `pixi run -e omnivla sim-omnivla` | sim driven by OmniVLA + viser |
| `pixi run -e full sim-nav2` | sim + Nav2 controller (drives via `/cmd_vel`) + viser |
| `pixi run -e ros rviz` | RViz with the waymark config (2D Goal Pose -> bridge) |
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

**System ROS (e.g. Humble):** not needed and never mixed in — everything runs
from the pixi-managed RoboStack **Jazzy**, and tasks use `clean-env` to shield
against a sourced `/opt/ros/...`. Only if you want external ROS nodes to talk
to the bridge over DDS do you need to match `ROS_DOMAIN_ID`.

## Interactive play

Set goals interactively and watch any of the three policy families drive.
In the browser viewer (viser): **click the floor to set a goal** (the policy
replans automatically), switch between `idle` / `oracle` (= policy drives) /
`teleop` (v/omega sliders) in the Control folder, reset to a new seed from the
Episode folder, and watch the robot's first-person camera as a
picture-in-picture image in the sidebar.

**A\* oracle** (default env):

```bash
pixi run sim                # open http://localhost:8080, click the floor
```

The viser browser viewer is on by default; `--headless` disables it (for
`--record traj.npz` or unattended runs). To watch a **Nav2** run in RViz,
launch `pixi run -e ros rviz` in another terminal — the Nav2 policies already
run the ROS bridge that publishes `/map /scan /odom /tf` (see *Nav2 with RViz*
below).

**OmniVLA** (needs the checkpoint, see below; ~1 min model load):

```bash
# NOTE: Please ensure downloading and installing the OmniVLA checkpoint below before running the following commands.
pixi run -e omnivla sim-omnivla                          # goal modality: pose
pixi run -e omnivla sim-omnivla --goal-modality language+pose
```

Clicked goals update `goal_local`/`goal_rgb` live, so `pose` / `image` goal
modalities follow them naturally. The language instruction is generated for
the original episode goal and is *not* rewritten by a click — for language
modalities, type your own instruction in the **Language** folder and press
"send instruction" (it overrides the episode instruction until reset).

**Nav2 in the browser** (full env; two terminals):

```bash
pixi run -e full nav2                     # terminal 1: Nav2 stack
pixi run -e full sim-nav2                  # terminal 2: bridge + viser
# lighter variant: only the global plan from Nav2, tracked in-sim:
pixi run -e full sim -- --policy nav2-plan
```

`sim-nav2` runs the full Nav2 closed loop: the controller_server
(RegulatedPurePursuit) publishes `/cmd_vel`, which the bridge feeds into the
sim. It needs (near) real time and takes a few extra seconds to start
(costmap/controller activation); `nav2-plan` fetches only the global plan and
tracks it with the sim's pure pursuit.

**Nav2 with RViz** (ros env; three terminals):

```bash
pixi run -e ros bridge --interactive      # Nav2 /cmd_vel drives; keeps
                                          #   running between goals
pixi run -e ros nav2
pixi run -e ros rviz                      # use the "2D Goal Pose" tool
```

The bridge subscribes to `/goal_pose` (what RViz's 2D Goal Pose publishes);
both Nav2 oracles replan/refollow when the goal changes. `--interactive`
keeps the episode alive after each SUCCESS so you can keep setting goals.

RViz can also be **attached to a running `sim-nav2` session** (same
`ROS_DOMAIN_ID=42`): launch `pixi run -e ros rviz` in another terminal to
watch the same sim in both viewers — goals set from either RViz (2D Goal
Pose) or the viser floor click drive the robot and stay in sync.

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
pixi run -e omnivla omnivla-eval --recipes supermarket mall plaza \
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

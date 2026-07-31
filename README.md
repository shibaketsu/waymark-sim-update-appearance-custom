# waymark-sim

Lightweight 2.5D simulator for Vision-Language Navigation (VLN) research.

The world's single source of truth is a set of 2D footprints (polygon + height
+ semantics). Collision, 2D LiDAR, the occupancy grid (Nav2), the floor map,
and the 3D render are all derived from the same geometry. Everything is
deterministic in `(recipe, config, seed)` — layout, objects, goal, and the
language instruction.

📖 **Full documentation: [`docs/index.html`](docs/index.html)** (architecture,
env API, policies, interactive play).

## Install

Requires [pixi](https://pixi.sh). Everything (including ROS 2 Jazzy via
RoboStack) installs into project-local environments:

```bash
pixi install            # sim environment (default): sim core + render + viser
pixi install -e ros     # ROS 2 Jazzy + Nav2 (optional)
pixi install -e omnivla # + PyTorch / OmniVLA (optional, needs a GPU)
pixi install -e full    # everything in one env: viser + render + torch + ROS 2
```

Never `source /opt/ros/...` together with the ros env; all pixi tasks run with
`clean-env` to shield against a system ROS in the shell.

### OmniVLA (optional)

To run the [OmniVLA](https://github.com/NHirose/OmniVLA) policy you also need
the git submodule and the model checkpoint (~16 GB, needs **CUDA 12 and a
≥20 GB GPU**). From a fresh clone:

```bash
git submodule update --init            # third_party/OmniVLA (code, unmodified)
pixi install -e omnivla                # torch 2.5.1 + moojink transformers fork
pixi run -e omnivla omnivla-download   # -> checkpoints/omnivla-original (~16 GB, resumable)
pixi run -e omnivla omnivla-smoke      # one forward pass — verifies the install
```

The checkpoint path resolves as explicit arg > `WAYMARK_OMNIVLA_CHECKPOINT` >
`checkpoints/omnivla-original`. See [OmniVLA in the docs](docs/index.html#policies).

### Visual assets (optional)

Fetch the CC0 textured meshes (Kenney / Poly Haven, ~40 MB) that replace the
procedural prisms for shelves, fridges, vending machines, plants, trees, etc.,
and the CC0 photo PBR map sets (ambientCG, ~40 MB) that replace the procedural
surfaces on floors, walls, pillars and paths:

```bash
pixi run fetch-all        # both; or fetch-assets / fetch-textures separately
```

Without them everything still works — entities fall back to procedural
textures. Collision/LiDAR/nav always use the 2D footprints; assets only change
visuals.

## Quickstart

```python
from waymark_sim.env import WaymarkEnv
from waymark_sim.config import ObsConfig

env = WaymarkEnv(recipe="supermarket")   # or "mall", "plaza"
obs, info = env.reset(seed=42)
print(info["instruction"])               # "Go to the red vending machine ..."
obs, reward, terminated, truncated, info = env.step([0.5, 0.1])  # (v, omega)
```

- **Observations** (`ObsConfig` selects the subset): `lidar (N,) f32`,
  `pose (3,) f32`, `goal_local (3,) f32`, `front_rgb/goal_rgb/third_rgb/`
  `topdown_rgb (H,W,3) u8` (need `render_config=RenderConfig()`),
  `floor_map_rgb`, `floor_map_semantic (C,Hm,Wm)`, `instruction`, `collision`.
- **Actions**: `np.array([v, omega])`, or waypoint mode
  `{"mode": "waypoints", "waypoints": (K,3) robot frame}` (built-in pure pursuit).
- **Reset info** additionally carries `shortest_path_length`, `floor_map_meta`,
  `nav_graph` (networkx) / `nav_graph_json`, `instruction_texts` (en/ja).

Full schema: [env API reference](docs/index.html#env-api).

## Demos

Each policy driving to its goal in the `supermarket` recipe — robot (blue), planned
route (orange), driven trail (teal), rendered headless into the 3D scene. Higher-quality
video and details in the [docs](docs/index.html#demos).

| A* oracle | OmniVLA (pose goal) | Nav2 closed loop |
| --- | --- | --- |
| ![A* oracle demo](docs/img/demo_astar.gif) | ![OmniVLA demo](docs/img/demo_omnivla.gif) | ![Nav2 closed-loop demo](docs/img/demo_nav2.gif) |

Reproduce: `pixi run capture-astar`, `pixi run -e omnivla capture-omnivla`,
`pixi run -e full capture-nav2`. (OmniVLA's language modality is limited by the
sim-to-real appearance gap, so the pose goal is shown.)

## Interactive play

Set goals interactively and watch any of the policies drive. In the viser
browser viewer: **click the floor to set a goal** (the policy replans
automatically), or switch the **Control** dropdown between `idle` /
`<policy>` (the policy name, e.g. `astar` — this drives to the goal) / `teleop`
(v/omega sliders). Reset a new seed from **Episode**, type a language goal in
**Language**, and watch the robot from the default third-person chase camera.
The **Camera** folder can disable following for a free map view or adjust the
back distance, height, look-at height, and azimuth. Mouse orbit/zoom changes
are captured into those settings, so the adjusted relative view keeps following
the robot. The robot's first-person camera remains available picture-in-picture.

**A\* oracle** (default env):

```bash
pixi run sim                # open http://localhost:8080, click the floor
```

The viewer is on by default; `--headless` disables it (for `--record traj.npz`
or batch). Pass script flags after `--`, e.g. `pixi run sim -- --recipe mall --seed 3`.

**OmniVLA** (omnivla env — needs the checkpoint above, ~1 min model load):

```bash
pixi run -e omnivla sim-omnivla                          # goal modality: pose
pixi run -e omnivla sim-omnivla --goal-modality language+pose
```

Clicked goals update `goal_local`/`goal_rgb` live, so the `pose` / `image`
modalities follow them. For language modalities, type your own instruction in
the **Language** folder (it overrides the episode instruction until reset).

**Nav2 in the browser** (full env; two terminals):

```bash
pixi run -e full nav2                      # terminal 1: Nav2 stack
pixi run -e full sim-nav2                  # terminal 2: bridge + viser (closed loop)
pixi run -e full sim -- --policy nav2-plan # lighter: only Nav2's global plan, tracked in-sim
```

**Nav2 in RViz** (ros env; three terminals) — use RViz's "2D Goal Pose" tool:

```bash
pixi run -e ros bridge --interactive       # keeps the episode alive between goals
pixi run -e ros nav2
pixi run -e ros rviz
```

RViz can also attach to a running `sim-nav2` session (same `ROS_DOMAIN_ID=42`):
goals set from either the viser floor click or RViz's 2D Goal Pose stay in sync.

More detail — the viewer, goal flow, all `run_sim.py` flags, and the ROS bridge:
[interactive play in the docs](docs/index.html#interactive-play).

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
| `pixi run fetch-textures` / `fetch-all` | download CC0 photo PBR map sets / both asset kinds |
| `pixi run capture-astar` / `-e omnivla capture-omnivla` / `-e full capture-nav2` | render the per-policy demo clips → `docs/img/demo_*.{gif,mp4}` |
| `pixi run sim` | sim + A* oracle + viser (`--policy ...`, `--headless` for batch) |
| `pixi run -e omnivla sim-omnivla` | sim driven by OmniVLA + viser |
| `pixi run -e omnivla omnivla-download` | fetch OmniVLA checkpoint (~16 GB) |
| `pixi run -e omnivla omnivla-smoke` | load the 7B model, one forward pass |
| `pixi run -e omnivla omnivla-eval` | closed-loop OmniVLA eval (success rate / SPL) |
| `pixi run -e omnivla test-omnivla` | OmniVLA GPU integration tests |
| `pixi run -e full sim-nav2` | sim + Nav2 controller (drives via `/cmd_vel`) + viser |
| `pixi run -e ros bridge` | sim<->ROS bridge, `--oracle plan\|closed_loop\|astar` |
| `pixi run -e ros nav2` | minimal Nav2 stack (map_server+planner+controller) |
| `pixi run -e ros rviz` | RViz with the waymark config (2D Goal Pose -> bridge) |
| `pixi run -e ros nav2-eval` | batch Nav2 closed-loop eval (fresh stack per seed) |
| `pixi run -e ros test-ros` | ROS conversion/bridge tests |

ROS tasks pin `ROS_DOMAIN_ID=42` to stay isolated from other ROS stacks. The
sim core never depends on ROS: `SimBridge` publishes `/clock /odom /tf /scan
/map` (ground-truth TF, no SLAM/amcl) and subscribes `/cmd_vel`.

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
  policy/  OmniVLA policy (prismatic loader, adapters), lazy torch import
  render/  pyrender/EGL: first/third/topdown, wide + fisheye approximation
  viz/     viser browser viewer
  ros/     bridge, conversions, Nav2 plan / closed-loop oracles
  runners.py   env / policy / bridge factory   config.py   Sim/Obs/Lidar config
```

The docs cover the design principles, the full module map, and the environment
pins (`numpy<2` for pyrender, the `pyopengl==3.1.6` override, conda `libopengl`
for glvnd/EGL): [architecture](docs/index.html#architecture) ·
[setup & environments](docs/index.html#setup).

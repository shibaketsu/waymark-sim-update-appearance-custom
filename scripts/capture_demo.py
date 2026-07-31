"""Capture a short 3D demo clip of a policy driving to its goal (GIF + MP4).

Renders the textured scene with the robot mesh, goal marker, and path drawn in
(the "viser look"), mirroring scripts/run_sim.py's headless loop, and encodes
the frames with ffmpeg. Used to produce the docs/README demo media.

    pixi run capture-astar                      # A* oracle,   default env
    pixi run -e omnivla capture-omnivla         # OmniVLA,     omnivla env (GPU)
    pixi run -e full capture-nav2               # Nav2 closed loop, full env

The Renderer owns the robot (`set_robot_visible` / `set_robot_pose`) but not the
goal beacon or the routes, so this script injects those per frame into a
dedicated high-res Renderer and views the whole world from a fixed oblique
bird's-eye camera.
"""

from __future__ import annotations

import argparse
import itertools
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

from waymark_sim import runners
from waymark_sim.render._gl import pyrender
from waymark_sim.render.config import QUALITY_LEVELS, CameraModel, RenderConfig
from waymark_sim.render.renderer import Renderer

REPO_ROOT = Path(__file__).resolve().parents[1]
NAV2_LAUNCH = REPO_ROOT / "scripts" / "ros" / "nav2_min.launch.py"
NAV2_POLICIES = ("nav2-plan", "nav2-closed")

PLANNED_COLOR = (245, 158, 66)  # orange, planned/global path
TRAIL_COLOR = (80, 210, 170)  # teal, driven trajectory
GOAL_COLOR = (230, 60, 60, 75)  # translucent red beacon, goal marker


# -- geometry helpers ----------------------------------------------------------


def look_at_gl(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """World-frame OpenGL camera pose (camera looks down its -Z at `target`)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, dtype=np.float64), z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-9 else np.array([1.0, 0.0, 0.0])
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, eye
    return m


def overview_camera(bounds, cam: CameraModel, elev_deg: float, azim_deg: float) -> np.ndarray:
    """Oblique bird's-eye pose framing the whole world (bounds + margin)."""
    xmin, ymin, xmax, ymax = bounds
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    ext = max(xmax - xmin, ymax - ymin)
    dist = ext / (2.0 * np.tan(cam.yfov / 2.0)) * 1.18 + ext * 0.08
    el, az = np.radians(elev_deg), np.radians(azim_deg)
    eye = np.array(
        [
            cx + dist * np.cos(el) * np.sin(az),
            cy - dist * np.cos(el) * np.cos(az),
            dist * np.sin(el),
        ]
    )
    return look_at_gl(eye, np.array([cx, cy, 0.0]))


def polyline_mesh(points, z: float, radius: float, color) -> trimesh.Trimesh | None:
    """A tube (cylinders + joint spheres) following a world-frame polyline."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 2:
        return None
    xy = pts[:, :2]
    kept = [xy[0]]
    for p in xy[1:]:
        if np.linalg.norm(p - kept[-1]) >= 0.15:
            kept.append(p)
    if np.linalg.norm(xy[-1] - kept[-1]) > 1e-6:
        kept.append(xy[-1])
    if len(kept) < 2:
        return None
    parts = []
    for a, b in itertools.pairwise(kept):
        p0, p1 = [*a, z], [*b, z]
        if np.linalg.norm(np.asarray(p1) - np.asarray(p0)) < 1e-6:
            continue
        parts.append(trimesh.creation.cylinder(radius=radius, segment=(p0, p1)))
    for p in kept:
        sph = trimesh.creation.uv_sphere(radius=radius, count=(8, 8))
        sph.apply_translation([p[0], p[1], z])
        parts.append(sph)
    if not parts:
        return None
    mesh = trimesh.util.concatenate(parts)
    mesh.visual.face_colors = np.tile(np.array([*color, 255], dtype=np.uint8), (len(mesh.faces), 1))
    return mesh


def goal_marker(goal, radius: float) -> pyrender.Mesh:
    """A translucent beacon (robot shows through) over an opaque floor ring."""
    gx, gy = float(goal.pose[0]), float(goal.pose[1])
    beam = trimesh.creation.cylinder(radius=radius * 0.9, height=1.4)
    beam.apply_translation([gx, gy, 0.7])
    beam.visual.face_colors = np.tile(np.array(GOAL_COLOR, dtype=np.uint8), (len(beam.faces), 1))
    ring = trimesh.creation.annulus(r_min=radius * 0.72, r_max=radius, height=0.05)
    ring.apply_translation([gx, gy, 0.03])
    ring.visual.face_colors = np.tile(np.array([235, 70, 70, 255], np.uint8), (len(ring.faces), 1))
    mesh = pyrender.Mesh.from_trimesh(trimesh.util.concatenate([beam, ring]), smooth=False)
    mesh.primitives[0].material.alphaMode = "BLEND"
    return mesh


# -- caption -------------------------------------------------------------------


def _font(size: int) -> ImageFont.FreeTypeFont:
    try:
        import matplotlib

        path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        return ImageFont.truetype(str(path), size)
    except Exception:
        return ImageFont.load_default()


def add_caption(rgb: np.ndarray, title: str, subtitle: str, status: str, ok: bool) -> np.ndarray:
    img = Image.fromarray(rgb).convert("RGB")
    w, h = img.size
    bar = int(h * 0.135)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([0, h - bar, w, h], fill=(14, 16, 21, 205))
    big, small = _font(int(bar * 0.33)), _font(int(bar * 0.27))
    draw.text((18, h - bar + int(bar * 0.12)), title, font=big, fill=(238, 240, 243))
    draw.text((18, h - bar + int(bar * 0.56)), subtitle, font=small, fill=(165, 172, 182))
    if status:
        color = (90, 210, 140) if ok else (240, 170, 90)
        sw = draw.textlength(status, font=small)
        draw.text((w - sw - 18, h - bar + int(bar * 0.56)), status, font=small, fill=color)
    return np.asarray(img)


# -- ffmpeg encode -------------------------------------------------------------


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def encode(frame_dir: Path, out_stem: Path, fps: int, gif_width: int) -> None:
    mp4, gif, pal = f"{out_stem}.mp4", f"{out_stem}.gif", str(frame_dir / "palette.png")
    _run(
        ["ffmpeg", "-y", "-framerate", str(fps), "-i", str(frame_dir / "f%05d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-movflags", "+faststart", mp4]
    )  # fmt: skip
    scale = f"fps={fps},scale={gif_width}:-1:flags=lanczos"
    _run(["ffmpeg", "-y", "-i", mp4, "-vf", f"{scale},palettegen", pal])
    _run(["ffmpeg", "-y", "-i", mp4, "-i", pal, "-lavfi",
          f"{scale}[x];[x][1:v]paletteuse", gif])  # fmt: skip
    print(f"  wrote {mp4} ({os.path.getsize(mp4) // 1024} KB) and "
          f"{gif} ({os.path.getsize(gif) // 1024} KB)")  # fmt: skip


# -- nav2 stack ----------------------------------------------------------------


def launch_nav2(map_dir: Path, bringup_s: float) -> subprocess.Popen:
    log = (map_dir / "nav2.log").open("w")
    proc = subprocess.Popen(
        ["ros2", "launch", str(NAV2_LAUNCH), f"map_yaml:={map_dir / 'map.yaml'}"],
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )  # fmt: skip
    print(f"  launched Nav2 stack (pid {proc.pid}); waiting {bringup_s:.0f}s for bringup")
    time.sleep(bringup_s)
    return proc


# -- main ----------------------------------------------------------------------


def main() -> None:
    argv = [a for a in sys.argv[1:] if a != "--"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="astar", choices=runners.POLICIES)
    ap.add_argument("--recipe", default="supermarket")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "img")
    ap.add_argument("--stem", default=None, help="output basename (default demo_<policy>)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fov", type=float, default=50.0)
    ap.add_argument("--quality", default="high", choices=QUALITY_LEVELS)
    ap.add_argument("--elev", type=float, default=52.0, help="camera elevation angle [deg]")
    ap.add_argument("--azim", type=float, default=32.0, help="camera azimuth [deg]")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--gif-width", type=int, default=720)
    ap.add_argument("--stride", type=int, default=2, help="capture every Nth sim step")
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--tail", type=int, default=8, help="extra frames held on the last pose")
    ap.add_argument("--speed", type=float, default=1.0, help="realtime factor (nav2 needs ~1)")
    ap.add_argument("--goal-modality", default="pose")
    ap.add_argument("--replan-every", type=int, default=2)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--bringup", type=float, default=10.0, help="nav2 lifecycle wait [s]")
    args = ap.parse_args(argv)

    need_bridge = args.policy in NAV2_POLICIES
    if need_bridge:
        os.environ.setdefault("ROS_DOMAIN_ID", "42")

    env = runners.make_env(args.recipe, camera=args.policy == "omnivla", policy=args.policy)
    obs, info = env.reset(seed=args.seed)

    map_dir = REPO_ROOT / "out" / "ros_demo"
    bridge, nav2 = None, None
    if need_bridge:
        bridge = runners.setup_ros_bridge(env, str(map_dir))
        nav2 = launch_nav2(map_dir, args.bringup)

    policy = runners.make_policy(
        args.policy, env=env, bridge=bridge, checkpoint=args.checkpoint,
        goal_modality=args.goal_modality, replan_every=args.replan_every,
    )  # fmt: skip
    policy.reset(obs, info)

    world = env.get_world()
    cfg = RenderConfig(width=args.width, height=args.height, quality=args.quality)
    rend = Renderer(world, cfg)
    # The clip is shot from a bird's-eye view, which an indoor ceiling would fill.
    rend.set_ceiling_visible(False)
    # Sticky for the whole run: this viewpoint never goes through `camera_obs`,
    # which is the only other thing that touches the flag.
    rend.set_robot_visible(True)
    cam = CameraModel(width=args.width, height=args.height, fov_x_deg=args.fov)
    cam_pose = overview_camera(world.bounds, cam, args.elev, args.azim)

    scene = rend.scene
    scene.add(goal_marker(env.goal, env.goal.radius), name="goal")
    path_node = trail_node = None

    frame_dir = REPO_ROOT / "out" / "_demo_frames" / args.policy
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old in frame_dir.glob("*.png"):
        old.unlink()

    instruction = info.get("instruction", "") or ""
    label = f"omnivla ({args.goal_modality} goal)" if args.policy == "omnivla" else args.policy
    control_dt = env.sim_config.control_dt / max(args.speed, 1e-3)
    poses = [env.true_pose[:2].copy()]
    n_frames, steps = 0, 0

    def capture(status: str, ok: bool) -> None:
        nonlocal path_node, trail_node, n_frames
        rend.set_robot_pose(env.true_pose)
        for node in (path_node, trail_node):
            if node is not None:
                scene.remove_node(node)
        path_node = trail_node = None
        planned = policy.planned_path if policy.planned_path is not None else env.active_path
        tube = polyline_mesh(planned, 0.06, 0.055, PLANNED_COLOR) if planned is not None else None
        if tube is not None:
            path_node = scene.add(pyrender.Mesh.from_trimesh(tube, smooth=False))
        trail = polyline_mesh(np.asarray(poses), 0.10, 0.05, TRAIL_COLOR)
        if trail is not None:
            trail_node = scene.add(pyrender.Mesh.from_trimesh(trail, smooth=False))
        rgb = rend.render(cam_pose, cam)
        sub = f"{label}   ·   step {steps}   ·   {info['distance_to_goal']:.2f} m to goal"
        rgb = add_caption(rgb, instruction, sub, status, ok)
        Image.fromarray(rgb).save(frame_dir / f"f{n_frames:05d}.png")
        n_frames += 1

    print(f"capturing {args.policy} on {args.recipe} seed {args.seed} ...")
    capture("", False)
    try:
        while steps < args.max_steps:
            if bridge is not None:
                bridge.spin_some(0.0)
            action = policy(obs, info)
            stepper = bridge.step if bridge is not None else env.step
            obs, _, _term, _trunc, info = stepper(action)
            poses.append(env.true_pose[:2].copy())
            steps += 1
            status = "SUCCESS" if info["success"] else ("COLLISION" if info["collision"] else "")
            if steps % args.stride == 0 or info["success"]:
                capture(status, info["success"])
            if info["success"]:
                break
            if need_bridge:
                time.sleep(control_dt)
    finally:
        policy.cancel()
        if nav2 is not None:
            os.killpg(os.getpgid(nav2.pid), signal.SIGKILL)
        rend.close()

    last_frame = Image.open(frame_dir / f"f{n_frames - 1:05d}.png")
    for _ in range(args.tail):  # hold the final frame so the loop reads clearly
        last_frame.save(frame_dir / f"f{n_frames:05d}.png")
        n_frames += 1

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.stem or f"demo_{args.policy.replace('-', '_')}"
    outcome = "SUCCESS" if info["success"] else f"stopped at {info['distance_to_goal']:.2f} m"
    print(f"  {n_frames} frames, {steps} steps, {outcome}")
    encode(frame_dir, args.out / stem, args.fps, args.gif_width)


if __name__ == "__main__":
    main()

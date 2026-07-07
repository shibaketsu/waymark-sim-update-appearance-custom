"""Headless pyrender renderer: render(camera_pose, camera_model) -> rgb.

The scene is derived from the same 2D world as everything else (extruded
footprints). One OffscreenRenderer instance is reused for all viewpoints.
Only this module (via _gl) touches OpenGL; the sim core never imports it.
"""

from __future__ import annotations

import numpy as np
import trimesh
from PIL import Image

from waymark_sim.core.frames import camera_pose_gl, se3_from_se2, transform
from waymark_sim.core.types import World
from waymark_sim.render._gl import probe_gl, pyrender
from waymark_sim.render.config import CameraModel, RenderConfig
from waymark_sim.render.fisheye import fisheye_postprocess
from waymark_sim.render.mesh import world_meshes
from waymark_sim.render.textures import floor_texture

INDOOR_BG = (0.92, 0.92, 0.94)
OUTDOOR_BG = (0.55, 0.72, 0.92)  # sky

# One process-wide OffscreenRenderer (EGL contexts don't coexist reliably);
# the viewport is resized per Renderer instance on demand.
_OFFSCREEN: pyrender.OffscreenRenderer | None = None


def _shared_offscreen(width: int, height: int) -> pyrender.OffscreenRenderer:
    global _OFFSCREEN
    if _OFFSCREEN is None:
        _OFFSCREEN = pyrender.OffscreenRenderer(width, height)
    else:
        _OFFSCREEN.viewport_width = width
        _OFFSCREEN.viewport_height = height
    return _OFFSCREEN


def _checker_texture(px: int = 512, tiles: int = 16, a=200, b=228) -> Image.Image:
    tile = px // tiles
    ys, xs = np.mgrid[0:px, 0:px]
    checker = (((ys // tile) + (xs // tile)) % 2).astype(np.uint8)
    img = np.where(checker[..., None] == 0, a, b).astype(np.uint8)
    img = np.repeat(img, 3, axis=2)
    return Image.fromarray(img)


def _ground_node(world: World) -> pyrender.Mesh:
    """Textured ground quad (per-recipe texture, checkerboard fallback)."""
    xmin, ymin, xmax, ymax = world.bounds
    pad = 2.0
    w, d = xmax - xmin + 2 * pad, ymax - ymin + 2 * pad
    vertices = np.array(
        [
            [xmin - pad, ymin - pad, 0.0],
            [xmax + pad, ymin - pad, 0.0],
            [xmax + pad, ymax + pad, 0.0],
            [xmin - pad, ymax + pad, 0.0],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    outdoor = bool(world.config.get("outdoor", False))
    img = floor_texture(world.recipe, outdoor)
    # The recipe textures hold 4-8 tiles per image; stretch so the whole
    # image repeats every ~4 m (tile ~0.5-1 m). Checker keeps 1 m tiles.
    repeat = 4.0 if img is not None else 16.0
    if img is None:
        img = _checker_texture(a=168, b=178) if outdoor else _checker_texture()
    uv = np.array([[0, 0], [w / repeat, 0], [w / repeat, d / repeat], [0, d / repeat]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=img, roughnessFactor=0.9, metallicFactor=0.0
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return pyrender.Mesh.from_trimesh(mesh, smooth=False)


class Renderer:
    def __init__(self, world: World, config: RenderConfig | None = None):
        self.config = config or RenderConfig()
        probe_gl()
        self._offscreen = _shared_offscreen(self.config.width, self.config.height)
        self._t_base_camera = transform(
            translation=(self.config.camera_forward, 0.0, self.config.camera_height)
        )
        self._t_base_third = transform(
            translation=(-self.config.third_back, 0.0, self.config.third_up),
            rpy=(0.0, self.config.third_pitch, 0.0),
        )
        self._goal_cache: dict[tuple, np.ndarray] = {}
        self.set_world(world)

    # -- scene ------------------------------------------------------------------

    def set_world(self, world: World) -> None:
        self.world = world
        outdoor = bool(world.config.get("outdoor", False))
        bg = OUTDOOR_BG if outdoor else INDOOR_BG
        ambient = self.config.ambient * np.array([1.0, 1.0, 1.0])
        self.scene = pyrender.Scene(bg_color=[*bg, 1.0], ambient_light=ambient)
        self.scene.add(_ground_node(world), name="ground")
        for eid, meshes in world_meshes(world).items():
            # Prisms want flat shading; GLB asset submeshes (tagged "smooth")
            # want vertex normals. from_trimesh accepts a list per call.
            flat = [m for m in meshes if not m.metadata.get("smooth")]
            smooth = [m for m in meshes if m.metadata.get("smooth")]
            if flat:
                self.scene.add(pyrender.Mesh.from_trimesh(flat, smooth=False), name=eid)
            if smooth:
                self.scene.add(pyrender.Mesh.from_trimesh(smooth, smooth=True), name=eid)
        sun = pyrender.DirectionalLight(
            color=np.ones(3), intensity=self.config.sun_intensity if outdoor else 2.2
        )
        sun_pose = transform(rpy=(0.0, np.deg2rad(35 if outdoor else 25), np.deg2rad(30)))
        self.scene.add(sun, pose=sun_pose)
        self._cam_node = None
        self._goal_cache.clear()

    # -- core API ------------------------------------------------------------------

    def render(self, camera_pose: np.ndarray, camera: CameraModel) -> np.ndarray:
        """RGB uint8 render from a world-frame OpenGL camera pose (4x4)."""
        self._offscreen = _shared_offscreen(self.config.width, self.config.height)
        cam = pyrender.PerspectiveCamera(yfov=camera.yfov, znear=0.05, zfar=200.0)
        if self._cam_node is not None:
            self.scene.remove_node(self._cam_node)
        self._cam_node = self.scene.add(cam, pose=camera_pose)
        color, _ = self._offscreen.render(self.scene)
        if camera.model == "fisheye":
            color = fisheye_postprocess(color, camera)
        return color

    def render_topdown(self) -> np.ndarray:
        xmin, ymin, xmax, ymax = self.world.bounds
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        m = self.config.topdown_margin
        xmag = (xmax - xmin) / 2 + m
        ymag = (ymax - ymin) / 2 + m
        # Match the image aspect ratio.
        aspect = self.config.width / self.config.height
        if xmag / ymag > aspect:
            ymag = xmag / aspect
        else:
            xmag = ymag * aspect
        self._offscreen = _shared_offscreen(self.config.width, self.config.height)
        cam = pyrender.OrthographicCamera(xmag=xmag, ymag=ymag, znear=0.1, zfar=100.0)
        pose = np.eye(4)
        pose[:3, 3] = [cx, cy, 50.0]
        if self._cam_node is not None:
            self.scene.remove_node(self._cam_node)
        self._cam_node = self.scene.add(cam, pose=pose)
        color, _ = self._offscreen.render(self.scene)
        return color

    # -- env-facing helpers -----------------------------------------------------------

    def camera_obs(self, key: str, robot_pose: np.ndarray, goal) -> np.ndarray:
        if key == "front_rgb":
            return self._first_person(robot_pose)
        if key == "goal_rgb":
            gkey = tuple(np.round(np.asarray(goal.pose), 4))
            if gkey not in self._goal_cache:
                self._goal_cache[gkey] = self._first_person(np.asarray(goal.pose))
            return self._goal_cache[gkey]
        if key == "third_rgb":
            base = se3_from_se2(robot_pose)
            pose = camera_pose_gl(base, self._t_base_third)
            return self.render(pose, self.config.third_camera())
        if key == "topdown_rgb":
            return self.render_topdown()
        raise KeyError(key)

    def _first_person(self, pose2d: np.ndarray) -> np.ndarray:
        base = se3_from_se2(pose2d)
        pose = camera_pose_gl(base, self._t_base_camera)
        return self.render(pose, self.config.front_camera())

    def close(self) -> None:
        # The offscreen renderer is process-shared; freed at interpreter exit.
        self._offscreen = None

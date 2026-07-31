"""Headless pyrender renderer: render(camera_pose, camera_model) -> rgb.

The scene is derived from the same 2D world as everything else (extruded
footprints). One OffscreenRenderer instance is reused for all viewpoints.
Only this module (via _gl) touches OpenGL; the sim core never imports it.
"""

from __future__ import annotations

import atexit
import warnings
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from waymark_sim.core.frames import camera_pose_gl, se3_from_se2, transform
from waymark_sim.core.types import World
from waymark_sim.render._gl import probe_gl, pyrender
from waymark_sim.render.architecture import ARCH_PREFIX
from waymark_sim.render.config import CameraModel, RenderConfig
from waymark_sim.render.fisheye import fisheye_postprocess
from waymark_sim.render.lighting import LightingRig, lighting_rig
from waymark_sim.render.mesh import ground_mesh, world_meshes
from waymark_sim.render.robot import ROBOT_NODE, robot_meshes, shell_rgb
from waymark_sim.render.sky import aerial_perspective, sky_image
from waymark_sim.render.sky import composite as sky_composite

CEILING_PREFIX = f"{ARCH_PREFIX}ceiling"

SHADER_DIR = Path(__file__).parent / "shaders"
_PYRENDER_SHADER_DIR = str(Path(pyrender.__file__).parent / "shaders")

# One process-wide OffscreenRenderer (EGL contexts don't coexist reliably);
# the viewport is resized per Renderer instance on demand.
_OFFSCREEN: pyrender.OffscreenRenderer | None = None


def _release_offscreen() -> None:
    """Drop the GL context while the interpreter is still healthy.

    Left to garbage collection at shutdown, PyOpenGL tries to free textures and
    framebuffers after its own module state has been torn down, which segfaults
    once the scene holds enough GL objects (measured: reliably at 1024 px entity
    textures plus 4096 px shadow maps, never at the smaller `fast` sizes). An
    atexit hook runs early enough that the frees still succeed.
    """
    global _OFFSCREEN
    if _OFFSCREEN is not None:
        try:
            _OFFSCREEN.delete()
        except Exception:  # already torn down; nothing useful left to do
            pass
        _OFFSCREEN = None


def _use_shaders(tonemap: bool) -> None:
    """Point the shader cache at our fork, or back at pyrender's own shaders.

    The cache lives on the process-global OffscreenRenderer, so a `fast`
    Renderer built after a `high` one would otherwise inherit the tonemapped
    programs. Re-applying on every render setup makes the swap idempotent and
    correct in a mixed-quality process. A compile failure falls back to stock
    pyrender rather than taking the render path down with it.
    """
    if _OFFSCREEN is None:
        return
    wanted = str(SHADER_DIR) if tonemap else None
    cache = _OFFSCREEN._renderer._program_cache
    if getattr(cache, "shader_dir", None) == (wanted or _PYRENDER_SHADER_DIR):
        return
    try:
        cache.clear()
        _OFFSCREEN._renderer._program_cache = pyrender.shader_program.ShaderProgramCache(
            shader_dir=wanted
        )
    except Exception as error:  # pragma: no cover - driver-specific
        warnings.warn(f"falling back to pyrender's shaders: {error}", stacklevel=2)


def _shared_offscreen(width: int, height: int, *, tonemap: bool = False):
    global _OFFSCREEN
    if _OFFSCREEN is None:
        _OFFSCREEN = pyrender.OffscreenRenderer(width, height)
        atexit.register(_release_offscreen)
    else:
        _OFFSCREEN.viewport_width = width
        _OFFSCREEN.viewport_height = height
    _use_shaders(tonemap)
    return _OFFSCREEN


class Renderer:
    def __init__(self, world: World, config: RenderConfig | None = None):
        self.config = config or RenderConfig()
        self.preset = self.config.preset()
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
        self.rig: LightingRig = lighting_rig(world, self.preset)
        # `ambient` / `sun_intensity` are overrides: None means "trust the rig".
        ambient = np.array(self.rig.ambient, dtype=np.float64)
        if self.config.ambient is not None:
            ambient = self.config.ambient * np.ones(3)
        # Outdoors the clear is transparent black: the zero alpha is what lets
        # render() tell sky from geometry, and the black is what keeps
        # sky.composite's `over` exact -- see there. Indoors nothing is
        # composited, so the horizon colour is the opaque backdrop.
        bg_color = [0.0, 0.0, 0.0, 0.0] if self._draws_sky else [*self.rig.sky_horizon, 1.0]
        self.scene = pyrender.Scene(bg_color=bg_color, ambient_light=ambient)
        # Kept as a local: the robot's shell colour is read off this very
        # surface, so the two can never disagree about what the floor is.
        ground = ground_mesh(world, quality=self.config.quality)
        self.scene.add(pyrender.Mesh.from_trimesh(ground, smooth=False), name="ground")
        for eid, meshes in world_meshes(world, quality=self.config.quality).items():
            # Prisms want flat shading; GLB asset submeshes (tagged "smooth")
            # want vertex normals. from_trimesh accepts a list per call.
            flat = [m for m in meshes if not m.metadata.get("smooth")]
            smooth = [m for m in meshes if m.metadata.get("smooth")]
            if flat:
                self.scene.add(pyrender.Mesh.from_trimesh(flat, smooth=False), name=eid)
            if smooth:
                self.scene.add(pyrender.Mesh.from_trimesh(smooth, smooth=True), name=eid)
        self._ceiling_nodes = [
            n for n in self.scene.mesh_nodes if (n.name or "").startswith(CEILING_PREFIX)
        ]
        # The robot is not world geometry: it is never an `Entity` and never
        # passes through `world_meshes`, so it gets its own node and its own
        # pose. `world.robot_radius` rather than the env's, because a Renderer
        # only ever sees a World -- the two differ only if `SimConfig` overrides
        # the radius, which nothing in this repo does.
        # Hidden by default: `render` and `render_topdown` draw the world, and
        # only `camera_obs` (and the demo capture) know whether the robot
        # belongs in the frame.
        self._robot_node = self.scene.add(
            pyrender.Mesh.from_trimesh(
                robot_meshes(world.robot_radius, shell_rgb(ground)), smooth=False
            ),
            name=ROBOT_NODE,
            pose=se3_from_se2(np.asarray(world.spawn)),
        )
        self.set_robot_visible(False)
        self._add_lights()
        self._cam_node = None
        self._goal_cache.clear()

    def set_ceiling_visible(self, visible: bool) -> None:
        """Show or hide the indoor ceiling.

        Any camera looking down at the world -- the top-down observation, the
        demo capture's bird's-eye view, viser's orbit camera -- would otherwise
        see nothing but ceiling panels.
        """
        for node in self._ceiling_nodes:
            node.mesh.is_visible = visible

    def set_robot_visible(self, visible: bool) -> None:
        """Show or hide the robot. A hidden mesh is skipped by the shadow pass
        too, so an invisible robot casts nothing."""
        self._robot_node.mesh.is_visible = visible

    def set_robot_pose(self, pose2d: np.ndarray) -> None:
        self.scene.set_pose(self._robot_node, se3_from_se2(np.asarray(pose2d)))

    def _add_lights(self) -> None:
        for spec in self.rig.lights:
            if spec.kind == "point":
                light = pyrender.PointLight(color=np.array(spec.color), intensity=spec.intensity)
                pose = transform(translation=spec.position or (0.0, 0.0, 0.0))
            else:
                intensity = spec.intensity
                if spec.cast_shadow and self.config.sun_intensity is not None:
                    intensity = self.config.sun_intensity
                # Stock DirectionalLight on purpose. Overriding _get_shadow_camera
                # to hug the world looks like an obvious win but is not: the
                # fragment shader's `shadow_calc` guards `light_coords.z > 1` and
                # nothing else, so any fragment outside the frustum's xy footprint
                # samples a wrapped texel and reads as shadowed. Measured on the
                # supermarket, halving xmag deleted the real shadow and painted a
                # blotch in the far corner instead. Resolution is the safe knob,
                # and it lives in _gl.SHADOW_MAP_PX.
                light = pyrender.DirectionalLight(color=np.array(spec.color), intensity=intensity)
                # Only the orientation matters: pyrender overwrites a directional
                # light node's translation when it builds the shadow camera.
                pose = transform(rpy=spec.rpy or (0.0, 0.0, 0.0))
            self.scene.add(light, pose=pose)

    @property
    def _flags(self) -> int:
        return self._shadow_flags(self.preset.shadows)

    @staticmethod
    def _shadow_flags(shadows: bool) -> int:
        # Never SHADOWS_POINT: PointLight._get_shadow_camera raises.
        return pyrender.RenderFlags.SHADOWS_DIRECTIONAL if shadows else pyrender.RenderFlags.NONE

    @property
    def _draws_sky(self) -> bool:
        """Only outdoors: indoors the ceiling covers what the sky would fill."""
        return self.preset.sky and self.rig.outdoor

    @property
    def _sky_flags(self) -> int:
        """A request, not a guarantee: pyrender ignores it on the platforms whose
        framebuffers it will not use, and sky.composite falls back to depth."""
        return pyrender.RenderFlags.RGBA if self._draws_sky else pyrender.RenderFlags.NONE

    # -- core API ------------------------------------------------------------------

    def render(
        self,
        camera_pose: np.ndarray,
        camera: CameraModel,
        *,
        supersample: int | None = None,
        shadows: bool | None = None,
    ) -> np.ndarray:
        """RGB uint8 render from a world-frame OpenGL camera pose (4x4).

        supersample / shadows override the quality preset (None = follow it).
        Viewers pass supersample=1, shadows=False for preview frames: the
        shadow pass re-renders the scene per casting light, so it dominates a
        frame whose resolution has already been dropped (measured on the
        supermarket at high: 213 ms with shadows, 84 ms without).
        """
        ss = self.config.effective_supersample() if supersample is None else max(1, supersample)
        width, height = self.config.width * ss, self.config.height * ss
        self._offscreen = _shared_offscreen(width, height, tonemap=self.preset.tonemap)
        # yfov is aspect-derived, and supersampling preserves the aspect ratio.
        self._set_camera(
            pyrender.PerspectiveCamera, camera_pose, yfov=camera.yfov, znear=0.05, zfar=200.0
        )
        flags = self._flags if shadows is None else self._shadow_flags(shadows)
        color, depth = self._offscreen.render(self.scene, flags=flags | self._sky_flags)
        if self._draws_sky:
            # Fog first, sky second: aerial perspective only touches pixels
            # that have geometry, and the sky fills the rest.
            color = aerial_perspective(color, depth, self.rig.fog)
            # The sky is low-frequency, so it is computed at output resolution
            # and upsampled to the render buffer rather than per supersampled
            # pixel (measured: 92 ms -> ~10 ms of a high plaza frame).
            # Composited at render resolution and before the fisheye remap, so
            # the sky bends with the lens and gets area-averaged on the way down.
            sky = sky_image(camera_pose, camera, self.rig)
            if ss > 1:
                sky = cv2.resize(sky, (width, height), interpolation=cv2.INTER_LINEAR)
            color = sky_composite(color, sky, depth)
        if camera.model == "fisheye":
            # Remap before downsampling: the equidistant mapping is scale
            # invariant (both focal lengths are linear in width), so the
            # geometry is identical while the compressed periphery gets
            # area-averaged instead of a single bilinear tap.
            color = fisheye_postprocess(color, replace(camera, width=width, height=height))
        return self._downsample(color, ss)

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
        ss = self.config.effective_supersample()
        self._offscreen = _shared_offscreen(
            self.config.width * ss, self.config.height * ss, tonemap=self.preset.tonemap
        )
        pose = np.eye(4)
        pose[:3, 3] = [cx, cy, 50.0]
        self._set_camera(
            pyrender.OrthographicCamera, pose, xmag=xmag, ymag=ymag, znear=0.1, zfar=100.0
        )
        self.set_ceiling_visible(False)
        try:
            color, _ = self._offscreen.render(self.scene, flags=self._flags)
        finally:
            self.set_ceiling_visible(True)
        return self._downsample(color, ss)

    def _set_camera(self, cam_type: type, pose: np.ndarray, **params) -> None:
        """Point the scene camera: reuse the node when the camera type matches.

        Mutating intrinsics and pose is cheap; remove_node + add would rebuild
        pyrender's node bookkeeping on every frame.
        """
        node = self._cam_node
        if node is not None and type(node.camera) is cam_type:
            for name, value in params.items():
                setattr(node.camera, name, value)
            self.scene.set_pose(node, pose)
            return
        if node is not None:
            self.scene.remove_node(node)
        self._cam_node = self.scene.add(cam_type(**params), pose=pose)

    def _downsample(self, color: np.ndarray, ss: int) -> np.ndarray:
        if ss <= 1:
            return color
        # INTER_AREA is an exact box filter for integer downscale factors.
        return cv2.resize(
            color, (self.config.width, self.config.height), interpolation=cv2.INTER_AREA
        )

    # -- env-facing helpers -----------------------------------------------------------

    def camera_obs(
        self,
        key: str,
        robot_pose: np.ndarray,
        goal,
        *,
        supersample: int | None = None,
        shadows: bool | None = None,
    ) -> np.ndarray:
        if key not in ("front_rgb", "goal_rgb", "third_rgb", "topdown_rgb"):
            raise KeyError(key)
        # The exterior views show the robot; the ego views cannot, because the
        # camera sits *inside* it -- `camera_height` is the middle of the sensor
        # band and `camera_forward` is well within the body radius (see
        # `render.robot`), so a visible robot would fill front_rgb / goal_rgb
        # with the inside of its own shell. Set unconditionally rather than
        # saved and restored: the key set above is exhaustive, and leaving the
        # flag where the last view put it is what lets `capture_demo` turn the
        # robot on once for a viewpoint that never comes through here.
        self.set_robot_pose(robot_pose)
        self.set_robot_visible(key in ("third_rgb", "topdown_rgb"))
        if key == "front_rgb":
            return self._first_person(robot_pose, supersample=supersample, shadows=shadows)
        if key == "goal_rgb":
            # Always rendered at preset quality: the cache is keyed by goal
            # pose alone, so a preview-quality frame must never enter it.
            gkey = tuple(np.round(np.asarray(goal.pose), 4))
            if gkey not in self._goal_cache:
                self._goal_cache[gkey] = self._first_person(np.asarray(goal.pose))
            return self._goal_cache[gkey]
        if key == "third_rgb":
            base = se3_from_se2(robot_pose)
            pose = camera_pose_gl(base, self._t_base_third)
            return self.render(
                pose, self.config.third_camera(), supersample=supersample, shadows=shadows
            )
        return self.render_topdown()

    def _first_person(
        self,
        pose2d: np.ndarray,
        *,
        supersample: int | None = None,
        shadows: bool | None = None,
    ) -> np.ndarray:
        base = se3_from_se2(pose2d)
        pose = camera_pose_gl(base, self._t_base_camera)
        return self.render(
            pose, self.config.front_camera(), supersample=supersample, shadows=shadows
        )

    def close(self) -> None:
        # The offscreen renderer is process-shared; freed at interpreter exit.
        self._offscreen = None

"""Browser visualization (viser): 3D mirror of the sim + interactive control.

The viewer never touches the env directly. GUI callbacks and scene clicks
push command dicts onto a queue; the sim loop (scripts/run_sim.py) drains
the queue and applies them via env.apply_command / env.reset.
"""

from __future__ import annotations

import queue
import threading
from collections import deque

import numpy as np
import trimesh
import viser

from waymark_sim.render.config import quality_preset
from waymark_sim.render.lighting import lighting_rig
from waymark_sim.render.mesh import ground_mesh, world_meshes
from waymark_sim.render.robot import robot_meshes, shell_rgb

_CAMERA_BACK_MIN = 0.5
_CAMERA_BACK_MAX = 20.0
_CAMERA_BACK_DEFAULT = 3.5
_CAMERA_HEIGHT_MIN = 0.3
_CAMERA_HEIGHT_MAX = 12.0
_CAMERA_HEIGHT_DEFAULT = 2.8
_CAMERA_LOOK_AT_MIN = 0.0
_CAMERA_LOOK_AT_MAX = 5.0
_CAMERA_LOOK_AT_DEFAULT = 0.5
_CAMERA_AZIMUTH_MIN = -180.0
_CAMERA_AZIMUTH_MAX = 180.0


def _yaw_wxyz(yaw: float) -> tuple[float, float, float, float]:
    return (float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2)))


def _rgb255(color) -> tuple[int, int, int]:
    """Linear float colour -> the 0-255 triple viser's light API expects."""
    return tuple(round(255 * min(max(float(c), 0.0), 1.0)) for c in color)  # type: ignore[return-value]


def _third_person_camera_pose(
    robot_pose: np.ndarray,
    back_distance: float,
    height: float,
    look_at_height: float,
    azimuth_offset_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return world-frame camera position and look-at point for a chase view."""
    x, y, yaw = (float(value) for value in robot_pose[:3])
    camera_heading = yaw + np.deg2rad(azimuth_offset_deg)
    camera_position = np.array(
        [
            x - back_distance * np.cos(camera_heading),
            y - back_distance * np.sin(camera_heading),
            height,
        ],
        dtype=np.float64,
    )
    look_at = np.array([x, y, look_at_height], dtype=np.float64)
    return camera_position, look_at


def _third_person_camera_settings(
    robot_pose: np.ndarray,
    camera_position: np.ndarray,
    look_at: np.ndarray,
) -> tuple[float, float, float, float]:
    """Recover chase-camera settings from a viser orbit-camera pose."""
    robot_xy = np.asarray(robot_pose[:2], dtype=np.float64)
    camera_xy = np.asarray(camera_position[:2], dtype=np.float64)
    camera_to_robot = robot_xy - camera_xy
    back_distance = float(np.linalg.norm(camera_to_robot))
    camera_heading = float(np.arctan2(camera_to_robot[1], camera_to_robot[0]))
    azimuth_offset = camera_heading - float(robot_pose[2])
    azimuth_offset = float(np.arctan2(np.sin(azimuth_offset), np.cos(azimuth_offset)))
    return (
        back_distance,
        float(camera_position[2]),
        float(look_at[2]),
        float(np.rad2deg(azimuth_offset)),
    )


def partition_world_meshes(
    meshes: list[trimesh.Trimesh],
) -> tuple[list[trimesh.Trimesh], list[trimesh.Trimesh]]:
    """(concatenable flat-color meshes, material-preserving meshes for the GLB blob).

    Only untextured meshes may be concatenated. `trimesh.util.concatenate`
    routes `TextureVisuals` through `visual.material.pack`, which builds an
    atlas and folds every UV back into [0, 1] with a modulus. Our prism UVs are
    local coordinates divided by metres-per-tile and routinely span several
    repeats — a supermarket wall measures -5..5 and comes out 0.0..0.87 — so
    concatenating silently replaced every tiled texture with a wrapped smear.
    pyrender never hit this because it uploads each mesh separately and gets
    GL_REPEAT; only the browser mirror was affected.
    """
    keep_material = [m for m in meshes if isinstance(m.visual, trimesh.visual.TextureVisuals)]
    prisms = [m for m in meshes if not isinstance(m.visual, trimesh.visual.TextureVisuals)]
    return prisms, keep_material


class VizServer:
    def __init__(
        self,
        env,
        port: int = 8080,
        policy_label: str = "oracle",
        quality: str = "high",
        read_only: bool = False,
    ):
        self.env = env
        self.policy_label = policy_label
        self.quality = quality
        self.read_only = read_only
        self.server = viser.ViserServer(port=port)
        self.commands: queue.Queue[dict] = queue.Queue()
        self._robot_frame = None
        self._goal_handle = None
        self._path_handle = None
        self._last_path = None
        self._reference_handle = None
        self._last_reference = None
        self._scan_handle = None
        self._robot_pose = self.env.true_pose
        self._sent_camera_poses: dict[int, deque[tuple[np.ndarray, np.ndarray]]] = {}
        self._sent_camera_poses_lock = threading.Lock()
        self._build_gui()
        self._update_initial_camera()
        self.server.on_client_connect(self._on_client_connect)
        if not read_only:
            self._register_click()

    # -- GUI -------------------------------------------------------------------

    def _build_gui(self):
        gui = self.server.gui
        self.instruction_md = gui.add_markdown("_(instruction)_")
        self.status_text = gui.add_text("status", initial_value="idle", disabled=True)
        with gui.add_folder("Episode"):
            self.seed_input = gui.add_number("seed", initial_value=0, min=0, max=10**6, step=1)
            reset_btn = gui.add_button("reset")
        with gui.add_folder("Control"):
            self.mode_dropdown = gui.add_dropdown(
                "mode", options=("idle", self.policy_label, "teleop"), initial_value="idle"
            )
            self.teleop_v = gui.add_slider(
                "v [m/s]", min=-0.5, max=1.0, step=0.05, initial_value=0.0
            )
            self.teleop_w = gui.add_slider(
                "omega [rad/s]", min=-1.5, max=1.5, step=0.05, initial_value=0.0
            )
            stop_btn = gui.add_button("stop")
            self.show_lidar = gui.add_checkbox("show lidar", initial_value=True)
            self.show_reference = gui.add_checkbox("show A* reference", initial_value=True)
            gui.add_markdown("**Paths:** 🟠 policy / 🟦 A* reference (episode start)")
        with gui.add_folder("Language"):
            self.instruction_input = gui.add_text("instruction", initial_value="")
            send_btn = gui.add_button("send instruction")
        with gui.add_folder("Camera"):
            self.follow_robot = gui.add_checkbox("follow robot", initial_value=True)
            self.camera_back = gui.add_slider(
                "back distance [m]",
                min=_CAMERA_BACK_MIN,
                max=_CAMERA_BACK_MAX,
                step=0.1,
                initial_value=_CAMERA_BACK_DEFAULT,
            )
            self.camera_height = gui.add_slider(
                "height [m]",
                min=_CAMERA_HEIGHT_MIN,
                max=_CAMERA_HEIGHT_MAX,
                step=0.1,
                initial_value=_CAMERA_HEIGHT_DEFAULT,
            )
            self.camera_look_at_height = gui.add_slider(
                "look-at height [m]",
                min=_CAMERA_LOOK_AT_MIN,
                max=_CAMERA_LOOK_AT_MAX,
                step=0.05,
                initial_value=_CAMERA_LOOK_AT_DEFAULT,
            )
            self.camera_azimuth = gui.add_slider(
                "azimuth offset [deg]",
                min=_CAMERA_AZIMUTH_MIN,
                max=_CAMERA_AZIMUTH_MAX,
                step=1.0,
                initial_value=0.0,
            )
        self.camera_image = None  # created lazily when a frame is supplied
        if self.read_only:
            for control in (
                self.seed_input,
                reset_btn,
                self.mode_dropdown,
                self.teleop_v,
                self.teleop_w,
                stop_btn,
                self.instruction_input,
                send_btn,
            ):
                control.disabled = True

        @self.show_reference.on_update
        def _(_):
            if self._reference_handle is not None:
                self._reference_handle.visible = self.show_reference.value

        @reset_btn.on_click
        def _(_):
            self.commands.put({"type": "reset", "seed": int(self.seed_input.value)})

        @stop_btn.on_click
        def _(_):
            self.teleop_v.value = 0.0
            self.teleop_w.value = 0.0
            self.mode_dropdown.value = "idle"

        @send_btn.on_click
        def _(_):
            self.commands.put({"type": "set_instruction", "text": self.instruction_input.value})

    def _camera_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return _third_person_camera_pose(
            self._robot_pose,
            float(self.camera_back.value),
            float(self.camera_height.value),
            float(self.camera_look_at_height.value),
            float(self.camera_azimuth.value),
        )

    def _update_initial_camera(self) -> None:
        if not self.follow_robot.value:
            return
        position, look_at = self._camera_pose()
        self.server.initial_camera.position = position
        self.server.initial_camera.look_at = look_at
        self.server.initial_camera.up = (0.0, 0.0, 1.0)

    def _update_client_camera(self, client: viser.ClientHandle) -> None:
        position, look_at = self._camera_pose()
        camera_changed = not np.allclose(client.camera.position, position, atol=1e-4) or not (
            np.allclose(client.camera.look_at, look_at, atol=1e-4)
        )
        if camera_changed:
            with self._sent_camera_poses_lock:
                sent_poses = self._sent_camera_poses.setdefault(client.client_id, deque(maxlen=8))
                sent_poses.append((position.copy(), look_at.copy()))
        with client.atomic():
            client.camera.position = position
            client.camera.look_at = look_at
            client.camera.up_direction = (0.0, 0.0, 1.0)

    def _capture_client_camera(self, camera: viser.CameraHandle) -> None:
        with self._sent_camera_poses_lock:
            sent_poses = self._sent_camera_poses.get(camera.client.client_id)
            if sent_poses is not None:
                for index, (position, look_at) in enumerate(sent_poses):
                    if np.allclose(camera.position, position, atol=1e-4) and np.allclose(
                        camera.look_at, look_at, atol=1e-4
                    ):
                        for _ in range(index + 1):
                            sent_poses.popleft()
                        return
        back_distance, height, look_at_height, azimuth = _third_person_camera_settings(
            self._robot_pose,
            camera.position,
            camera.look_at,
        )
        self.camera_back.value = float(np.clip(back_distance, _CAMERA_BACK_MIN, _CAMERA_BACK_MAX))
        self.camera_height.value = float(np.clip(height, _CAMERA_HEIGHT_MIN, _CAMERA_HEIGHT_MAX))
        self.camera_look_at_height.value = float(
            np.clip(look_at_height, _CAMERA_LOOK_AT_MIN, _CAMERA_LOOK_AT_MAX)
        )
        self.camera_azimuth.value = float(
            np.clip(azimuth, _CAMERA_AZIMUTH_MIN, _CAMERA_AZIMUTH_MAX)
        )

    def _on_client_connect(self, client: viser.ClientHandle) -> None:
        if self.follow_robot.value:
            self._update_client_camera(client)
        client.camera.on_update(self._capture_client_camera)

    def _register_click(self):
        @self.server.scene.on_pointer_event("click")
        def _(event: viser.ScenePointerEvent):
            origin = np.asarray(event.ray_origin)
            direction = np.asarray(event.ray_direction)
            if abs(direction[2]) < 1e-6:
                return
            t = -origin[2] / direction[2]
            if t <= 0:
                return
            point = origin + t * direction
            self.commands.put({"type": "set_goal", "pose": [float(point[0]), float(point[1]), 0.0]})

    # -- scene ------------------------------------------------------------------

    def load_world(self) -> None:
        world = self.env.get_world()
        scene = self.server.scene
        scene.reset()
        # scene.reset() dropped the nodes these handles point at.
        self._path_handle = None
        self._last_path = None
        self._reference_handle = None
        self._last_reference = None
        self._scan_handle = None
        self._apply_lighting(world)
        ground = ground_mesh(world, quality=self.quality)
        scene.add_mesh_trimesh("/ground", ground, receive_shadow=True)
        meshes = [m for group in world_meshes(world, quality=self.quality).values() for m in group]
        prisms, assets = partition_world_meshes(meshes)
        if prisms:
            scene.add_mesh_trimesh("/world", trimesh.util.concatenate(prisms))
        if assets:
            asset_scene = trimesh.Scene()
            for i, m in enumerate(assets):
                asset_scene.add_geometry(m, node_name=f"asset_{i}", geom_name=f"asset_{i}")
            scene.add_glb("/world_assets", asset_scene.export(file_type="glb"))
        self._robot_frame = scene.add_frame("/robot", show_axes=False)
        # One GLB for the whole machine, the same path the textured world assets
        # take: the parts carry a PBR material each, and concatenating them would
        # collapse five finishes into one (and repack the UVs -- see
        # `partition_world_meshes`). Parented to the frame, so a pose update
        # moves the geometry without re-uploading it.
        robot_scene = trimesh.Scene()
        # Same ground mesh the floor is drawn from, so the browser and the
        # offscreen renderer never disagree about the shell colour.
        for i, m in enumerate(robot_meshes(self.env.robot_radius, shell_rgb(ground))):
            robot_scene.add_geometry(m, node_name=f"robot_{i}", geom_name=f"robot_{i}")
        scene.add_glb("/robot/mesh", robot_scene.export(file_type="glb"))
        goal = trimesh.creation.cylinder(radius=self.env.goal.radius, height=0.05)
        goal.visual.face_colors = np.tile(
            np.array([220, 60, 50, 160], dtype=np.uint8), (len(goal.faces), 1)
        )
        self._goal_handle = scene.add_mesh_trimesh("/goal", goal)
        self.update_goal()
        self.update_robot(self.env.true_pose)
        if self.env.get_world().instruction:
            self.instruction_md.content = f"**{self.env.get_world().instruction.text}**"

    def _apply_lighting(self, world) -> None:
        """Mirror the pyrender lighting rig into three.js.

        The two renderers do not share units: pyrender takes a radiance
        multiplier and candela with linear float colours, three.js takes
        unitless intensities and viser takes 0-255 colours. `LightSpec` carries
        both numbers so the conversion lives in one place. Directional lights
        are aimed by *position* -- viser's client derives the ray as
        `normalize(origin - worldPosition)` and ignores the rotation.
        """
        scene = self.server.scene
        rig = lighting_rig(world, quality_preset(self.quality))
        scene.configure_default_lights(False)
        scene.configure_environment_map(
            hdri=rig.viser_hdri,
            background=rig.outdoor,
            background_blurriness=0.3 if rig.outdoor else 0.0,
            environment_intensity=rig.viser_env_intensity,
        )
        scene.add_light_hemisphere(
            "/lights/sky",
            sky_color=_rgb255(rig.sky_zenith),
            ground_color=_rgb255(rig.ground_bounce),
            intensity=0.6,
        )
        for i, spec in enumerate(rig.lights):
            if spec.kind == "point":
                scene.add_light_point(
                    f"/lights/fixture_{i}",
                    color=_rgb255(spec.color),
                    intensity=spec.viser_intensity,
                    position=spec.viser_position(),
                )
            else:
                scene.add_light_directional(
                    f"/lights/sun_{i}",
                    color=_rgb255(spec.color),
                    intensity=spec.viser_intensity,
                    cast_shadow=spec.cast_shadow,
                    position=spec.viser_position(),
                )
        if rig.fog is not None:
            near, far, color = rig.fog
            scene.configure_fog(near=near, far=far, color=_rgb255(color))

    def update_goal(self) -> None:
        if self._goal_handle is not None:
            g = self.env.goal.pose
            self._goal_handle.position = (float(g[0]), float(g[1]), 0.03)

    def update_robot(self, pose: np.ndarray) -> None:
        self._robot_pose = np.asarray(pose, dtype=np.float64).copy()
        if self._robot_frame is not None:
            self._robot_frame.position = (float(pose[0]), float(pose[1]), 0.0)
            self._robot_frame.wxyz = _yaw_wxyz(float(pose[2]))
        if not self.follow_robot.value:
            return
        self._update_initial_camera()
        for client in self.server.get_clients().values():
            self._update_client_camera(client)

    def update_path(self, path: np.ndarray | None) -> None:
        if path is None or len(path) < 2:
            self._last_path = None
            if self._path_handle is not None:
                self._path_handle.remove()
                self._path_handle = None
            return
        pts = np.asarray(path, dtype=np.float64)[:, :2]
        # A path only changes on a replan; rebuilding the polyline every step
        # deep-copies and re-broadcasts the whole node for nothing.
        if self._last_path is not None and np.array_equal(pts, self._last_path):
            return
        self._last_path = pts.copy()
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        points3 = np.concatenate([segs, np.full((*segs.shape[:2], 1), 0.08)], axis=2)
        self._path_handle = self.server.scene.add_line_segments(
            "/path",
            points=points3.astype(np.float32),
            colors=np.tile(np.array([255, 160, 30], dtype=np.uint8), (len(segs), 2, 1)),
            line_width=3.0,
        )

    def update_reference_path(self, path: np.ndarray | None) -> None:
        """Separate fixed evaluation reference; never replace the policy's path."""
        if path is None or len(path) < 2:
            self._last_reference = None
            if self._reference_handle is not None:
                self._reference_handle.remove()
                self._reference_handle = None
            return
        points = np.asarray(path, dtype=np.float64)[:, :2]
        if self._last_reference is not None and np.array_equal(points, self._last_reference):
            return
        self._last_reference = points.copy()
        segments = np.stack([points[:-1], points[1:]], axis=1)
        points3 = np.concatenate([segments, np.full((*segments.shape[:2], 1), 0.045)], axis=2)
        self._reference_handle = self.server.scene.add_line_segments(
            "/astar_reference",
            points=points3.astype(np.float32),
            colors=np.tile(np.array([30, 190, 255], dtype=np.uint8), (len(segments), 2, 1)),
            line_width=2.0,
            visible=self.show_reference.value,
        )

    def update_scan(self, points: np.ndarray | None) -> None:
        """World-frame lidar hit points (K, 3); None hides the cloud."""
        if points is None or len(points) == 0 or not self.show_lidar.value:
            if self._scan_handle is not None and self._scan_handle.visible:
                self._scan_handle.visible = False
            return
        pts = np.asarray(points, dtype=np.float32)
        if self._scan_handle is None:
            # One node, updated in place each step: recreating it would
            # deep-copy the arrays and resend create + visibility messages.
            # A (3,) colour paints every point without an (N, 3) tile.
            self._scan_handle = self.server.scene.add_point_cloud(
                "/scan",
                points=pts,
                colors=np.array([235, 60, 60], dtype=np.uint8),
                point_size=0.06,
            )
        else:
            if not self._scan_handle.visible:
                self._scan_handle.visible = True
            self._scan_handle.points = pts

    def has_clients(self) -> bool:
        """True while at least one browser is attached."""
        return bool(self.server.get_clients())

    def set_status(self, text: str) -> None:
        self.status_text.value = text

    def set_camera_image(self, rgb: np.ndarray) -> None:
        if self.camera_image is None:
            self.camera_image = self.server.gui.add_image(rgb, label="front camera")
        else:
            self.camera_image.image = rgb

    # -- control readout -----------------------------------------------------------

    @property
    def mode(self) -> str:
        return self.mode_dropdown.value

    @property
    def policy_active(self) -> bool:
        return self.mode_dropdown.value == self.policy_label

    def teleop_action(self) -> np.ndarray:
        return np.array([self.teleop_v.value, self.teleop_w.value], dtype=np.float32)

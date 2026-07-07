"""Browser visualization (viser): 3D mirror of the sim + interactive control.

The viewer never touches the env directly. GUI callbacks and scene clicks
push command dicts onto a queue; the sim loop (scripts/run_sim.py) drains
the queue and applies them via env.apply_command / env.reset.
"""

from __future__ import annotations

import queue

import numpy as np
import trimesh
import viser

from waymark_sim.render.mesh import ground_mesh, robot_mesh, world_meshes


def _yaw_wxyz(yaw: float) -> tuple[float, float, float, float]:
    return (float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2)))


class VizServer:
    def __init__(self, env, port: int = 8080, policy_label: str = "oracle"):
        self.env = env
        self.policy_label = policy_label
        self.server = viser.ViserServer(port=port)
        self.commands: queue.Queue[dict] = queue.Queue()
        self._robot_frame = None
        self._goal_handle = None
        self._path_handle = None
        self._scan_handle = None
        self._build_gui()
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
        with gui.add_folder("Language"):
            self.instruction_input = gui.add_text("instruction", initial_value="")
            send_btn = gui.add_button("send instruction")
        self.camera_image = None  # created lazily when a frame is supplied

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
        scene.add_mesh_trimesh("/ground", ground_mesh(world))
        # Prisms concatenate fine (single procedural texture each is baked per
        # face color/UV set); multi-material GLB assets must NOT be
        # concatenated (materials get destroyed) — ship them as one GLB blob.
        meshes = [m for group in world_meshes(world).values() for m in group]
        prisms = [m for m in meshes if not m.metadata.get("smooth")]
        if prisms:
            scene.add_mesh_trimesh("/world", trimesh.util.concatenate(prisms))
        assets = [m for m in meshes if m.metadata.get("smooth")]
        if assets:
            asset_scene = trimesh.Scene()
            for i, m in enumerate(assets):
                asset_scene.add_geometry(m, node_name=f"asset_{i}", geom_name=f"asset_{i}")
            scene.add_glb("/world_assets", asset_scene.export(file_type="glb"))
        self._robot_frame = scene.add_frame("/robot", show_axes=False)
        scene.add_mesh_trimesh("/robot/mesh", robot_mesh(self.env.robot_radius))
        goal = trimesh.creation.cylinder(radius=self.env.goal.radius, height=0.05)
        goal.visual.face_colors = np.tile(
            np.array([220, 60, 50, 160], dtype=np.uint8), (len(goal.faces), 1)
        )
        self._goal_handle = scene.add_mesh_trimesh("/goal", goal)
        self.update_goal()
        if self.env.get_world().instruction:
            self.instruction_md.content = f"**{self.env.get_world().instruction.text}**"

    def update_goal(self) -> None:
        if self._goal_handle is not None:
            g = self.env.goal.pose
            self._goal_handle.position = (float(g[0]), float(g[1]), 0.03)

    def update_robot(self, pose: np.ndarray) -> None:
        if self._robot_frame is not None:
            self._robot_frame.position = (float(pose[0]), float(pose[1]), 0.0)
            self._robot_frame.wxyz = _yaw_wxyz(float(pose[2]))

    def update_path(self, path: np.ndarray | None) -> None:
        if path is None or len(path) < 2:
            if self._path_handle is not None:
                self._path_handle.remove()
                self._path_handle = None
            return
        pts = np.asarray(path, dtype=np.float64)[:, :2]
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        points3 = np.concatenate([segs, np.full((*segs.shape[:2], 1), 0.08)], axis=2)
        self._path_handle = self.server.scene.add_line_segments(
            "/path",
            points=points3.astype(np.float32),
            colors=np.tile(np.array([255, 160, 30], dtype=np.uint8), (len(segs), 2, 1)),
            line_width=3.0,
        )

    def update_scan(self, points: np.ndarray | None) -> None:
        """World-frame lidar hit points (K, 3); None hides the cloud."""
        if points is None or len(points) == 0 or not self.show_lidar.value:
            if self._scan_handle is not None:
                self._scan_handle.remove()
                self._scan_handle = None
            return
        self._scan_handle = self.server.scene.add_point_cloud(
            "/scan",
            points=np.asarray(points, dtype=np.float32),
            colors=np.tile(np.array([235, 60, 60], dtype=np.uint8), (len(points), 1)),
            point_size=0.06,
        )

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

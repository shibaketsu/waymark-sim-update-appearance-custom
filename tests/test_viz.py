"""viser chase-camera geometry and client synchronization."""

from __future__ import annotations

import queue
import threading
from collections import deque
from contextlib import nullcontext

import numpy as np
import pytest

from waymark_sim.viz.viser_app import (
    VizServer,
    _third_person_camera_pose,
    _third_person_camera_settings,
)


@pytest.mark.parametrize(
    ("yaw", "expected_position"),
    [
        (0.0, (8.0, 20.0, 1.6)),
        (np.pi / 2, (10.0, 18.0, 1.6)),
        (np.pi, (12.0, 20.0, 1.6)),
    ],
)
def test_third_person_camera_stays_behind_robot(yaw, expected_position):
    position, look_at = _third_person_camera_pose(
        np.array([10.0, 20.0, yaw]),
        back_distance=2.0,
        height=1.6,
        look_at_height=0.8,
    )

    np.testing.assert_allclose(position, expected_position, atol=1e-12)
    np.testing.assert_allclose(look_at, (10.0, 20.0, 0.8), atol=1e-12)


def test_camera_settings_round_trip_mouse_orbit():
    robot_pose = np.array([10.0, 20.0, np.pi / 2])
    position, look_at = _third_person_camera_pose(
        robot_pose,
        back_distance=4.0,
        height=3.2,
        look_at_height=0.7,
        azimuth_offset_deg=90.0,
    )

    settings = _third_person_camera_settings(robot_pose, position, look_at)

    np.testing.assert_allclose(settings, (4.0, 3.2, 0.7, 90.0), atol=1e-12)


class _ValueHandle:
    def __init__(self, value):
        self.value = value


class _Camera:
    def __init__(self, client):
        self.client = client
        self.position = np.array([-1.0, -1.0, -1.0])
        self.look_at = np.array([-1.0, -1.0, -1.0])
        self.up_direction = np.array([-1.0, -1.0, -1.0])
        self.update_callback = None

    def on_update(self, callback):
        self.update_callback = callback
        return callback


class _Client:
    _next_id = 0

    def __init__(self):
        self.client_id = self._next_id
        type(self)._next_id += 1
        self.camera = _Camera(self)

    def atomic(self):
        return nullcontext()


class _InitialCamera:
    def __init__(self):
        self.position = np.array([-1.0, -1.0, -1.0])
        self.look_at = np.array([-1.0, -1.0, -1.0])
        self.up = np.array([-1.0, -1.0, -1.0])


class _Server:
    def __init__(self, clients):
        self.initial_camera = _InitialCamera()
        self._clients = clients

    def get_clients(self):
        return self._clients


class _ContendedLock:
    def __init__(self, competing_operation_reached):
        self._lock = threading.Lock()
        self._competing_operation_reached = competing_operation_reached

    def __enter__(self):
        if not self._lock.acquire(blocking=False):
            self._competing_operation_reached.put(None)
            self._lock.acquire()
        return self

    def __exit__(self, *_):
        self._lock.release()


class _AppendDuringIterationDeque(deque):
    def __init__(self, values, start_update, competing_operation_reached):
        super().__init__(values, maxlen=8)
        self._start_update = start_update
        self._competing_operation_reached = competing_operation_reached

    def __iter__(self):
        iterator = super().__iter__()
        try:
            first_value = next(iterator)
        except StopIteration:
            return
        yield first_value
        self._start_update.set()
        self._competing_operation_reached.get(timeout=1.0)
        yield from iterator

    def append(self, value):
        super().append(value)
        self._competing_operation_reached.put(None)


class _OverlappingPopleftDeque(deque):
    def __init__(self, values, start_second_capture, competing_operation_reached):
        super().__init__(values, maxlen=8)
        self._start_second_capture = start_second_capture
        self._competing_operation_reached = competing_operation_reached
        self._is_first_popleft = True

    def popleft(self):
        if self._is_first_popleft:
            self._is_first_popleft = False
            self._start_second_capture.set()
            self._competing_operation_reached.get(timeout=1.0)
        else:
            self._competing_operation_reached.put(None)
        return super().popleft()


def _make_viz(*clients, follow=True):
    viz = VizServer.__new__(VizServer)
    viz._robot_frame = None
    viz._robot_pose = np.zeros(3)
    viz.follow_robot = _ValueHandle(follow)
    viz.camera_back = _ValueHandle(2.0)
    viz.camera_height = _ValueHandle(1.5)
    viz.camera_look_at_height = _ValueHandle(0.4)
    viz.camera_azimuth = _ValueHandle(0.0)
    viz._sent_camera_poses = {}
    viz._sent_camera_poses_lock = threading.Lock()
    viz.server = _Server(dict(enumerate(clients)))
    return viz


def test_update_robot_synchronizes_all_following_clients():
    clients = (_Client(), _Client())
    viz = _make_viz(*clients)

    viz.update_robot(np.array([4.0, 3.0, np.pi / 2]))

    for client in clients:
        np.testing.assert_allclose(client.camera.position, (4.0, 1.0, 1.5))
        np.testing.assert_allclose(client.camera.look_at, (4.0, 3.0, 0.4))
        np.testing.assert_allclose(client.camera.up_direction, (0.0, 0.0, 1.0))
    np.testing.assert_allclose(viz.server.initial_camera.position, (4.0, 1.0, 1.5))
    np.testing.assert_allclose(viz.server.initial_camera.look_at, (4.0, 3.0, 0.4))
    np.testing.assert_allclose(viz.server.initial_camera.up, (0.0, 0.0, 1.0))


def test_disabled_follow_preserves_free_view_until_reenabled():
    client = _Client()
    viz = _make_viz(client, follow=False)
    original_position = client.camera.position.copy()

    viz.update_robot(np.array([2.0, 3.0, 0.0]))
    np.testing.assert_array_equal(client.camera.position, original_position)

    viz.follow_robot.value = True
    viz.update_robot(np.array([2.0, 3.0, 0.0]))
    np.testing.assert_allclose(client.camera.position, (0.0, 3.0, 1.5))


def test_new_client_uses_latest_robot_pose():
    viz = _make_viz()
    viz.update_robot(np.array([5.0, 6.0, np.pi]))
    client = _Client()

    viz._on_client_connect(client)

    np.testing.assert_allclose(client.camera.position, (7.0, 6.0, 1.5))
    np.testing.assert_allclose(client.camera.look_at, (5.0, 6.0, 0.4))
    assert client.camera.update_callback == viz._capture_client_camera


def test_mouse_camera_update_is_reflected_in_follow_settings():
    client = _Client()
    viz = _make_viz(client)
    viz._robot_pose = np.array([10.0, 20.0, np.pi / 2])
    client.camera.position = np.array([14.0, 20.0, 3.2])
    client.camera.look_at = np.array([10.0, 20.0, 0.7])

    viz._capture_client_camera(client.camera)

    assert viz.camera_back.value == pytest.approx(4.0)
    assert viz.camera_height.value == pytest.approx(3.2)
    assert viz.camera_look_at_height.value == pytest.approx(0.7)
    assert viz.camera_azimuth.value == pytest.approx(90.0)
    position, look_at = viz._camera_pose()
    np.testing.assert_allclose(position, client.camera.position, atol=1e-12)
    np.testing.assert_allclose(look_at, client.camera.look_at, atol=1e-12)


def test_server_camera_update_does_not_overwrite_mouse_settings():
    client = _Client()
    viz = _make_viz(client)
    viz._update_client_camera(client)
    viz.camera_back.value = 6.0

    viz._capture_client_camera(client.camera)

    assert viz.camera_back.value == 6.0
    assert not viz._sent_camera_poses[client.client_id]


def test_camera_capture_remains_consistent_during_follow_update():
    client = _Client()
    viz = _make_viz(client)
    start_update = threading.Event()
    competing_operation_reached = queue.Queue()
    update_errors = []
    old_position = np.array([4.0, 3.0, 2.0])
    old_look_at = np.array([2.0, 3.0, 0.5])
    viz._sent_camera_poses[client.client_id] = _AppendDuringIterationDeque(
        [(old_position, old_look_at)],
        start_update,
        competing_operation_reached,
    )
    viz._sent_camera_poses_lock = _ContendedLock(competing_operation_reached)

    def update_camera():
        start_update.wait(timeout=1.0)
        try:
            viz._update_client_camera(client)
        except Exception as error:  # pragma: no cover - asserted below
            update_errors.append(error)

    update_thread = threading.Thread(target=update_camera)
    update_thread.start()
    try:
        viz._capture_client_camera(client.camera)
    finally:
        update_thread.join(timeout=1.0)

    assert not update_thread.is_alive()
    assert not update_errors


def test_concurrent_camera_captures_consume_sent_pose_once():
    client = _Client()
    viz = _make_viz(client)
    client.camera.position = np.array([-2.0, 0.0, 1.5])
    client.camera.look_at = np.array([0.0, 0.0, 0.4])
    start_second_capture = threading.Event()
    competing_operation_reached = queue.Queue()
    capture_errors = []
    viz._sent_camera_poses[client.client_id] = _OverlappingPopleftDeque(
        [(client.camera.position.copy(), client.camera.look_at.copy())],
        start_second_capture,
        competing_operation_reached,
    )
    viz._sent_camera_poses_lock = _ContendedLock(competing_operation_reached)

    def capture_camera():
        start_second_capture.wait(timeout=1.0)
        try:
            viz._capture_client_camera(client.camera)
        except Exception as error:  # pragma: no cover - asserted below
            capture_errors.append(error)

    second_capture_thread = threading.Thread(target=capture_camera)
    second_capture_thread.start()
    try:
        viz._capture_client_camera(client.camera)
    finally:
        second_capture_thread.join(timeout=1.0)

    assert not second_capture_thread.is_alive()
    assert not capture_errors
    assert not viz._sent_camera_poses[client.client_id]

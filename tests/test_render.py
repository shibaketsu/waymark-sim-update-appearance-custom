import numpy as np
import pytest

pytestmark = pytest.mark.render

from waymark_sim.config import ObsConfig  # noqa: E402
from waymark_sim.core.types import GoalSpec, World  # noqa: E402
from waymark_sim.gen.common import box_entity  # noqa: E402
from waymark_sim.render.config import CameraModel, RenderConfig  # noqa: E402


def _bare_world(entities) -> World:
    return World(
        schema_version=1,
        world_id="render-test",
        recipe="test",
        seed=0,
        config={},
        bounds=(-10.0, -10.0, 10.0, 10.0),
        entities=entities,
        navigable=[],
        regions=[],
        spawn=(0.0, 0.0, 0.0),
        goals=[GoalSpec(pose=(1.0, 0.0, 0.0))],
    )


@pytest.fixture(scope="module")
def red_box_world():
    box = box_entity(
        "red",
        "box",
        pose=(3.0, 0.0, 0.0),
        width=2.0,
        depth=4.0,
        height=2.5,
        color_rgb=(0.85, 0.05, 0.05),
    )
    return _bare_world([box])


@pytest.fixture(scope="module")
def renderer(red_box_world):
    from waymark_sim.render.renderer import Renderer

    r = Renderer(red_box_world, RenderConfig(width=160, height=120))
    yield r
    r.close()


def test_probe_gl():
    from waymark_sim.render._gl import probe_gl

    assert probe_gl() in ("egl", "osmesa")


def test_camera_obs_shapes(renderer, red_box_world):
    pose = np.array(red_box_world.spawn)
    goal = red_box_world.goals[0]
    for key in ("front_rgb", "third_rgb", "topdown_rgb", "goal_rgb"):
        img = renderer.camera_obs(key, pose, goal)
        assert img.shape == (120, 160, 3), key
        assert img.dtype == np.uint8, key


def test_known_scene_center_is_red(renderer, red_box_world):
    img = renderer.camera_obs("front_rgb", np.array(red_box_world.spawn), red_box_world.goals[0])
    center = img[50:70, 70:90].astype(int).reshape(-1, 3).mean(axis=0)
    assert center[0] > 100 and center[0] > 2 * center[1] and center[0] > 2 * center[2]


def test_goal_rgb_cached(renderer, red_box_world):
    goal = red_box_world.goals[0]
    a = renderer.camera_obs("goal_rgb", np.zeros(3), goal)
    b = renderer.camera_obs("goal_rgb", np.ones(3), goal)
    assert a is b  # rendered once per goal pose


def test_fisheye_center_matches_pinhole(renderer, red_box_world):
    pose = np.array(red_box_world.spawn)
    cam_pin = CameraModel(width=160, height=120, fov_x_deg=110.0, model="pinhole")
    cam_fish = CameraModel(width=160, height=120, fov_x_deg=110.0, model="fisheye")
    from waymark_sim.core.frames import camera_pose_gl, se3_from_se2, transform

    cam_pose = camera_pose_gl(se3_from_se2(pose), transform(translation=(0.1, 0, 0.4)))
    pin = renderer.render(cam_pose, cam_pin).astype(int)
    fish = renderer.render(cam_pose, cam_fish).astype(int)
    # Identical at the image center; corners of the fisheye are dark (outside FOV).
    assert np.abs(pin[58:62, 78:82] - fish[58:62, 78:82]).mean() < 10
    assert fish[:4, :4].mean() < 20


def test_env_camera_obs():
    from waymark_sim.env import WaymarkEnv

    env = WaymarkEnv(
        recipe="supermarket",
        obs_config=ObsConfig(front_rgb=True, goal_rgb=True, third_rgb=True, topdown_rgb=True),
        render_config=RenderConfig(width=160, height=120),
    )
    try:
        obs, _ = env.reset(seed=0)
        for key in ("front_rgb", "goal_rgb", "third_rgb", "topdown_rgb"):
            assert obs[key].shape == (120, 160, 3)
            assert obs[key].dtype == np.uint8
        assert obs in env.observation_space
        obs2, *_ = env.step(np.array([0.5, 0.2], dtype=np.float32))
        assert not np.array_equal(obs["front_rgb"], obs2["front_rgb"])  # robot moved
        np.testing.assert_array_equal(obs["goal_rgb"], obs2["goal_rgb"])  # static
    finally:
        env.close()

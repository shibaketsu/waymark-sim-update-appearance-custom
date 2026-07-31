import os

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

    # "fast" is the no-shadow, no-supersample baseline, so the absolute pixel
    # assertions below stay pinned to a fixed look rather than to the rig.
    r = Renderer(red_box_world, RenderConfig(width=160, height=120, quality="fast"))
    yield r
    r.close()


@pytest.fixture(scope="module")
def hq_renderer(red_box_world):
    from waymark_sim.render.renderer import Renderer

    r = Renderer(red_box_world, RenderConfig(width=160, height=120, quality="high"))
    yield r
    r.close()


def test_probe_gl():
    from waymark_sim.render._gl import probe_gl

    assert probe_gl() in ("egl", "osmesa", "pyglet")


def test_gl_platform_matches_the_environment():
    """GL_PLATFORM must not drift from the platform pyrender will pick from os.environ."""
    from waymark_sim.render import _gl

    assert (_gl.GL_PLATFORM == "pyglet") == ("PYOPENGL_PLATFORM" not in os.environ)


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, "egl"),  # the linux-64 default
        ({"PYOPENGL_PLATFORM": "osmesa"}, "osmesa"),  # explicit, or pixi's osx-arm64 activation
        ({"WAYMARK_GL": "pyglet"}, "pyglet"),  # the opt-in
        ({"WAYMARK_GL": "pyglet", "PYOPENGL_PLATFORM": "osmesa"}, "pyglet"),  # beats the activation
        ({"WAYMARK_GL": " PyGlet "}, "pyglet"),
        ({"WAYMARK_GL": "", "PYOPENGL_PLATFORM": "osmesa"}, "osmesa"),  # empty is not an opt-in
    ],
)
def test_gl_platform_resolution(env, expected):
    from waymark_sim.render._gl import _gl_platform

    assert _gl_platform(env) == expected


def test_unknown_waymark_gl_value_is_an_error():
    """A typo must fail loudly rather than silently fall back to software rendering."""
    from waymark_sim.render._gl import _gl_platform

    with pytest.raises(ValueError, match="WAYMARK_GL"):
        _gl_platform({"WAYMARK_GL": "pyglett"})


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
    # The face pointed at the camera receives no direct light from the rig (the
    # key rakes along +y, the diffuser points straight down), so its level comes
    # from ambient alone -- around 85, not the ~150 the old flat 0.42 ambient
    # gave. Hue is what this test is actually about.
    assert center[0] > 60 and center[0] > 2 * center[1] and center[0] > 2 * center[2]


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


def _topdown_pixel(renderer, x, y):
    """World (x, y) -> (row, col) in a top-down render. Mirrors render_topdown."""
    xmin, ymin, xmax, ymax = renderer.world.bounds
    cfg = renderer.config
    xmag = (xmax - xmin) / 2 + cfg.topdown_margin
    ymag = (ymax - ymin) / 2 + cfg.topdown_margin
    aspect = cfg.width / cfg.height
    if xmag / ymag > aspect:
        ymag = xmag / aspect
    else:
        xmag = ymag * aspect
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    col = ((x - cx) / xmag + 1) / 2 * cfg.width
    row = (1 - (y - cy) / ymag) / 2 * cfg.height
    return round(row), round(col)


def _patch_mean(img, row, col, half=3):
    return float(img[row - half : row + half, col - half : col + half].mean())


def test_shadow_darkens_the_lee_side(hq_renderer):
    """The key light rakes toward +y, so the box's shadow lands north of it."""
    img = hq_renderer.render_topdown().astype(float)
    # The box spans x in [2, 4], y in [-2, 2] and is 2.5 m tall; at 60 deg
    # elevation the shadow reaches ~1.4 m past its northern face.
    shadow = _patch_mean(img, *_topdown_pixel(hq_renderer, 3.0, 2.7))
    lit = _patch_mean(img, *_topdown_pixel(hq_renderer, 3.0, -2.7))
    # The threshold is loose because two stages deliberately compress this
    # ratio: the sky-dome fill lights the shadow instead of leaving it black,
    # and the ACES curve lifts shadows on its way to rolling off highlights.
    assert shadow < 0.85 * lit, f"shadow={shadow:.1f} lit={lit:.1f}"
    assert shadow > 5.0, "shadowed ground should still be lit by fill, not black"


def _edge_transition_width(row_profile):
    """Pixels spanned by the 20-80% crossing of a step edge (contrast-invariant)."""
    lo, hi = row_profile.min(), row_profile.max()
    span = hi - lo
    inside = np.where((row_profile > lo + 0.2 * span) & (row_profile < lo + 0.8 * span))[0]
    return len(inside)


def test_supersampling_softens_silhouette_edges(renderer, hq_renderer, red_box_world):
    """quality="high" renders 3x and box-filters down, so edges stop stair-stepping.

    Only >=, not >: pyglet's Retina dpscale already resamples the fast path, so the
    two come out equal there.
    """
    assert renderer.config.effective_supersample() == 1
    assert hq_renderer.config.effective_supersample() == 3
    pose, goal = np.array(red_box_world.spawn), red_box_world.goals[0]
    # A scanline across the box's left silhouette against the background.
    fast = renderer.camera_obs("front_rgb", pose, goal)[60].mean(axis=1)
    high = hq_renderer.camera_obs("front_rgb", pose, goal)[60].mean(axis=1)
    assert _edge_transition_width(high) >= _edge_transition_width(fast)


def test_env_camera_obs():
    from waymark_sim.env import WaymarkEnv

    env = WaymarkEnv(
        recipe="supermarket",
        obs_config=ObsConfig(front_rgb=True, goal_rgb=True, third_rgb=True, topdown_rgb=True),
        render_config=RenderConfig(width=160, height=120, quality="fast"),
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

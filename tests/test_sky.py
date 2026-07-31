import numpy as np
import pytest

from waymark_sim.core.frames import transform
from waymark_sim.gen.generate import generate_world
from waymark_sim.render.config import CameraModel, quality_preset
from waymark_sim.render.lighting import lighting_rig
from waymark_sim.render.sky import composite, sky_image

CAMERA = CameraModel(width=64, height=48, fov_x_deg=90.0)


def _rig(recipe="plaza"):
    return lighting_rig(generate_world(recipe, 0), quality_preset("high"))


def _level_camera(yaw=0.0):
    """Camera at eye height looking along +x with the horizon centred."""
    from waymark_sim.core.frames import camera_pose_gl, se3_from_se2

    return camera_pose_gl(se3_from_se2((0.0, 0.0, yaw)), transform(translation=(0.0, 0.0, 1.5)))


def test_sky_deepens_toward_the_zenith():
    """A clear sky is darkest and most saturated overhead and washes out toward
    the horizon -- so the blue *channel* actually falls while saturation rises."""
    sky = sky_image(_level_camera(), CAMERA, _rig())
    top, horizon = sky[:8].mean(axis=(0, 1)), sky[20:24].mean(axis=(0, 1))
    assert top.mean() < horizon.mean()
    assert top[2] - top[0] > horizon[2] - horizon[0]


def test_below_the_horizon_is_haze_not_sky():
    """The ground quad is finite; a low camera can see past its edge."""
    rig = _rig()
    sky = sky_image(_level_camera(), CAMERA, rig)
    below = sky[-4:].mean()
    assert below < np.mean(rig.sky_horizon)


def _pose_looking_at(direction: np.ndarray) -> np.ndarray:
    """pyrender camera pose whose view axis (local -z) points along `direction`."""
    z = -np.asarray(direction, dtype=np.float64)
    z /= np.linalg.norm(z)
    x = np.cross((0.0, 0.0, 1.0), z)
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = x, np.cross(z, x), z
    return pose


def test_the_sun_appears_where_the_rig_says_it_is():
    rig = _rig()
    # Rays travel along sun_direction, so the sun itself is the other way.
    sky = sky_image(_pose_looking_at(-np.asarray(rig.sun_direction)), CAMERA, rig)
    luma = sky.mean(axis=2)
    row, col = np.unravel_index(int(luma.argmax()), luma.shape)
    # The disc is a couple of pixels across at this resolution, so allow the
    # brightest pixel to sit either side of the exact centre.
    assert abs(row - CAMERA.height // 2) <= 2 and abs(col - CAMERA.width // 2) <= 2
    # Not exactly SUN_CORE: at this resolution the nearest pixel centre is about
    # a degree off axis, part way down the disc's falloff.
    assert luma.max() > 0.9, "the sun core should be near white"
    assert luma.max() > sky[:2, :2].mean() + 0.1


def test_composite_replaces_only_the_background():
    sky = np.full((4, 4, 3), 0.5)  # mid grey, so a leak either way is obvious
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)  # cleared to transparent black
    rgba[0, 0] = (10, 200, 30, 255)  # one fully opaque geometry pixel
    depth = np.zeros((4, 4))
    depth[0, 0] = 3.2
    out = composite(rgba, sky, depth)
    np.testing.assert_allclose(out[0, 0], (10, 200, 30), atol=1)
    np.testing.assert_allclose(out[1, 1], (128, 128, 128), atol=1)


def test_composite_is_exact_at_a_half_covered_edge():
    """MSAA leaves fractional alpha on silhouettes; `over` has to recover that
    coverage exactly, with no halo of the clear colour left at the edge."""
    sky = np.zeros((1, 1, 3))
    geometry = np.array([1.0, 0.0, 0.0])
    alpha = 0.5
    rgba = np.zeros((1, 1, 4), dtype=np.uint8)
    rgba[0, 0, :3] = np.round(alpha * geometry * 255)  # a*geometry + (1-a)*black
    rgba[0, 0, 3] = round(alpha * 255)
    out = composite(rgba, sky, np.full((1, 1), 3.2))[0, 0] / 255.0
    np.testing.assert_allclose(out, alpha * geometry + (1 - alpha) * sky[0, 0], atol=0.01)


def test_composite_falls_back_to_depth_without_an_alpha_channel():
    """pyrender reads the default framebuffer as GL_RGB on the platforms whose
    framebuffers it will not use, so `depth == 0` has to mark the same pixels the
    alpha channel would have."""
    sky = np.full((2, 2, 3), 0.5)
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[0, 0] = (10, 200, 30)
    depth = np.zeros((2, 2))
    depth[0, 0] = 3.2  # the only pixel with geometry in front of the camera
    out = composite(rgb, sky, depth)
    np.testing.assert_allclose(out[0, 0], (10, 200, 30), atol=1)
    np.testing.assert_allclose(out[1, 1], (128, 128, 128), atol=1)


@pytest.mark.parametrize("recipe", ["supermarket", "mall"])
def test_indoor_recipes_get_no_sky(recipe):
    """Indoors the ceiling covers what the sky would fill, and an alpha-zero
    background would punch holes wherever geometry does not."""
    from waymark_sim.render.renderer import Renderer

    renderer = Renderer.__new__(Renderer)
    renderer.preset = quality_preset("high")
    renderer.rig = _rig(recipe)
    assert not renderer._draws_sky

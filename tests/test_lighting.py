import numpy as np
import pytest

from waymark_sim.gen.generate import generate_world
from waymark_sim.render.config import quality_preset
from waymark_sim.render.lighting import (
    ceiling_height,
    light_direction,
    lighting_rig,
    sun_rpy,
)

RECIPES = ("supermarket", "mall", "plaza")


def _rig(recipe, quality="high", seed=0):
    return lighting_rig(generate_world(recipe, seed), quality_preset(quality))


@pytest.mark.parametrize("recipe", RECIPES)
def test_rig_is_deterministic(recipe):
    assert _rig(recipe) == _rig(recipe)


@pytest.mark.parametrize(
    ("elevation", "azimuth", "expected"),
    [
        (90.0, 0.0, (0.0, 0.0, -1.0)),  # straight down
        (-90.0, 0.0, (0.0, 0.0, 1.0)),  # straight up (bounce)
        (0.0, 90.0, (0.0, 1.0, 0.0)),  # horizontal, travelling +y
        (0.0, 0.0, (1.0, 0.0, 0.0)),  # horizontal, travelling +x
    ],
)
def test_sun_rpy_travel_direction(elevation, azimuth, expected):
    d = light_direction(sun_rpy(elevation, azimuth))
    np.testing.assert_allclose(d, expected, atol=1e-9)


@pytest.mark.parametrize("recipe", RECIPES)
def test_rig_stays_inside_the_pyrender_light_budget(recipe):
    """pyrender caps point lights at 4 and picks the nearest N per mesh node."""
    lights = _rig(recipe).lights
    assert sum(light.kind == "directional" for light in lights) <= 4
    assert sum(light.kind == "point" for light in lights) <= 4


@pytest.mark.parametrize("recipe", RECIPES)
def test_point_lights_never_cast_shadows(recipe):
    """PointLight._get_shadow_camera raises NotImplementedError in pyrender."""
    assert not any(light.cast_shadow for light in _rig(recipe).lights if light.kind == "point")


@pytest.mark.parametrize("recipe", RECIPES)
def test_every_directional_light_casts_at_high_quality(recipe):
    """SHADOWS_DIRECTIONAL is a render flag, not per-light, so the rig's
    cast_shadow just records what pyrender will do to all of them."""
    directional = [light for light in _rig(recipe).lights if light.kind == "directional"]
    assert directional and all(light.cast_shadow for light in directional)


@pytest.mark.parametrize("recipe", RECIPES)
def test_fast_quality_casts_no_shadows_and_lights_no_fixtures(recipe):
    rig = _rig(recipe, quality="fast")
    assert not any(light.cast_shadow for light in rig.lights)
    assert rig.fixtures == ()


@pytest.mark.parametrize("recipe", RECIPES)
def test_no_upward_directional_light(recipe):
    """An up-facing bounce light would be occluded by the ground plane it
    bounces off, because pyrender shadows every directional light at once.
    The bounce lives in `ambient` instead."""
    for light in _rig(recipe).lights:
        if light.kind == "directional":
            assert light_direction(light.rpy)[2] < 0.0


@pytest.mark.parametrize("recipe", ("supermarket", "mall"))
def test_indoor_fixtures_sit_inside_the_room_below_the_ceiling(recipe):
    world = generate_world(recipe, 0)
    rig = lighting_rig(world, quality_preset("high"))
    xmin, ymin, xmax, ymax = world.bounds
    assert rig.fixtures
    for x, y, z in rig.fixtures:
        assert xmin < x < xmax and ymin < y < ymax
        assert 0.0 < z < ceiling_height(world)


def test_plaza_is_outdoor_and_foggy_supermarket_is_not():
    assert _rig("plaza").outdoor and _rig("plaza").fog is not None
    assert not _rig("supermarket").outdoor and _rig("supermarket").fog is None


@pytest.mark.parametrize("recipe", RECIPES)
def test_viser_directional_position_reproduces_the_pyrender_direction(recipe):
    """viser aims a directional light from its node position toward the origin."""
    for light in _rig(recipe).lights:
        if light.kind != "directional":
            continue
        pos = np.array(light.viser_position())
        np.testing.assert_allclose(
            -pos / np.linalg.norm(pos), light_direction(light.rpy), atol=1e-9
        )

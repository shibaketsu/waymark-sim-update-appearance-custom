import numpy as np

from waymark_sim.gen.generate import generate_world
from waymark_sim.maps.floorplan import (
    FloorMapRenderer,
    pixel_to_world,
    semantic_channels,
    world_to_pixel,
)


def _render(seed=0, **kwargs):
    world = generate_world("supermarket", seed)
    return world, FloorMapRenderer(world, resolution=0.05, **kwargs).render()


def test_shapes_and_meta():
    _, result = _render()
    assert result.rgb.shape == (400, 600, 3)
    assert result.rgb.dtype == np.uint8
    assert result.semantic.shape == (len(semantic_channels()), 400, 600)
    assert result.semantic.dtype == np.uint8
    assert result.meta["height_px"] == 400
    assert result.meta["width_px"] == 600
    assert result.meta["resolution"] == 0.05
    assert result.meta["channels"] == semantic_channels()


def test_semantic_consistency():
    world, result = _render()
    ch = {name: i for i, name in enumerate(result.meta["channels"])}
    occupied = result.semantic[ch["occupied"]]
    navigable = result.semantic[ch["navigable"]]
    # Occupied and navigable are (nearly) complementary inside the map.
    assert not np.logical_and(occupied == 255, navigable == 255).any()
    # Spawn cell is navigable; a shelf cell is occupied and tagged shelf.
    r, c = world_to_pixel(result.meta, np.asarray(world.spawn[:2])).astype(int)
    assert navigable[r, c] == 255
    shelf = next(e for e in world.entities if e.category == "shelf")
    r, c = world_to_pixel(result.meta, np.asarray(shelf.pose[:2])).astype(int)
    assert occupied[r, c] == 255
    assert result.semantic[ch["shelf"], r, c] == 255
    # The invisible door barrier is occupied but has no category channel.
    barrier = next(e for e in world.entities if e.category == "barrier")
    r, c = world_to_pixel(result.meta, np.asarray(barrier.pose[:2])).astype(int)
    assert occupied[r, c] == 255
    assert result.semantic[ch["barrier"], r, c] == 0


def test_floorplan_invisible_not_drawn():
    """The magenta door barrier must not appear in the human RGB map."""
    _, result = _render()
    rgb = result.rgb.astype(int)
    magenta = (rgb[:, :, 0] > 200) & (rgb[:, :, 1] < 60) & (rgb[:, :, 2] > 200)
    assert not magenta.any()


def test_pixel_roundtrip():
    _, result = _render()
    pts = np.random.default_rng(1).uniform([0.5, 0.5], [29.5, 19.5], size=(100, 2))
    back = pixel_to_world(result.meta, world_to_pixel(result.meta, pts))
    assert np.abs(back - pts).max() < 1e-9


def test_png_determinism(tmp_path):
    world = generate_world("supermarket", 4)
    a = FloorMapRenderer(world, 0.05).save(tmp_path / "a")
    b = FloorMapRenderer(world, 0.05).save(tmp_path / "b")
    assert a["png"].read_bytes() == b["png"].read_bytes()
    assert a["svg"].read_bytes() == b["svg"].read_bytes()


def test_rgb_render_determinism():
    _, r0 = _render(seed=2)
    _, r1 = _render(seed=2)
    np.testing.assert_array_equal(r0.rgb, r1.rgb)
    np.testing.assert_array_equal(r0.semantic, r1.semantic)

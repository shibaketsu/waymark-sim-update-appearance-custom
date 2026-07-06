"""Procedural texture synthesis: determinism, color fidelity, mesh wiring."""

import numpy as np
import pytest

from waymark_sim.render.textures import (
    TEXTURE_KINDS,
    floor_texture,
    texture_image,
    texture_seed,
)

RED = (0.82, 0.12, 0.12)


def test_texture_seed_stable_and_distinct():
    assert texture_seed("vending_0", "panel") == texture_seed("vending_0", "panel")
    assert texture_seed("vending_0", "panel") != texture_seed("vending_1", "panel")
    assert texture_seed("vending_0", "panel") != texture_seed("vending_0", "metal")


@pytest.mark.parametrize("kind", TEXTURE_KINDS)
def test_texture_image_deterministic(kind):
    a = np.asarray(texture_image(kind, RED, seed=42, px=64))
    texture_image.cache_clear()  # force regeneration, not a cache hit
    b = np.asarray(texture_image(kind, RED, seed=42, px=64))
    np.testing.assert_array_equal(a, b)
    assert a.shape == (64, 64, 3) and a.dtype == np.uint8


def test_texture_base_color_dominates():
    img = np.asarray(texture_image("panel", RED, seed=0, px=64)).reshape(-1, 3)
    mean = img.mean(axis=0)
    assert mean[0] > mean[1] and mean[0] > mean[2]


def test_unknown_kind_raises():
    with pytest.raises(KeyError):
        texture_image("granite", RED, seed=0)


def test_floor_texture_per_recipe():
    assert floor_texture("supermarket", outdoor=False) is not None
    assert floor_texture("plaza", outdoor=True) is not None
    assert floor_texture("custom_recipe", outdoor=False) is None  # checker fallback


def test_entity_mesh_texture_path():
    import trimesh

    from waymark_sim.gen.common import box_entity
    from waymark_sim.render.mesh import entity_mesh

    box = box_entity(
        "vend",
        "vending_machine",
        (2.0, 1.0, 0.7),
        0.65,
        0.9,
        1.83,
        color_rgb=RED,
        texture="panel",
    )
    mesh = entity_mesh(box)
    assert isinstance(mesh.visual, trimesh.visual.TextureVisuals)
    assert mesh.visual.uv.shape == (len(mesh.vertices), 2)
    assert np.isfinite(mesh.visual.uv).all()
    # Flat-color path is untouched when texture is unset.
    plain = entity_mesh(box_entity("b", "box", (0, 0, 0), 1, 1, 1, color_rgb=RED))
    assert isinstance(plain.visual, trimesh.visual.ColorVisuals)


def test_world_entities_carry_textures():
    from waymark_sim.gen.generate import generate_world

    world = generate_world("supermarket", seed=0)
    textured = {e.category for e in world.entities if e.texture}
    assert {"wall", "shelf", "vending_machine"} <= textured
    # Barriers stay untextured (invisible collision-only entities).
    assert all(e.texture is None for e in world.entities if e.category == "barrier")


@pytest.mark.render
def test_textured_render_has_more_detail():
    """A textured world renders with visibly more local variance than flat colors."""
    from dataclasses import replace

    from waymark_sim.gen.generate import generate_world
    from waymark_sim.render.config import RenderConfig
    from waymark_sim.render.renderer import Renderer

    world = generate_world("supermarket", seed=0)
    r = Renderer(world, RenderConfig(width=160, height=120))
    pose = np.array(world.spawn)
    textured = r.camera_obs("front_rgb", pose, world.goals[0]).astype(float)

    flat_entities = [replace(e, texture=None) for e in world.entities]
    r.set_world(replace(world, entities=flat_entities))
    flat = r.camera_obs("front_rgb", pose, world.goals[0]).astype(float)

    def local_var(img):
        return np.abs(np.diff(img.mean(axis=2), axis=1)).mean()

    assert local_var(textured) > local_var(flat)
    r.close()

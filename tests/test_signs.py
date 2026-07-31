"""Sign boards: label resolution, bitmap determinism, purpose isolation."""

import numpy as np
import pytest

from waymark_sim.core.types import Entity
from waymark_sim.gen.generate import generate_world
from waymark_sim.maps.occupancy import OccupancyGrid
from waymark_sim.render import text as text_mod
from waymark_sim.render.mesh import world_meshes
from waymark_sim.render.signs import entity_signs, sign_image, sign_label
from waymark_sim.viz.viser_app import partition_world_meshes

PLATE = (0.36, 0.29, 0.32)


def _entity(category, semantics=None, names=None, footprint_wd=(2.0, 4.0), height=4.0):
    w, d = footprint_wd
    return Entity(
        id=f"{category}_t",
        category=category,
        pose=(3.0, 5.0, 0.7),
        footprint=((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)),
        height=height,
        names=names or {},
        color_rgb=(0.8, 0.65, 0.72),
        semantics=semantics or {},
    )


# -- label resolution --------------------------------------------------------


def test_sign_label_per_category():
    assert sign_label(_entity("store", names={"en": "clothing store"})) == "CLOTHING STORE"
    assert sign_label(_entity("building", names={"en": "hotel"})) is None  # no genre
    assert sign_label(_entity("building", {"genre": "hotel"}, {"en": "hotel"})) == "HOTEL"
    assert sign_label(_entity("kiosk", {"color": "red"}, {"en": "kiosk"})) is None
    assert sign_label(_entity("kiosk", {"genre": "coffee"}, {"en": "coffee stand"})) == (
        "COFFEE STAND"
    )
    assert sign_label(_entity("shelf", {"department": "produce"})) == "PRODUCE"
    assert sign_label(_entity("fridge_case", {"content": "frozen"})) == "FROZEN"
    assert sign_label(_entity("wall")) is None


def test_entity_signs_empty_for_unsigned_entities():
    assert entity_signs(_entity("wall")) == []
    assert entity_signs(_entity("building", names={"en": "building"})) == []


# -- bitmap ------------------------------------------------------------------


def test_sign_image_deterministic_and_text_sensitive():
    a = np.asarray(sign_image("BAKERY", PLATE))
    sign_image.cache_clear()
    b = np.asarray(sign_image("BAKERY", PLATE))
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.uint8 and a.shape[2] == 3
    c = np.asarray(sign_image("CINEMA", PLATE))
    assert (a != c).any()


def test_sign_image_aspect_clamped():
    assert sign_image("A", PLATE, aspect=99).width == 10 * sign_image("A", PLATE, aspect=99).height
    assert sign_image("A", PLATE, aspect=0).width == sign_image("A", PLATE, aspect=0).height


def test_font_fallback_never_raises(monkeypatch):
    monkeypatch.setattr(text_mod, "_font_candidates", lambda: [])
    text_mod.load_font.cache_clear()
    try:
        font = text_mod.load_font(20)
        assert font is not None
        sign_image.cache_clear()
        assert np.asarray(sign_image("FALLBACK", PLATE)).size > 0
    finally:
        text_mod.load_font.cache_clear()
        sign_image.cache_clear()


# -- geometry ----------------------------------------------------------------


def test_sign_geometry_deterministic():
    e = _entity("store", names={"en": "clothing store"})
    a, b = entity_signs(e), entity_signs(e)
    assert len(a) == len(b) == 2
    for ma, mb in zip(a, b, strict=True):
        np.testing.assert_array_equal(ma.vertices, mb.vertices)
        assert ma.metadata.get("sign") is True


def test_sign_quads_hug_the_footprint():
    world = generate_world("supermarket", seed=0)
    for e in world.entities:
        boards = entity_signs(e)
        if not boards:
            continue
        xs = np.array([p[0] for p in e.local_polygon("visual")])
        ys = np.array([p[1] for p in e.local_polygon("visual")])
        # world-frame AABB of the footprint, padded by the allowed overhang
        corners = np.stack([xs, ys], axis=1)
        c, s = np.cos(e.pose[2]), np.sin(e.pose[2])
        rot = np.array([[c, -s], [s, c]])
        wc = corners @ rot.T + np.array(e.pose[:2])
        lo, hi = wc.min(axis=0) - 0.05, wc.max(axis=0) + 0.05
        for board in boards:
            v = board.vertices[:, :2]
            assert (v >= lo - 1e-6).all() and (v <= hi + 1e-6).all(), e.id


# -- purpose isolation (footprints stay the single source of truth) ----------


@pytest.mark.parametrize("recipe", ["supermarket", "mall", "plaza"])
def test_signs_only_in_visual_purpose(recipe):
    world = generate_world(recipe, seed=0)
    visual = [m for group in world_meshes(world, "visual").values() for m in group]
    assert any(m.metadata.get("sign") for m in visual)
    for purpose in ("collision", "lidar", "semantic"):
        meshes = [m for group in world_meshes(world, purpose).values() for m in group]
        assert not any(m.metadata.get("sign") for m in meshes)


def test_occupancy_grid_unaffected_by_sign_meshes():
    world = generate_world("supermarket", seed=1)
    before = OccupancyGrid.from_world(world)
    world_meshes(world, "visual")
    after = OccupancyGrid.from_world(world)
    np.testing.assert_array_equal(before.data, after.data)


# -- viser routing -----------------------------------------------------------


def test_partition_keeps_sign_materials_out_of_concatenate():
    world = generate_world("mall", seed=0)
    meshes = [m for group in world_meshes(world, "visual").values() for m in group]
    prisms, keep = partition_world_meshes(meshes)
    assert not any(m.metadata.get("sign") for m in prisms)
    assert any(m.metadata.get("sign") for m in keep)
    assert len(prisms) + len(keep) == len(meshes)


@pytest.mark.parametrize("recipe", ["supermarket", "mall", "plaza"])
def test_partition_never_concatenates_a_tiled_texture(recipe):
    """trimesh.util.concatenate folds UVs back into [0, 1] with a modulus, so a
    textured mesh reaching the concatenate bucket loses its tiling in the
    browser. Nothing textured may end up there."""
    import trimesh

    world = generate_world(recipe, seed=0)
    meshes = [m for group in world_meshes(world, "visual").values() for m in group]
    prisms, _ = partition_world_meshes(meshes)
    assert not any(isinstance(m.visual, trimesh.visual.TextureVisuals) for m in prisms)


def test_store_sign_plates_carry_the_genre_brand_colour_and_stay_legible():
    """A store's own colour is its cladding -- low-chroma stone or plaster by
    design -- so plates derived from it would be sixteen identical greys. The
    brand hue belongs on the sign band, and the text has to survive it."""
    from waymark_sim.gen.recipes.palettes import STORE_PALETTE
    from waymark_sim.render.signs import _plate_rgb
    from waymark_sim.render.text import contrast_fill

    plates = set()
    for genre, (fascia, cladding) in STORE_PALETTE.items():
        entity = _entity("store", semantics={"genre": genre}, names={"en": genre})
        entity = entity.__class__(**{**entity.__dict__, "color_rgb": cladding})
        plate = _plate_rgb(entity)
        assert plate == fascia, genre
        plates.add(plate)
        # contrast_fill flips at luminance 0.55; assert it actually separates.
        fill = contrast_fill(plate)
        luma = 0.299 * plate[0] + 0.587 * plate[1] + 0.114 * plate[2]
        assert abs(luma - fill[0] / 255.0) > 0.25, f"{genre}: text/plate too close"
    assert len(plates) == len(STORE_PALETTE), "genres must be distinguishable by plate"


def test_store_cladding_is_low_chroma():
    """The pastel spread was the strongest toy cue in the mall render, so the
    thing to pin for stores is saturation. The pastels this replaced ran
    0.19-0.47 (toys 0.47, games 0.26, pharmacy 0.23)."""
    from waymark_sim.gen.recipes.palettes import STORE_PALETTE

    for genre, (_, cladding) in STORE_PALETTE.items():
        saturation = (max(cladding) - min(cladding)) / max(max(cladding), 1e-6)
        assert saturation <= 0.22, f"store/{genre} saturation {saturation:.2f}"


def test_building_cladding_actually_varies():
    """The plaza's defect was the opposite one: `shade * (1, 0.97, 0.9)` was
    already low-chroma (0.10) but gave fifteen near-identical beige boxes.
    Masonry is legitimately coloured, so what matters here is spread."""
    from waymark_sim.gen.recipes.palettes import BUILDING_PALETTE

    values = [0.299 * r + 0.587 * g + 0.114 * b for r, g, b in BUILDING_PALETTE.values()]
    assert max(values) - min(values) > 0.30, "buildings still read as one material"
    hues = {round((max(c) - min(c)) / max(max(c), 1e-6), 1) for c in BUILDING_PALETTE.values()}
    assert len(hues) >= 3, "buildings need more than one cladding family"

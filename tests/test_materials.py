"""Photo-texture manifest and material assembly.

These never need the downloaded images: every assertion is about the manifest,
the fallback path, or a synthesized map set.
"""

import numpy as np
import pytest
import trimesh
from PIL import Image

from waymark_sim.gen.catalog import default_catalog
from waymark_sim.gen.texture_assets import (
    MAP_ROLES,
    MapRef,
    TextureSpec,
    choose_texture,
    load_manifest,
    texture_manifest,
)
from waymark_sim.render.materials import (
    DEFAULT_FINISH,
    FINISH_BY_CATEGORY,
    finish,
    is_tinted,
    photo_material,
    procedural_material,
)

TINTED_CATEGORIES = {"vending_machine", "promo_bin", "kiosk", "flower_bed"}


def test_shipped_manifest_is_valid():
    manifest = load_manifest()
    assert manifest, "the shipped manifest should declare at least one slot"
    for slot, variants in manifest.items():
        assert variants, f"{slot} has no variants"
        for spec in variants:
            assert "color" in spec.maps
            assert set(spec.maps) <= set(MAP_ROLES)
            assert spec.license == "CC0-1.0"
            for ref in spec.maps.values():
                assert ref.sha256 and len(ref.sha256) == 64, f"{spec.ref}/{ref.role} unpinned"


def test_manifest_files_are_unique():
    files = [ref.file for v in texture_manifest().values() for s in v for ref in s.maps.values()]
    assert len(set(files)) == len(files)


@pytest.mark.parametrize("slot", ["floor/supermarket", "wall", "pillar", "path"])
def test_choose_texture_is_deterministic_and_spreads(slot):
    assert choose_texture(slot, "wall_n", 0) is choose_texture(slot, "wall_n", 0)
    picked = {choose_texture(slot, f"e_{i}", 0).key for i in range(30)}
    assert len(picked) == len(texture_manifest()[slot])


def test_variant_tile_m_overrides_the_slot_default(tmp_path):
    """Physical scale belongs to the photographed material, not the slot: a
    polished slab and a 200 mm tile both belong on a mall floor."""
    path = tmp_path / "manifest.yaml"
    path.write_text(
        "schema_version: 3\nslots:\n  wall:\n    tile_m: 2.5\n    variants:\n"
        "      - key: inherits\n        maps: {color: {file: a.jpg}}\n"
        "      - key: overrides\n        tile_m: 0.6\n        maps: {color: {file: b.jpg}}\n"
    )
    inherits, overrides = load_manifest(path)["wall"]
    assert inherits.tile_m == 2.5
    assert overrides.tile_m == 0.6


def test_unknown_slot_is_rejected(tmp_path):
    bad = tmp_path / "manifest.yaml"
    bad.write_text("schema_version: 2\nslots:\n  not_a_category:\n    variants: []\n")
    with pytest.raises(ValueError, match=r"not in landmarks\.yaml"):
        load_manifest(bad)


def test_variant_without_a_colour_map_is_rejected(tmp_path):
    bad = tmp_path / "manifest.yaml"
    bad.write_text(
        "schema_version: 2\nslots:\n  wall:\n    variants:\n"
        "      - key: k\n        maps:\n          normal: {file: a.jpg}\n"
    )
    with pytest.raises(ValueError, match="colour map"):
        load_manifest(bad)


def test_every_catalog_category_has_a_finish():
    """A missing entry silently falls back to matte dielectric, which is wrong
    for anything metal."""
    missing = set(default_catalog().categories) - set(FINISH_BY_CATEGORY)
    assert not missing, f"no SurfaceFinish for {sorted(missing)}"
    assert finish("nonexistent") is DEFAULT_FINISH


def test_metal_categories_are_actually_metallic():
    for category in ("checkout", "atm", "cart_area"):
        assert finish(category).metallic > 0.5
    for category in ("wall", "pillar", "bench"):
        assert finish(category).metallic == 0.0


def test_tint_applies_exactly_to_the_categories_named_in_instructions():
    tinted = {c for c in default_catalog().categories if is_tinted(c)}
    assert tinted == TINTED_CATEGORIES


def _fake_spec(**kw) -> TextureSpec:
    return TextureSpec(
        key="k",
        slot="wall",
        source_url="",
        license="CC0-1.0",
        maps={"color": MapRef(role="color", file="missing.jpg")},
        **kw,
    )


def test_no_material_ever_carries_a_metallic_roughness_texture():
    """pyrender reads mr.r as roughness and mr.g as metallic; the glTF spec and
    three.js read green and blue. No single packing satisfies both."""
    img = Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8))
    for category in default_catalog().categories:
        assert procedural_material(img, category).metallicRoughnessTexture is None
        assert (
            photo_material(_fake_spec(), category, (1.0, 0.0, 0.0)).metallicRoughnessTexture is None
        )


def test_photo_material_tints_only_identity_bearing_categories():
    # trimesh stores baseColorFactor as uint8 RGBA, not the float we hand it.
    red = (1.0, 0.2, 0.2)
    tinted = photo_material(_fake_spec(), "vending_machine", red).baseColorFactor
    np.testing.assert_allclose(tinted[:3], (255, 51, 51), atol=1)
    plain = photo_material(_fake_spec(), "wall", red).baseColorFactor
    np.testing.assert_allclose(plain[:3], (255, 255, 255), atol=1)


def test_fast_downsamples_photo_maps_and_drops_relief(tmp_path):
    """`fast` exists to be cheap. The shipped floors are 2K, so without this the
    training path would upload full-resolution colour, normal and AO maps."""
    src = tmp_path / "big.jpg"
    Image.fromarray(np.full((1024, 1024, 3), 128, dtype=np.uint8)).save(src)
    spec = TextureSpec(
        key="k",
        slot="wall",
        source_url="",
        license="CC0-1.0",
        maps={role: MapRef(role=role, file=str(src)) for role in ("color", "normal", "ao")},
    )
    # MapRef.path is TEXTURES_DIR / file; an absolute `file` resolves to itself.
    high = photo_material(spec, "wall", None)
    assert high.baseColorTexture.size == (1024, 1024)
    assert high.normalTexture is not None and high.occlusionTexture is not None

    fast = photo_material(spec, "wall", None, max_px=512, pbr_maps=False)
    assert max(fast.baseColorTexture.size) == 512
    assert fast.normalTexture is None and fast.occlusionTexture is None


@pytest.mark.parametrize("recipe", ["supermarket", "mall", "plaza"])
def test_no_mesh_in_any_recipe_carries_a_metallic_roughness_texture(recipe):
    """Stronger than the per-category check: walks every material that actually
    reaches the renderer, including the ground, architecture and sign boards."""
    from waymark_sim.gen.generate import generate_world
    from waymark_sim.render.mesh import ground_mesh, world_meshes

    meshes = [ground_mesh(generate_world(recipe, 0))]
    meshes += [m for group in world_meshes(generate_world(recipe, 0)).values() for m in group]
    for mesh in meshes:
        material = getattr(mesh.visual, "material", None)
        assert getattr(material, "metallicRoughnessTexture", None) is None


@pytest.mark.parametrize("recipe", ["supermarket", "mall", "plaza"])
def test_every_slot_falls_back_when_nothing_is_downloaded(recipe, tmp_path, monkeypatch):
    """A fresh clone has no images and no network. Every surface must still
    build a material from its procedural generator."""
    from waymark_sim.gen import texture_assets
    from waymark_sim.gen.generate import generate_world
    from waymark_sim.render.mesh import ground_mesh, world_meshes

    monkeypatch.setattr(texture_assets, "TEXTURES_DIR", tmp_path)
    world = generate_world(recipe, 0)
    groups = world_meshes(world)
    assert ground_mesh(world).visual.material is not None
    for key, group in groups.items():
        for mesh in group:
            material = getattr(mesh.visual, "material", None)
            assert material is not None or mesh.visual.face_colors is not None, key


def test_pbr_maps_survive_a_glb_round_trip(tmp_path):
    """The viser mirror ships materials through a GLB blob; normal and occlusion
    maps are only worth authoring if they arrive intact."""
    img = Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8))
    mesh = trimesh.creation.box(extents=[1, 1, 1])
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=img, normalTexture=img, occlusionTexture=img
        ),
    )
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="m", geom_name="m")
    reloaded = trimesh.load(
        trimesh.util.wrap_as_stream(scene.export(file_type="glb")), file_type="glb"
    )
    material = next(iter(reloaded.geometry.values())).visual.material
    assert material.baseColorTexture is not None
    assert material.normalTexture is not None
    assert material.occlusionTexture is not None

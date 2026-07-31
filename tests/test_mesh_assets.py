"""Mesh-asset manifest, deterministic variant choice, and GLB fit transform.

The GLB fixtures are synthesized with trimesh at test time, so no downloaded
assets are required.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh
from PIL import Image

from waymark_sim.core.serialization import world_from_yaml, world_to_yaml
from waymark_sim.gen import mesh_assets
from waymark_sim.gen.common import box_entity
from waymark_sim.render import assets
from waymark_sim.render.mesh import entity_mesh, world_meshes

MANIFEST_TEMPLATE = """
schema_version: 1
categories:
  shelf:
    - key: box_a
      file: shelf/box_a.glb
      source: {{url: "https://example.com/a.zip", license: CC0-1.0}}
      up_axis: "{up_axis}"
      yaw_offset: {yaw_offset}
      scale_mode: {scale_mode}
      single_instance: {single_instance}
    - key: box_b
      file: shelf/box_b.glb
      source: {{url: "https://example.com/b.zip", license: CC0-1.0}}
      up_axis: "+z"
"""


def _textured_box(extents, translate=(0, 0, 0), color=(255, 0, 0)) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=extents)
    box.apply_translation(translate)
    box.unmerge_vertices()
    img = Image.new("RGB", (8, 8), color)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=img)
    uv = np.zeros((len(box.vertices), 2))
    box.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return box


def _textured_boxes(boxes, color=(255, 0, 0)) -> trimesh.Trimesh:
    """One textured submesh holding several disconnected boxes (one material).

    Poly Haven groups a showcase scene's copies by material, so the crop has to
    mask faces *within* a submesh, not just drop whole submeshes.
    """
    parts = []
    for extents, translate in boxes:
        part = trimesh.creation.box(extents=extents)
        part.apply_translation(translate)
        parts.append(part)
    mesh = trimesh.util.concatenate(parts)
    mesh.unmerge_vertices()
    img = Image.new("RGB", (8, 8), color)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=img)
    uv = np.zeros((len(mesh.vertices), 2))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return mesh


def _install_manifest(tmp_path, monkeypatch, **fmt):
    fmt.setdefault("up_axis", "+z")
    fmt.setdefault("yaw_offset", 0.0)
    fmt.setdefault("scale_mode", "stretch")
    fmt.setdefault("single_instance", "false")
    (tmp_path / "manifest.yaml").write_text(MANIFEST_TEMPLATE.format(**fmt))
    monkeypatch.setattr(mesh_assets, "MESHES_DIR", tmp_path)
    monkeypatch.setattr(mesh_assets, "MANIFEST_PATH", tmp_path / "manifest.yaml")
    mesh_assets.asset_manifest.cache_clear()
    assets._canonical_submeshes.cache_clear()


def _write_parts_fixture(tmp_path, monkeypatch, parts, *, single_instance=True, **fmt):
    """A GLB from explicit ((sx, sy, sz), (x, y, z)) boxes, all in one submesh."""
    (tmp_path / "shelf").mkdir(exist_ok=True)
    scene = trimesh.Scene()
    scene.add_geometry(_textured_boxes(parts))
    (tmp_path / "shelf" / "box_a.glb").write_bytes(scene.export(file_type="glb"))
    _install_manifest(
        tmp_path, monkeypatch, single_instance=str(bool(single_instance)).lower(), **fmt
    )


def _write_scene_fixture(
    tmp_path, monkeypatch, *, sizes=(1.0, 1.0, 1.0), gap=0.5, single_instance=True, **fmt
):
    """A showcase scene: several copies of one box laid out along x.

    Each copy is a red half and a blue half meeting at its centre (so its two
    components' xy boxes touch and cluster together); the halves of every copy
    share a submesh, so cropping must mask faces inside one mesh.
    """
    (tmp_path / "shelf").mkdir(exist_ok=True)
    reds, blues, cursor = [], [], 0.0
    for size in sizes:
        centre = cursor + size / 2
        reds.append(((size / 2, size, size), (centre - size / 4, 0, 0)))
        blues.append(((size / 2, size, size), (centre + size / 4, 0, 0)))
        cursor += size + gap
    scene = trimesh.Scene()
    scene.add_geometry(_textured_boxes(reds, color=(255, 0, 0)))
    scene.add_geometry(_textured_boxes(blues, color=(0, 0, 255)))
    (tmp_path / "shelf" / "box_a.glb").write_bytes(scene.export(file_type="glb"))
    _install_manifest(
        tmp_path, monkeypatch, single_instance=str(bool(single_instance)).lower(), **fmt
    )


def _write_fixture(
    tmp_path,
    monkeypatch,
    up_axis="+z",
    yaw_offset=0.0,
    scale_mode="stretch",
    extents=(1, 1, 1),
    single_instance=False,
):
    """Point MESHES_DIR/MANIFEST_PATH at tmp_path with a 2-submesh GLB asset."""
    (tmp_path / "shelf").mkdir(exist_ok=True)
    scene = trimesh.Scene()
    # Two textured submeshes, one on a translated node: combined AABB has the
    # requested extents; exercises scene.dump() transform baking.
    ex = np.asarray(extents, dtype=float)
    half = _textured_box(ex * [0.5, 1, 1], color=(255, 0, 0))
    other = _textured_box(ex * [0.5, 1, 1], color=(0, 0, 255))
    scene.add_geometry(
        half, transform=trimesh.transformations.translation_matrix([-ex[0] / 4, 0, 0])
    )
    scene.add_geometry(
        other, transform=trimesh.transformations.translation_matrix([ex[0] / 4, 0, 0])
    )
    (tmp_path / "shelf" / "box_a.glb").write_bytes(scene.export(file_type="glb"))
    _install_manifest(
        tmp_path,
        monkeypatch,
        up_axis=up_axis,
        yaw_offset=yaw_offset,
        scale_mode=scale_mode,
        single_instance=str(bool(single_instance)).lower(),
    )


@pytest.fixture(autouse=True)
def _clear_caches():
    yield
    mesh_assets.asset_manifest.cache_clear()
    assets._canonical_submeshes.cache_clear()


def _shelf_entity(**kwargs):
    defaults = dict(
        pose=(3.0, -2.0, 0.0), width=2.0, depth=1.0, height=3.0, mesh_asset="shelf/box_a"
    )
    defaults.update(kwargs)
    return box_entity("shelf_0", "shelf", **defaults)


# -- manifest ---------------------------------------------------------------


def test_manifest_parses(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch)
    manifest = mesh_assets.asset_manifest()
    assert set(manifest) == {"shelf"}
    a, b = manifest["shelf"]
    assert a.ref == "shelf/box_a" and a.path.exists()
    assert b.ref == "shelf/box_b" and not b.path.exists()
    assert (a.single_instance, b.single_instance) == (False, False)
    assert mesh_assets.asset_spec("shelf/box_a") is a
    assert mesh_assets.asset_spec("shelf/nope") is None
    assert mesh_assets.asset_spec("nope/box_a") is None


def test_manifest_round_trips_single_instance(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch, single_instance=True)
    a, b = mesh_assets.asset_manifest()["shelf"]
    assert a.single_instance is True
    assert b.single_instance is False, "the flag defaults off"


def test_manifest_rejects_unknown_category(tmp_path, monkeypatch):
    (tmp_path / "manifest.yaml").write_text(
        "categories:\n  not_a_category:\n    - {key: x, file: x.glb}\n"
    )
    with pytest.raises(ValueError, match=r"not in landmarks\.yaml"):
        mesh_assets.load_manifest(tmp_path / "manifest.yaml")


def test_manifest_rejects_duplicates_and_bad_enums(tmp_path, monkeypatch):
    (tmp_path / "manifest.yaml").write_text(
        "categories:\n  shelf:\n    - {key: x, file: a.glb}\n    - {key: x, file: b.glb}\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        mesh_assets.load_manifest(tmp_path / "manifest.yaml")
    (tmp_path / "manifest.yaml").write_text(
        "categories:\n  shelf:\n    - {key: x, file: a.glb, scale_mode: nope}\n"
    )
    with pytest.raises(ValueError, match="scale_mode"):
        mesh_assets.load_manifest(tmp_path / "manifest.yaml")


def test_missing_manifest_is_empty(tmp_path):
    assert mesh_assets.load_manifest(tmp_path / "absent.yaml") == {}


def test_shipped_manifest_is_valid():
    """Whatever manifest ships in the repo must parse and validate."""
    mesh_assets.load_manifest()


# -- deterministic choice -----------------------------------------------------


def test_choose_asset_deterministic(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch)
    ref = mesh_assets.choose_asset("shelf", "shelf_3a", seed=42)
    assert ref in ("shelf/box_a", "shelf/box_b")
    assert all(mesh_assets.choose_asset("shelf", "shelf_3a", 42) == ref for _ in range(3))
    assert mesh_assets.choose_asset("plant", "plant_0", 42) is None
    # Different seeds spread the same entity id across variants.
    refs = {mesh_assets.choose_asset("shelf", "shelf_3a", s) for s in range(20)}
    assert len(refs) == 2


# -- fit transform ------------------------------------------------------------


def test_fit_stretch_matches_footprint(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch, extents=(1.0, 2.0, 4.0))
    e = _shelf_entity()
    meshes = assets.entity_asset_meshes(e)
    assert meshes is not None and len(meshes) == 2
    bounds = np.array([m.bounds for m in meshes])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    np.testing.assert_allclose(lo, [3.0 - 1.0, -2.0 - 0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(hi, [3.0 + 1.0, -2.0 + 0.5, 3.0], atol=1e-6)


def test_fit_respects_pose_yaw_and_z_offset(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch)
    e = _shelf_entity(pose=(1.0, 1.0, np.pi / 2), z_offset=0.5)
    bounds = np.array([m.bounds for m in assets.entity_asset_meshes(e)])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    # 2 m width now spans y; 1 m depth spans x; base lifted by z_offset.
    np.testing.assert_allclose(lo, [0.5, 0.0, 0.5], atol=1e-6)
    np.testing.assert_allclose(hi, [1.5, 2.0, 3.5], atol=1e-6)


def test_fit_uniform_fits_inside(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch, scale_mode="uniform", extents=(1.0, 1.0, 1.0))
    e = _shelf_entity()  # target 2 x 1 x 3 -> min ratio = 1 (depth)
    bounds = np.array([m.bounds for m in assets.entity_asset_meshes(e)])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    np.testing.assert_allclose(hi - lo, [1.0, 1.0, 1.0], atol=1e-6)
    # Centered in the footprint, base on the floor.
    np.testing.assert_allclose((lo + hi)[:2] / 2, [3.0, -2.0], atol=1e-6)
    assert abs(lo[2]) < 1e-6


def test_fit_uniform_fits_the_footprint_not_the_height(tmp_path, monkeypatch):
    """The mall bench, synthesized. `entity.height` is the catalog's semantic
    prism height (0.45 m is a bench's *seat*), not a ceiling — clamping the
    isotropic scale to it rendered a 1.165 m bench at 0.589 m inside a 1.6 m
    footprint, 37% of the polygon the planner treats as solid."""
    _write_fixture(tmp_path, monkeypatch, scale_mode="uniform", extents=(1.165, 0.497, 0.889))
    e = _shelf_entity(pose=(0.0, 0.0, 0.0), width=1.6, depth=0.5, height=0.45)
    bounds = np.array([m.bounds for m in assets.entity_asset_meshes(e)])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    scale = min(1.6 / 1.165, 0.5 / 0.497)  # depth binds
    np.testing.assert_allclose(hi - lo, np.array([1.165, 0.497, 0.889]) * scale, atol=1e-6)
    assert hi[2] > e.height, "standing taller than entity.height is the point"
    assert abs(lo[2]) < 1e-6


def test_fit_uniform_never_leaves_the_footprint(tmp_path, monkeypatch):
    """Filling the footprint must never mean overflowing it."""
    _write_fixture(tmp_path, monkeypatch, scale_mode="uniform", extents=(2.0, 0.4, 0.5))
    e = _shelf_entity(pose=(0.0, 0.0, 0.0), width=1.0, depth=1.0, height=3.0)
    bounds = np.array([m.bounds for m in assets.entity_asset_meshes(e)])
    span = (bounds[:, 1].max(axis=0) - bounds[:, 0].min(axis=0))[:2]
    assert span[0] <= 1.0 + 1e-9 and span[1] <= 1.0 + 1e-9
    assert abs(span[0] - 1.0) < 1e-6, "the binding axis touches the footprint"


def test_fit_repeat_unit_never_overflows_the_long_axis():
    """`max(1, floor(...))` used to let one oversize unit through: a 2.06 m
    seating module was rendered into a 1.6 m bench footprint."""
    from waymark_sim.render.assets import _fit_transforms

    entity = box_entity("row", "shelf", pose=(0.0, 0.0, 0.0), width=1.6, depth=0.5, height=0.45)
    spec = mesh_assets.AssetSpec(
        key="k",
        category="shelf",
        file="x.glb",
        source_url="",
        license="CC0-1.0",
        scale_mode="repeat",
    )
    extents = np.array([2.0, 0.5, 0.5])  # old factor was min(1.0, 0.9) -> a 1.8 m unit
    transforms = _fit_transforms(entity, extents, spec)
    assert len(transforms) >= 1
    axes = [np.linalg.norm(transforms[0][:3, i]) for i in range(3)]
    assert max(axes) - min(axes) < 1e-9, "repeat must stay isotropic"
    unit = extents[0] * axes[0]
    assert len(transforms) * unit <= 1.6 + 1e-9


# -- single_instance ----------------------------------------------------------


def test_single_instance_crops_a_showcase_scene_to_one_copy(tmp_path, monkeypatch):
    """A Poly Haven "model" is often a scene staging several copies, and the
    AABB of the scene is not the object's."""
    _write_scene_fixture(
        tmp_path, monkeypatch, sizes=(1.0, 1.0, 1.0), gap=0.5, single_instance=False
    )
    whole = assets._canonical_submeshes("shelf/box_a")
    bounds = np.array([m.bounds for m in whole])
    assert abs((bounds[:, 1].max(axis=0) - bounds[:, 0].min(axis=0))[0] - 4.0) < 1e-6

    _write_scene_fixture(tmp_path, monkeypatch, sizes=(1.0, 1.0, 1.0), gap=0.5)
    cropped = assets._canonical_submeshes("shelf/box_a")
    bounds = np.array([m.bounds for m in cropped])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    np.testing.assert_allclose(hi - lo, [1.0, 1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose((lo + hi)[:2] / 2, [0.0, 0.0], atol=1e-6)
    assert abs(lo[2]) < 1e-6
    for m in cropped:
        assert isinstance(m.visual, trimesh.visual.TextureVisuals)
        assert m.visual.material.baseColorTexture is not None
        assert len(m.visual.uv) == len(m.vertices), "the crop must keep UVs in step"


def test_single_instance_is_a_no_op_on_a_single_object(tmp_path, monkeypatch):
    """What makes the flag safe: an asset that is already one object is
    untouched, so setting it defensively can never delete geometry."""
    _write_fixture(tmp_path, monkeypatch, extents=(1.0, 2.0, 3.0))
    plain = [(m.bounds.tolist(), len(m.faces)) for m in assets._canonical_submeshes("shelf/box_a")]
    _write_fixture(tmp_path, monkeypatch, extents=(1.0, 2.0, 3.0), single_instance=True)
    flagged = [
        (m.bounds.tolist(), len(m.faces)) for m in assets._canonical_submeshes("shelf/box_a")
    ]
    assert plain == flagged


def test_single_instance_keeps_the_largest_copy_and_is_deterministic(tmp_path, monkeypatch):
    """Surface area picks the copy; the tie-break stops the choice depending on
    component order (fire_hydrant's two copies tie on area, faces and origin
    distance alike)."""
    _write_scene_fixture(tmp_path, monkeypatch, sizes=(1.0, 2.0, 0.5), gap=0.5)
    first = assets._canonical_submeshes("shelf/box_a")
    bounds = np.array([m.bounds for m in first])
    np.testing.assert_allclose(
        bounds[:, 1].max(axis=0) - bounds[:, 0].min(axis=0), [2.0, 2.0, 2.0], atol=1e-6
    )
    assets._canonical_submeshes.cache_clear()
    again = assets._canonical_submeshes("shelf/box_a")
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a.vertices, b.vertices)


def test_single_instance_keeps_the_supports_under_a_cantilevered_copy(tmp_path, monkeypatch):
    """`modular_street_seating` is two decks sharing a set of pillars, so the
    deck clusters alone — it never touches a pillar's xy box. Cropping to it
    and re-zeroing at z=0 dropped a bench-shaped plate flat onto the floor."""
    parts = [
        ((1.8, 0.6, 0.2), (1.1, 0, 0.4)),  # deck A, x [0.2, 2.0], floating 0.3
        ((0.15, 0.6, 0.5), (0.075, 0, 0.25)),  # its pillar, x [0, 0.15] — 0.05 away
        ((1.0, 0.6, 0.2), (-1.5, 0, 0.4)),  # deck B, smaller so A wins
        ((0.15, 0.6, 0.5), (-2.125, 0, 0.25)),  # its pillar
    ]
    _write_parts_fixture(tmp_path, monkeypatch, parts)
    bounds = np.array([m.bounds for m in assets._canonical_submeshes("shelf/box_a")])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    np.testing.assert_allclose(hi - lo, [2.0, 0.6, 0.5], atol=1e-6)
    assert abs(lo[2]) < 1e-6, "the kept copy must stand on the ground, not float"


def test_single_instance_declines_to_crop_an_unsupported_fragment(tmp_path, monkeypatch):
    """No support within reach means the largest cluster is not a whole object,
    and a silent flattening is worse than no crop: leave the scene alone and let
    test_every_footprint_fitting_asset_is_a_single_instance be the signal."""
    parts = [
        ((1.8, 0.6, 0.2), (1.1, 0, 0.4)),  # a deck floating 0.3 m up
        ((0.15, 0.6, 0.5), (-2.075, 0, 0.25)),  # the only ground part, 3 m away
    ]
    _write_parts_fixture(tmp_path, monkeypatch, parts)
    bounds = np.array([m.bounds for m in assets._canonical_submeshes("shelf/box_a")])
    span = bounds[:, 1].max(axis=0) - bounds[:, 0].min(axis=0)
    assert span[0] > 3.0, "the whole scene is kept when the crop cannot be trusted"


def test_manifest_rejects_a_non_boolean_single_instance(tmp_path):
    """`bool("no")` is True, so an unvalidated typo would enable the crop."""
    (tmp_path / "manifest.yaml").write_text(
        "categories:\n  shelf:\n    - {key: x, file: a.glb, single_instance: maybe}\n"
    )
    with pytest.raises(ValueError, match="single_instance"):
        mesh_assets.load_manifest(tmp_path / "manifest.yaml")


def test_y_up_conversion(tmp_path, monkeypatch):
    # GLB frame extents (x=1, y=2, z=4) with +y up -> canonical z (height) = 2.
    _write_fixture(tmp_path, monkeypatch, up_axis="+y", extents=(1.0, 2.0, 4.0))
    canonical = assets._canonical_submeshes("shelf/box_a")
    bounds = np.array([m.bounds for m in canonical])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    np.testing.assert_allclose(hi - lo, [1.0, 4.0, 2.0], atol=1e-6)
    assert abs(lo[2]) < 1e-6  # base at z=0


def test_yaw_offset_rotates_canonical(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch, yaw_offset=np.pi / 2, extents=(1.0, 2.0, 3.0))
    canonical = assets._canonical_submeshes("shelf/box_a")
    bounds = np.array([m.bounds for m in canonical])
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    np.testing.assert_allclose(hi - lo, [2.0, 1.0, 3.0], atol=1e-6)


def test_textures_survive_load_and_fit(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch)
    for m in assets.entity_asset_meshes(_shelf_entity()):
        assert isinstance(m.visual, trimesh.visual.TextureVisuals)
        assert m.visual.material.baseColorTexture is not None
        assert m.metadata.get("smooth") is True


# -- fallback and world_meshes -------------------------------------------------


def test_fallback_when_glb_missing(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch)
    e = _shelf_entity(mesh_asset="shelf/box_b")  # in manifest, file absent
    assert assets.entity_asset_meshes(e) is None
    e = _shelf_entity(mesh_asset="shelf/gone")  # not in manifest at all
    assert assets.entity_asset_meshes(e) is None


def test_world_meshes_mixes_assets_and_prisms(tmp_path, monkeypatch, toy_world):
    _write_fixture(tmp_path, monkeypatch)
    w = toy_world
    w.entities.append(_shelf_entity())
    w.entities.append(
        box_entity(
            "shelf_1",
            "shelf",
            pose=(5.0, 5.0, 0.0),
            width=2.0,
            depth=1.0,
            height=3.0,
            mesh_asset="shelf/box_b",
        )
    )
    w.entities.append(
        box_entity("promo_0", "promo_bin", pose=(7.0, 5.0, 0.0), width=0.7, depth=0.7, height=0.9)
    )
    meshes = world_meshes(w)
    assert len(meshes["shelf_0"]) == 2  # asset submeshes
    assert meshes["shelf_0"][0].metadata.get("smooth") is True
    # A missing GLB drops to the next tier. For `shelf` that is the parametric
    # fixture, not the prism -- `render.fixtures` owns the supermarket
    # categories precisely because no CC0 photoscan of them exists.
    fixture = meshes["shelf_1"]
    assert len(fixture) > 1 and all(m.metadata.get("fixture") for m in fixture)
    # A category with no builder still lands on the prism, unchanged.
    prism = meshes["promo_0"]
    assert len(prism) == 1 and not prism[0].metadata.get("smooth")
    np.testing.assert_array_equal(
        prism[0].vertices, entity_mesh(w.entity("promo_0"), "visual").vertices
    )
    # Non-visual purposes never use assets or fixtures.
    assert all(len(v) == 1 for v in world_meshes(w, purpose="collision").values())


# -- pyrender smoke -------------------------------------------------------------


@pytest.mark.render
def test_asset_world_renders(tmp_path, monkeypatch):
    """A synthetic textured GLB asset renders through the pyrender path: red
    (left submesh) and blue (right submesh) both visible around the center."""
    from waymark_sim.core.types import GoalSpec, World
    from waymark_sim.render.config import RenderConfig
    from waymark_sim.render.renderer import Renderer

    _write_fixture(tmp_path, monkeypatch)
    world = World(
        schema_version=1,
        world_id="asset-render-test",
        recipe="test",
        seed=0,
        config={},
        bounds=(-10.0, -10.0, 10.0, 10.0),
        # yaw 90 deg so the asset's two submeshes (split along local x) span
        # the image horizontally as seen from the spawn looking +x.
        entities=[_shelf_entity(pose=(3.0, 0.0, np.pi / 2), width=4.0, depth=1.0, height=2.5)],
        navigable=[],
        regions=[],
        spawn=(0.0, 0.0, 0.0),
        goals=[GoalSpec(pose=(1.0, 0.0, 0.0))],
    )
    r = Renderer(world, RenderConfig(width=160, height=120))
    try:
        img = r.camera_obs("front_rgb", np.array(world.spawn), world.goals[0]).astype(int)
        left = img[45:75, 20:60].reshape(-1, 3).mean(axis=0)
        right = img[45:75, 100:140].reshape(-1, 3).mean(axis=0)
        # One side red-dominant, the other blue-dominant: both textured
        # submeshes made it through trimesh -> pyrender.
        sides = {int(np.argmax(left)), int(np.argmax(right))}
        assert sides == {0, 2}, (left, right)
    finally:
        r.close()


# -- serialization ---------------------------------------------------------------


def test_mesh_asset_roundtrips(toy_world):
    toy_world.entities.append(_shelf_entity())
    w2 = world_from_yaml(world_to_yaml(toy_world))
    assert w2 == toy_world
    assert w2.entity("shelf_0").mesh_asset == "shelf/box_a"


def test_fit_repeat_tiles_along_the_long_axis(tmp_path, monkeypatch):
    """A 4 m footprint fitted with a 1 m asset should place four units, each
    undistorted, spanning the footprint."""
    from waymark_sim.render.assets import _fit_transforms

    entity = box_entity("row", "shelf", pose=(0.0, 0.0, 0.0), width=4.0, depth=1.0, height=1.0)
    extents = np.array([1.0, 1.0, 1.0])
    spec = mesh_assets.AssetSpec(
        key="k",
        category="shelf",
        file="x.glb",
        source_url="",
        license="CC0-1.0",
        scale_mode="repeat",
    )
    transforms = _fit_transforms(entity, extents, spec)
    assert len(transforms) == 4
    scales = [np.linalg.norm(t[:3, 0]) for t in transforms]
    assert all(abs(s - scales[0]) < 1e-9 for s in scales), "units must share one isotropic scale"
    centers = sorted(t[0, 3] for t in transforms)
    np.testing.assert_allclose(centers, [-1.5, -0.5, 0.5, 1.5], atol=1e-9)


def test_fit_repeat_never_distorts_the_asset():
    """This is the whole point of the mode: a real supermarket shelf row."""
    from waymark_sim.render.assets import _fit_transforms

    entity = box_entity("row", "shelf", pose=(0.0, 0.0, 0.0), width=4.75, depth=1.0, height=1.8)
    spec = mesh_assets.AssetSpec(
        key="k",
        category="shelf",
        file="x.glb",
        source_url="",
        license="CC0-1.0",
        scale_mode="repeat",
    )
    for transform in _fit_transforms(entity, np.array([1.0, 0.9, 1.7]), spec):
        axes = [np.linalg.norm(transform[:3, i]) for i in range(3)]
        assert max(axes) - min(axes) < 1e-9, "repeat must stay isotropic"


@pytest.mark.parametrize("recipe", ["supermarket", "mall", "plaza"])
def test_asset_choice_is_the_only_thing_the_manifest_can_change(recipe, tmp_path, monkeypatch):
    """Adding a variant shifts which GLB an entity references, and nothing else.

    `choose_asset` hashes (seed, entity_id) precisely so it never draws from a
    recipe RNG stream; if it ever did, adding an asset would silently move
    furniture and re-target goals in every existing seed.
    """
    import dataclasses

    from waymark_sim.gen.generate import generate_world

    with_assets = generate_world(recipe, 0)
    empty = tmp_path / "empty.yaml"
    empty.write_text("schema_version: 1\ncategories: {}\n")
    monkeypatch.setattr(mesh_assets, "MANIFEST_PATH", empty)
    mesh_assets.asset_manifest.cache_clear()
    without = generate_world(recipe, 0)

    assert with_assets.world_id == without.world_id
    assert with_assets.goals == without.goals and with_assets.spawn == without.spawn
    assert with_assets.instruction == without.instruction
    assert with_assets.navigable == without.navigable
    for a, b in zip(with_assets.entities, without.entities, strict=True):
        assert dataclasses.replace(a, mesh_asset=None) == dataclasses.replace(b, mesh_asset=None)
    assert all(e.mesh_asset is None for e in without.entities)


def _observed_footprints():
    """category -> {(width, depth, height)} actually used by the recipes.

    Derived rather than hand-copied: the recipes disagree about which axis is a
    bench's long one (mall 1.6 x 0.5, plaza 0.5 x 1.6) and a literal in the
    test would go stale the first time one of them moved.
    """
    from waymark_sim.gen.generate import generate_world

    out: dict[str, set[tuple[float, float, float]]] = {}
    for recipe in ("supermarket", "mall", "plaza"):
        for seed in range(8):
            for e in generate_world(recipe, seed).entities:
                if e.category not in mesh_assets.asset_manifest():
                    continue
                poly = np.asarray(e.local_polygon("visual"))
                lo, hi = poly.min(axis=0), poly.max(axis=0)
                size = (round(hi[0] - lo[0], 4), round(hi[1] - lo[1], 4), round(e.height, 4))
                out.setdefault(e.category, set()).add(size)
    return out


@pytest.mark.slow
def test_downloaded_assets_fit_their_footprints():
    """Every GLB, fitted at the footprints its recipes really use, must agree
    with the polygon the collision checker and planner treat as solid.

    Iterating manifest variants against observed footprints rather than over
    entities is deliberate: `choose_asset` does not pick every variant within a
    handful of seeds, so an entity-driven loop skips some in silence.
    """
    from waymark_sim.render.assets import _canonical_submeshes, _fit_transforms

    footprints = _observed_footprints()
    for category, variants in mesh_assets.asset_manifest().items():
        assert category in footprints, f"{category}: no recipe places it, so nothing is tested"
        for spec in variants:
            if not spec.path.exists():
                continue  # fresh clone: the suite never needs the network
            canonical = _canonical_submeshes(spec.ref)
            if canonical is None:
                continue
            bounds = np.array([m.bounds for m in canonical])
            extents = bounds[:, 1].max(axis=0) - bounds[:, 0].min(axis=0)
            for width, depth, height in sorted(footprints[category]):
                entity = box_entity(
                    f"{category}_0",
                    category,
                    pose=(0.0, 0.0, 0.0),
                    width=width,
                    depth=depth,
                    height=height,
                    mesh_asset=spec.ref,
                )
                meshes = assets.entity_asset_meshes(entity)
                b = np.array([m.bounds for m in meshes])
                span = b[:, 1].max(axis=0) - b[:, 0].min(axis=0)
                target = np.array([width, depth])
                where = f"{spec.ref} in {width}x{depth}x{height}"

                if spec.scale_mode == "height":
                    # Overhang is this mode's contract (a tree's canopy clears
                    # the robot); only the anchor is pinned. The deferred fix
                    # is a clamp on geometry *below* robot height — see the
                    # street_lamp_02 (0.92 x 1.93 in 0.3 x 0.3) and gothic
                    # statue (2.55 x 2.70 in 1.2 x 1.2) cases.
                    assert abs(span[2] - height) < 1e-6, where
                    continue

                assert np.all(span[:2] <= target + 1e-6), f"{where}: {span[:2]} overflows"
                if spec.scale_mode == "stretch":
                    np.testing.assert_allclose(span[:2], target, atol=1e-6, err_msg=where)
                elif spec.scale_mode == "uniform":
                    # Contact on the binding axis, not a fill fraction: a
                    # 0.91 x 0.41 m planter box in a square 0.7 m footprint can
                    # only touch one side, and that is geometry, not a defect.
                    assert max(span[:2] / target) >= 1 - 1e-6, f"{where}: {span[:2]} underfills"
                else:  # repeat
                    count = len(_fit_transforms(entity, extents, spec))
                    long_axis = int(np.argmax(target))
                    unit = span[long_axis] / count
                    assert target[long_axis] - span[long_axis] < unit + 1e-6, where


@pytest.mark.slow
def test_the_mall_bench_fills_its_footprint():
    """The reported bug, pinned by name: a 1.6 m bench rendered 0.589 m long."""
    spec = mesh_assets.asset_spec("bench/ph_painted_wooden_bench")
    if spec is None or not spec.path.exists():
        pytest.skip("bench GLB not downloaded")
    entity = box_entity(
        "bench_0",
        "bench",
        pose=(0.0, 0.0, 0.0),
        width=1.6,
        depth=0.5,
        height=0.45,
        mesh_asset=spec.ref,
    )
    b = np.array([m.bounds for m in assets.entity_asset_meshes(entity)])
    span = b[:, 1].max(axis=0) - b[:, 0].min(axis=0)
    assert span[0] >= 1.0, f"bench spans {span[0]:.3f} m of a 1.6 m footprint"


@pytest.mark.slow
def test_every_footprint_fitting_asset_is_a_single_instance():
    """The constant-free guard on Cause B: an asset that fits *to* its
    footprint must be one object, or the fit squeezes a whole showcase scene
    into it.

    "One object" is not "one cluster" — a cantilevered deck never touches its
    pillar's xy box — so the assertion is that there is nothing left to crop:
    the largest cluster plus its supports already covers every component.
    Passes today only because the showcase scenes are flagged, so it fails the
    moment an unflagged one is added."""
    from waymark_sim.render.assets import (
        _canonical_submeshes,
        _component_boxes,
        _with_supports,
        _xy_overlap_groups,
    )

    for variants in mesh_assets.asset_manifest().values():
        for spec in variants:
            if spec.scale_mode not in ("uniform", "repeat") or not spec.path.exists():
                continue
            canonical = _canonical_submeshes(spec.ref)
            if canonical is None:
                continue
            lo, hi, area, owners = _component_boxes(list(canonical))
            groups = _xy_overlap_groups(lo, hi)
            keep = max(groups, key=lambda g: (float(area[g].sum()), -int(g.min())))
            kept = _with_supports(groups, keep, lo, hi)
            covered = 0 if kept is None else sum(len(g) for g in kept)
            assert covered == len(owners), (
                f"{spec.ref}: {len(owners) - covered} of {len(owners)} components are a "
                f"separate copy — set single_instance"
            )


@pytest.mark.slow
@pytest.mark.parametrize("recipe", ["supermarket", "mall", "plaza"])
def test_asset_fitting_never_perturbs_world_artifacts(recipe):
    """Fitting is render-time only: the world, its grid and everything derived
    from them must come out byte-identical."""
    from waymark_sim.gen.generate import generate_world
    from waymark_sim.maps.occupancy import OccupancyGrid

    world = generate_world(recipe, 0)
    before_yaml = world_to_yaml(world)
    before_grid = OccupancyGrid.from_world(world, 0.05).data.copy()
    world_meshes(world, "visual", quality="high")
    assert world_to_yaml(world) == before_yaml
    np.testing.assert_array_equal(OccupancyGrid.from_world(world, 0.05).data, before_grid)


def test_every_shipped_asset_falls_back_with_nothing_downloaded(tmp_path, monkeypatch):
    """A fresh clone has the manifest but no GLBs, and must still render."""
    from waymark_sim.gen.generate import generate_world

    monkeypatch.setattr(mesh_assets, "MESHES_DIR", tmp_path)
    mesh_assets.asset_manifest.cache_clear()
    assets._canonical_submeshes.cache_clear()
    for variants in mesh_assets.asset_manifest().values():
        for spec in variants:
            entity = box_entity(
                f"{spec.category}_0",
                spec.category,
                pose=(0.0, 0.0, 0.0),
                width=1.0,
                depth=1.0,
                height=1.0,
                mesh_asset=spec.ref,
            )
            assert assets.entity_asset_meshes(entity) is None
    world = generate_world("mall", 0)
    meshes = world_meshes(world, "visual", quality="high")
    assert meshes and all(v for v in meshes.values())


@pytest.mark.slow
def test_downloaded_assets_respect_the_triangle_budget():
    """Poly Haven serves geometry from its highest-resolution folder whatever
    texture resolution you ask for, and the plaza plants eight trees. Before
    `fetch_assets._decimate`, `pine_tree_01` shipped 17.2 million triangles in
    a 779 MB GLB; the whole mesh directory was 1.1 GB.

    The ceiling is above `MAX_ASSET_TRIS` on purpose: quadric decimation cannot
    collapse below a mesh's boundary edges, and a foliage card is almost all
    boundary, so a leafy scan lands a few times over the target. What must
    never come back is the order-of-magnitude case.
    """
    from waymark_sim.render.assets import _canonical_submeshes

    ceiling = 600_000
    for variants in mesh_assets.asset_manifest().values():
        for spec in variants:
            if not spec.path.exists():
                continue
            submeshes = _canonical_submeshes(spec.ref)
            if submeshes is None:
                continue
            tris = sum(len(m.faces) for m in submeshes)
            assert tris <= ceiling, f"{spec.ref}: {tris:,} triangles"

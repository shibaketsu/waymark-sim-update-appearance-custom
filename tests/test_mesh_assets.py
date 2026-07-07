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


def _write_fixture(
    tmp_path, monkeypatch, up_axis="+z", yaw_offset=0.0, scale_mode="stretch", extents=(1, 1, 1)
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

    manifest = MANIFEST_TEMPLATE.format(
        up_axis=up_axis, yaw_offset=yaw_offset, scale_mode=scale_mode
    )
    (tmp_path / "manifest.yaml").write_text(manifest)
    monkeypatch.setattr(mesh_assets, "MESHES_DIR", tmp_path)
    monkeypatch.setattr(mesh_assets, "MANIFEST_PATH", tmp_path / "manifest.yaml")
    mesh_assets.asset_manifest.cache_clear()
    assets._canonical_submeshes.cache_clear()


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
    assert mesh_assets.asset_spec("shelf/box_a") is a
    assert mesh_assets.asset_spec("shelf/nope") is None
    assert mesh_assets.asset_spec("nope/box_a") is None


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
    meshes = world_meshes(w)
    assert len(meshes["shelf_0"]) == 2  # asset submeshes
    assert meshes["shelf_0"][0].metadata.get("smooth") is True
    # Missing GLB falls back to the prism, identical to entity_mesh.
    fallback = meshes["shelf_1"]
    assert len(fallback) == 1 and not fallback[0].metadata.get("smooth")
    np.testing.assert_array_equal(
        fallback[0].vertices, entity_mesh(w.entity("shelf_1"), "visual").vertices
    )
    # Non-visual purposes never use assets.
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

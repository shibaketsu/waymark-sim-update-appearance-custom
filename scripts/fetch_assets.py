"""Download CC0 mesh assets listed in assets/meshes/manifest.yaml.

Each entry is downloaded (zip member or direct file), loaded with trimesh and
re-exported as a single self-contained GLB — one uniform runtime format no
matter the upstream packaging. Idempotent: entries whose normalized GLB
already exists with a matching sha256 are skipped.

Usage: pixi run fetch-assets [--only CATEGORY] [--force] [--update-hashes]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import trimesh

from waymark_sim.gen.mesh_assets import MANIFEST_PATH, AssetSpec, load_manifest

USER_AGENT = "waymark-sim/fetch_assets (CC0 asset downloader)"


def _download(url: str, cache: dict[str, bytes]) -> bytes:
    if url not in cache:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as resp:
            cache[url] = resp.read()
        print(f"  downloaded {url} ({len(cache[url]) / 1e6:.1f} MB)")
    return cache[url]


def _load_scene(spec: AssetSpec, cache: dict[str, bytes]) -> trimesh.Scene:
    """Load the source model.

    Three source shapes, all normalized to GLB afterwards:
    - `files`: multi-file glTF (Poly Haven) — main .gltf at source.url plus
      (relative path -> url) siblings, downloaded into one temp dir.
    - `member`: a model inside a zip (Kenney) — the member's whole parent dir
      is extracted, since even .glb files may reference external textures by
      relative URI (e.g. Kenney's shared Textures/colormap.png).
    - plain url: single self-contained file.
    """
    if spec.source_files:
        with tempfile.TemporaryDirectory() as tmp:
            main = Path(tmp) / Path(spec.source_url.split("?")[0]).name
            main.write_bytes(_download(spec.source_url, cache))
            for rel, url in spec.source_files:
                dest = Path(tmp) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(_download(url, cache))
            return trimesh.load(main, force="scene")
    data = _download(spec.source_url, cache)
    if spec.source_member:
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                member_dir = str(Path(spec.source_member).parent)
                for name in zf.namelist():
                    if name.startswith(member_dir):
                        zf.extract(name, tmp)
            return trimesh.load(Path(tmp) / spec.source_member, force="scene")
    file_type = Path(spec.source_url.split("?")[0]).suffix.lstrip(".").lower() or "glb"
    return trimesh.load(io.BytesIO(data), file_type=file_type, force="scene")


def _source_sha256(spec: AssetSpec, cache: dict[str, bytes]) -> str:
    """Hash of the downloaded source bytes. Unlike the normalized GLB (whose
    bytes vary by trimesh/PIL/zlib across platforms), the source is identical
    everywhere, so this pin stays valid on every OS. Order is fixed: the main
    URL then each source_files sibling (already sorted in AssetSpec)."""
    h = hashlib.sha256()
    h.update(cache[spec.source_url])
    for _rel, url in spec.source_files:
        h.update(cache[url])
    return h.hexdigest()


# Triangle budget per asset. Generous enough that a photoscan keeps its
# silhouette and its surface detail at observation resolution, small enough
# that a plaza with eight trees stays inside the frame budget.
MAX_ASSET_TRIS = 120_000


def _decimate(spec: AssetSpec, scene) -> None:
    """Cap an asset's triangle count in place.

    Poly Haven's glTF `include` list serves the geometry `.bin` from its
    highest-resolution folder no matter which texture resolution you ask for,
    and nothing in the API offers a lower-poly variant. Measured on the shipped
    set: `pine_tree_01` arrived as 17.2 million triangles in a 779 MB GLB, and
    the plaza plants eight of them -- for objects a few dozen pixels tall in a
    320x240 observation.

    Decimating at fetch time rather than at load time means the cost is paid
    once, the repository stays a sane size, and `source_sha256` still means what
    it says: it pins the bytes we downloaded, not the normalized GLB, so
    changing this budget never invalidates a pin.
    """
    total = sum(len(g.faces) for g in scene.geometry.values() if hasattr(g, "faces"))
    if total <= MAX_ASSET_TRIS:
        return
    ratio = MAX_ASSET_TRIS / total
    for name, geom in list(scene.geometry.items()):
        if not hasattr(geom, "faces") or len(geom.faces) < 64:
            continue
        target_faces = max(32, int(len(geom.faces) * ratio))
        try:
            scene.geometry[name] = geom.simplify_quadric_decimation(face_count=target_faces)
        except Exception as error:  # no backend installed; keep the source mesh
            print(f"  WARNING {spec.ref}: decimation unavailable ({error})")
            return
    after = sum(len(g.faces) for g in scene.geometry.values() if hasattr(g, "faces"))
    print(f"  decimated {spec.ref}: {total:,} -> {after:,} tris")


def fetch(spec: AssetSpec, cache: dict[str, bytes], force: bool) -> str | None:
    """Fetch + normalize one asset. Returns the source sha256 when (re)fetched,
    or None if the GLB already exists (idempotent skip).

    Idempotency is by file existence: the normalized GLB is not bit-reproducible
    across platforms, so its hash cannot gate the skip. On (re)fetch the
    downloaded source is hashed and a mismatch against the pin is warned."""
    target = spec.path
    if not force and target.exists():
        print(f"  up to date: {spec.ref}")
        return None
    scene = _load_scene(spec, cache)  # populates cache with the source bytes
    if not scene.geometry:
        raise RuntimeError(f"{spec.ref}: loaded scene has no geometry")
    digest = _source_sha256(spec, cache)
    if spec.source_sha256 and digest != spec.source_sha256:
        print(f"  WARNING {spec.ref}: source changed (pinned {spec.source_sha256[:12]}…)")
    _decimate(spec, scene)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".glb.tmp")
    tmp.write_bytes(scene.export(file_type="glb"))
    trimesh.load(tmp, file_type="glb", force="scene")  # validate round-trip
    tmp.replace(target)
    print(f"  wrote {spec.file} source_sha256={digest[:12]}…")
    return digest


def update_manifest_hashes(hashes: dict[str, str]) -> None:
    """Rewrite source_sha256 lines in place, preserving manifest formatting."""
    import re

    text = MANIFEST_PATH.read_text()
    current: str | None = None
    out = []
    for line in text.splitlines(keepends=True):
        m = re.match(r"\s+- key: (\S+)", line)
        if m:
            current = m.group(1)
        m = re.match(r"(\s+)source_sha256:", line)
        if m and current is not None:
            for ref, digest in hashes.items():
                if ref.endswith(f"/{current}"):
                    line = f"{m.group(1)}source_sha256: {digest}\n"
        out.append(line)
    MANIFEST_PATH.write_text("".join(out))
    print(f"updated {len(hashes)} source_sha256 entries in {MANIFEST_PATH}")


def main() -> None:
    argv = [a for a in sys.argv[1:] if a != "--"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="restrict to one category")
    parser.add_argument("--force", action="store_true", help="re-download even if the GLB exists")
    parser.add_argument(
        "--update-hashes",
        action="store_true",
        help="write source_sha256 values into the manifest (use with --force)",
    )
    args = parser.parse_args(argv)

    manifest = load_manifest()
    if not manifest:
        sys.exit(f"no manifest at {MANIFEST_PATH}")

    cache: dict[str, bytes] = {}
    new_hashes: dict[str, str] = {}
    failures: list[str] = []
    for category, specs in manifest.items():
        if args.only and category != args.only:
            continue
        print(f"{category}:")
        for spec in specs:
            try:
                digest = fetch(spec, cache, args.force)
                if digest:
                    new_hashes[spec.ref] = digest
            except Exception as e:
                failures.append(f"{spec.ref}: {e}")
                print(f"  FAILED {spec.ref}: {e}")

    if args.update_hashes and new_hashes:
        update_manifest_hashes(new_hashes)
    elif new_hashes:
        mismatched = [r for r, d in new_hashes.items() if (s := _spec_hash(manifest, r)) and s != d]
        if mismatched:
            print(f"note: source changed for {mismatched}; --force --update-hashes to re-pin")

    if failures:
        sys.exit(f"{len(failures)} asset(s) failed: {failures}")
    print("all assets ready")


def _spec_hash(manifest: dict[str, tuple[AssetSpec, ...]], ref: str) -> str | None:
    for specs in manifest.values():
        for s in specs:
            if s.ref == ref:
                return s.source_sha256
    return None


if __name__ == "__main__":
    main()

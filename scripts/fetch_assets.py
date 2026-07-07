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

from waymark_sim.gen.mesh_assets import MANIFEST_PATH, MESHES_DIR, AssetSpec, load_manifest

USER_AGENT = "waymark-sim/fetch_assets (CC0 asset downloader)"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def fetch(spec: AssetSpec, cache: dict[str, bytes], force: bool) -> str | None:
    """Fetch + normalize one asset. Returns the sha256 of the written GLB,
    or None if it was already up to date."""
    target = spec.path
    if not force and target.exists() and spec.sha256 and _sha256(target) == spec.sha256:
        print(f"  up to date: {spec.ref}")
        return None
    scene = _load_scene(spec, cache)
    if not scene.geometry:
        raise RuntimeError(f"{spec.ref}: loaded scene has no geometry")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".glb.tmp")
    tmp.write_bytes(scene.export(file_type="glb"))
    trimesh.load(tmp, file_type="glb", force="scene")  # validate round-trip
    tmp.replace(target)
    digest = _sha256(target)
    print(f"  wrote {target.relative_to(MESHES_DIR)} sha256={digest[:12]}…")
    return digest


def update_manifest_hashes(hashes: dict[str, str]) -> None:
    """Rewrite sha256 lines in place, preserving manifest formatting."""
    import re

    text = MANIFEST_PATH.read_text()
    current: str | None = None
    out = []
    for line in text.splitlines(keepends=True):
        m = re.match(r"\s+- key: (\S+)", line)
        if m:
            current = m.group(1)
        m = re.match(r"(\s+)sha256:", line)
        if m and current is not None:
            for ref, digest in hashes.items():
                if ref.endswith(f"/{current}"):
                    line = f"{m.group(1)}sha256: {digest}\n"
        out.append(line)
    MANIFEST_PATH.write_text("".join(out))
    print(f"updated {len(hashes)} sha256 entries in {MANIFEST_PATH}")


def main() -> None:
    argv = [a for a in sys.argv[1:] if a != "--"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="restrict to one category")
    parser.add_argument("--force", action="store_true", help="re-download even if hash matches")
    parser.add_argument(
        "--update-hashes", action="store_true", help="write new sha256 values into the manifest"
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
            print(f"note: sha256 changed for {mismatched}; rerun with --update-hashes to pin")

    if failures:
        sys.exit(f"{len(failures)} asset(s) failed: {failures}")
    print("all assets ready")


def _spec_hash(manifest: dict[str, tuple[AssetSpec, ...]], ref: str) -> str | None:
    for specs in manifest.values():
        for s in specs:
            if s.ref == ref:
                return s.sha256
    return None


if __name__ == "__main__":
    main()

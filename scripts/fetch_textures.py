"""Download the CC0 photo textures listed in assets/textures/manifest.yaml.

Each map is either a direct file URL or a member of a downloaded zip
(ambientCG). The raw image bytes are written verbatim -- no re-encoding -- so
the pinned sha256 is reproducible on any machine. Idempotent: a map whose file
already exists with a matching digest is skipped, and one zip download serves
every map of a variant.

Usage: pixi run fetch-textures [--only SLOT] [--force] [--update-hashes]
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

from _fetch_common import download, sha256_file, update_hashes_by_file
from waymark_sim.gen.texture_assets import (
    MANIFEST_PATH,
    TEXTURES_DIR,
    MapRef,
    TextureSpec,
    load_manifest,
)


def _map_bytes(spec: TextureSpec, ref: MapRef, cache: dict[str, bytes]) -> bytes:
    data = download(spec.source_url, cache)
    if not ref.member:
        return data
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        # Match by basename: ambientCG sometimes nests files inside a folder.
        for name in zf.namelist():
            if Path(name).name == Path(ref.member).name:
                return zf.read(name)
    raise RuntimeError(f"{spec.ref}: member {ref.member!r} not in the zip")


def fetch_map(
    spec: TextureSpec, ref: MapRef, cache: dict[str, bytes], force: bool
) -> tuple[str, str] | None:
    """Fetch one map. Returns (file, sha256) when written, None when current."""
    target = ref.path
    if not force and target.exists() and ref.sha256 and sha256_file(target) == ref.sha256:
        return None
    data = _map_bytes(spec, ref, cache)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(target)
    digest = sha256_file(target)
    status = "" if not ref.sha256 else ("" if digest == ref.sha256 else "  SOURCE CHANGED")
    print(f"  wrote {target.relative_to(TEXTURES_DIR)} sha256={digest[:12]}...{status}")
    return ref.file, digest


def main() -> None:
    argv = [a for a in sys.argv[1:] if a != "--"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="restrict to one slot")
    parser.add_argument("--force", action="store_true", help="re-download even if the hash matches")
    parser.add_argument(
        "--update-hashes", action="store_true", help="write new sha256 values into the manifest"
    )
    args = parser.parse_args(argv)

    manifest = load_manifest()
    if not manifest:
        sys.exit(f"no manifest at {MANIFEST_PATH}")

    cache: dict[str, bytes] = {}
    new_hashes: dict[str, str] = {}
    drifted: list[str] = []
    failures: list[str] = []
    for slot, specs in manifest.items():
        if args.only and slot != args.only:
            continue
        print(f"{slot}:")
        for spec in specs:
            for ref in spec.maps.values():
                try:
                    written = fetch_map(spec, ref, cache, args.force)
                except Exception as e:  # keep going; report every failure at the end
                    failures.append(f"{spec.ref}/{ref.role}: {e}")
                    print(f"  FAILED {spec.ref}/{ref.role}: {e}")
                    continue
                if written is None:
                    continue
                new_hashes[written[0]] = written[1]
                if ref.sha256 and ref.sha256 != written[1]:
                    drifted.append(f"{spec.ref}/{ref.role}")
            # A variant's zip is 3 MB and is only needed while its own maps are
            # extracted; dropping it keeps peak memory flat across the manifest.
            cache.pop(spec.source_url, None)

    if args.update_hashes and new_hashes:
        update_hashes_by_file(MANIFEST_PATH, new_hashes)
    elif drifted:
        print(f"note: the source changed for {drifted}; rerun with --update-hashes to re-pin")

    if failures:
        sys.exit(f"{len(failures)} texture(s) failed: {failures}")
    print("all textures ready")


if __name__ == "__main__":
    main()

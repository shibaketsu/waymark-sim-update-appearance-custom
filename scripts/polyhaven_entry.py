#!/usr/bin/env python
"""Print a ready-to-paste mesh-manifest block for a Poly Haven model.

Poly Haven serves a glTF's sibling files from paths the main URL does not
imply -- the `.bin` and the textures each carry their own resolution suffix and
sometimes come from a different resolution folder entirely. Those are exactly
the lines that get mistyped when a manifest entry is written by hand, and a
wrong sibling URL does not fail loudly: `fetch_assets` reports one download
error among many and the category silently falls back to a prism.

So the list is read from the API at authoring time and pasted in. The manifest
stays fully explicit and `source_sha256`-pinned; nothing calls this at runtime.

    pixi run polyhaven-entry --slug jacaranda_tree --category tree
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

API = "https://api.polyhaven.com/files/{slug}"
UA = "waymark-sim/fetch (CC0 asset downloader)"


def fetch_files(slug: str) -> dict:
    request = urllib.request.Request(API.format(slug=slug), headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def entry(slug: str, category: str, res: str, scale_mode: str, single_instance: bool) -> str:
    data = fetch_files(slug)
    try:
        gltf = data["gltf"][res]["gltf"]
    except KeyError:
        available = sorted((data.get("gltf") or {}).keys())
        raise SystemExit(f"{slug}: no {res} gltf; available: {available}") from None

    authors = ", ".join(sorted(data.get("authors") or {})) if isinstance(data, dict) else ""
    lines = [
        f"    - key: ph_{slug}",
        f"      file: {category}/ph_{slug}.glb",
        "      source:",
        f"        url: {gltf['url']}",
        "        files:",
    ]
    for relpath, meta in sorted((gltf.get("include") or {}).items()):
        lines.append(f'          "{relpath}": {meta["url"]}')
    lines += [
        "        license: CC0-1.0",
        f"        attribution: Poly Haven{f' ({authors})' if authors else ''}",
        "      source_sha256: null  # pin with `pixi run fetch-assets --update-hashes`",
        f"      scale_mode: {scale_mode}",
    ]
    if single_instance:
        lines.append("      single_instance: true")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slug", required=True, help="Poly Haven asset slug")
    parser.add_argument("--category", required=True, help="catalog category the entry belongs to")
    parser.add_argument("--res", default="1k", help="texture resolution folder (default 1k)")
    parser.add_argument(
        "--scale-mode",
        default="uniform",
        choices=("stretch", "uniform", "height", "repeat"),
        help="never `stretch` a photoscan unless it is genuinely a flat panel",
    )
    parser.add_argument(
        "--single-instance",
        action="store_true",
        help="the source stages several copies of the object (open it and look) — keep the largest",
    )
    args = parser.parse_args()
    print(entry(args.slug, args.category, args.res, args.scale_mode, args.single_instance))
    return 0


if __name__ == "__main__":
    sys.exit(main())

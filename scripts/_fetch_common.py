"""Shared helpers for the CC0 asset download scripts (fetch_assets, fetch_textures)."""

from __future__ import annotations

import hashlib
import re
import urllib.request
from pathlib import Path

USER_AGENT = "waymark-sim/fetch (CC0 asset downloader)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, cache: dict[str, bytes]) -> bytes:
    if url not in cache:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=180) as resp:
            cache[url] = resp.read()
        print(f"  downloaded {url} ({len(cache[url]) / 1e6:.1f} MB)")
    return cache[url]


def update_hashes_by_file(manifest_path: Path, hashes: dict[str, str]) -> None:
    """Rewrite `sha256:` in place on the lines that declare each `file:`.

    A texture variant carries several maps, each with its own file and digest,
    so the digest has to be anchored to something unique on the same line --
    hence the requirement that each map be written as a one-line flow mapping.
    `hashes` maps the manifest-relative file path to its new digest. `null` is
    the marker for a not-yet-pinned entry, so it has to be replaceable too.
    """
    text = manifest_path.read_text()
    out, updated = [], 0
    for line in text.splitlines(keepends=True):
        m = re.search(r"file:\s*(\S+?)\s*[,}]", line)
        if m and m.group(1) in hashes:
            line, n = re.subn(
                r"sha256:\s*(?:[0-9a-f]+|null)?", f"sha256: {hashes[m.group(1)]}", line, count=1
            )
            updated += n
        out.append(line)
    manifest_path.write_text("".join(out))
    print(f"updated {updated} sha256 entries in {manifest_path}")

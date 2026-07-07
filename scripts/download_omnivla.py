"""Download OmniVLA checkpoints from HuggingFace (resumable, ~16 GB).

Usage: pixi run -e omnivla omnivla-download [--repo NHirose/omnivla-original]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO = "NHirose/omnivla-original"
DEFAULT_DIR = Path("checkpoints")


def main() -> None:
    # pixi forwards a literal "--" separator into the script args; drop it
    # (no positionals in this parser, so "--" carries no meaning here).
    argv = [a for a in sys.argv[1:] if a != "--"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument(
        "--out", type=Path, default=None, help="target dir (default: checkpoints/<repo name>)"
    )
    args = parser.parse_args(argv)

    out = args.out or DEFAULT_DIR / args.repo.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=args.repo, local_dir=out)
    print(f"checkpoint ready: {path}")


if __name__ == "__main__":
    main()

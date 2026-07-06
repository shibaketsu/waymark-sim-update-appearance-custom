"""Download OmniVLA checkpoints from HuggingFace (resumable, ~16 GB).

Usage: pixi run -e omnivla omnivla-download [--repo NHirose/omnivla-original]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO = "NHirose/omnivla-original"
DEFAULT_DIR = Path("checkpoints")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument(
        "--out", type=Path, default=None, help="target dir (default: checkpoints/<repo name>)"
    )
    args = parser.parse_args()

    out = args.out or DEFAULT_DIR / args.repo.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=args.repo, local_dir=out)
    print(f"checkpoint ready: {path}")


if __name__ == "__main__":
    main()

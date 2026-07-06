"""Import OmniVLA's prismatic package from the submodule without its training deps.

third_party/OmniVLA is used unmodified and never pip-installed. Importing any
`prismatic.*` submodule normally runs the package __init__s, which pull the
training stack (tensorflow, dlimp, wandb, lerobot, ...). We skip every package
__init__ by pre-registering path-only stub modules, then import just the leaf
modules the inference path needs (torch/timm/tokenizers/transformers only).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
OMNIVLA_ROOT = REPO_ROOT / "third_party" / "OmniVLA"

# Packages whose real __init__ imports training-only dependencies.
_STUB_PACKAGES = (
    "prismatic",
    "prismatic.vla",
    "prismatic.models",
    "prismatic.models.backbones",
    "prismatic.models.backbones.llm",
    "prismatic.training",
    "prismatic.extern",
    "prismatic.extern.hf",
)


def install_prismatic() -> None:
    """Make `prismatic.*` leaf modules importable (idempotent)."""
    if not (OMNIVLA_ROOT / "prismatic").is_dir():
        raise FileNotFoundError(
            f"OmniVLA submodule missing at {OMNIVLA_ROOT}; run: git submodule update --init"
        )
    if str(OMNIVLA_ROOT) not in sys.path:
        sys.path.insert(0, str(OMNIVLA_ROOT))
    for pkg in _STUB_PACKAGES:
        if pkg in sys.modules:
            continue
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(OMNIVLA_ROOT / pkg.replace(".", "/"))]
        mod.__package__ = pkg
        sys.modules[pkg] = mod

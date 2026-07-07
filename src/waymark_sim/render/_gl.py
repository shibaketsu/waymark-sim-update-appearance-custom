"""GL platform bootstrap. Import pyrender ONLY through this module.

PYOPENGL_PLATFORM must be set before OpenGL/pyrender is imported (and before
anything initializes CUDA when embedding large models later: initialize the
renderer before importing torch). The platform cannot be switched after
import, so the osmesa fallback is opt-in via the environment:

    PYOPENGL_PLATFORM=osmesa pixi run ...   # software rendering fallback
"""

from __future__ import annotations

import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np

# pyrender 0.1.45 still references np.infty, which numpy 2 removed. Restore
# the alias before pyrender is imported (this module is the only import site).
if not hasattr(np, "infty"):
    np.infty = np.inf  # noqa: NPY201 -- restoring the alias is the point

import pyrender

_PLATFORM: str | None = None


def probe_gl() -> str:
    """Verify offscreen rendering works; returns the platform name."""
    global _PLATFORM
    if _PLATFORM is not None:
        return _PLATFORM
    platform = os.environ["PYOPENGL_PLATFORM"]
    try:
        scene = pyrender.Scene()
        camera = pyrender.PerspectiveCamera(yfov=1.0)
        scene.add(camera, pose=np.eye(4))
        r = pyrender.OffscreenRenderer(16, 16)
        r.render(scene)
        r.delete()
        _PLATFORM = platform
        return _PLATFORM
    except Exception as error:
        hint = " (try PYOPENGL_PLATFORM=osmesa for software rendering)" if platform == "egl" else ""
        raise RuntimeError(f"offscreen GL init failed on {platform!r}: {error}{hint}") from error

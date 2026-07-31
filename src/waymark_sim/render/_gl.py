"""GL platform bootstrap. Import pyrender ONLY through this module.

PYOPENGL_PLATFORM must be set before OpenGL/pyrender is imported (and before
anything initializes CUDA when embedding large models later: initialize the
renderer before importing torch). The platform cannot be switched after
import, so it is frozen at the first OpenGL import. pixi's activation sets the
per-platform default; the alternatives are opt-in through the environment:

    PYOPENGL_PLATFORM=osmesa python ...     # software rendering fallback
    pixi run gl -- <script> ...             # macOS' own GL; see _gl_platform
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping


def _gl_platform(env: Mapping[str, str]) -> str:
    """Which platform pyrender should select, from the environment.

    "pyglet" is requested by *unsetting* PYOPENGL_PLATFORM, since offscreen.py
    keys on that variable's absence and understands no value naming it. Asking
    takes a second variable, because pixi's per-platform activation exports
    PYOPENGL_PLATFORM itself and so overrides anything inherited for that name.
    """
    requested = env.get("WAYMARK_GL", "").strip().lower()
    if requested == "pyglet":
        return requested
    if requested:
        raise ValueError(f"WAYMARK_GL must be unset or 'pyglet', got {requested!r}")
    return env.get("PYOPENGL_PLATFORM", "egl")


# Read this rather than os.environ: on the pyglet path the variable is absent.
GL_PLATFORM = _gl_platform(os.environ)
if GL_PLATFORM == "pyglet":
    os.environ.pop("PYOPENGL_PLATFORM", None)
else:
    os.environ["PYOPENGL_PLATFORM"] = GL_PLATFORM

import numpy as np  # noqa: E402

# pyrender 0.1.45 still references np.infty, which numpy 2 removed. Restore
# the alias before pyrender is imported (this module is the only import site).
if not hasattr(np, "infty"):
    np.infty = np.inf  # noqa: NPY201 -- restoring the alias is the point

import pyrender  # noqa: E402

# pyrender doubles the viewport on macOS (its Renderer.dpscale) to support
# Retina windows; headless OSMesa/EGL has no such scaling, so it only shrinks
# and offsets the image. Undo it for the headless platforms this module sets --
# but not for pyglet, whose hidden window really is Retina, so rendering at 2x
# and resampling down is what pyrender intends.
if sys.platform == "darwin" and GL_PLATFORM in ("osmesa", "egl"):
    _renderer_init = pyrender.renderer.Renderer.__init__

    def _headless_renderer_init(self, viewport_width, viewport_height, point_size=1.0):
        _renderer_init(self, viewport_width, viewport_height, point_size)
        self.dpscale = 1
        self.viewport_width = viewport_width  # re-apply through the setters at 1x
        self.viewport_height = viewport_height

    pyrender.renderer.Renderer.__init__ = _headless_renderer_init

# pyrender's stock 2048 px shadow map is too coarse for our world scale: over a
# plaza the shadow camera spans ~106 m, giving 10 cm texels, and the resulting
# depth error shows up as acne blotches tens of metres from the caster. 4096
# removes almost all of it (8192 removes all of it, at 256 MB of VRAM per light).
#
# It has to be patched at BOTH import sites: `light.py` sizes the depth texture
# from its own `from .constants import SHADOW_TEX_SZ`, and `renderer.py` sets the
# shadow pass viewport from a separate one. Changing only one silently disables
# shadows, because the viewport and the texture then disagree.
#
# Deliberately a single process-wide value rather than a per-quality knob: the
# textures are cached on each light while the viewport is read per pass, so two
# renderers wanting different sizes in one process would break each other.
SHADOW_MAP_PX = 4096

pyrender.light.SHADOW_TEX_SZ = SHADOW_MAP_PX
pyrender.renderer.SHADOW_TEX_SZ = SHADOW_MAP_PX

_PLATFORM: str | None = None


def probe_gl() -> str:
    """Verify offscreen rendering works; returns the platform name."""
    global _PLATFORM
    if _PLATFORM is not None:
        return _PLATFORM
    platform = GL_PLATFORM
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
        hint = {
            "egl": " (try PYOPENGL_PLATFORM=osmesa for software rendering)",
            "pyglet": " (needs a GUI session with an awake display; unset WAYMARK_GL for osmesa)",
        }.get(platform, "")
        raise RuntimeError(f"offscreen GL init failed on {platform!r}: {error}{hint}") from error

"""Outdoor sky, composited in numpy rather than modelled in the scene.

A sky dome mesh is the obvious approach and it does not work here:
pyrender's `_shadow_mapping_pass` renders every visible mesh into the depth
map, so a dome enclosing the world puts the entire world in shadow, and
`is_visible = False` would drop it from the colour pass too.

So the scene is rendered with `RenderFlags.RGBA` against a transparent black
background, and the gradient is blended in afterwards. MSAA gives fractional
alpha along silhouettes, which makes the composite correct at edges for free --
see `composite` for why the clear has to be black, and for the platforms that
return no alpha channel to composite with.

Colours here are display-space, matching what pyrender writes out: the composite
lands after the fragment shader and the tonemap, so a sky authored in linear
space would not match the geometry it is blended against.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from waymark_sim.render.config import CameraModel
from waymark_sim.render.lighting import LightingRig

# How the gradient is distributed: the sky reaches its zenith colour by this
# elevation, and fades into a haze band this far below the horizon (the ground
# quad is finite, so a low camera can see past its edge).
ZENITH_ELEVATION_DEG = 55.0
HAZE_BAND_DEG = 12.0
GROUND_HAZE_SHADE = 0.72  # horizon colour scaled down, below the horizon

SUN_ANGULAR_RADIUS_DEG = 2.5
SUN_GLOW_DEG = 22.0
SUN_CORE = (1.0, 0.98, 0.92)

# Clouds and a distant skyline, both drawn here rather than modelled.
#
# A ring of building meshes at 150 m is the obvious way to get a skyline and it
# fails for the same reason `sky.py` exists at all: `_shadow_mapping_pass`
# renders every visible mesh into the depth map, so the ring would enlarge each
# directional light's fitted shadow frustum -- coarsening the 4096 px map over
# the whole plaza, which is the acne `_gl.SHADOW_MAP_PX` was raised to fix --
# and then cast its own long shadows across the square. Painted into the sky
# instead, it costs one numpy compare, touches no light, and is automatically
# correct under the fisheye remap because it composites before it.
CLOUD_GRID = 64
CLOUD_SMOOTH = 3.5
CLOUD_COVER = 0.52  # noise above this becomes cloud
CLOUD_SOFTNESS = 0.22
CLOUD_TOP = (1.0, 1.0, 1.0)
CLOUD_BASE = (0.78, 0.80, 0.85)
CLOUD_FADE_DEG = 14.0  # clouds fade out below this elevation

SKYLINE_SECTORS = 48
SKYLINE_MIN_DEG = 0.5
SKYLINE_MAX_DEG = 3.4
SKYLINE_SHADE = 0.72  # horizon colour scaled toward the silhouette


@lru_cache(maxsize=8)
def _camera_rays(width: int, height: int, yfov: float) -> np.ndarray:
    """Unit ray directions in the camera frame, one per pixel, (H, W, 3).

    pyrender cameras look down local -z with x right and y up, and row 0 of the
    image is the top, hence the flipped v.
    """
    ty = np.tan(yfov / 2)
    tx = ty * (width / height)
    u = np.linspace(-1.0, 1.0, width) * tx
    v = np.linspace(1.0, -1.0, height) * ty
    uu, vv = np.meshgrid(u, v)
    rays = np.stack([uu, vv, -np.ones_like(uu)], axis=-1)
    # float32 throughout the sky: it is composited into an 8-bit render, so
    # single precision is already ~2^15 steps per display level.
    return (rays / np.linalg.norm(rays, axis=-1, keepdims=True)).astype(np.float32)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@lru_cache(maxsize=4)
def _cloud_field(seed: int) -> np.ndarray:
    """Seeded, wrapping value-noise field indexed by (elevation, azimuth)."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    noise = rng.random((CLOUD_GRID, CLOUD_GRID))
    # `wrap` on the azimuth axis so the field is seamless all the way round.
    smooth = ndimage.gaussian_filter(noise, CLOUD_SMOOTH, mode=("nearest", "wrap"))
    smooth -= smooth.min()
    return smooth / max(smooth.max(), 1e-9)


@lru_cache(maxsize=4)
def _roofline(seed: int) -> np.ndarray:
    """Seeded piecewise-constant skyline elevation per azimuth sector [rad]."""
    rng = np.random.default_rng(seed ^ 0x5B1E)
    return np.deg2rad(rng.uniform(SKYLINE_MIN_DEG, SKYLINE_MAX_DEG, size=SKYLINE_SECTORS))


def sky_image(camera_pose: np.ndarray, camera: CameraModel, rig: LightingRig) -> np.ndarray:
    """(H, W, 3) float sky for this view: gradient, clouds, skyline and sun."""
    rays = _camera_rays(camera.width, camera.height, camera.yfov)
    world_rays = rays @ np.asarray(camera_pose[:3, :3], dtype=np.float32).T
    elevation = np.arcsin(np.clip(world_rays[..., 2], -1.0, 1.0))
    azimuth = np.arctan2(world_rays[..., 1], world_rays[..., 0])

    horizon = np.asarray(rig.sky_horizon, dtype=np.float32)
    zenith = np.asarray(rig.sky_zenith, dtype=np.float32)
    up = _smoothstep(0.0, np.deg2rad(ZENITH_ELEVATION_DEG), elevation)[..., None]
    sky = horizon + (zenith - horizon) * up

    # Clouds. Indexed by (elevation, azimuth) so they wrap seamlessly and hold
    # still as the camera turns; faded out near the horizon, where a real sky
    # goes to haze rather than to more cloud.
    ny, nx = CLOUD_GRID, CLOUD_GRID
    ei = np.clip((elevation / (np.pi / 2) * ny).astype(int), 0, ny - 1)
    ai = ((azimuth + np.pi) / (2 * np.pi) * nx).astype(int) % nx
    density = _cloud_field(rig.sky_seed)[ei, ai]
    cover = _smoothstep(CLOUD_COVER, CLOUD_COVER + CLOUD_SOFTNESS, density)
    cover = cover * _smoothstep(0.0, np.deg2rad(CLOUD_FADE_DEG), elevation)
    base = np.asarray(CLOUD_BASE, dtype=np.float32)
    top = np.asarray(CLOUD_TOP, dtype=np.float32)
    cloud = base + (top - base) * density[..., None].astype(np.float32)
    sky = sky + (cloud - sky) * cover[..., None]

    # Distant skyline, just above the horizon: without it a plaza reads as a
    # paved field under an empty dome rather than a square in a town.
    roofline = _roofline(rig.sky_seed)[
        ((azimuth + np.pi) / (2 * np.pi) * SKYLINE_SECTORS).astype(int) % SKYLINE_SECTORS
    ]
    silhouette = (elevation > 0.0) & (elevation < roofline)
    sky = np.where(silhouette[..., None], horizon * SKYLINE_SHADE, sky)

    # Below the horizon the ground quad has ended; fade to a darker haze rather
    # than showing sky under the robot's feet.
    down = _smoothstep(0.0, -np.deg2rad(HAZE_BAND_DEG), elevation)[..., None]
    sky = sky + (horizon * GROUND_HAZE_SHADE - sky) * down

    # The sun sits opposite the direction its rays travel.
    to_sun = -np.asarray(rig.sun_direction, dtype=np.float32)
    angle = np.arccos(np.clip(world_rays @ to_sun, -1.0, 1.0))
    glow = 1.0 - _smoothstep(np.deg2rad(SUN_ANGULAR_RADIUS_DEG), np.deg2rad(SUN_GLOW_DEG), angle)
    core = 1.0 - _smoothstep(0.0, np.deg2rad(SUN_ANGULAR_RADIUS_DEG), angle)
    intensity = np.clip(0.45 * glow + core, 0.0, 1.0)[..., None]
    sun_core = np.asarray(SUN_CORE, dtype=np.float32)
    return np.clip(sky + (sun_core - sky) * intensity, 0.0, 1.0).astype(np.float32)


def composite(color: np.ndarray, sky: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Blend `sky` in behind the geometry of an outdoor render.

    The scene is cleared to transparent black, so a partly covered edge pixel
    reads `a*geometry` and `over` restores what MSAA left: `a*geometry +
    (1-a)*sky` is exact at silhouettes, not merely correct where nothing was
    drawn. Black rather than the horizon colour is what makes that hold under
    either alpha convention -- against a zero clear, a straight buffer and a
    premultiplied one are the same buffer.

    `RenderFlags.RGBA` is only a request. pyrender drops it on any platform
    whose framebuffers it considers unusable -- every `osmesa` one, so macOS's
    default path and Linux's documented software fallback alike -- and reads the
    default framebuffer as `GL_RGB` instead. `depth == 0` marks the pixels
    nothing was drawn into and stands in for the absent alpha, losing nothing:
    that same branch skips `RenderFlags.OFFSCREEN`, so the render never had
    multisample coverage to lose.
    """
    rgb = color[..., :3].astype(np.float32) / 255.0
    sky = np.asarray(sky, dtype=np.float32)
    if color.shape[-1] == 4:
        alpha = color[..., 3:4].astype(np.float32) / 255.0
        out = rgb + (1.0 - alpha) * sky
    else:
        out = np.where((depth <= 0.0)[..., None], sky, rgb)
    out *= 255.0
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


def aerial_perspective(rgba: np.ndarray, depth: np.ndarray, fog) -> np.ndarray:
    """Blend geometry toward the horizon colour with distance.

    `LightingRig.fog` has always been computed and, until now, consumed only by
    the viser mirror -- pyrender's `render()` returns a depth buffer that
    `Renderer.render` discarded. Doing it here rather than in the shader is
    deliberate: `tests/test_shaders.py::test_fork_tracks_upstream` allows
    exactly one hunk of divergence from upstream pyrender (the ACES block), and
    widening the fork is what makes a pyrender upgrade expensive. A depth
    composite costs one numpy blend, needs no fork, and is testable without a
    GPU.

    Applied before `composite`, so the sky still fills the pixels where nothing
    was drawn (`depth == 0`).
    """
    if fog is None:
        return rgba
    near, far, color = fog
    out: np.ndarray = rgba.astype(np.float32)
    lit = depth > 0.0
    amount = np.where(lit, _smoothstep(near, far, depth.astype(np.float32)), 0.0)[..., None]
    target = np.asarray(color, dtype=np.float32) * 255.0
    out[..., :3] = out[..., :3] + (target - out[..., :3]) * amount
    return np.clip(out, 0, 255).astype(np.uint8)

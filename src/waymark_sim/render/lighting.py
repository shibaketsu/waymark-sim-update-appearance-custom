"""Per-recipe lighting rigs (no GL imports here; safe to import anywhere).

`lighting_rig` returns plain dataclasses; `render/renderer.py` turns them into
pyrender lights and `viz/viser_app.py` turns the same rig into three.js lights,
so the offscreen render and the browser mirror are lit from one description.

pyrender light budget, measured against pyrender 0.1.45 -- the rigs below stay
inside it deliberately:

* `MAX_N_LIGHTS = 4`. The directional cap is raised to
  `GL_MAX_TEXTURE_IMAGE_UNITS - 6` only while `SHADOWS_DIRECTIONAL` is set;
  point and spot lights stay at 4 always.
* Over the cap, `Renderer._bind_lighting` keeps the nearest N lights **per mesh
  node**, not per fragment. Five ceiling fixtures would therefore pop as the
  robot moves between entities, and the single ground quad would resolve one
  lighting solution for the whole floor. Hence `fixture_lights <= 4` until the
  ground and ceiling are tiled.
* `PointLight._get_shadow_camera` raises `NotImplementedError`, so a point light
  can never cast a shadow and `RenderFlags.SHADOWS_POINT` must never be passed.

Intensities are in pyrender's units (directional lights are used as a plain
radiance multiplier; point lights attenuate as `intensity / d^2`). three.js
does not share those units, so every `LightSpec` also carries a separately
calibrated `viser_intensity`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from waymark_sim.core.types import World
from waymark_sim.render.config import QualityPreset

Vec3 = tuple[float, float, float]

# three.js takes unitless intensities where pyrender takes a radiance multiplier
# and candela. These two gains were matched by eye against render-preview output
# and are empirical: change them only alongside a fresh side-by-side comparison.
VISER_DIR_GAIN = 0.75
VISER_POINT_GAIN = 0.35

# Distance at which a viser directional light is parked. viser aims such a light
# from its node position toward the world origin (see client CsmDirectionalLight:
# `direction = normalize(origin - worldPosition)`), so only the ray matters --
# the magnitude just has to clear the scene.
VISER_LIGHT_DISTANCE = 100.0


@dataclass(frozen=True)
class LightSpec:
    kind: Literal["directional", "point"]
    color: Vec3
    intensity: float  # pyrender units: radiance multiplier / candela
    viser_intensity: float  # three.js units
    rpy: tuple[float, float, float] | None = None  # directional aim
    position: Vec3 | None = None  # point light placement
    cast_shadow: bool = False

    def viser_position(self) -> Vec3:
        """Where viser must park this light for it to shine the right way."""
        if self.kind == "point":
            assert self.position is not None
            return self.position
        d = light_direction(self.rpy or (0.0, 0.0, 0.0))
        return (
            float(-d[0] * VISER_LIGHT_DISTANCE),
            float(-d[1] * VISER_LIGHT_DISTANCE),
            float(-d[2] * VISER_LIGHT_DISTANCE),
        )


@dataclass(frozen=True)
class LightingRig:
    ambient: Vec3
    lights: tuple[LightSpec, ...]
    sky_zenith: Vec3
    sky_horizon: Vec3  # also the clear color indoors, where no sky is composited
    ground_bounce: Vec3  # viser's hemisphere ground color; folded into `ambient` for pyrender
    sun_direction: Vec3  # unit vector the key light's rays travel along
    fog: tuple[float, float, Vec3] | None  # (near, far, color)
    sky_seed: int  # seeds the composited clouds and skyline
    viser_hdri: str
    viser_env_intensity: float
    fixtures: tuple[Vec3, ...]  # ceiling fixture positions
    outdoor: bool


def sun_rpy(elevation_deg: float, travel_azimuth_deg: float) -> tuple[float, float, float]:
    """Roll/pitch/yaw aiming a directional light's rays.

    pyrender shines a directional light along its local -z. With
    `frames.transform`'s `rot = Rz(yaw) @ Ry(pitch)`, local -z comes out as
    `(-sin p cos y, -sin p sin y, -cos p)`: pitch is the zenith angle, and yaw
    points back toward where the light comes *from*. We parametrise by the
    bearing the rays travel *toward* instead, which is the intuitive direction
    for "sunlight rakes in through the south door", hence the 180 deg flip.

    Elevation is measured up from the horizon: +90 shines straight down, -90
    straight up (a bounce light), and the azimuth is then irrelevant.
    """
    return (
        0.0,
        float(np.deg2rad(90.0 - elevation_deg)),
        float(np.deg2rad(travel_azimuth_deg + 180.0)),
    )


def light_direction(rpy: tuple[float, float, float]) -> np.ndarray:
    """Unit vector the rays of a directional light with this `rpy` travel along."""
    _, pitch, yaw = rpy
    return np.array(
        [-np.sin(pitch) * np.cos(yaw), -np.sin(pitch) * np.sin(yaw), -np.cos(pitch)],
        dtype=np.float64,
    )


def _as_vec3(v: np.ndarray) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))


def _directional(color: Vec3, intensity: float, rpy, *, cast_shadow: bool = False) -> LightSpec:
    return LightSpec(
        kind="directional",
        color=color,
        intensity=intensity,
        viser_intensity=intensity * VISER_DIR_GAIN,
        rpy=rpy,
        cast_shadow=cast_shadow,
    )


def _point(color: Vec3, intensity: float, position: Vec3) -> LightSpec:
    return LightSpec(
        kind="point",
        color=color,
        intensity=intensity,
        viser_intensity=intensity * VISER_POINT_GAIN,
        position=position,
        cast_shadow=False,  # pyrender cannot shadow a point light
    )


def _sky_dome_fill(
    zenith: Vec3,
    horizon: Vec3,
    sun_azimuth: float,
    overhead: float,
    lateral: float,
    preset: QualityPreset,
) -> tuple[LightSpec, ...]:
    """Three directional lights standing in for a sky dome.

    pyrender's `ambient_light` is a single flat term, so a surface facing away
    from every light drops to ambient alone -- which rendered the shaded side of
    plaza buildings nearly black. Real skylight wraps around such a surface, so
    we approximate the dome with one overhead fill plus two low ones from either
    side of the sun. They cast shadows along with everything else, which is what
    keeps the wrap from leaking into genuinely enclosed spaces.
    """
    return (
        _directional(
            zenith, overhead, sun_rpy(80.0, sun_azimuth + 180.0), cast_shadow=preset.shadows
        ),
        _directional(
            horizon, lateral, sun_rpy(25.0, sun_azimuth + 90.0), cast_shadow=preset.shadows
        ),
        _directional(
            horizon, lateral, sun_rpy(25.0, sun_azimuth - 90.0), cast_shadow=preset.shadows
        ),
    )


# Categories that define how tall an indoor space is. The mall's pillars (4.5 m)
# and storefronts (4.0 m) stand taller than its walls (3.0 m), so keying the
# ceiling off walls alone would push it straight through them.
STRUCTURE_CATEGORIES = ("wall", "pillar", "store")


def ceiling_height(world: World) -> float:
    """Height of the indoor ceiling plane: just clear of the tallest structure."""
    heights = [e.height for e in world.entities if e.category in STRUCTURE_CATEGORIES]
    return max(heights) + 0.1 if heights else 3.0


def _fixture_grid(world: World, count: int) -> tuple[Vec3, ...]:
    """Ceiling fixture positions on a square grid inset from the world bounds."""
    if count <= 0:
        return ()
    xmin, ymin, xmax, ymax = world.bounds
    z = ceiling_height(world) - 0.15
    n = round(float(np.sqrt(count)))
    fracs = [(i + 0.5) / n for i in range(n)]
    return tuple(
        (float(xmin + (xmax - xmin) * fx), float(ymin + (ymax - ymin) * fy), float(z))
        for fy in fracs
        for fx in fracs
    )[:count]


# Sun elevation/azimuth per recipe. Both indoor recipes put their entrance in the
# south wall, so their key light rakes in from the doorway travelling +y.
_SUN_AIM = {
    "supermarket": (58.0, 90.0),
    "mall": (62.0, 90.0),
    "plaza": (42.0, 125.0),
}
_INDOOR_SUN_AIM = (60.0, 90.0)
_OUTDOOR_SUN_AIM = (45.0, 125.0)


def lighting_rig(world: World, preset: QualityPreset) -> LightingRig:
    """Deterministic rig for a world. Depends only on (recipe, outdoor, bounds)."""
    outdoor = bool(world.config.get("outdoor", False))
    elevation, azimuth = _SUN_AIM.get(
        world.recipe, _OUTDOOR_SUN_AIM if outdoor else _INDOOR_SUN_AIM
    )
    sun_rot = sun_rpy(elevation, azimuth)

    if outdoor:
        zenith = (0.36, 0.52, 0.86)
        horizon = (0.72, 0.81, 0.92)
        bounce = (0.55, 0.52, 0.45)
        lights = (
            _directional((1.00, 0.96, 0.88), 3.0, sun_rot, cast_shadow=preset.shadows),
            *_sky_dome_fill(zenith, horizon, azimuth, 0.55, 0.35, preset),
        )
        return LightingRig(
            # Ambient stands in for the ground bounce: pyrender applies
            # SHADOWS_DIRECTIONAL to every directional light, so an upward-facing
            # bounce light would be occluded by the ground plane it bounces off.
            ambient=(0.13, 0.13, 0.15),
            lights=lights,
            sky_zenith=zenith,
            sky_horizon=horizon,
            ground_bounce=bounce,
            sun_direction=_as_vec3(light_direction(sun_rot)),
            fog=(25.0, 140.0, horizon),
            sky_seed=int(world.seed),
            viser_hdri="park",
            viser_env_intensity=0.6,
            fixtures=(),
            outdoor=True,
        )

    zenith = (0.86, 0.88, 0.94)
    horizon = (0.80, 0.82, 0.87)
    bounce = (0.52, 0.49, 0.45)
    fixtures = _fixture_grid(world, preset.fixture_lights)
    lights = (
        # Daylight through the entrance, a cool ceiling-diffuser wash, and a warm
        # floor bounce -- together these stand in for the hemispheric term that
        # pyrender's flat `ambient_light` cannot express.
        _directional((1.00, 0.97, 0.90), 1.7, sun_rot, cast_shadow=preset.shadows),
        *_sky_dome_fill(zenith, horizon, azimuth, 0.35, 0.30, preset),
    )
    # pyrender attenuates a point light as intensity / d^2 with no normalization,
    # so a 3 m ceiling wants single digits: 5 cd lands ~0.6 lux on the floor
    # directly below, comparable to the diffuser wash but local to the fixture.
    lights += tuple(_point((1.00, 0.95, 0.86), 5.0, p) for p in fixtures)
    return LightingRig(
        ambient=(0.11, 0.105, 0.10),  # warm: stands in for the floor bounce
        lights=lights,
        sky_zenith=zenith,
        sky_horizon=horizon,
        ground_bounce=bounce,
        sun_direction=_as_vec3(light_direction(sun_rot)),
        fog=None,
        sky_seed=int(world.seed),
        viser_hdri="warehouse",
        viser_env_intensity=0.35,
        fixtures=fixtures,
        outdoor=False,
    )

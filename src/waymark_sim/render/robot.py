"""The robot's own geometry: a parametric indoor service robot.

Built rather than downloaded, for the same reason `fixtures` builds the
supermarket gondolas: there is no CC0 photoscan of an indoor delivery robot.
Building it also buys the two properties a downloaded model could not promise.

**The bumper ring sits at exactly `World.robot_radius`.** The rendered
silhouette is therefore the very circle the collision checker and the planner
treat as solid. Anything wider would be an obstacle the camera shows and the
LiDAR does not, which is the sim-to-real defect this whole codebase is shaped
to avoid; anything narrower would make the robot look like it fits through gaps
it cannot.

**The dark glass sensor band brackets `RenderConfig.camera_height`.** The ego
camera sits at `(camera_forward, 0, camera_height)` in this frame -- inside the
shell, behind that band -- which is both why the machine looks like it has eyes
where its eyes are, and why `Renderer.camera_obs` must hide the robot for
`front_rgb` / `goal_rgb`. A visible robot would fill those two views with the
inside of its own body.

Local frame: +x forward, base at z = 0, so the renderer and the viser viewer
can both pose it with a plain SE(2) transform. xy dimensions are fractions of
`radius`; **z values are absolute metres**, because scaling the machine
uniformly would slide the sensor band off the camera height it is pinned to.

Unlike `fixtures` and `dressing` this is not gated on the quality preset. The
robot is drawn in `third_rgb` and `topdown_rgb`, which are training
observations at `fast` too, so dropping it there would be a defect rather than
a saving -- and at ~7k triangles in five primitives there is nothing to save.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import trimesh
from PIL import Image
from shapely.geometry import Polygon

from waymark_sim.render.prims import merge_shaded

ROBOT_TAG = "robot"
# The pyrender node name. Entity ids never start with an underscore, and the
# generated-geometry namespaces are `_arch/` and `_dress/`, so this collides
# with nothing -- including `renderer.CEILING_PREFIX`, which hides nodes by
# name prefix and would otherwise take the robot down with the ceiling.
ROBOT_NODE = "_robot"

ROBOT_HEIGHT = 1.00  # m, base at z = 0
SENSOR_BAND = (0.352, 0.448)  # m; must bracket RenderConfig.camera_height
SECTIONS = 48  # cylinder facets; everything is flat-shaded, so this is the silhouette

# Finishes as (roughness, metallic), following `fixtures`.
DARK = (0.70, 0.05)  # rubber bumper, plinth, brow
SHELL = (0.40, 0.05)  # painted body panels
GLASS = (0.08, 0.0)  # sensor glazing and the screen
STEEL = (0.30, 0.85)  # scanner bezels and the neck collar
ACCENT = (0.55, 0.00)  # the status light band

DARK_RGB = (0.11, 0.115, 0.13)
# Two shells, and `shell_rgb` picks whichever contrasts more with the floor.
# Teal rather than a neutral charcoal for the dark option, because the bumper,
# the visor and the rear vent are all near-black and a dark grey shell would
# swallow them; its saturation is what keeps the bands legible.
SHELL_RGB = (0.91, 0.92, 0.94)
SHELL_TEAL_RGB = (0.08, 0.26, 0.30)
SHELLS = (SHELL_RGB, SHELL_TEAL_RGB)
GLASS_RGB = (0.05, 0.06, 0.08)
STEEL_RGB = (0.72, 0.73, 0.76)
# Cyan rather than blue, and a dark base under it. The band is *additively*
# lit, so a bright base clips to white; and the ACES curve in the forked
# shader swings a saturated blue toward magenta on its way to the roll-off,
# which is exactly what a status light must not do.
ACCENT_RGB = (0.03, 0.15, 0.19)
ACCENT_GLOW = (0.00, 0.55, 0.62)  # what the band emits, as opposed to its base colour


def luminance(rgb: Sequence[float]) -> float:
    """Rec. 709 relative luminance of a linear RGB triple."""
    return float(np.asarray(rgb, dtype=np.float64) @ (0.2126, 0.7152, 0.0722))


def shell_rgb(ground: trimesh.Trimesh | None) -> tuple[float, float, float]:
    """Whichever body colour stands out more against this world's floor.

    A white machine on a white supermarket tile has no silhouette at all in
    `third_rgb`, which makes this a matter of the observation being readable
    rather than of taste. Measured mean floor luminance over seeds 0-3:
    supermarket 0.858 / 0.972, mall 0.540 / 0.682, plaza 0.539 / 0.608 --
    against a pale shell at 0.919 the supermarket separates by 0.05.

    Picking the better of two shells rather than thresholding is what makes
    this hold for floors nobody has measured yet: a threshold placed in
    today's gap gave the 0.682 mall floor only 0.24 of separation, where
    maximising leaves every recipe at 0.38 or better.

    The decision is read off the floor's *own* texture -- which `photo_spec`
    picks per seed, falling back to a procedural generator when nothing is
    downloaded -- and never off the recipe name, which would quietly become a
    lie the first time a new floor variant was added. It takes the ground mesh
    the caller has already built rather than importing `mesh.ground_mesh`, so
    the renderer and the viser viewer read the very surface they are about to
    draw and can never disagree.
    """
    material = getattr(ground.visual, "material", None) if ground is not None else None
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        return SHELL_RGB
    # 16x16 is plenty for a mean and costs nothing next to a 2K source.
    mean = np.asarray(image.convert("RGB").resize((16, 16)), dtype=np.float64).reshape(-1, 3)
    mean = mean.mean(axis=0) / 255.0
    # trimesh normalises baseColorFactor to uint8 RGBA whatever it was given.
    factor = getattr(material, "baseColorFactor", None)
    if factor is not None:
        mean = mean * np.asarray(factor, dtype=np.float64)[:3] / 255.0
    floor = luminance(mean)
    return max(SHELLS, key=lambda shell: abs(luminance(shell) - floor))


def _cylinder(radius: float, z0: float, z1: float) -> trimesh.Trimesh:
    """Cylinder on the z axis spanning [z0, z1]."""
    mesh = trimesh.creation.cylinder(radius=radius, height=z1 - z0, sections=SECTIONS)
    mesh.apply_translation([0.0, 0.0, (z0 + z1) / 2])
    return mesh


def _dome(radius: float, z_base: float, rise: float) -> trimesh.Trimesh:
    """A domed cap on the body. Its lower half is buried inside the shell, so
    only the crown shows -- a stack of ever-smaller discs reads as a wedding
    cake, which is the one shape a moulded plastic robot never has."""
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    mesh.apply_scale([radius, radius, rise])
    mesh.apply_translation([0.0, 0.0, z_base])
    return mesh


def _arc(
    r_inner: float,
    r_outer: float,
    z0: float,
    z1: float,
    half_span: float,
    center: float = 0.0,
) -> trimesh.Trimesh:
    """A curved panel let into the body: a ring sector, extruded.

    The screen and the brow have to follow the body's curve rather than sit on
    it as flat slabs. At Ø0.60 m there is simply no room for a tablet standing
    proud of the shell -- its corners would swing past the collision radius --
    so the front features are built into the surface instead, which is what a
    real machine of this size does too.
    """
    angles = center + np.linspace(
        -half_span, half_span, max(4, round(SECTIONS * half_span / np.pi))
    )
    outer = np.stack([r_outer * np.cos(angles), r_outer * np.sin(angles)], axis=1)
    inner = np.stack([r_inner * np.cos(angles[::-1]), r_inner * np.sin(angles[::-1])], axis=1)
    mesh = trimesh.creation.extrude_polygon(Polygon(np.concatenate([outer, inner])), z1 - z0)
    mesh.apply_translation([0.0, 0.0, z0])
    return mesh


def _glow_image() -> Image.Image:
    """A solid image for the status band's `emissiveTexture`.

    `merge_shaded` gives its output zero UVs, so every fragment samples this
    one texel -- a uniform glow. The texture is what makes a *coloured* glow
    possible at all: with `emissiveFactor` alone pyrender's shader applies the
    factor twice (see `architecture._fixture_panel`), so anything short of
    white comes out squared, and white comes out blown.
    """
    return Image.new("RGB", (2, 2), tuple(round(255 * c) for c in ACCENT_GLOW))


def robot_meshes(radius: float, shell: Sequence[float] = SHELL_RGB) -> list[trimesh.Trimesh]:
    """The robot in its own frame: +x forward, base at z = 0.

    `shell` is the painted body colour, from `shell_rgb`. It touches nothing but
    that one merge group, so every geometric invariant holds at any colour.

    One primitive per finish -- five in total -- built from fourteen parts, the
    same draw-call discipline `fixtures` and `facade` follow.

    Adjacent bands deliberately overlap in z and differ in radius: two
    flat-shaded coplanar faces z-fight, and an overlap is what makes the union
    read as one moulded shell instead of a stack of tins.

    The machine is not rotationally symmetric, and that is the point: the
    screen and its brow on the front, and the vent panel on the back, are what
    make the heading legible from the chase camera and from directly overhead.
    """
    r = radius
    parts: list[tuple[tuple[float, float], Sequence[float], list[trimesh.Trimesh]]] = [
        (
            DARK,
            DARK_RGB,
            [
                # Recessed plinth, so the bumper above it genuinely overhangs
                # and reads as a bumper. The drive wheels live in here and are
                # not modelled: at this diameter they would either hide behind
                # the skirt, as they do on a real service robot, or break the
                # collision radius.
                _cylinder(0.80 * r, 0.000, 0.055),
                _cylinder(1.00 * r, 0.045, 0.215),  # the widest part, exactly `radius`
                # The brow caps the screen and is the one part that breaks the
                # silhouette's rotational symmetry seen from directly overhead.
                _arc(0.93 * r, 1.00 * r, 0.796, 0.830, 0.68),
                # A vent panel on the back. Small, but a featureless rear is
                # the same "drawn, not built" cue a painted-on window grid is.
                _arc(0.90 * r, 0.945 * r, 0.362, 0.502, 0.42, np.pi),
            ],
        ),
        (
            SHELL,
            shell,
            [
                _cylinder(0.93 * r, 0.200, 0.620),  # lower body
                _cylinder(0.90 * r, 0.605, 0.880),  # upper body, tapered in
                _dome(0.90 * r, 0.880, 0.115),  # crown
            ],
        ),
        (
            GLASS,
            GLASS_RGB,
            [
                # The scanner slot sits low, where a 2D lidar belongs -- and
                # where this sim's own lidar conceptually sweeps.
                _cylinder(0.97 * r, 0.218, 0.268),
                _cylinder(0.955 * r, *SENSOR_BAND),  # the eyes, proud of the body
                _arc(0.90 * r, 0.965 * r, 0.520, 0.800, 0.62),  # the face
            ],
        ),
        (
            STEEL,
            STEEL_RGB,
            [
                _cylinder(0.985 * r, 0.204, 0.220),  # scanner bezels, so the slot
                _cylinder(0.985 * r, 0.266, 0.282),  # reads as recessed
                _cylinder(0.915 * r, 0.858, 0.874),  # ring at the dome's spring line
            ],
        ),
    ]
    meshes = [merge_shaded(group, rgb, *fin, ROBOT_TAG) for fin, rgb, group in parts]
    meshes.append(
        merge_shaded(
            # A lit seam at the waist, where the two body sections meet. It
            # passes behind the screen rather than through it, so the light
            # reads as a band interrupted by the display.
            [_cylinder(0.945 * r, 0.596, 0.634)],
            ACCENT_RGB,
            *ACCENT,
            ROBOT_TAG,
            emissive=_glow_image(),
        )
    )
    return [m for m in meshes if m is not None]


def robot_bounds(radius: float) -> tuple[float, float]:
    """(max distance from the z axis, max height) of the built geometry.

    Exported so the invariants this module is pinned to -- never wider than the
    collision circle, never taller than `ROBOT_HEIGHT` -- can be checked
    without re-deriving the part table.
    """
    vertices = np.concatenate([m.vertices for m in robot_meshes(radius)])
    return float(np.linalg.norm(vertices[:, :2], axis=1).max()), float(vertices[:, 2].max())

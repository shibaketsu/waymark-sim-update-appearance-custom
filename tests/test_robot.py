import numpy as np
import pytest
import trimesh
from PIL import Image

from waymark_sim.gen.generate import generate_world
from waymark_sim.render.architecture import ARCH_PREFIX
from waymark_sim.render.config import RenderConfig
from waymark_sim.render.dressing import DRESS_PREFIX
from waymark_sim.render.mesh import ground_mesh, world_meshes
from waymark_sim.render.robot import (
    ROBOT_HEIGHT,
    ROBOT_NODE,
    ROBOT_TAG,
    SENSOR_BAND,
    SHELL_RGB,
    SHELL_TEAL_RGB,
    luminance,
    robot_bounds,
    robot_meshes,
    shell_rgb,
)

RECIPES = ("supermarket", "mall", "plaza")
RADIUS = 0.30  # every recipe's World.robot_radius
MESHES = robot_meshes(RADIUS)  # no RNG, no world: one fixed object
SEEDS = (0, 1, 2, 3)
MIN_CONTRAST = 0.30  # luminance the shell must differ from the floor by


def test_robot_primitive_budget():
    """One primitive per finish, not one per part: this is fourteen parts."""
    assert len(MESHES) <= 6
    assert sum(len(m.faces) for m in MESHES) > 12 * 6, "a robot is not a handful of boxes"


def test_the_robot_never_leaves_its_collision_circle():
    """The rendered silhouette is the circle the planner treats as solid.

    Anything wider would be an obstacle the camera shows and the LiDAR does
    not, which is the sim-to-real defect the 2.5D model exists to rule out.
    """
    reach, top = robot_bounds(RADIUS)
    assert reach <= RADIUS + 1e-6, f"{reach} m past the collision radius"
    assert top <= ROBOT_HEIGHT + 1e-6
    assert top >= 0.97 * ROBOT_HEIGHT, "ROBOT_HEIGHT should be the real height, not a loose bound"
    floor = min(float(m.vertices[:, 2].min()) for m in MESHES)
    assert floor == pytest.approx(0.0, abs=1e-9), "the robot stands on the floor"


def _floor_luma(world, quality="high") -> float:
    image = ground_mesh(world, quality=quality).visual.material.baseColorTexture
    pixels = np.asarray(image.convert("RGB"), dtype=float).reshape(-1, 3)
    return luminance(pixels.mean(axis=0) / 255.0)


def _flat_ground(level: int) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=[1.0, 1.0, 0.01])
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new("RGB", (4, 4), (level, level, level))
        ),
    )
    return mesh


def test_shell_colour_follows_the_floor():
    assert shell_rgb(_flat_ground(245)) == SHELL_TEAL_RGB
    assert shell_rgb(_flat_ground(90)) == SHELL_RGB
    # No ground, or an untextured one: the pale shell is the safe default and
    # nothing may raise -- a fresh clone has no photo textures at all.
    assert shell_rgb(None) == SHELL_RGB
    assert shell_rgb(trimesh.creation.box(extents=[1.0, 1.0, 0.01])) == SHELL_RGB


@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("seed", SEEDS)
def test_the_shell_always_contrasts_with_the_floor(recipe, seed):
    """A white machine on a white tile has no silhouette in `third_rgb`, which
    makes this a matter of the observation being readable, not of taste. The
    assertion is on the contrast achieved, not on where the threshold sits."""
    world = generate_world(recipe, seed)
    floor = _floor_luma(world)
    shell = luminance(shell_rgb(ground_mesh(world, quality="high")))
    assert abs(shell - floor) >= MIN_CONTRAST, (
        f"{recipe}/{seed}: floor {floor:.3f} shell {shell:.3f}"
    )


@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("seed", SEEDS)
def test_quality_never_changes_the_shell_colour(recipe, seed):
    """`fast` downsamples the photo maps to 512 px; the mean colour barely
    moves, and a robot that changed colour with the preset would break the
    "presets differ in cost, not in intent" contract."""
    world = generate_world(recipe, seed)
    assert shell_rgb(ground_mesh(world, quality="fast")) == shell_rgb(
        ground_mesh(world, quality="high")
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_the_supermarket_never_gets_a_pale_shell(seed):
    """The case that motivated all of this: its floor is 0.86-0.97, and a pale
    shell separates from it by 0.05."""
    world = generate_world("supermarket", seed)
    assert shell_rgb(ground_mesh(world, quality="high")) == SHELL_TEAL_RGB


def test_the_shell_colour_never_moves_the_geometry():
    assert robot_bounds(RADIUS) == robot_bounds(RADIUS)
    teal = robot_meshes(RADIUS, SHELL_TEAL_RGB)
    assert len(teal) == len(MESHES)
    for a, b in zip(teal, MESHES, strict=True):
        np.testing.assert_array_equal(a.vertices, b.vertices)


def test_the_ego_camera_sits_inside_the_shell():
    """Why `camera_obs` hides the robot for front_rgb / goal_rgb."""
    config = RenderConfig()
    assert SENSOR_BAND[0] < config.camera_height < SENSOR_BAND[1]
    assert config.camera_forward < 0.9 * RADIUS


def test_no_robot_part_carries_a_metallic_roughness_texture():
    """pyrender reads mr.r/mr.g, glTF and three.js read green/blue; no packing
    satisfies both. `test_materials` sweeps `world_meshes`, which the robot
    never enters, so it needs its own assertion."""
    assert all(m.visual.material.metallicRoughnessTexture is None for m in MESHES)


def test_the_status_band_emits_at_a_factor_of_one():
    """pyrender's shader applies `emissiveFactor` twice, so anything else is
    squared -- see `architecture._fixture_panel`."""
    lit = [m for m in MESHES if m.visual.material.emissiveTexture is not None]
    assert lit, "the status band should carry an emissive map"
    for mesh in lit:
        np.testing.assert_allclose(mesh.visual.material.emissiveFactor, 1.0)


@pytest.mark.parametrize("recipe", RECIPES)
def test_the_robot_is_not_world_geometry(recipe):
    """It is never an Entity, so its node name cannot collide with one and its
    tag cannot appear in any purpose's meshes -- which is what keeps the
    occupancy grid, the nav graph and the serialized world untouched."""
    from waymark_sim.render.renderer import CEILING_PREFIX

    world = generate_world(recipe, 0)
    assert ROBOT_NODE not in {e.id for e in world.entities}
    # `set_ceiling_visible` collects nodes by name prefix; a robot caught by it
    # would vanish from exactly the top-down view that should show it.
    assert not ROBOT_NODE.startswith((ARCH_PREFIX, DRESS_PREFIX, CEILING_PREFIX))
    for purpose in ("visual", "collision", "lidar", "semantic"):
        for meshes in world_meshes(world, purpose, quality="high").values():
            assert not any(m.metadata.get(ROBOT_TAG) for m in meshes)


@pytest.mark.render
def test_camera_obs_hides_the_robot_from_the_ego_views():
    from waymark_sim.render.renderer import Renderer

    world = generate_world("supermarket", 0)
    renderer = Renderer(world, RenderConfig(width=160, height=120, quality="fast"))
    try:
        pose, goal = np.array(world.spawn), world.goals[0]
        renderer.set_robot_visible(True)
        shown = renderer.camera_obs("front_rgb", pose, goal)
        renderer.set_robot_visible(False)
        hidden = renderer.camera_obs("front_rgb", pose, goal)
        np.testing.assert_array_equal(shown, hidden)
    finally:
        renderer.close()


@pytest.mark.render
def test_the_robot_is_visible_in_the_exterior_views():
    from waymark_sim.core.frames import camera_pose_gl, se3_from_se2, transform
    from waymark_sim.render.renderer import Renderer

    world = generate_world("supermarket", 0)
    config = RenderConfig(width=160, height=120, quality="fast")
    renderer = Renderer(world, config)
    try:
        pose, goal = np.array(world.spawn), world.goals[0]
        with_robot = renderer.camera_obs("third_rgb", pose, goal).astype(int)
        # The same viewpoint by hand, with the robot back off, so the only
        # difference between the two frames is the machine itself.
        renderer.set_robot_visible(False)
        chase = transform(
            translation=(-config.third_back, 0.0, config.third_up),
            rpy=(0.0, config.third_pitch, 0.0),
        )
        without = renderer.render(
            camera_pose_gl(se3_from_se2(pose), chase), config.third_camera()
        ).astype(int)
        changed = np.abs(with_robot - without).max(axis=2) > 8
        assert changed.mean() > 0.02, f"only {changed.mean():.1%} of the frame changed"
    finally:
        renderer.close()

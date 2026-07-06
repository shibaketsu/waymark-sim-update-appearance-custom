import importlib.util

import pytest

from waymark_sim.core.types import GoalSpec, PolygonSpec, World

# tests/ros needs rclpy; skip collection entirely outside the ros env.
if importlib.util.find_spec("rclpy") is None:
    collect_ignore = ["ros"]
from waymark_sim.core.world_index import WorldGeometryIndex
from waymark_sim.gen.common import box_entity, perimeter_walls


def make_toy_world() -> World:
    """10x10 m square room with one 2x1 m box in the north-east quadrant."""
    bounds = (0.0, 0.0, 10.0, 10.0)
    entities = perimeter_walls(bounds, thickness=0.2, height=3.0)
    entities.append(
        box_entity("box_0", "box", pose=(7.0, 7.0, 0.0), width=2.0, depth=1.0, height=1.0)
    )
    navigable = [
        PolygonSpec(
            exterior=((0.2, 0.2), (9.8, 0.2), (9.8, 9.8), (0.2, 9.8)),
            holes=(((6.0, 6.5), (8.0, 6.5), (8.0, 7.5), (6.0, 7.5)),),
        )
    ]
    return World(
        schema_version=1,
        world_id="toy-000000-00000000",
        recipe="toy",
        seed=0,
        config={},
        bounds=bounds,
        entities=entities,
        navigable=navigable,
        regions=[],
        spawn=(2.0, 2.0, 0.0),
        goals=[GoalSpec(pose=(8.0, 2.0, 0.0), radius=0.5)],
        robot_radius=0.30,
    )


@pytest.fixture
def toy_world() -> World:
    return make_toy_world()


@pytest.fixture
def toy_index(toy_world) -> WorldGeometryIndex:
    return WorldGeometryIndex(toy_world)

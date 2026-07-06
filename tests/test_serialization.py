from waymark_sim.core.serialization import (
    world_from_yaml,
    world_to_dict,
    world_to_json,
    world_to_yaml,
)
from waymark_sim.core.types import (
    Entity,
    EntityFlags,
    GraphNodeSpec,
    GraphSpec,
    Instruction,
    Region,
)


def test_roundtrip_toy(toy_world):
    assert world_from_yaml(world_to_yaml(toy_world)) == toy_world


def test_roundtrip_full_features(toy_world):
    """Round-trip with every optional field populated."""
    w = toy_world
    w.entities.append(
        Entity(
            id="vending_001",
            category="vending_machine",
            pose=(2.0, 9.0, -1.5708),
            footprint=((-0.45, -0.3), (0.45, -0.3), (0.45, 0.3), (-0.45, 0.3)),
            height=1.83,
            z_offset=0.1,
            names={"ja": "赤い自販機", "en": "red vending machine"},
            color_rgb=(0.85, 0.1, 0.1),
            texture="vending_red",
            flags=EntityFlags(collidable=True, floorplan_visible=False),
            semantics={"color": "red", "near_region": "entrance"},
            is_landmark=True,
            geom_overrides={"lidar": ((-0.4, -0.25), (0.4, -0.25), (0.4, 0.25), (-0.4, 0.25))},
        )
    )
    w.regions.append(
        Region(
            id="entrance",
            polygon=((0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)),
            names={"ja": "入口", "en": "entrance"},
        )
    )
    w.instruction = Instruction(
        text="Go to the red vending machine near the entrance.",
        lang="en",
        goal_index=0,
        texts={"en": "Go to the red vending machine near the entrance.", "ja": "入口へ"},
    )
    w.nav_graph_hint = GraphSpec(
        nodes=(
            GraphNodeSpec(id="n0", xy=(1.0, 1.0)),
            GraphNodeSpec(id="n1", xy=(2.0, 9.0), kind="landmark_front", entity_id="vending_001"),
        ),
        edges=(("n0", "n1"),),
    )
    w.meta = {"generator_version": "0.1.0", "retries": 0}

    assert world_from_yaml(world_to_yaml(w)) == w


def test_yaml_is_plain_safe(toy_world):
    text = world_to_yaml(toy_world)
    assert "!!python" not in text


def test_json_deterministic(toy_world):
    assert world_to_json(toy_world) == world_to_json(toy_world)
    d = world_to_dict(toy_world)
    assert d["schema_version"] == 1

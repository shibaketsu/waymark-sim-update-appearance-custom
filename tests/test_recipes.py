import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from waymark_sim.gen.generate import generate_world
from waymark_sim.gen.recipes import available_recipes

N_SEEDS = 20


def _navigable_contains(world, xy) -> bool:
    for spec in world.navigable:
        poly = Polygon(spec.exterior, holes=[list(h) for h in spec.holes])
        if poly.contains(Point(xy)):
            return True
    return False


@pytest.mark.parametrize("recipe", available_recipes())
def test_generation_success_and_invariants(recipe):
    for seed in range(N_SEEDS):
        world = generate_world(recipe, seed)

        assert world.instruction is not None
        for lang in ("en", "ja"):
            assert world.instruction.texts[lang].strip()

        assert world.goals, f"{recipe} seed={seed}: no goals"
        goal = world.goal
        assert _navigable_contains(world, goal.pose[:2]), (
            f"{recipe} seed={seed}: goal {goal.entity_id} at {goal.pose[:2]} not navigable"
        )
        assert _navigable_contains(world, world.spawn[:2])

        # Goal entity must exist and be a landmark.
        entity = world.entity(goal.entity_id)
        assert entity.is_landmark


@pytest.mark.parametrize("recipe", available_recipes())
def test_seeds_produce_different_worlds(recipe):
    w0 = generate_world(recipe, 0)
    w1 = generate_world(recipe, 1)
    assert w0.entities != w1.entities or w0.instruction != w1.instruction


@pytest.mark.slow
def test_supermarket_100_seeds():
    retries = []
    for seed in range(100):
        world = generate_world("supermarket", seed)
        retries.append(world.meta["retries"])
    assert np.mean(retries) < 1.0  # nearly all seeds succeed on the first attempt

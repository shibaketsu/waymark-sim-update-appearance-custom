"""World generation pipeline: recipe -> validate -> goal/instruction -> World.

Fully deterministic in (recipe, config, seed): retries draw fresh layouts via
the attempt counter, never from global random state.
"""

from __future__ import annotations

import copy
from collections import OrderedDict
from dataclasses import replace

import waymark_sim
from waymark_sim.core.rng import config_hash, make_world_id, named_rng
from waymark_sim.core.types import World
from waymark_sim.gen.instructions import InstructionGenerator
from waymark_sim.gen.mesh_assets import choose_asset
from waymark_sim.gen.recipes import get_recipe
from waymark_sim.gen.validate import validate_world

MAX_ATTEMPTS = 10

# In-process cache of generated worlds, keyed by (recipe, seed, config hash).
# generate_world() is a pure function of those three, so revisiting a seed
# already seen this process (e.g. cycling a fixed pool of training seeds)
# skips shapely/rasterization/instruction-generation work entirely. Holds
# plain dataclasses/lists/tuples, not images, so a generous size is cheap.
_WORLD_CACHE_SIZE = 256
_world_cache: OrderedDict[tuple[str, int, str], World] = OrderedDict()


def clear_world_cache() -> None:
    """Drop all cached generated worlds (e.g. after editing a recipe in-process)."""
    _world_cache.clear()


class GenerationError(RuntimeError):
    pass


def generate_world(recipe: str, seed: int, config: dict | None = None) -> World:
    recipe_fn, defaults = get_recipe(recipe)
    cfg = {**defaults, **(config or {})}

    cache_key = (recipe, seed, config_hash(cfg))
    cached = _world_cache.get(cache_key)
    if cached is not None:
        _world_cache.move_to_end(cache_key)
        # Always hand back an independent copy: World is a mutable dataclass
        # and "generate, then edit the World in Python" is a documented
        # workflow -- a caller's edit must never leak into the cache.
        world = copy.deepcopy(cached)
    else:
        world = _build_world(recipe, seed, cfg, recipe_fn)
        _world_cache[cache_key] = world
        if len(_world_cache) > _WORLD_CACHE_SIZE:
            _world_cache.popitem(last=False)
        world = copy.deepcopy(world)

    # Mesh-asset choice reads the live manifest (assets/meshes/manifest.yaml),
    # which is mutable independently of (recipe, seed, config) -- tests
    # monkeypatch it, and `pixi run fetch-assets` can add variants mid-session
    # -- so it's re-resolved on every call rather than trusted from the cache.
    # `choose_asset` is a cheap per-entity hash lookup, not layout work.
    world.entities = [
        replace(e, mesh_asset=choose_asset(e.category, e.id, seed)) for e in world.entities
    ]
    return world


def _build_world(recipe: str, seed: int, cfg: dict, recipe_fn) -> World:
    instr_gen = InstructionGenerator()
    failures: list[str] = []

    for attempt in range(MAX_ATTEMPTS):
        world = recipe_fn(seed, cfg, attempt)
        result = validate_world(world, resolution=cfg.get("map_resolution", 0.05))
        if not result.ok:
            failures.append(f"attempt {attempt}: {'; '.join(result.reasons)}")
            continue

        world.goals = [world.goals[i] for i in result.reachable_goal_indices]
        instruction = instr_gen.generate(
            world, named_rng(seed, "instruction", attempt), primary_lang=cfg.get("lang", "en")
        )
        if instruction is None:
            failures.append(f"attempt {attempt}: no unambiguous instruction")
            continue

        world.instruction = instruction
        world.world_id = make_world_id(recipe, seed, cfg)
        world.meta.update(retries=attempt, generator_version=waymark_sim.__version__)
        return world

    raise GenerationError(f"{recipe} seed={seed} failed after {MAX_ATTEMPTS} attempts: {failures}")

"""World generation pipeline: recipe -> validate -> goal/instruction -> World.

Fully deterministic in (recipe, config, seed): retries draw fresh layouts via
the attempt counter, never from global random state.
"""

from __future__ import annotations

from dataclasses import replace

import waymark_sim
from waymark_sim.core.rng import make_world_id, named_rng
from waymark_sim.core.types import World
from waymark_sim.gen.instructions import InstructionGenerator
from waymark_sim.gen.mesh_assets import choose_asset
from waymark_sim.gen.recipes import get_recipe
from waymark_sim.gen.validate import validate_world

MAX_ATTEMPTS = 10


class GenerationError(RuntimeError):
    pass


def generate_world(recipe: str, seed: int, config: dict | None = None) -> World:
    recipe_fn, defaults = get_recipe(recipe)
    cfg = {**defaults, **(config or {})}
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

        # Deterministic post-pass (crc32, no RNG stream consumed): assign a
        # textured mesh-asset variant to entities whose category has assets.
        world.entities = [
            replace(e, mesh_asset=choose_asset(e.category, e.id, seed)) for e in world.entities
        ]

        world.instruction = instruction
        world.world_id = make_world_id(recipe, seed, cfg)
        world.meta.update(retries=attempt, generator_version=waymark_sim.__version__)
        return world

    raise GenerationError(f"{recipe} seed={seed} failed after {MAX_ATTEMPTS} attempts: {failures}")

"""Recipe registry. A recipe builds a raw World from (seed, config, attempt)."""

from __future__ import annotations

from collections.abc import Callable

from waymark_sim.core.types import World

RecipeFn = Callable[[int, dict, int], World]

_RECIPES: dict[str, tuple[RecipeFn, dict]] = {}


def register(name: str, defaults: dict):
    def deco(fn: RecipeFn) -> RecipeFn:
        _RECIPES[name] = (fn, defaults)
        return fn

    return deco


def get_recipe(name: str) -> tuple[RecipeFn, dict]:
    if name not in _RECIPES:
        raise KeyError(f"unknown recipe {name!r}; available: {sorted(_RECIPES)}")
    return _RECIPES[name]


def available_recipes() -> list[str]:
    return sorted(_RECIPES)


# Import recipe modules so they register themselves.
from waymark_sim.gen.recipes import mall, plaza, supermarket  # noqa: E402, F401

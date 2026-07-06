"""Language instruction generation from world semantics.

A goal landmark is referred to by one of four reference patterns (plain,
colored, near-region, next-to-landmark). A reference is only used when it
matches exactly one landmark in the world, so instructions are always
unambiguous. The generator returns None when no goal has an unambiguous
reference; world generation then retries with a different layout.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from shapely.geometry import Point, Polygon

from waymark_sim.core.types import Entity, Instruction, World
from waymark_sim.gen.catalog import ASSETS_DIR, default_catalog

REGION_NEAR_DIST = 3.0  # landmark counts as "near" a region within this distance
NEXT_TO_DIST = 4.0  # landmark counts as "next to" another within this distance


@lru_cache(maxsize=1)
def default_templates() -> dict:
    path = ASSETS_DIR / "catalog" / "instructions.yaml"
    return yaml.safe_load(Path(path).read_text())["langs"]


def _base_name(entity: Entity, lang: str) -> str:
    return entity.names.get(lang) or entity.names.get("en") or entity.category


def _color_names(entity: Entity, lang: str) -> str | None:
    """Localized color adjective from the catalog for entity's color key."""
    color = entity.semantics.get("color")
    if color is None:
        return None
    spec = default_catalog().categories.get(entity.category)
    if spec is None:
        return None
    for choice in spec.color_choices:
        if choice.key == color:
            return choice.names.get(lang) or choice.names.get("en")
    return None


class InstructionGenerator:
    def __init__(self, templates: dict | None = None):
        self.templates = templates or default_templates()

    # -- reference matching ----------------------------------------------------

    @staticmethod
    def _same_name(a: Entity, b: Entity) -> bool:
        return _base_name(a, "en") == _base_name(b, "en")

    def _matches(self, desc: tuple, entity: Entity, goal: Entity, world: World) -> bool:
        kind = desc[0]
        if not self._same_name(entity, goal):
            return False
        if kind == "plain":
            return True
        if kind == "colored":
            return entity.semantics.get("color") == desc[1]
        if kind == "region":
            region = next(r for r in world.regions if r.id == desc[1])
            poly = Polygon(region.polygon)
            return poly.distance(Point(entity.pose[:2])) <= REGION_NEAR_DIST
        if kind == "next_to":
            other = world.entity(desc[1])
            d = np.hypot(entity.pose[0] - other.pose[0], entity.pose[1] - other.pose[1])
            return entity.id != other.id and d <= NEXT_TO_DIST
        raise ValueError(kind)

    def _is_unambiguous(self, desc: tuple, goal: Entity, world: World) -> bool:
        matches = [lm for lm in world.landmarks if self._matches(desc, lm, goal, world)]
        return len(matches) == 1 and matches[0].id == goal.id

    # -- candidate references ----------------------------------------------------

    def _candidates(self, goal: Entity, world: World) -> list[tuple]:
        cands: list[tuple] = [("plain",)]
        if goal.semantics.get("color"):
            cands.append(("colored", goal.semantics["color"]))
        gx, gy = goal.pose[0], goal.pose[1]
        for region in world.regions:
            if Polygon(region.polygon).distance(Point(gx, gy)) <= REGION_NEAR_DIST:
                cands.append(("region", region.id))
        for other in world.landmarks:
            if other.id == goal.id or self._same_name(other, goal):
                continue
            if np.hypot(gx - other.pose[0], gy - other.pose[1]) <= NEXT_TO_DIST:
                # The anchor itself must be plainly unique.
                if self._is_unambiguous(("plain",), other, world):
                    cands.append(("next_to", other.id))
        return [c for c in cands if self._is_unambiguous(c, goal, world)]

    def _render_ref(self, desc: tuple, goal: Entity, world: World, lang: str) -> str:
        t = self.templates[lang]
        name = _base_name(goal, lang)
        kind = desc[0]
        if kind == "plain":
            return t["ref_plain"].format(name=name)
        if kind == "colored":
            return t["ref_colored"].format(color=_color_names(goal, lang), name=name)
        if kind == "region":
            region = next(r for r in world.regions if r.id == desc[1])
            return t["ref_region"].format(name=name, region=region.name(lang))
        if kind == "next_to":
            other = world.entity(desc[1])
            other_ref = t["ref_plain"].format(name=_base_name(other, lang))
            return t["ref_next_to"].format(name=name, other=other_ref)
        raise ValueError(kind)

    # -- public API ---------------------------------------------------------------

    def generate(
        self,
        world: World,
        rng: np.random.Generator,
        primary_lang: str = "en",
        langs: tuple[str, ...] = ("en", "ja"),
    ) -> Instruction | None:
        """Pick a describable goal and build the instruction in all `langs`."""
        goal_order = rng.permutation(len(world.goals))
        for gi in goal_order:
            goal_spec = world.goals[int(gi)]
            if goal_spec.entity_id is None:
                continue
            goal = world.entity(goal_spec.entity_id)
            cands = self._candidates(goal, world)
            if not cands:
                continue
            desc = cands[int(rng.integers(len(cands)))]
            texts = {}
            for lang in langs:
                goto = self.templates[lang]["goto"]
                template = goto[int(rng.integers(len(goto)))]
                texts[lang] = template.format(ref=self._render_ref(desc, goal, world, lang))
            return Instruction(
                text=texts[primary_lang],
                lang=primary_lang,
                goal_index=int(gi),
                texts=texts,
            )
        return None

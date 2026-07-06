"""Mall recipe: perimeter walls, store banks, island blocks, pillar grid,
corridor furniture (default 60 x 40 m, entrance on the south wall).

    +---------------------------------------------------+ north
    | [store][store][store][store][store][store][store] |
    |     north corridor   (pillars, benches, ...)      |
    |   +----------+    center    +----------+          |
    |   |  island  |    court     |  island  |          |
    |   +----------+              +----------+          |
    |     south corridor                                 |
    | [store][store][store]  ==door==  [store][store]   |
    +---------------------------------------------------+ south

No nav_graph_hint: the mall exercises the generic skeleton fallback.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import box as shapely_box

from waymark_sim.core.rng import named_rng
from waymark_sim.core.types import Entity, EntityFlags, Region, World
from waymark_sim.gen.catalog import default_catalog
from waymark_sim.gen.common import box_entity, goal_in_front, navigable_from_entities
from waymark_sim.gen.recipes import register

DEFAULTS = {
    "width": 60.0,
    "depth": 40.0,
    "wall_thickness": 0.3,
    "store_depth": 6.0,
    "n_north_stores": 7,
    "n_furniture": 10,
    "robot_radius": 0.30,
    "map_resolution": 0.05,
    "lang": "en",
}

# (key, en, ja, accent RGB)
GENRES = [
    ("cafe", "cafe", "カフェ", (0.72, 0.55, 0.40)),
    ("bookstore", "bookstore", "書店", (0.55, 0.62, 0.72)),
    ("pharmacy", "pharmacy", "薬局", (0.60, 0.78, 0.66)),
    ("clothing", "clothing store", "衣料品店", (0.80, 0.65, 0.72)),
    ("toys", "toy store", "おもちゃ屋", (0.85, 0.72, 0.45)),
    ("electronics", "electronics store", "家電店", (0.58, 0.66, 0.80)),
    ("bakery", "bakery", "ベーカリー", (0.86, 0.76, 0.55)),
    ("flowers", "flower shop", "花屋", (0.70, 0.80, 0.58)),
    ("shoes", "shoe store", "靴屋", (0.70, 0.58, 0.48)),
    ("sports", "sports store", "スポーツ用品店", (0.52, 0.72, 0.78)),
    ("jewelry", "jewelry store", "宝石店", (0.80, 0.74, 0.58)),
    ("mobile", "mobile shop", "携帯ショップ", (0.64, 0.64, 0.74)),
    ("pets", "pet shop", "ペットショップ", (0.76, 0.68, 0.52)),
    ("games", "game center", "ゲームセンター", (0.62, 0.56, 0.76)),
    ("restaurant", "restaurant", "レストラン", (0.78, 0.58, 0.50)),
    ("food", "food court", "フードコート", (0.82, 0.68, 0.48)),
]

_INVISIBLE = EntityFlags(
    collidable=True, lidar_visible=False, camera_visible=False, floorplan_visible=False
)


def _store(entity_id, genre, cx, cy, yaw, width_along_wall, depth, spec):
    key, en, ja, accent = genre
    return box_entity(
        entity_id,
        "store",
        (cx, cy, yaw),  # local +x = front (faces the corridor)
        depth,
        width_along_wall,
        height=spec.height,
        color_rgb=tuple(accent),
        texture=spec.texture,
        names={"en": en, "ja": ja},
        semantics={"genre": key},
        is_landmark=True,
    )


@register("mall", DEFAULTS)
def build(seed: int, cfg: dict, attempt: int = 0) -> World:
    rng_sem = named_rng(seed, "semantics", attempt)
    rng_layout = named_rng(seed, "layout", attempt)
    rng_spawn = named_rng(seed, "spawn", attempt)
    cat = default_catalog()

    w, d, t = cfg["width"], cfg["depth"], cfg["wall_thickness"]
    sd = float(cfg["store_depth"])
    entities: list[Entity] = []
    wall = cat.spec("wall")
    wall_kw = dict(height=wall.height, color_rgb=wall.color_rgb, texture=wall.texture)

    # -- walls + south entrance -------------------------------------------------
    door_x0, door_x1 = w / 2 - 2.5, w / 2 + 2.5
    entities += [
        box_entity("wall_n", "wall", (w / 2, d - t / 2, 0.0), w, t, **wall_kw),
        box_entity("wall_w", "wall", (t / 2, d / 2, 0.0), t, d - 2 * t, **wall_kw),
        box_entity("wall_e", "wall", (w - t / 2, d / 2, 0.0), t, d - 2 * t, **wall_kw),
        box_entity("wall_s0", "wall", (door_x0 / 2, t / 2, 0.0), door_x0, t, **wall_kw),
        box_entity("wall_s1", "wall", ((door_x1 + w) / 2, t / 2, 0.0), w - door_x1, t, **wall_kw),
        box_entity(
            "door_barrier",
            "barrier",
            (w / 2, t / 2, 0.0),
            door_x1 - door_x0,
            t,
            height=cat.spec("barrier").height,
            flags=_INVISIBLE,
        ),
    ]

    # -- stores -------------------------------------------------------------------
    store_spec = cat.spec("store")
    n_north = int(cfg["n_north_stores"])
    genre_idx = list(rng_sem.permutation(len(GENRES)))
    gi = 0

    def next_genre():
        nonlocal gi
        genre = GENRES[genre_idx[gi % len(genre_idx)]]
        gi += 1
        return genre

    # North bank: n_north units across the full width, front south.
    unit_w = (w - 2 * t) / n_north
    for i in range(n_north):
        cx = t + unit_w * (i + 0.5)
        entities.append(
            _store(
                f"store_n{i}", next_genre(), cx, d - t - sd / 2, -np.pi / 2, unit_w, sd, store_spec
            )
        )
    # South banks flanking the entrance, front north.
    for side, (x0, x1) in (("w", (t, door_x0 - 2.0)), ("e", (door_x1 + 2.0, w - t))):
        n_units = 3
        uw = (x1 - x0) / n_units
        for i in range(n_units):
            cx = x0 + uw * (i + 0.5)
            entities.append(
                _store(
                    f"store_s{side}{i}", next_genre(), cx, t + sd / 2, np.pi / 2, uw, sd, store_spec
                )
            )
    # Two central island blocks, each split into a west-facing and east-facing store.
    isl_y0, isl_y1 = 15.0, 25.0
    for j, (ix0, ix1) in enumerate(((10.0, 26.0), (34.0, 50.0))):
        half = (ix1 - ix0) / 2
        cy = (isl_y0 + isl_y1) / 2
        entities.append(
            _store(
                f"store_i{j}w",
                next_genre(),
                ix0 + half / 2,
                cy,
                np.pi,
                isl_y1 - isl_y0,
                half,
                store_spec,
            )
        )
        entities.append(
            _store(
                f"store_i{j}e",
                next_genre(),
                ix1 - half / 2,
                cy,
                0.0,
                isl_y1 - isl_y0,
                half,
                store_spec,
            )
        )

    # -- pillar grid in corridors ----------------------------------------------------
    pillar = cat.spec("pillar")
    k = 0
    for py in (10.5, 29.5):
        for px in np.linspace(6.0, w - 6.0, 7):
            entities.append(
                box_entity(
                    f"pillar_{k}",
                    "pillar",
                    (float(px), py, 0.0),
                    0.5,
                    0.5,
                    height=pillar.height,
                    color_rgb=pillar.color_rgb,
                    texture=pillar.texture,
                )
            )
            k += 1

    # -- corridor furniture ------------------------------------------------------------
    # Sampled inside corridor bands, away from store fronts and pillars.
    bands = [
        (8.0, w - 8.0, 8.5, 12.5),  # south corridor
        (8.0, w - 8.0, 27.5, 31.5),  # north corridor
        (27.5, 32.5, 9.0, 31.0),  # center court (between islands)
    ]
    furniture_defs = [
        ("bench", 1.6, 0.5),
        ("planter", 0.7, 0.7),
        ("info_board", 1.2, 0.35),
        ("vending_machine", 0.65, 0.9),
        ("kiosk", 2.0, 2.0),
    ]
    n_furn = int(cfg["n_furniture"])
    placed: list[tuple[float, float, float]] = []  # (x, y, min_sep)
    for i in range(n_furn):
        fkind, fw, fd = furniture_defs[int(rng_layout.integers(len(furniture_defs)))]
        spec = cat.spec(fkind)
        band = bands[int(rng_layout.integers(len(bands)))]
        for _try in range(20):
            fx = float(rng_layout.uniform(band[0], band[1]))
            fy = float(rng_layout.uniform(band[2], band[3]))
            if all(np.hypot(fx - px, fy - py) > sep + 2.5 for px, py, sep in placed) and all(
                np.hypot(fx - float(qx), fy - qy) > 2.0
                for qy in (10.5, 29.5)
                for qx in np.linspace(6.0, w - 6.0, 7)
            ):
                break
        else:
            continue
        placed.append((fx, fy, max(fw, fd)))
        yaw = float(rng_layout.choice([0.0, np.pi / 2, np.pi, -np.pi / 2]))
        kwargs: dict = {"texture": spec.texture}
        if spec.color_choices:
            color = spec.color_choices[int(rng_sem.integers(len(spec.color_choices)))]
            kwargs["color_rgb"] = color.rgb
            kwargs["semantics"] = {"color": color.key}
        else:
            kwargs["color_rgb"] = spec.color_rgb
        entities.append(
            box_entity(
                f"{fkind}_{i}",
                fkind,
                (fx, fy, yaw),
                fw,
                fd,
                height=spec.height,
                names=dict(spec.names),
                is_landmark=spec.landmark,
                **kwargs,
            )
        )

    # -- regions --------------------------------------------------------------------------
    regions = [
        Region(
            id="entrance",
            polygon=((w / 2 - 4, t), (w / 2 + 4, t), (w / 2 + 4, 7.5), (w / 2 - 4, 7.5)),
            names={"en": "entrance", "ja": "入口"},
        ),
        Region(
            id="center_court",
            polygon=(
                (26.5, isl_y0 - 1),
                (33.5, isl_y0 - 1),
                (33.5, isl_y1 + 1),
                (26.5, isl_y1 + 1),
            ),
            names={"en": "center court", "ja": "センターコート"},
        ),
        Region(
            id="north_corridor",
            polygon=((t, 25.5), (w - t, 25.5), (w - t, d - t - sd), (t, d - t - sd)),
            names={"en": "north corridor", "ja": "北通路"},
        ),
        Region(
            id="south_corridor",
            polygon=((t, sd + 0.5), (w - t, sd + 0.5), (w - t, 14.5), (t, 14.5)),
            names={"en": "south corridor", "ja": "南通路"},
        ),
    ]

    # -- navigable / spawn / goals ------------------------------------------------------------
    interior = shapely_box(t, t, w - t, d - t)
    navigable = navigable_from_entities(interior, entities)
    robot_radius = float(cfg["robot_radius"])
    spawn = (
        w / 2 + float(rng_spawn.uniform(-1.0, 1.0)),
        2.0 + float(rng_spawn.uniform(-0.3, 0.3)),
        np.pi / 2,
    )
    goals = [goal_in_front(e, robot_radius) for e in entities if e.is_landmark]

    return World(
        schema_version=1,
        world_id="",
        recipe="mall",
        seed=seed,
        config=dict(cfg),
        bounds=(0.0, 0.0, w, d),
        entities=entities,
        navigable=navigable,
        regions=regions,
        spawn=spawn,
        goals=goals,
        robot_radius=robot_radius,
    )

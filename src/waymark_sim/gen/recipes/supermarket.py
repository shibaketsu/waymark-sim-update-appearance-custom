"""Supermarket recipe: regular shelf aisles, checkout row, wall fridges.

Layout (default 30 x 20 m, entrance on the south wall):

    +--------------------------------------------------+  north
    | plant  [fridge] [fridge] [fridge] [fridge] plant |
    |            back aisle                            |
    | s  ||  ||  ||  ||  ||  ||     <- shelf rows      |
    | v  ||  ||  ||  ||  ||  ||        (N-S aisles,    |
    | c  ||  ||  ||  ||  ||  ||         mid cross      |
    |    ||  ||  ||  ||  ||  ||         corridor)      |
    |    [endcap bins at some row ends]                |
    | cart  [chk] [chk] [chk] [chk]    vend vend atm   |
    |  == door ==                                      |  south
    +--------------------------------------------------+

Aisle width is guaranteed constructively:
(block_width - n_rows * shelf_depth) / (n_rows + 1) >= min_aisle_width.

Entity front convention: local +x faces the open space (used for goal poses).
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import box as shapely_box

from waymark_sim.core.rng import named_rng
from waymark_sim.core.types import (
    Entity,
    GraphNodeSpec,
    GraphSpec,
    Region,
    World,
)
from waymark_sim.gen.catalog import default_catalog
from waymark_sim.gen.common import (
    box_entity,
    goal_in_front,
    navigable_from_entities,
    place_clutter,
    random_free_pose,
)
from waymark_sim.gen.recipes import register

DEFAULTS = {
    "n_clutter": 5,
    "width": 30.0,
    "depth": 20.0,
    "wall_thickness": 0.2,
    "n_shelf_rows": 6,
    "shelf_depth": 1.0,
    "min_aisle_width": 1.6,
    "n_checkouts": 4,
    "n_vending": 2,
    "n_fridges": 4,
    "n_endcaps": 2,
    "robot_radius": 0.30,
    "map_resolution": 0.05,
    "lang": "en",
}

CLUTTER_SPECS = [
    ("trash_bin", 0.5, 0.5, 0.9),
    ("wet_floor_sign", 0.42, 0.42, 0.65),
]
CLUTTER_HOSTS = ("shelf", "fridge_case")

# (key, en, ja, floormap accent RGB)
DEPARTMENTS = [
    ("produce", "produce", "青果", (0.55, 0.75, 0.45)),
    ("bakery", "bakery", "パン", (0.85, 0.70, 0.45)),
    ("snacks", "snacks", "菓子", (0.85, 0.60, 0.60)),
    ("beverages", "beverages", "飲料", (0.55, 0.65, 0.85)),
    ("household", "household goods", "日用品", (0.70, 0.70, 0.75)),
    ("dairy", "dairy", "乳製品", (0.90, 0.88, 0.75)),
    ("frozen", "frozen food", "冷凍食品", (0.65, 0.80, 0.88)),
    ("condiments", "condiments", "調味料", (0.80, 0.68, 0.50)),
]

FRIDGE_CONTENTS = [
    ("dairy", "dairy fridge", "乳製品の冷蔵ケース"),
    ("frozen", "frozen fridge", "冷凍の冷蔵ケース"),
    ("drinks", "drinks fridge", "飲み物の冷蔵ケース"),
    ("meat", "meat fridge", "精肉の冷蔵ケース"),
]


@register("supermarket", DEFAULTS)
def build(seed: int, cfg: dict, attempt: int = 0) -> World:
    rng_sem = named_rng(seed, "semantics", attempt)
    rng_layout = named_rng(seed, "layout", attempt)
    rng_spawn = named_rng(seed, "spawn", attempt)
    cat = default_catalog()

    w, d, t = cfg["width"], cfg["depth"], cfg["wall_thickness"]
    wall = cat.spec("wall")
    entities: list[Entity] = []

    # -- walls with a closed entrance door on the south wall ------------------------
    door_x0, door_x1 = 2.2, 4.2
    wall_kw = dict(height=wall.height, color_rgb=wall.color_rgb, texture=wall.texture)
    entities += [
        box_entity("wall_n", "wall", (w / 2, d - t / 2, 0.0), w, t, **wall_kw),
        box_entity("wall_w", "wall", (t / 2, d / 2, 0.0), t, d - 2 * t, **wall_kw),
        box_entity("wall_e", "wall", (w - t / 2, d / 2, 0.0), t, d - 2 * t, **wall_kw),
        box_entity("wall_s0", "wall", (door_x0 / 2, t / 2, 0.0), door_x0, t, **wall_kw),
        box_entity("wall_s1", "wall", ((door_x1 + w) / 2, t / 2, 0.0), w - door_x1, t, **wall_kw),
        # Opaque closed door: camera, LiDAR and collision agree the entrance is blocked.
        box_entity(
            "entrance_door",
            "door",
            ((door_x0 + door_x1) / 2, t / 2, 0.0),
            door_x1 - door_x0,
            t,
            height=wall.height,
            color_rgb=(0.25, 0.35, 0.42),
            texture="metal",
            names={"en": "closed entrance door", "ja": "閉じた入口ドア"},
            semantics={"state": "closed"},
        ),
    ]

    # -- shelf rows -------------------------------------------------------------
    n_rows = int(cfg["n_shelf_rows"])
    sd = float(cfg["shelf_depth"])
    xb0, xb1 = 4.5, w - 4.5
    aisle = (xb1 - xb0 - n_rows * sd) / (n_rows + 1)
    if aisle < cfg["min_aisle_width"]:
        raise ValueError(
            f"aisle width {aisle:.2f} < min {cfg['min_aisle_width']}: "
            f"reduce n_shelf_rows or widen the store"
        )
    y_lo, y_hi = 7.0, d - 3.5  # shelf block extent (16.5 for d=20)
    y_mid = (y_lo + y_hi) / 2
    cross_half = 1.0  # mid cross-corridor half width
    shelf_spec = cat.spec("shelf")
    dep_idx = rng_sem.choice(len(DEPARTMENTS), size=n_rows, replace=False)
    shelf_rows_x = []
    for i in range(n_rows):
        x_i = xb0 + aisle * (i + 1) + sd * (i + 0.5)
        shelf_rows_x.append(x_i)
        key, en, ja, accent = DEPARTMENTS[int(dep_idx[i])]
        for suffix, (ya, yb) in (
            ("a", (y_lo, y_mid - cross_half)),
            ("b", (y_mid + cross_half, y_hi)),
        ):
            entities.append(
                box_entity(
                    f"shelf_{i}{suffix}",
                    "shelf",
                    (x_i, (ya + yb) / 2, np.pi / 2),  # front +x -> east aisle side
                    yb - ya,  # local x = row length (rotated 90 deg)
                    sd,
                    height=shelf_spec.height,
                    color_rgb=tuple(accent),
                    texture=shelf_spec.texture,
                    names={"en": f"{en} shelf", "ja": f"{ja}の棚"},
                    semantics={"department": key, "row": str(i)},
                    is_landmark=suffix == "a",  # one goal-able half per department
                )
            )

    # -- checkout row -------------------------------------------------------------
    chk = cat.spec("checkout")
    n_chk = int(cfg["n_checkouts"])
    for i, cx in enumerate(np.linspace(8.0, 20.0, n_chk)):
        entities.append(
            box_entity(
                f"checkout_{i}",
                "checkout",
                (float(cx), 3.5, np.pi / 2),  # long side along y, front north
                2.0,
                0.6,
                height=chk.height,
                color_rgb=chk.color_rgb,
                texture=chk.texture,
                names=dict(chk.names),
            )
        )

    # -- wall fridges (north), landmarks ------------------------------------------
    fr = cat.spec("fridge_case")
    n_fr = int(cfg["n_fridges"])
    contents_idx = rng_sem.permutation(len(FRIDGE_CONTENTS))[:n_fr]
    for i, fx in enumerate(np.linspace(6.0, w - 6.0, n_fr)):
        key, en, ja = FRIDGE_CONTENTS[int(contents_idx[i])]
        entities.append(
            box_entity(
                f"fridge_{i}",
                "fridge_case",
                (float(fx), d - t - 0.4, -np.pi / 2),  # against north wall, front south
                0.8,
                3.0,
                height=fr.height,
                color_rgb=fr.color_rgb,
                texture=fr.texture,
                names={"en": en, "ja": ja},
                semantics={"content": key},
                is_landmark=True,
            )
        )

    # -- south-east appliances: vending machines + ATM ----------------------------
    vend = cat.spec("vending_machine")
    n_vend = min(int(cfg["n_vending"]), len(vend.color_choices))
    color_idx = rng_sem.choice(len(vend.color_choices), size=n_vend, replace=False)
    for i in range(n_vend):
        color = vend.color_choices[int(color_idx[i])]
        vx = 22.5 + 1.6 * i
        entities.append(
            box_entity(
                f"vending_{i}",
                "vending_machine",
                (vx, t + 0.33, np.pi / 2),  # against south wall, front north
                0.65,
                0.9,
                height=vend.height,
                color_rgb=color.rgb,
                texture=vend.texture,
                names=dict(vend.names),
                semantics={"color": color.key},
                is_landmark=True,
            )
        )
    atm = cat.spec("atm")
    entities.append(
        box_entity(
            "atm_0",
            "atm",
            (27.2, t + 0.3, np.pi / 2),
            0.6,
            0.7,
            height=atm.height,
            color_rgb=atm.color_rgb,
            texture=atm.texture,
            names=dict(atm.names),
            is_landmark=True,
        )
    )

    # -- west wall: cart area + service counter ------------------------------------
    cart = cat.spec("cart_area")
    entities.append(
        box_entity(
            "cart_area_0",
            "cart_area",
            (t + 0.6, 2.5, 0.0),  # front east
            1.2,
            2.0,
            height=cart.height,
            color_rgb=cart.color_rgb,
            texture=cart.texture,
            names=dict(cart.names),
            is_landmark=True,
        )
    )
    svc = cat.spec("service_counter")
    entities.append(
        box_entity(
            "service_counter_0",
            "service_counter",
            (t + 0.35, 6.5, 0.0),
            0.7,
            3.0,
            height=svc.height,
            color_rgb=svc.color_rgb,
            texture=svc.texture,
            names=dict(svc.names),
            is_landmark=True,
        )
    )

    # -- endcap promo bins at random shelf row south ends ---------------------------
    promo = cat.spec("promo_bin")
    n_endcaps = min(int(cfg["n_endcaps"]), n_rows, len(promo.color_choices))
    rows = rng_layout.choice(n_rows, size=n_endcaps, replace=False)
    bin_colors = rng_layout.choice(len(promo.color_choices), size=n_endcaps, replace=False)
    for j in range(n_endcaps):
        x_i = shelf_rows_x[int(rows[j])]
        color = promo.color_choices[int(bin_colors[j])]
        entities.append(
            box_entity(
                f"promo_bin_{j}",
                "promo_bin",
                (x_i, y_lo - 0.35, -np.pi / 2),  # flush to row start, front south
                0.7,
                0.7,
                height=promo.height,
                color_rgb=color.rgb,
                texture=promo.texture,
                names=dict(promo.names),
                semantics={"color": color.key},
                is_landmark=True,
            )
        )

    # -- corner plants ---------------------------------------------------------------
    plant = cat.spec("plant")
    corner_plants = (
        ("plant_0", (t + 0.25, d - t - 0.25), -np.pi / 4),  # NW corner, front faces SE
        ("plant_1", (w - t - 0.25, d - t - 0.25), -3 * np.pi / 4),  # NE corner, front faces SW
    )
    for pid, (px, py), yaw in corner_plants:
        entities.append(
            box_entity(
                pid,
                "plant",
                (px, py, yaw),
                0.5,
                0.5,
                height=plant.height,
                color_rgb=plant.color_rgb,
                texture=plant.texture,
                names=dict(plant.names),
                is_landmark=True,
            )
        )

    # -- regions -----------------------------------------------------------------------
    regions = [
        Region(
            id="entrance",
            polygon=((1.7, t), (4.7, t), (4.7, 2.6), (1.7, 2.6)),
            names={"en": "entrance", "ja": "入口"},
        ),
        Region(
            id="checkout_area",
            polygon=((6.5, 2.2), (21.5, 2.2), (21.5, 4.8), (6.5, 4.8)),
            names={"en": "checkout area", "ja": "レジ"},
        ),
        Region(
            id="back_aisle",
            polygon=((t, y_hi + 0.1), (w - t, y_hi + 0.1), (w - t, d - t - 0.8), (t, d - t - 0.8)),
            names={"en": "back aisle", "ja": "奥の通路"},
        ),
    ]

    # -- navigable / spawn / goals --------------------------------------------------------
    interior = shapely_box(t, t, w - t, d - t)
    robot_radius = float(cfg["robot_radius"])
    spawn = random_free_pose(interior, entities, rng_spawn, robot_radius)
    # Floor clutter last, on its own RNG substream so every draw above
    # stays byte-identical and existing layouts do not move. Keep clear of the
    # spawn point too, or clutter could be placed on top of it.
    entities.extend(
        place_clutter(
            entities,
            interior,
            named_rng(seed, "clutter", attempt),
            robot_radius,
            CLUTTER_SPECS,
            int(cfg["n_clutter"]),
            CLUTTER_HOSTS,
            avoid=[
                spawn[:2],
                *[goal_in_front(e, robot_radius).pose[:2] for e in entities if e.is_landmark],
            ],
        )
    )
    navigable = navigable_from_entities(interior, entities)
    goals = [goal_in_front(e, robot_radius) for e in entities if e.is_landmark]

    # -- structural nav graph hint: corridor grid ------------------------------------
    # Verticals: west/east open corridors + every aisle center between shelf rows.
    aisle_centers = [xb0 + aisle * (i + 0.5) + sd * i for i in range(n_rows + 1)]
    xs = [2.5, *aisle_centers, w - 1.5]
    y_south = (4.5 + y_lo) / 2  # between checkout row and shelf block
    y_north = (y_hi + (d - t - 0.8)) / 2  # between shelf block and fridge faces
    ys = [y_south, y_mid, y_north]
    y_ent = 1.4  # entrance corridor, in front of checkouts/vending

    nodes = [
        GraphNodeSpec(id=f"h{ix}_{iy}", xy=(float(x), float(y)))
        for ix, x in enumerate(xs)
        for iy, y in enumerate(ys)
    ]
    nodes += [
        GraphNodeSpec(id="e0", xy=(float(xs[0]), y_ent)),
        GraphNodeSpec(id="e1", xy=(float(xs[-1]), y_ent)),
    ]
    edges: list[tuple[str, str]] = []
    for ix in range(len(xs)):
        for iy in range(len(ys) - 1):
            edges.append((f"h{ix}_{iy}", f"h{ix}_{iy + 1}"))
    for iy in range(len(ys)):
        for ix in range(len(xs) - 1):
            edges.append((f"h{ix}_{iy}", f"h{ix + 1}_{iy}"))
    edges += [("e0", "e1"), ("e0", "h0_0"), ("e1", f"h{len(xs) - 1}_0")]
    hint = GraphSpec(nodes=tuple(nodes), edges=tuple(edges))

    return World(
        schema_version=1,
        world_id="",  # filled by generate_world
        recipe="supermarket",
        seed=seed,
        config=dict(cfg),
        bounds=(0.0, 0.0, w, d),
        entities=entities,
        navigable=navigable,
        regions=regions,
        spawn=spawn,
        goals=goals,
        robot_radius=robot_radius,
        nav_graph_hint=hint,
    )

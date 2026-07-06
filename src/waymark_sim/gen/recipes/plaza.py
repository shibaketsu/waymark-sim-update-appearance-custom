"""Outdoor plaza recipe (default 80 x 60 m): buildings around the perimeter,
central fountain, paved paths, flower beds, trees, benches, lamps.

No perimeter walls: invisible barriers keep the robot inside the bounds and
LiDAR sees only real obstacles (long ranges outdoors). Paved paths are
non-collidable ground decals (camera / floor map only). Outdoor overrides:
lidar_range_max = 30 m, map_resolution = 0.1 m.

No nav_graph_hint: uses the generic skeleton fallback.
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
    "width": 80.0,
    "depth": 60.0,
    "n_trees": 10,
    "n_benches": 6,
    "robot_radius": 0.30,
    "map_resolution": 0.1,
    "lidar_range_max": 30.0,
    "outdoor": True,
    "lang": "en",
}

_BARRIER = EntityFlags(
    collidable=True, lidar_visible=False, camera_visible=False, floorplan_visible=False
)
_DECAL = EntityFlags(
    collidable=False, lidar_visible=False, camera_visible=True, floorplan_visible=True
)


def _regular_polygon(radius: float, n: int = 8) -> tuple[tuple[float, float], ...]:
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return tuple((float(radius * np.cos(a)), float(radius * np.sin(a))) for a in ang)


@register("plaza", DEFAULTS)
def build(seed: int, cfg: dict, attempt: int = 0) -> World:
    rng_sem = named_rng(seed, "semantics", attempt)
    rng_layout = named_rng(seed, "layout", attempt)
    rng_spawn = named_rng(seed, "spawn", attempt)
    cat = default_catalog()

    w, d = cfg["width"], cfg["depth"]
    cx0, cy0 = w / 2, d / 2  # plaza center
    entities: list[Entity] = []

    # -- invisible perimeter barriers ----------------------------------------------
    bt = 0.2
    barrier_kw = dict(height=2.0, flags=_BARRIER)
    entities += [
        box_entity("border_s", "barrier", (w / 2, bt / 2, 0.0), w, bt, **barrier_kw),
        box_entity("border_n", "barrier", (w / 2, d - bt / 2, 0.0), w, bt, **barrier_kw),
        box_entity("border_w", "barrier", (bt / 2, d / 2, 0.0), bt, d - 2 * bt, **barrier_kw),
        box_entity("border_e", "barrier", (w - bt / 2, d / 2, 0.0), bt, d - 2 * bt, **barrier_kw),
    ]

    # -- paved paths (ground decals, non-collidable) ----------------------------------
    path_spec = cat.spec("path")
    path_kw = dict(
        height=path_spec.height,
        color_rgb=path_spec.color_rgb,
        texture=path_spec.texture,
        flags=_DECAL,
    )
    entities += [
        box_entity("path_ns", "path", (cx0, cy0, 0.0), 5.0, d - 4.0, **path_kw),
        box_entity("path_ew", "path", (cx0, cy0, 0.0), w - 4.0, 5.0, **path_kw),
        box_entity("path_ring", "path", (cx0, cy0, np.pi / 4), 22.0, 22.0, **path_kw),
    ]

    # -- buildings around the perimeter -------------------------------------------------
    bld = cat.spec("building")
    slots = []
    for bx in np.linspace(10.0, w - 10.0, 5):
        slots.append((float(bx), d - 5.5, -np.pi / 2))  # north edge, front south
    for bx in np.linspace(12.0, w - 12.0, 4):
        slots.append((float(bx), 5.5, np.pi / 2))  # south edge, front north
    for by in np.linspace(16.0, d - 16.0, 3):
        slots.append((5.5, float(by), 0.0))  # west edge, front east
        slots.append((w - 5.5, float(by), np.pi))  # east edge, front west
    # Keep the south center open as the plaza entry.
    slots = [s for s in slots if not (abs(s[0] - cx0) < 8.0 and s[1] < 10.0)]
    for i, (bx, by, yaw) in enumerate(slots):
        bw = float(rng_layout.uniform(8.0, 13.0))
        bd = float(rng_layout.uniform(6.0, 9.0))
        shade = float(rng_layout.uniform(0.68, 0.85))
        entities.append(
            box_entity(
                f"building_{i}",
                "building",
                (bx, by, yaw),
                bd,
                bw,
                height=float(rng_layout.uniform(6.0, 12.0)),
                color_rgb=(shade, shade * 0.97, shade * 0.9),
                texture=bld.texture,
                names=dict(bld.names),
            )
        )

    # -- central fountain + statue ---------------------------------------------------------
    fnt = cat.spec("fountain")
    entities.append(
        Entity(
            id="fountain_0",
            category="fountain",
            pose=(cx0, cy0, 0.0),
            footprint=_regular_polygon(3.0),
            height=fnt.height,
            names=dict(fnt.names),
            color_rgb=fnt.color_rgb,
            texture=fnt.texture,
            is_landmark=True,
        )
    )
    st = cat.spec("statue")
    sx = cx0 + float(rng_layout.choice([-1.0, 1.0])) * 14.0
    sy = cy0 + float(rng_layout.uniform(-4.0, 4.0))
    entities.append(
        box_entity(
            "statue_0",
            "statue",
            (sx, sy, 0.0),
            1.2,
            1.2,
            height=st.height,
            color_rgb=st.color_rgb,
            texture=st.texture,
            names=dict(st.names),
            is_landmark=True,
        )
    )

    # -- flower beds around the fountain -----------------------------------------------------
    fb = cat.spec("flower_bed")
    color_idx = rng_sem.choice(len(fb.color_choices), size=4, replace=False)
    for i, ang in enumerate(np.linspace(0, 2 * np.pi, 4, endpoint=False) + np.pi / 4):
        fx = cx0 + 8.0 * np.cos(ang)
        fy = cy0 + 8.0 * np.sin(ang)
        color = fb.color_choices[int(color_idx[i])]
        entities.append(
            box_entity(
                f"flower_bed_{i}",
                "flower_bed",
                (float(fx), float(fy), float(ang)),
                2.0,
                3.0,
                height=fb.height,
                color_rgb=color.rgb,
                texture=fb.texture,
                names=dict(fb.names),
                semantics={"color": color.key},
                is_landmark=True,
            )
        )

    # -- kiosk ---------------------------------------------------------------------------------
    kiosk = cat.spec("kiosk")
    kcolor = kiosk.color_choices[int(rng_sem.integers(len(kiosk.color_choices)))]
    kx = cx0 + float(rng_layout.uniform(-18.0, -12.0))
    ky = cy0 + float(rng_layout.uniform(8.0, 12.0))
    entities.append(
        box_entity(
            "kiosk_0",
            "kiosk",
            (kx, ky, -np.pi / 2),
            2.0,
            2.0,
            height=kiosk.height,
            color_rgb=kcolor.rgb,
            texture=kiosk.texture,
            names=dict(kiosk.names),
            semantics={"color": kcolor.key},
            is_landmark=True,
        )
    )

    # -- trees / lamps along the EW path, benches near the center --------------------------------
    tree = cat.spec("tree")
    n_trees = int(cfg["n_trees"])
    txs = np.linspace(14.0, w - 14.0, n_trees // 2)
    k = 0
    for ty in (cy0 - 6.5, cy0 + 6.5):
        for tx in txs:
            if abs(float(tx) - cx0) < 6.0:
                continue  # keep the center clear
            entities.append(
                box_entity(
                    f"tree_{k}",
                    "tree",
                    (float(tx), ty, 0.0),
                    0.6,
                    0.6,
                    height=tree.height,
                    color_rgb=tree.color_rgb,
                    texture=tree.texture,
                )
            )
            k += 1
    lamp = cat.spec("street_lamp")
    for k, lx in enumerate(np.linspace(16.0, w - 16.0, 6)):
        entities.append(
            box_entity(
                f"lamp_{k}",
                "street_lamp",
                (float(lx), cy0 + 3.2, 0.0),
                0.3,
                0.3,
                height=lamp.height,
                color_rgb=lamp.color_rgb,
                texture=lamp.texture,
            )
        )

    bench = cat.spec("bench")
    n_benches = int(cfg["n_benches"])
    for i, ang in enumerate(np.linspace(0, 2 * np.pi, n_benches, endpoint=False)):
        bx = cx0 + 12.0 * np.cos(ang)
        by = cy0 + 12.0 * np.sin(ang)
        entities.append(
            box_entity(
                f"bench_{i}",
                "bench",
                (float(bx), float(by), float(ang + np.pi)),  # front faces the fountain
                0.5,
                1.6,
                height=bench.height,
                color_rgb=bench.color_rgb,
                texture=bench.texture,
                names=dict(bench.names),
                is_landmark=(i == 0),  # one canonical bench landmark (others identical)
            )
        )

    # -- regions -----------------------------------------------------------------------------------
    regions = [
        Region(
            id="plaza_center",
            polygon=(
                (cx0 - 10, cy0 - 10),
                (cx0 + 10, cy0 - 10),
                (cx0 + 10, cy0 + 10),
                (cx0 - 10, cy0 + 10),
            ),
            names={"en": "plaza center", "ja": "広場中央"},
        ),
        Region(
            id="south_entry",
            polygon=((cx0 - 6, 0.5), (cx0 + 6, 0.5), (cx0 + 6, 10.0), (cx0 - 6, 10.0)),
            names={"en": "south entry", "ja": "南入口"},
        ),
    ]

    # -- navigable / spawn / goals ---------------------------------------------------
    interior = shapely_box(bt, bt, w - bt, d - bt)
    navigable = navigable_from_entities(interior, entities)
    robot_radius = float(cfg["robot_radius"])
    spawn = (
        cx0 + float(rng_spawn.uniform(-1.5, 1.5)),
        3.0 + float(rng_spawn.uniform(-0.5, 0.5)),
        np.pi / 2,
    )
    goals = [goal_in_front(e, robot_radius) for e in entities if e.is_landmark]

    return World(
        schema_version=1,
        world_id="",
        recipe="plaza",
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

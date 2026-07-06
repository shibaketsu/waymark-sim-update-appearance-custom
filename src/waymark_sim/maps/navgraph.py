"""Navigation graph: nodes = key free-space locations, edges = traversable
connections with geometric polylines and clearance.

Build priority:
1. recipe-provided structural graph (world.nav_graph_hint)
2. skeleton extracted from the inflated free-space grid (generic fallback)
Then landmark_front nodes (one per goal) are attached, edges are snapped to
free space (straight if line-of-sight, else grid A*), and every edge gets
length / min_width / polyline attributes.
"""

from __future__ import annotations

import itertools
import json

import networkx as nx
import numpy as np
from scipy import ndimage

from waymark_sim.core.types import World
from waymark_sim.maps.occupancy import OccupancyGrid
from waymark_sim.maps.skeleton import skeleton_graph

VALIDATION_MARGIN = 0.05


# -- construction -----------------------------------------------------------------


def build_nav_graph(
    world: World,
    grid: OccupancyGrid | None = None,
    use_hint: bool = True,
) -> nx.Graph:
    if grid is None:
        grid = OccupancyGrid.from_world(world, world.config.get("map_resolution", 0.05))
    inflated = grid.inflated(world.robot_radius + VALIDATION_MARGIN)

    if use_hint and world.nav_graph_hint is not None:
        g = _graph_from_hint(world)
    else:
        g = skeleton_graph(inflated, min_spur=2 * world.robot_radius)

    _attach_landmarks(g, world, inflated)
    _finalize_edges(g, grid)
    return g


def _graph_from_hint(world: World) -> nx.Graph:
    g = nx.Graph()
    hint = world.nav_graph_hint
    for n in hint.nodes:
        g.add_node(n.id, pos=(float(n.xy[0]), float(n.xy[1])), kind=n.kind)
        if n.entity_id:
            g.nodes[n.id]["entity_id"] = n.entity_id
    for a, b in hint.edges:
        pa, pb = np.asarray(g.nodes[a]["pos"]), np.asarray(g.nodes[b]["pos"])
        g.add_edge(a, b, polyline=np.stack([pa, pb]))
    return g


def _line_free(inflated: OccupancyGrid, a: np.ndarray, b: np.ndarray) -> bool:
    n = max(2, int(np.linalg.norm(b - a) / (inflated.resolution * 0.5)) + 1)
    pts = np.linspace(a, b, n)
    cells = inflated.world_to_grid(pts)
    iy, ix = cells[:, 0], cells[:, 1]
    ok = (iy >= 0) & (iy < inflated.height) & (ix >= 0) & (ix < inflated.width)
    if not ok.all():
        return False
    return bool(inflated.free_mask()[iy, ix].all())


def _nearest_node(g: nx.Graph, xy: np.ndarray, exclude_kind: str | None = None) -> str | None:
    best, best_d = None, np.inf
    for node, data in sorted(g.nodes(data=True)):
        if exclude_kind and data.get("kind") == exclude_kind:
            continue
        d = float(np.linalg.norm(np.asarray(data["pos"]) - xy))
        if d < best_d:
            best, best_d = node, d
    return best


def _attach_landmarks(g: nx.Graph, world: World, inflated: OccupancyGrid) -> None:
    """One landmark_front node per goal, connected into the graph."""
    for goal in world.goals:
        if goal.entity_id is None:
            continue
        entity = world.entity(goal.entity_id)
        xy = np.asarray(goal.pose[:2], dtype=np.float64)
        node_id = f"lm_{goal.entity_id}"
        g.add_node(
            node_id,
            pos=(float(xy[0]), float(xy[1])),
            kind="landmark_front",
            entity_id=entity.id,
            name=entity.name("en"),
            category=entity.category,
        )
        target = _nearest_node(g, xy, exclude_kind="landmark_front")
        if target is None:
            continue
        tpos = np.asarray(g.nodes[target]["pos"])
        if _line_free(inflated, xy, tpos):
            g.add_edge(node_id, target, polyline=np.stack([xy, tpos]))
        else:
            path = inflated.astar(xy, tpos)
            if path is not None:
                polyline = np.vstack([[xy], path, [tpos]])
                g.add_edge(node_id, target, polyline=polyline)
            # else: leave unconnected; validation will reject if it matters.


def _finalize_edges(g: nx.Graph, grid: OccupancyGrid) -> None:
    free = grid.free_mask()
    dist = ndimage.distance_transform_edt(free) * grid.resolution
    for _u, _v, data in g.edges(data=True):
        polyline = np.asarray(data["polyline"], dtype=np.float64)
        seg = np.diff(polyline, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        data["length"] = float(seg_len.sum())
        # Sample along the polyline every half resolution for clearance.
        samples = [polyline[0]]
        for i, sl in enumerate(seg_len):
            n = max(1, int(sl / (grid.resolution * 2)))
            samples.append(np.linspace(polyline[i], polyline[i + 1], n + 1)[1:])
        pts = np.vstack([np.atleast_2d(s) for s in samples])
        cells = grid.world_to_grid(pts)
        iy = np.clip(cells[:, 0], 0, grid.height - 1)
        ix = np.clip(cells[:, 1], 0, grid.width - 1)
        data["min_width"] = float(2.0 * dist[iy, ix].min())
        data["polyline"] = polyline


# -- queries ----------------------------------------------------------------------


def project_to_graph(g: nx.Graph, xy) -> str | None:
    return _nearest_node(g, np.asarray(xy, dtype=np.float64))


def graph_reaches(g: nx.Graph, start_xy, goal_xy) -> bool:
    a = project_to_graph(g, start_xy)
    b = project_to_graph(g, goal_xy)
    if a is None or b is None:
        return False
    return nx.has_path(g, a, b)


def plan_on_graph(g: nx.Graph, start_xy, goal_xy) -> np.ndarray | None:
    """Shortest path on the graph; returns the concatenated polyline (K, 2)."""
    a = project_to_graph(g, start_xy)
    b = project_to_graph(g, goal_xy)
    if a is None or b is None or not nx.has_path(g, a, b):
        return None
    nodes = nx.shortest_path(g, a, b, weight="length")
    if len(nodes) == 1:
        return np.asarray([g.nodes[nodes[0]]["pos"]])
    pts = []
    for u, v in itertools.pairwise(nodes):
        polyline = np.asarray(g.edges[u, v]["polyline"])
        if np.linalg.norm(polyline[0] - np.asarray(g.nodes[u]["pos"])) > np.linalg.norm(
            polyline[-1] - np.asarray(g.nodes[u]["pos"])
        ):
            polyline = polyline[::-1]
        pts.append(polyline if not pts else polyline[1:])
    return np.vstack(pts)


# -- serialization -----------------------------------------------------------------


def nav_graph_to_json(g: nx.Graph) -> dict:
    nodes = []
    for node, data in sorted(g.nodes(data=True)):
        item = {
            "id": node,
            "x": float(data["pos"][0]),
            "y": float(data["pos"][1]),
            "kind": data.get("kind", "junction"),
        }
        for key in ("entity_id", "name", "category"):
            if key in data:
                item[key] = data[key]
        nodes.append(item)
    edges = [
        {
            "u": u,
            "v": v,
            "length": float(data["length"]),
            "min_width": float(data["min_width"]),
            "polyline": [[float(x), float(y)] for x, y in np.asarray(data["polyline"])],
        }
        for u, v, data in sorted(g.edges(data=True), key=lambda e: (e[0], e[1]))
    ]
    return {"nodes": nodes, "edges": edges}


def nav_graph_from_json(d: dict | str) -> nx.Graph:
    if isinstance(d, str):
        d = json.loads(d)
    g = nx.Graph()
    for n in d["nodes"]:
        attrs = {"pos": (n["x"], n["y"]), "kind": n["kind"]}
        for key in ("entity_id", "name", "category"):
            if key in n:
                attrs[key] = n[key]
        g.add_node(n["id"], **attrs)
    for e in d["edges"]:
        g.add_edge(
            e["u"],
            e["v"],
            length=e["length"],
            min_width=e["min_width"],
            polyline=np.asarray(e["polyline"], dtype=np.float64),
        )
    return g


KIND_ORDER = ("junction", "endpoint", "landmark_front", "region")


def nav_graph_tensors(g: nx.Graph) -> tuple[np.ndarray, np.ndarray, dict]:
    """(node_features (N, 2+len(KIND_ORDER)), edge_index (2, E*2), meta)."""
    node_ids = sorted(g.nodes)
    index = {n: i for i, n in enumerate(node_ids)}
    feats = np.zeros((len(node_ids), 2 + len(KIND_ORDER)), dtype=np.float32)
    for n, i in index.items():
        x, y = g.nodes[n]["pos"]
        feats[i, 0], feats[i, 1] = x, y
        kind = g.nodes[n].get("kind", "junction")
        feats[i, 2 + KIND_ORDER.index(kind)] = 1.0
    edges = []
    attrs = []
    for u, v, data in sorted(g.edges(data=True), key=lambda e: (e[0], e[1])):
        edges += [(index[u], index[v]), (index[v], index[u])]
        attrs += [(data["length"], data["min_width"])] * 2
    edge_index = np.asarray(edges, dtype=np.int64).T.reshape(2, -1)
    meta = {
        "node_ids": node_ids,
        "kind_order": list(KIND_ORDER),
        "edge_attrs": np.asarray(attrs, dtype=np.float32),
    }
    return feats, edge_index, meta


# -- debug overlay -------------------------------------------------------------------


def draw_graph_overlay(world: World, grid: OccupancyGrid, g: nx.Graph, path) -> None:
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 10 * grid.height / grid.width))
    xmin, ymin = grid.origin[0], grid.origin[1]
    extent = (
        xmin,
        xmin + grid.width * grid.resolution,
        ymin,
        ymin + grid.height * grid.resolution,
    )
    ax.imshow(grid.free_mask(), origin="lower", extent=extent, cmap="gray", alpha=0.9)
    for _u, _v, data in g.edges(data=True):
        polyline = np.asarray(data["polyline"])
        ax.plot(polyline[:, 0], polyline[:, 1], "-", color="tab:orange", lw=1.2)
    for _node, data in g.nodes(data=True):
        x, y = data["pos"]
        kind = data.get("kind", "junction")
        color = {"junction": "tab:blue", "endpoint": "tab:green", "landmark_front": "tab:red"}.get(
            kind, "tab:purple"
        )
        ax.plot(x, y, "o", color=color, ms=4)
    ax.plot(*world.spawn[:2], "s", color="cyan", ms=8, label="spawn")
    ax.plot(*world.goal.pose[:2], "*", color="magenta", ms=12, label="goal")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

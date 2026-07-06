"""Free-space skeleton -> topological graph (generic nav-graph fallback).

Pipeline: skimage.skeletonize on the (inflated) free mask, classify skeleton
pixels by 8-neighbor count (node: != 2, edge: == 2), contract node-pixel
clusters to single nodes, trace edge-pixel chains into polylines, then prune
short spurs and contract degree-2 chains. All iteration orders are sorted, so
the result is deterministic.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy import ndimage
from shapely.geometry import LineString
from skimage.morphology import skeletonize

from waymark_sim.maps.occupancy import OccupancyGrid

_NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def _simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    if len(pts) < 3:
        return pts
    line = LineString(pts).simplify(tol, preserve_topology=False)
    return np.asarray(line.coords)


def _add_edge_split(g: nx.Graph, u: str, v: str, polyline: np.ndarray, counter: list[int]):
    """Add edge, splitting with artificial nodes when it would duplicate/self-loop."""
    if u == v or g.has_edge(u, v):
        if len(polyline) < 3:
            return  # degenerate duplicate, drop
        k = len(polyline) // 2
        mid = f"x{counter[0]}"
        counter[0] += 1
        g.add_node(mid, pos=(float(polyline[k][0]), float(polyline[k][1])), kind="junction")
        _add_edge_split(g, u, mid, polyline[: k + 1], counter)
        _add_edge_split(g, mid, v, polyline[k:], counter)
        return
    g.add_edge(u, v, polyline=polyline)


def skeleton_graph(grid: OccupancyGrid, min_spur: float = 0.6) -> nx.Graph:
    """Topological graph of the free space of `grid` (usually inflated)."""
    free = grid.free_mask()
    skel = skeletonize(free)
    kernel = np.ones((3, 3), dtype=int)
    kernel[1, 1] = 0
    ncount = ndimage.convolve(skel.astype(int), kernel, mode="constant")
    node_mask = skel & (ncount != 2)
    edge_mask = skel & (ncount == 2)

    labels, n_labels = ndimage.label(node_mask, structure=np.ones((3, 3), dtype=bool))
    g = nx.Graph()
    if n_labels == 0 and not edge_mask.any():
        return g

    centroids = ndimage.center_of_mass(node_mask, labels, range(1, n_labels + 1))
    for lab, (cy, cx) in enumerate(centroids, start=1):
        xy = grid.grid_to_world(np.array([cy, cx]))
        g.add_node(f"s{lab}", pos=(float(xy[0]), float(xy[1])), kind="junction")

    h, w = skel.shape
    visited = np.zeros_like(skel, dtype=bool)
    counter = [0]

    def walk(start_node_pix, first_edge_pix):
        """Trace an edge-pixel chain from a node pixel; return (chain, end_label)."""
        chain = [start_node_pix, first_edge_pix]
        visited[first_edge_pix] = True
        prev, cur = start_node_pix, first_edge_pix
        while True:
            nxts = []
            cy, cx = cur
            for dy, dx in _NEIGHBORS:
                ny, nx_ = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx_ < w and skel[ny, nx_] and (ny, nx_) != prev:
                    # Do not jump diagonally across the previous pixel.
                    if abs(ny - prev[0]) <= 1 and abs(nx_ - prev[1]) <= 1 and (ny, nx_) != cur:
                        continue
                    nxts.append((ny, nx_))
            nxts = [p for p in nxts if node_mask[p] or (edge_mask[p] and not visited[p])]
            if not nxts:
                return chain, None  # dead end (shouldn't happen often)
            nxt = sorted(nxts)[0]
            chain.append(nxt)
            if node_mask[nxt]:
                return chain, int(labels[nxt])
            visited[nxt] = True
            prev, cur = cur, nxt

    # Trace from every node cluster pixel, in sorted order.
    node_pixels = sorted(zip(*np.nonzero(node_mask), strict=True))
    for py, px in node_pixels:
        lab = int(labels[py, px])
        for dy, dx in _NEIGHBORS:
            qy, qx = py + dy, px + dx
            if 0 <= qy < h and 0 <= qx < w and edge_mask[qy, qx] and not visited[qy, qx]:
                chain, end_lab = walk((py, px), (qy, qx))
                if end_lab is None:
                    continue
                pts = grid.grid_to_world(np.asarray(chain, dtype=np.float64))
                pts = _simplify(pts, grid.resolution)
                _add_edge_split(g, f"s{lab}", f"s{end_lab}", pts, counter)

    # Leftover unvisited edge pixels are pure loops: break each at its smallest pixel.
    remaining = sorted(zip(*np.nonzero(edge_mask & ~visited), strict=True))
    while remaining:
        py, px = remaining[0]
        lab_id = f"loop{counter[0]}"
        counter[0] += 1
        xy = grid.grid_to_world(np.array([py, px], dtype=np.float64))
        g.add_node(lab_id, pos=(float(xy[0]), float(xy[1])), kind="junction")
        visited[py, px] = True
        # Trace the loop in one direction until back at start.
        chain = [(py, px)]
        prev, cur = None, (py, px)
        while True:
            nxts = [
                (cur[0] + dy, cur[1] + dx)
                for dy, dx in _NEIGHBORS
                if 0 <= cur[0] + dy < h
                and 0 <= cur[1] + dx < w
                and edge_mask[cur[0] + dy, cur[1] + dx]
                and (cur[0] + dy, cur[1] + dx) != prev
                and not visited[cur[0] + dy, cur[1] + dx]
            ]
            if not nxts:
                break
            nxt = sorted(nxts)[0]
            visited[nxt] = True
            chain.append(nxt)
            prev, cur = cur, nxt
        chain.append((py, px))
        pts = grid.grid_to_world(np.asarray(chain, dtype=np.float64))
        pts = _simplify(pts, grid.resolution)
        _add_edge_split(g, lab_id, lab_id, pts, counter)
        remaining = sorted(zip(*np.nonzero(edge_mask & ~visited), strict=True))

    _prune_spurs(g, min_spur)
    _contract_degree2(g)
    _classify_kinds(g)
    return g


def _prune_spurs(g: nx.Graph, min_spur: float) -> None:
    changed = True
    while changed:
        changed = False
        for node in sorted(g.nodes):
            if g.degree(node) == 1:
                ((_, _, data),) = g.edges(node, data=True)
                if _polyline_length(np.asarray(data["polyline"])) < min_spur:
                    g.remove_node(node)
                    changed = True


def _contract_degree2(g: nx.Graph) -> None:
    changed = True
    while changed:
        changed = False
        for node in sorted(g.nodes):
            if g.degree(node) != 2:
                continue
            (u, _, du), (v, _, dv) = (
                (a if a != node else b, node, d) for a, b, d in g.edges(node, data=True)
            )
            if u == node or v == node or u == v or g.has_edge(u, v):
                continue  # keep: loop structure or would duplicate
            pu = np.asarray(du["polyline"])
            pv = np.asarray(dv["polyline"])
            npos = np.asarray(g.nodes[node]["pos"])
            # Orient both polylines to run u -> node -> v.
            if np.linalg.norm(pu[0] - npos) < np.linalg.norm(pu[-1] - npos):
                pu = pu[::-1]
            if np.linalg.norm(pv[-1] - npos) < np.linalg.norm(pv[0] - npos):
                pv = pv[::-1]
            merged = np.vstack([pu, pv[1:]])
            g.remove_node(node)
            g.add_edge(u, v, polyline=merged)
            changed = True


def _classify_kinds(g: nx.Graph) -> None:
    for node in g.nodes:
        if g.nodes[node].get("kind") == "landmark_front":
            continue
        g.nodes[node]["kind"] = "endpoint" if g.degree(node) == 1 else "junction"

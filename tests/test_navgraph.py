import itertools
import json
from pathlib import Path

import networkx as nx
import numpy as np

from waymark_sim.gen.generate import generate_world
from waymark_sim.maps.navgraph import (
    build_nav_graph,
    draw_graph_overlay,
    graph_reaches,
    nav_graph_from_json,
    nav_graph_tensors,
    nav_graph_to_json,
    plan_on_graph,
)
from waymark_sim.maps.occupancy import OccupancyGrid

KNOWN_MISMATCH_SEEDS_FILE = Path(__file__).parent / "data" / "navgraph_regression_seeds.json"
N_SEEDS = 10


def _world_and_grid(seed):
    world = generate_world("supermarket", seed)
    grid = OccupancyGrid.from_world(world, 0.05)
    return world, grid


def test_hint_graph_hard_requirement():
    """Grid-A*-reachable (spawn, goal) must be connected on the hint graph."""
    for seed in range(N_SEEDS):
        world, grid = _world_and_grid(seed)
        inflated = grid.inflated(world.robot_radius + 0.05)
        g = build_nav_graph(world, grid, use_hint=True)
        for goal in world.goals:
            grid_ok = inflated.astar(world.spawn[:2], goal.pose[:2]) is not None
            if grid_ok:
                assert graph_reaches(g, world.spawn[:2], goal.pose[:2]), (
                    f"seed={seed} goal={goal.entity_id}: reachable on grid but not on graph"
                )


def test_skeleton_fallback_agreement_regression(tmp_path):
    """Skeleton graph reachability agrees with grid A*; known mismatches recorded."""
    known = set(json.loads(KNOWN_MISMATCH_SEEDS_FILE.read_text()))
    new_mismatches = []
    for seed in range(N_SEEDS):
        world, grid = _world_and_grid(seed)
        inflated = grid.inflated(world.robot_radius + 0.05)
        g = build_nav_graph(world, grid, use_hint=False)
        grid_ok = inflated.astar(world.spawn[:2], world.goal.pose[:2]) is not None
        graph_ok = graph_reaches(g, world.spawn[:2], world.goal.pose[:2])
        if grid_ok != graph_ok and seed not in known:
            out = Path("out/debug")
            out.mkdir(parents=True, exist_ok=True)
            draw_graph_overlay(world, grid, g, out / f"navgraph_mismatch_seed{seed}.png")
            new_mismatches.append(seed)
    assert not new_mismatches, (
        f"new skeleton/grid reachability mismatches at seeds {new_mismatches}; "
        f"overlays saved under out/debug/"
    )


def test_edge_attributes():
    world, grid = _world_and_grid(0)
    for use_hint in (True, False):
        g = build_nav_graph(world, grid, use_hint=use_hint)
        assert g.number_of_edges() > 0
        for _, _, data in g.edges(data=True):
            assert data["length"] > 0
            assert data["min_width"] > 0  # clearance strictly positive
            polyline = np.asarray(data["polyline"])
            assert polyline.ndim == 2 and polyline.shape[1] == 2 and len(polyline) >= 2


def test_landmark_nodes_present():
    world, grid = _world_and_grid(1)
    g = build_nav_graph(world, grid)
    lm_nodes = [n for n, d in g.nodes(data=True) if d["kind"] == "landmark_front"]
    assert len(lm_nodes) == len(world.goals)
    for n in lm_nodes:
        data = g.nodes[n]
        assert data["entity_id"] and data["name"] and data["category"]


def test_json_roundtrip():
    world, grid = _world_and_grid(2)
    g = build_nav_graph(world, grid)
    g2 = nav_graph_from_json(json.loads(json.dumps(nav_graph_to_json(g))))
    assert set(g2.nodes) == set(g.nodes)
    assert {frozenset(e) for e in g2.edges} == {frozenset(e) for e in g.edges}
    for n in g.nodes:
        assert g2.nodes[n]["kind"] == g.nodes[n]["kind"]
        np.testing.assert_allclose(g2.nodes[n]["pos"], g.nodes[n]["pos"])
    for u, v in g.edges:
        np.testing.assert_allclose(g2.edges[u, v]["polyline"], g.edges[u, v]["polyline"])


def test_tensorize():
    world, grid = _world_and_grid(3)
    g = build_nav_graph(world, grid)
    feats, edge_index, meta = nav_graph_tensors(g)
    assert feats.shape == (g.number_of_nodes(), 6)
    assert feats.dtype == np.float32
    assert edge_index.shape == (2, 2 * g.number_of_edges())
    assert edge_index.max() < g.number_of_nodes()
    assert meta["edge_attrs"].shape == (2 * g.number_of_edges(), 2)
    # One-hot kinds sum to 1.
    np.testing.assert_array_equal(feats[:, 2:].sum(axis=1), np.ones(len(feats)))


def test_plan_on_graph_polyline():
    world, grid = _world_and_grid(4)
    g = build_nav_graph(world, grid)
    path = plan_on_graph(g, world.spawn[:2], world.goal.pose[:2])
    assert path is not None and len(path) >= 2
    # Every path segment stays in inflated free space (densely sampled).
    inflated = grid.inflated(world.robot_radius)
    for a, b in itertools.pairwise(path):
        n = max(2, int(np.linalg.norm(b - a) / 0.05) + 1)
        for p in np.linspace(a, b, n):
            assert inflated.is_free_world(p), f"segment {a}->{b} leaves free space at {p}"


def test_determinism():
    world, grid = _world_and_grid(5)
    a = nav_graph_to_json(build_nav_graph(world, grid, use_hint=False))
    b = nav_graph_to_json(build_nav_graph(world, grid, use_hint=False))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_skeleton_toy_world(toy_world):
    grid = OccupancyGrid.from_world(toy_world, 0.05).inflated(0.35)
    g = build_nav_graph(toy_world, OccupancyGrid.from_world(toy_world, 0.05), use_hint=False)
    assert g.number_of_nodes() > 0
    assert nx.number_connected_components(g) >= 1
    assert grid.free_mask().any()

import json

import numpy as np
import pytest

from waymark_sim.env.navigation_metrics import NavigationMetrics


class StraightGrid:
    def astar(self, start, goal):
        return np.array([start, goal])


def test_spl_counts_detours_and_failures_but_excludes_partial_trials(tmp_path):
    recorder = NavigationMetrics(tmp_path / "metrics.jsonl", {"policy": "omnivla"})
    recorder.start([0, 0, 0], [2, 0, 0], StraightGrid(), "test")
    # Four metres travelled for a two-metre optimal route.
    for pose in ([0, 1, 0], [2, 1, 0], [2, 0, 0]):
        recorder.update(pose, False, 0.2)
    result = recorder.finish("success")
    assert result["spl"] == 0.5
    recorder.start([0, 0, 0], [2, 0, 0], StraightGrid(), "test")
    recorder.update([0, 0, np.pi / 2], True, 0.2)
    result = recorder.finish("timeout")
    assert result["spl"] == 0
    assert result["travelled"] == 0
    assert result["rotation_radians"] == pytest.approx(np.pi / 2)
    assert result["collisions"] == 1
    recorder.start([0, 0, 0], [2, 0, 0], StraightGrid(), "test")
    recorder.finish("interrupted")
    summary = json.loads((tmp_path / "metrics.summary.json").read_text())
    assert summary["mean_spl"] == 0.25
    assert summary["success_rate"] == 0.5
    assert summary["interrupted"] == 1
    assert summary["scored"] == 2


def test_manual_and_unreachable_trials_do_not_pollute_metrics(tmp_path):
    recorder = NavigationMetrics(tmp_path / "metrics.jsonl", {})
    recorder.start([0, 0, 0], [2, 0, 0], StraightGrid(), "test")
    recorder.invalidate("manual_intervention")
    assert recorder.finish("success")["spl"] is None

    class UnreachableGrid:
        def astar(self, start, goal):
            return None

    recorder.start([0, 0, 0], [2, 0, 0], UnreachableGrid(), "test")
    row = recorder.finish("timeout")
    assert row["spl"] is None and row["exclusion_reason"] == "no_reference_path"
    assert recorder.mean_spl is None
    summary = json.loads((tmp_path / "metrics.summary.json").read_text())
    assert summary["excluded"] == 2 and summary["success_rate"] is None
    with pytest.raises(FileExistsError):
        NavigationMetrics(tmp_path / "metrics.jsonl", {})


def test_reference_follows_obstacle_aware_astar_not_straight_line(tmp_path):
    from waymark_sim.maps.occupancy import OccupancyGrid

    cells = np.zeros((5, 7), dtype=np.uint8)
    cells[:4, 3] = 100
    grid = OccupancyGrid(cells, resolution=1.0)
    recorder = NavigationMetrics(tmp_path / "metrics.jsonl", {})
    recorder.start([1.5, 1.5, 0], [5.5, 1.5, 0], grid, "wall")
    row = recorder.finish("timeout")
    assert row["shortest_path_length"] > 4
    assert row["spl"] == 0


def test_collision_events_and_blocked_steps_are_saved_separately(tmp_path):
    recorder = NavigationMetrics(tmp_path / "metrics.jsonl", {})
    recorder.start([0, 0, 0], [2, 0, 0], StraightGrid(), "test")
    for _ in range(10):
        recorder.update([0, 0, 0], True, 0.2)
    row = recorder.finish("timeout")
    assert row["collisions"] == 1
    assert row["collision_steps"] == 10
    assert row["collision_seconds"] == pytest.approx(2.0)
    summary = json.loads((tmp_path / "metrics.summary.json").read_text())
    assert summary["collisions"] == 1
    assert summary["collision_steps"] == 10
    recorder.start([0, 0, 0], [2, 0, 0], StraightGrid(), "test")
    recorder.update([0, 0, 0], True, 0.2)
    assert recorder.finish("timeout")["collisions"] == 1

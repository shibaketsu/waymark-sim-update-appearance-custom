import sys

import numpy as np
import pytest
from scripts import run_sim

from waymark_sim.config import SimConfig
from waymark_sim.core.frames import goal_in_robot_frame
from waymark_sim.env import WaymarkEnv


@pytest.mark.parametrize("succeed", [True, False])
@pytest.mark.parametrize("episodes", [0, 3])
def test_random_goal_loop_stops_and_refreshes_observations(
    toy_world, monkeypatch, capsys, succeed, episodes, tmp_path
):
    env = WaymarkEnv(world=toy_world, sim_config=SimConfig(max_episode_steps=1))
    reset_poses = []
    episode_ids = []

    class TestPolicy:
        def reset(self, obs, info):
            np.testing.assert_allclose(
                obs["goal_local"],
                goal_in_robot_frame(env.true_pose, env.goal.pose),
                atol=1e-6,
            )
            assert not info["success"]
            assert info["collision_count"] == 0
            reset_poses.append(env.true_pose)
            episode_ids.append(info["episode_id"])

        def __call__(self, obs, info):
            if succeed:
                env.apply_command({"type": "teleport", "pose": env.goal.pose})
            return np.zeros(2, dtype=np.float32)

        def cancel(self):
            pass

    monkeypatch.setattr(run_sim.runners, "make_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(run_sim.runners, "make_policy", lambda *args, **kwargs: TestPolicy())
    monkeypatch.setattr(run_sim.time, "sleep", lambda seconds: None)
    argv = [
        "run_sim.py",
        "--random-goals",
        "--timeout-recovery",
        "none",
        "--headless",
        "--no-camera",
        "--episodes",
        str(episodes),
        "--metrics-out",
        str(tmp_path / "metrics.jsonl"),
        "--episode-max-steps",
        "1",
    ]
    if episodes == 0:
        argv.extend(["--max-steps", "3"])
    monkeypatch.setattr(sys, "argv", argv)
    run_sim.main()
    output = capsys.readouterr().out
    import json

    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert all(row["spl"] == (1.0 if succeed else 0.0) for row in rows)
    summary = json.loads((tmp_path / "metrics.summary.json").read_text())
    assert summary["scored"] == 3
    assert summary["success_rate"] == float(succeed)
    assert output.count("goal=") == 3
    assert output.count("success |" if succeed else "timeout |") == 3
    assert len(episode_ids) == len(set(episode_ids)) == 3
    np.testing.assert_array_equal(reset_poses[0], toy_world.spawn)
    if succeed:
        assert not np.array_equal(reset_poses[1], toy_world.spawn)
    else:
        np.testing.assert_array_equal(reset_poses[1], toy_world.spawn)


def test_timeout_recovery_moves_without_polluting_spl(toy_world, monkeypatch, tmp_path):
    import json

    env = WaymarkEnv(world=toy_world, sim_config=SimConfig(max_episode_steps=1))
    starts = []

    class IdlePolicy:
        def reset(self, obs, info):
            starts.append(env.true_pose.copy())

        def __call__(self, obs, info):
            return np.zeros(2)

        def cancel(self):
            pass

    monkeypatch.setattr(run_sim.runners, "make_env", lambda *a, **k: env)
    monkeypatch.setattr(run_sim.runners, "make_policy", lambda *a, **k: IdlePolicy())
    monkeypatch.setattr(run_sim.time, "sleep", lambda seconds: None)
    path = tmp_path / "recovery.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_sim.py",
            "--random-goals",
            "--headless",
            "--no-camera",
            "--episodes",
            "2",
            "--episode-max-steps",
            "1",
            "--metrics-out",
            str(path),
        ],
    )
    run_sim.main()
    assert len(starts) == 2
    assert np.linalg.norm(starts[1][:2] - starts[0][:2]) == pytest.approx(1.0, abs=1e-3)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2
    assert all(row["spl"] == 0 and row["travelled"] == 0 for row in rows)
    summary = json.loads(path.with_suffix(".summary.json").read_text())
    assert summary["recovery_attempts"] == 1
    assert summary["recovery_distance"] == pytest.approx(1.0, abs=1e-3)
    assert summary["recovery_collisions"] == 0
    recovery = json.loads(path.with_suffix(".recovery.jsonl").read_text())
    assert recovery["completed"] and recovery["after_completed"] == 1


def test_recovery_obeys_step_budget_and_cancel(toy_world):
    from waymark_sim.rl.recovery import recover_from_timeout

    env = WaymarkEnv(world=toy_world)
    try:
        env.reset(seed=0)
        pose = env.true_pose.copy()
        report = recover_from_timeout(env, should_stop=lambda: True)
        assert report["steps"] == 0
        np.testing.assert_array_equal(env.true_pose, pose)
        report = recover_from_timeout(env, step_limit=1)
        assert report["steps"] <= 1
        assert report["distance"] <= 0.051
        assert not report["completed"]
    finally:
        env.close()


def test_independent_goals_match_across_different_policy_outcomes(toy_world, monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(run_sim.time, "sleep", lambda seconds: None)
    runs = []
    for succeeds in (False, True):
        env = WaymarkEnv(world=toy_world, sim_config=SimConfig(max_episode_steps=1))

        class Policy:
            def reset(self, obs, info):
                pass

            def __call__(self, obs, info, succeeds=succeeds, env=env):
                if succeeds:
                    env.apply_command({"type": "teleport", "pose": env.goal.pose})
                return np.zeros(2)

            def cancel(self):
                pass

        monkeypatch.setattr(run_sim.runners, "make_env", lambda *a, env=env, **k: env)
        monkeypatch.setattr(run_sim.runners, "make_policy", lambda *a, **k: Policy())
        path = tmp_path / f"{succeeds}.jsonl"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_sim.py",
                "--random-goals",
                "--independent-goals",
                "--headless",
                "--no-camera",
                "--episodes",
                "3",
                "--episode-max-steps",
                "1",
                "--metrics-out",
                str(path),
            ],
        )
        run_sim.main()
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == 3
        assert not path.with_suffix(".recovery.jsonl").exists()
        assert all(row["start_pose"] == list(toy_world.spawn) for row in rows)
        runs.append(rows)
    assert [row["goal_pose"] for row in runs[0]] == [row["goal_pose"] for row in runs[1]]
    assert all(row["spl"] == 0 for row in runs[0])
    assert all(row["spl"] == 1 for row in runs[1])


def test_missing_sac_checkpoint_fails_before_creating_metrics(monkeypatch, tmp_path):
    output = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_sim.py",
            "--policy",
            "sac",
            "--random-goals",
            "--checkpoint",
            str(tmp_path / "missing.zip"),
            "--metrics-out",
            str(output),
        ],
    )

    def unexpected_environment(*args, **kwargs):
        pytest.fail("missing checkpoint must be rejected before simulator creation")

    monkeypatch.setattr(run_sim.runners, "make_env", unexpected_environment)
    with pytest.raises(SystemExit) as error:
        run_sim.main()
    assert error.value.code == 2
    assert not output.exists()

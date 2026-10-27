import json
from dataclasses import asdict
from itertools import pairwise

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from waymark_sim.config import ObsConfig, SimConfig
from waymark_sim.env import WaymarkEnv
from waymark_sim.rl.env import SACNavigationEnv
from waymark_sim.rl.observations import (
    ACTION_SIZE,
    SACConfig,
    encode_observation,
    observation_space,
    waypoint_action,
)
from waymark_sim.rl.rewards import RewardWeights, RouteReference, path_change_cost, reward_terms


@pytest.mark.rl
def test_wandb_logger_preserves_sac_steps_and_filters_scalars():
    pytest.importorskip("stable_baselines3")
    from waymark_sim.rl.wandb_logging import WandbOutputFormat

    class FakeRun:
        def __init__(self):
            self.definitions = []
            self.events = []

        def define_metric(self, name, **kwargs):
            self.definitions.append((name, kwargs))

        def log(self, values):
            self.events.append(values)

    run = FakeRun()
    writer = WandbOutputFormat(run)
    writer.write(
        {
            "train/actor_loss": np.float32(1.5),
            "eval/success_rate": 0.75,
            "private": 42,
            "nan": float("nan"),
            "text": "ignore",
        },
        {"private": ("wandb",)},
        step=100,
    )
    writer.write({"train/critic_loss": 2.0}, {}, step=100)
    assert run.events == [
        {"train/actor_loss": 1.5, "eval/success_rate": 0.75, "global_step": 100},
        {"train/critic_loss": 2.0, "global_step": 100},
    ]
    assert ("*", {"step_metric": "global_step"}) in run.definitions


def test_waypoint_output_supports_left_right_and_rear():
    config = SACConfig(use_image=False)
    for target in ((0.0, 1.0), (0.0, -1.0), (-1.0, 0.0)):
        action = np.tile(target, 8).astype(np.float32)
        command = waypoint_action(action, config)
        assert command["mode"] == "waypoints"
        assert command["waypoints"].shape == (8, 3)
        np.testing.assert_allclose(
            command["waypoints"][:, :2], np.tile(np.array(target) * 0.8, (8, 1))
        )
    with pytest.raises(ValueError, match="finite"):
        waypoint_action(np.full(ACTION_SIZE, np.nan), config)


def test_observation_goal_signs_and_no_privileged_inputs():
    config = SACConfig()
    obs = {
        "goal_local": np.array([2.0, 3.0, np.pi / 2]),
        "front_rgb": np.zeros((240, 320, 3), dtype=np.uint8),
    }
    info = {"collision": True, "nav_graph": "must not reach actor"}
    encoded = encode_observation(obs, info, config, np.zeros(ACTION_SIZE))
    assert set(encoded) == {"state", "front_rgb"}
    assert encoded["state"].shape == (26,)
    assert encoded["state"][1] > 0
    assert encoded["state"][6] > 0
    assert encoded["state"][9] == 1
    assert observation_space(config).contains(encoded)


def test_reference_follows_detour_instead_of_euclidean_distance():
    route = RouteReference(np.array([[0, 0], [0, 2], [2, 2], [2, 0]]))
    before, _ = route.distances(np.array([0.0, 0.0]))
    after, deviation = route.distances(np.array([0.0, 1.0]))
    assert after < before
    assert deviation == 0
    _, off_path = route.distances(np.array([-1.0, 1.0]))
    assert off_path == 1


def test_rewards_penalize_collisions_deviation_and_timeout():
    weights = RewardWeights()
    baseline = reward_terms(5, 4, 0, 0, 0, False, False, 0.99, weights)
    failed = reward_terms(5, 4, 1, 2, 1, False, True, 0.99, weights)
    assert failed["collision"] == -2 * weights.collision
    assert failed["deviation"] < baseline["deviation"]
    assert sum(failed.values()) < sum(baseline.values())
    arrived = reward_terms(0.4, 0.4, 0, 0, 0, True, True, 0.99, weights)
    assert arrived["arrival"] == 20
    assert arrived["timeout"] == 0
    assert arrived["progress"] == pytest.approx(0.8)


def test_path_change_ignores_forward_progress_and_penalizes_turns():
    old = np.array([[0.0, 0.0], [0.4, 0.0], [0.8, 0.0]])
    forward = np.array([[0.2, 0.0], [0.6, 0.0], [1.0, 0.0]])
    slight = np.array([[0.2, 0.0], [0.6, 0.01], [1.0, 0.02]])
    left = np.array([[0.2, 0.0], [0.2, 0.4], [0.2, 0.8]])
    reverse = np.array([[0.2, 0.0], [-0.2, 0.0], [-0.6, 0.0]])
    assert path_change_cost(None, left, 0.8) == 0
    assert path_change_cost(old, forward, 0.8) == pytest.approx(0)
    assert path_change_cost(old, slight, 0.8) == pytest.approx(0)
    turning = path_change_cost(old, left, 0.8)
    assert 0 < turning < path_change_cost(old, reverse, 0.8) <= 4
    stopped = np.tile([0.2, 0.0], (3, 1))
    assert path_change_cost(old, stopped, 0.8) > 0
    terms = reward_terms(5, 4, 0, 0, 0, False, False, 0.99, RewardWeights(), path_change=turning)
    assert terms["path_change"] == pytest.approx(-0.5 * turning)


def test_path_change_is_invariant_to_world_rotation_and_translation():
    from waymark_sim.core.frames import body_to_world

    old = np.array([[0.0, 0.0], [0.4, 0.0], [0.8, 0.0]])
    new = np.array([[0.2, 0.0], [0.4, 0.3], [0.6, 0.6]])
    transform = (4.0, -2.0, 1.2)
    assert path_change_cost(body_to_world(transform, old), body_to_world(transform, new), 0.8) == (
        pytest.approx(path_change_cost(old, new, 0.8))
    )


def make_test_env(toy_world, config):
    sim = WaymarkEnv(
        world=toy_world,
        sim_config=SimConfig(max_lin_vel=0.5, max_episode_steps=100),
        obs_config=ObsConfig(lidar=False, pose=False),
    )
    return SACNavigationEnv(sim, config)


def test_sac_env_checker_and_goal_progress(toy_world):
    config = SACConfig(use_image=False, world_count=1, max_episode_steps=2)
    env = make_test_env(toy_world, config)
    try:
        check_env(env, skip_render_check=True)
        options = {"start_pose": (2.0, 2.0, 0.0), "goal_pose": (8.0, 2.0, 0.0)}
        obs, _ = env.reset(seed=0, options=options)
        assert env.observation_space.contains(obs)
        action = np.column_stack([np.linspace(0.125, 1.0, 8), np.zeros(8)]).ravel()
        obs, reward, terminated, truncated, info = env.step(action)
        assert reward > 0
        assert info["route_deviation"] <= env.sim.get_occupancy_grid().resolution / 2 + 1e-6
        assert not terminated and not truncated
        assert env.sim.true_pose[0] > 2
        _, _, _, truncated, info = env.step(action)
        assert truncated
        assert info["reward_terms"]["timeout"] == -2
        env.reset(seed=0, options=options)
        env.sim.apply_command({"type": "teleport", "pose": [8.0, 2.0, 0.0]})
        _, _, terminated, _, info = env.step(np.zeros(ACTION_SIZE, dtype=np.float32))
        assert terminated and info["is_success"]
    finally:
        env.close()


def test_evaluation_observer_sees_control_steps_without_changing_results(toy_world):
    config = SACConfig(use_image=False, world_count=1, action_repeat=3)
    env = make_test_env(toy_world, config)
    options = {"start_pose": (2.0, 2.0, 0.0), "goal_pose": (8.0, 2.0, 0.0)}
    action = np.column_stack([np.linspace(0.125, 1.0, 8), np.zeros(8)]).ravel()
    observed_poses = []
    try:
        env.reset(seed=0, options=options)
        expected = env.step(action)
        expected_pose = env.sim.true_pose.copy()
        env.reset(seed=0, options=options)
        env.step_observer = lambda obs, info: observed_poses.append(env.sim.true_pose.copy())
        actual = env.step(action)
        assert len(observed_poses) == config.action_repeat
        assert all(after[0] > before[0] for before, after in pairwise(observed_poses))
        np.testing.assert_array_equal(env.sim.true_pose, expected_pose)
        np.testing.assert_array_equal(actual[0]["state"], expected[0]["state"])
        assert actual[1:4] == expected[1:4]
    finally:
        env.close()


def test_timeout_moves_one_metre_without_teleport_on_automatic_reset(toy_world, monkeypatch):
    config = SACConfig(use_image=False, world_count=1, max_episode_steps=1)
    env = make_test_env(toy_world, config)
    options = {"start_pose": (2.0, 2.0, 0.0), "goal_pose": (8.0, 2.0, 0.0)}
    try:
        env.reset(seed=0, options=options)
        stuck_pose = env.sim.true_pose.copy()
        _, _, terminated, truncated, terminal_info = env.step(np.zeros(ACTION_SIZE))
        assert truncated and not terminated
        assert terminal_info["reward_terms"]["timeout"] == -2
        # Keep the terminal observation intact for replay-buffer bootstrapping.
        np.testing.assert_array_equal(env.sim.true_pose, stuck_pose)
        original_reset = env.sim.reset
        original_command = env.sim.apply_command
        recovery_poses = [stuck_pose.copy()]

        def reject_reset(*args, **kwargs):
            pytest.fail("timeout recovery must preserve the current map and robot pose")

        def reject_teleport(command):
            assert command["type"] != "teleport"
            return original_command(command)

        monkeypatch.setattr(env.sim, "reset", reject_reset)
        monkeypatch.setattr(env.sim, "apply_command", reject_teleport)
        env.step_observer = lambda obs, info: recovery_poses.append(env.sim.true_pose.copy())
        obs, info = env.reset()
        assert info["timeout_recovery"]["completed"]
        assert info["timeout_recovery"]["distance"] == pytest.approx(1.0, abs=1e-3)
        assert info["timeout_recovery"]["collisions"] == 0
        assert np.linalg.norm(env.sim.true_pose[:2] - stuck_pose[:2]) == pytest.approx(
            1.0, abs=1e-3
        )
        assert all(
            np.linalg.norm(after[:2] - before[:2]) <= 0.051
            for before, after in pairwise(recovery_poses)
        )
        assert env.decisions == 0
        np.testing.assert_array_equal(env.previous_action, np.zeros(ACTION_SIZE))
        assert env.observation_space.contains(obs)
        env.step(np.zeros(ACTION_SIZE))
        monkeypatch.setattr(env.sim, "reset", original_reset)
        monkeypatch.setattr(env.sim, "apply_command", original_command)
        _, info = env.reset(seed=0, options=options)
        assert "timeout_recovery" not in info
        np.testing.assert_array_equal(env.sim.true_pose, stuck_pose)
    finally:
        env.close()


def test_lidar_recovery_rejects_narrow_ray_and_invalid_scan():
    from waymark_sim.config import LidarConfig
    from waymark_sim.rl.recovery import corridor_clearance

    angles = LidarConfig().angles()
    ranges = np.full(len(angles), 0.4)
    ranges[np.argmin(np.abs(angles))] = 10.0
    assert corridor_clearance(ranges, angles, 0.35, np.array([0.0]))[0] < 0.1
    ranges[:] = 10.0
    assert corridor_clearance(ranges, angles, 0.35, np.array([0.0]))[0] > 1.0
    ranges[0] = np.nan
    assert corridor_clearance(ranges, angles, 0.35, np.array([0.0]))[0] == 0.0


def test_blocked_recovery_stops_without_teleporting(toy_world, monkeypatch):
    from waymark_sim.rl.recovery import recover_from_timeout

    env = make_test_env(toy_world, SACConfig(use_image=False, world_count=1))
    try:
        env.reset(seed=0)
        initial_pose = env.sim.true_pose.copy()
        monkeypatch.setattr(
            env.sim, "lidar_scan", lambda: np.full(env.sim.lidar_config.num_beams, 0.1)
        )
        result = recover_from_timeout(env.sim)
        assert not result["completed"]
        assert result["distance"] == 0
        assert result["steps"] == 0
        np.testing.assert_array_equal(env.sim.true_pose, initial_pose)
    finally:
        env.close()


def test_lidar_recovery_turns_out_of_corner_and_drives_one_metre(toy_world):
    from waymark_sim.rl.recovery import recover_from_timeout

    env = make_test_env(toy_world, SACConfig(use_image=False, world_count=1))
    try:
        env.reset(
            seed=0, options={"start_pose": (0.6, 0.6, -3 * np.pi / 4), "goal_pose": (8.0, 2.0, 0.0)}
        )
        start_pose = env.sim.true_pose.copy()
        result = recover_from_timeout(env.sim)
        assert result["completed"]
        assert result["collisions"] == 0
        assert result["distance"] == pytest.approx(1.0, abs=1e-3)
        assert env.sim.true_pose[0] > start_pose[0]
        assert env.sim.true_pose[1] > start_pose[1]
        assert abs(env.sim.true_pose[2] - start_pose[2]) > 0.5
    finally:
        env.close()


def test_evaluation_viewer_waits_for_browser_and_paces_control_steps(toy_world, monkeypatch):
    from waymark_sim.rl import evaluation_viewer

    clock = [0.0]
    sleeps = []

    class FakeViewer:
        def __init__(self, *args, **kwargs):
            assert kwargs["read_only"]
            self.connected = False

        def has_clients(self):
            return self.connected

        def __getattr__(self, name):
            return lambda *args: None

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds
        viewer.viz.connected = True

    monkeypatch.setattr(evaluation_viewer, "VizServer", FakeViewer)
    monkeypatch.setattr(evaluation_viewer.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(evaluation_viewer.time, "sleep", sleep)
    env = make_test_env(toy_world, SACConfig(use_image=False, world_count=1))
    try:
        env.reset(seed=0)
        viewer = evaluation_viewer.EvaluationViewer(env.sim)
        viewer.start_episode(1, 20)
        assert sleeps == [0.1]  # No evaluation steps run before the browser connects.
        info = {"distance_to_goal": 2.0, "success": False, "collision": False}
        viewer.update({}, info)
        viewer.update({}, info)
        assert sleeps[1:] == pytest.approx([env.sim.sim_config.control_dt] * 2)
        clock[0] += 10.0  # A slow inference must not cause fast catch-up steps.
        viewer.update({}, info)
        viewer.update({}, info)
        assert sleeps[-1] == pytest.approx(env.sim.sim_config.control_dt)
        assert len(sleeps) == 4
    finally:
        env.close()


@pytest.mark.rl
@pytest.mark.parametrize("use_image", [False, True])
def test_sac_updates_save_load_and_sim_policy(toy_world, tmp_path, use_image):
    torch = pytest.importorskip("torch")
    sb3 = pytest.importorskip("stable_baselines3")
    from waymark_sim.policy.sac_policy import SACWaypointPolicy

    torch.set_num_threads(1)
    config = SACConfig(use_image=use_image, world_count=1, max_episode_steps=4)
    env = make_test_env(toy_world, config)
    if use_image:
        # Exercise CNN learning without requiring an EGL/GPU renderer.
        env.sim._camera_obs = lambda *args, **kwargs: np.zeros((64, 64, 3), dtype=np.uint8)
        env.sim.obs_config = ObsConfig(lidar=False, pose=False, front_rgb=True)
    try:
        model = sb3.SAC(
            "MultiInputPolicy",
            env,
            learning_starts=2,
            buffer_size=32,
            batch_size=4,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=0,
        )
        model.learn(total_timesteps=8)
        assert model._n_updates > 0
        checkpoint = tmp_path / "model.zip"
        model.save(checkpoint)
        checkpoint.with_suffix(".json").write_text(json.dumps({"env": asdict(config)}))
        obs, info = env.sim.begin_goal_episode((8.0, 2.0, 0.0))
        policy = SACWaypointPolicy(env.sim, checkpoint, device="cpu")
        policy.reset(obs, info)
        command = policy(obs, info)
        assert command["waypoints"].shape == (8, 3)
        assert np.isfinite(command["waypoints"]).all()
        assert policy(obs, info) == {"mode": "waypoints"}
        encoded = encode_observation(obs, info, config, np.zeros(ACTION_SIZE))
        expected, _ = model.predict(encoded, deterministic=True)
        np.testing.assert_allclose(
            command["waypoints"], waypoint_action(expected, config)["waypoints"], atol=1e-6
        )
    finally:
        env.close()


def test_timeout_recovery_can_escape_when_safety_margin_overlaps_wall(toy_world):
    from waymark_sim.rl.recovery import recover_from_timeout

    env = WaymarkEnv(world=toy_world)
    try:
        env.reset(seed=0)
        env.apply_command({"type": "teleport", "pose": (9.49, 2.0, 0.0)})
        result = recover_from_timeout(env)
        assert result["distance"] > 0.5
        assert result["collisions"] == 0
        assert env.true_pose[0] < 9.49
    finally:
        env.close()

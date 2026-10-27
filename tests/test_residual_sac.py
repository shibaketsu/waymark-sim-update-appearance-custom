"""Residual policy contracts, with a lightweight stand-in for frozen OmniVLA."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from waymark_sim.config import ObsConfig, SimConfig
from waymark_sim.core.frames import body_to_world
from waymark_sim.env import WaymarkEnv
from waymark_sim.rl.env import SACNavigationEnv
from waymark_sim.rl.observations import (
    SACConfig,
    encode_observation,
    observation_space,
    waypoint_action,
)
from waymark_sim.rl.rewards import RewardWeights, path_bending_cost, reward_terms


class FakeOmniVLA:
    def __init__(self):
        self.calls = 0

    def predict_waypoints(self, obs, info):
        self.calls += 1
        # OmniVLA uses 0.1 m units. This plan reaches 1.6 m, beyond direct SAC's 0.8 m bound.
        xy = np.column_stack([np.linspace(2, 16, 8), np.zeros(8)])
        return np.column_stack([xy, np.ones(8), np.zeros(8)]).astype(np.float32)


def make_residual_env(toy_world):
    config = SACConfig(use_image=False, action_mode="residual", world_count=1, max_episode_steps=4)
    sim = WaymarkEnv(
        world=toy_world,
        sim_config=SimConfig(max_lin_vel=0.5, max_episode_steps=8),
        obs_config=ObsConfig(lidar=False, pose=False),
    )
    predictor = FakeOmniVLA()
    return SACNavigationEnv(sim, config, base_policy=predictor), predictor


def test_zero_residual_preserves_omnivla_and_bounds_corrections():
    config = SACConfig(use_image=False, action_mode="residual", residual_scale=0.8)
    base = np.column_stack([np.linspace(0.2, 1.6, 8), np.zeros(8)])
    zero = waypoint_action(np.zeros(16), config, base)["waypoints"][:, :2]
    np.testing.assert_allclose(zero, base)
    corrected = waypoint_action(np.tile([-2.0, 2.0], 8), config, base)["waypoints"][:, :2]
    np.testing.assert_allclose(corrected - base, np.tile([-0.8, 0.8], (8, 1)), atol=1e-6)
    obs = encode_observation(
        {"goal_local": [2, 0, 0]}, {}, config, np.zeros(16), base_waypoints=base
    )
    assert observation_space(config).contains(obs)
    np.testing.assert_allclose(obs["base_waypoints"].reshape(8, 2), base / 0.8)
    with pytest.raises(ValueError, match="requires OmniVLA"):
        waypoint_action(np.zeros(16), config)


def test_residual_env_follows_the_same_base_plan_given_to_actor(toy_world):
    env, predictor = make_residual_env(toy_world)
    try:
        obs, _ = env.reset(
            seed=0, options={"start_pose": (2.0, 2.0, 0.0), "goal_pose": (8.0, 2.0, 0.0)}
        )
        pose = env.sim.true_pose.copy()
        base = obs["base_waypoints"].reshape(8, 2) * env.config.waypoint_scale
        action = np.tile([0.0, 0.25], 8)
        next_obs, _, _, _, info = env.step(action)
        expected = base + action.reshape(8, 2) * env.config.residual_scale
        np.testing.assert_allclose(env.sim.active_path, body_to_world(pose, expected), atol=1e-6)
        assert predictor.calls == 2  # Reset and next state; action uses the cached base plan.
        assert env.observation_space.contains(next_obs)
        assert info["reward_terms"]["residual_effort"] < 0
        assert info["reward_terms"]["travel"] < 0
    finally:
        env.close()


def test_residual_rewards_discourage_zigzags_and_unnecessary_correction():
    straight = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    zigzag = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    assert path_bending_cost(straight) == 0
    assert path_bending_cost(zigzag) > 0
    assert path_bending_cost(np.zeros((9, 2))) == 0
    terms = reward_terms(
        5,
        4,
        0,
        0,
        0,
        False,
        False,
        0.99,
        RewardWeights(),
        path_bending=1.0,
        residual_effort=1.0,
        travel=1.0,
    )
    assert terms["path_bending"] == -0.1
    assert terms["residual_effort"] == -0.02
    assert terms["travel"] == -0.05


@pytest.mark.rl
def test_residual_sac_learns_saves_and_uses_base_during_inference(toy_world, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    sb3 = pytest.importorskip("stable_baselines3")
    from waymark_sim.policy import sac_policy

    torch.set_num_threads(1)
    env, predictor = make_residual_env(toy_world)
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
        checkpoint.with_suffix(".json").write_text(json.dumps({"env": asdict(env.config)}))
        monkeypatch.setattr(sac_policy, "make_base_policy", lambda config: predictor)
        env.sim.obs_config = ObsConfig(front_rgb=True)
        obs, info = (
            {
                "goal_local": np.array([2.0, 0.0, 0.0]),
                "front_rgb": np.zeros((48, 64, 3), dtype=np.uint8),
                "goal_rgb": np.zeros((48, 64, 3), dtype=np.uint8),
            },
            {},
        )
        policy = sac_policy.SACWaypointPolicy(env.sim, checkpoint, device="cpu")
        policy.reset(obs, info)
        base = np.column_stack([np.linspace(0.2, 1.6, 8), np.zeros(8)])
        encoded = encode_observation(obs, info, env.config, np.zeros(16), base_waypoints=base)
        action, _ = model.predict(encoded, deterministic=True)
        command = policy(obs, info)
        np.testing.assert_allclose(
            command["waypoints"], waypoint_action(action, env.config, base)["waypoints"], atol=1e-6
        )
        assert policy(obs, info) == {"mode": "waypoints"}
    finally:
        env.close()


def test_relative_residual_limit_prevents_waypoint_reversal():
    config = SACConfig(action_mode="residual", residual_max_ratio=0.5)
    rng = np.random.default_rng(42)
    for _ in range(100):
        base = rng.normal(size=(8, 2)).astype(np.float32)
        action = rng.uniform(-1, 1, 16).astype(np.float32)
        result = waypoint_action(action, config, base)["waypoints"][:, :2]
        base_length = np.linalg.norm(base, axis=1)
        assert np.all(np.linalg.norm(result - base, axis=1) <= 0.5 * base_length + 1e-6)
        cosine = (result * base).sum(axis=1) / (np.linalg.norm(result, axis=1) * base_length)
        assert np.all(cosine >= np.cos(np.pi / 6) - 1e-6)
    zero = waypoint_action(np.ones(16), config, np.zeros((8, 2)))["waypoints"][:, :2]
    np.testing.assert_array_equal(zero, 0.0)
    with pytest.raises(ValueError, match="residual_max_ratio"):
        SACConfig(residual_max_ratio=1.0)


def test_residual_baseline_does_not_exit_when_goal_moves_behind(toy_world):
    env, _ = make_residual_env(toy_world)
    try:
        env.reset(
            seed=0,
            options={
                "start_pose": (3.0, 2.0, 0.0),
                "goal_pose": (1.0, 2.0, 0.0),
            },
        )
        _, _, terminated, truncated, info = env.step(np.zeros(16))
        assert not terminated and not truncated
        assert not info["front_exit"]
        assert info["controller"] == "sac"
        assert info["reward_terms"]["front_exit"] == 0
    finally:
        env.close()


def test_training_render_quality_is_saved_and_old_configs_remain_valid():
    from waymark_sim.rl.env import make_training_sim

    config = SACConfig(action_mode="residual", render_quality="high")
    assert SACConfig(**asdict(config)).render_quality == "high"
    assert SACConfig().render_quality == "fast"
    sim = make_training_sim("supermarket", config)
    try:
        assert sim.render_config.quality == "high"
        assert sim.render_config.width == 320
        assert sim.render_config.height == 240
    finally:
        sim.close()


def test_continuous_training_keeps_success_pose_and_seeded_reset_restarts(toy_world):
    from dataclasses import replace

    env, _ = make_residual_env(toy_world)
    env.config = replace(env.config, continuous_goals=True)
    try:
        env.reset(seed=0)
        np.testing.assert_allclose(env.sim.true_pose, toy_world.spawn)
        target = env.sim.goal.pose
        env.sim.apply_command({"type": "teleport", "pose": target})
        _, _, terminated, _, _ = env.step(np.zeros(16))
        assert terminated
        end = env.sim.true_pose.copy()
        env.reset()
        np.testing.assert_allclose(env.sim.true_pose, end)
        env.reset(seed=0)
        np.testing.assert_allclose(env.sim.true_pose, toy_world.spawn)
    finally:
        env.close()


def test_contact_recovery_runs_inside_training_steps(toy_world):
    from dataclasses import replace

    from waymark_sim.rl.recovery import ContactRecovery

    env, _ = make_residual_env(toy_world)
    env.config = replace(env.config, contact_recovery_steps=5, action_repeat=1)
    try:
        env.reset(
            seed=0,
            options={
                "start_pose": (9.3, 2.0, 0.0),
                "goal_pose": (2.0, 2.0, 0.0),
            },
        )
        env.sim.apply_command({"type": "teleport", "pose": (9.49, 2.0, 0.0)})
        _, _, _, _, info = env.step(np.zeros(16))
        assert info["collision"]
        before = env.sim.true_pose.copy()
        _, _, _, _, info = env.step(np.zeros(16))
        assert info["contact_recovery"]
        assert env.sim.true_pose[0] < before[0]
        assert env.travelled > 0
        recovery = ContactRecovery(5)
        assert recovery.command(False) is None
        assert recovery.command(True)[0] == pytest.approx(-0.3)
        for _ in range(4):
            assert recovery.command(False)[0] == pytest.approx(-0.3)
        assert recovery.command(False) is None
    finally:
        env.close()


@pytest.mark.parametrize("collisions", [0, 1])
def test_limited_timeout_recovery_keeps_valid_pose_and_continues(
    toy_world, monkeypatch, collisions
):
    from dataclasses import replace

    import waymark_sim.rl.env as module

    env, _ = make_residual_env(toy_world)
    env.config = replace(env.config, continuous_goals=True)
    try:
        env.reset(seed=0)
        before = env.sim.true_pose.copy()
        env._timeout_pending = True
        monkeypatch.setattr(
            module,
            "recover_from_timeout",
            lambda *a: {
                "distance": 0.0,
                "collisions": collisions,
                "steps": 0,
                "completed": False,
            },
        )
        _, info = env.reset()
        np.testing.assert_array_equal(before, env.sim.true_pose)
        assert info["timeout_recovery"]["blocked"]
        assert env.reference is not None
        env.step(np.zeros(16))
    finally:
        env.close()


def test_reported_boundary_pose_continues_without_teleport(monkeypatch):
    import waymark_sim.rl.env as module
    from waymark_sim.rl.env import make_training_sim

    config = SACConfig(use_image=False, continuous_goals=True, world_seed_offset=1, world_count=1)
    sim = make_training_sim("supermarket", config)
    env = SACNavigationEnv(sim, config)
    try:
        env.reset(seed=10000)
        pose = np.array([22.05184706693554, 8.619414416733543, -2.1340892829729534])
        sim.apply_command({"type": "teleport", "pose": pose})
        sampler = env._samplers[sim.get_world().world_id]
        assert not sampler.grid.is_free_world(pose[:2])
        anchor = sampler.planning_pose(pose)
        assert np.linalg.norm(anchor[:2] - pose[:2]) < 0.03
        env._timeout_pending = True
        monkeypatch.setattr(
            module,
            "recover_from_timeout",
            lambda *a: {
                "distance": 0.0,
                "steps": 5,
                "collisions": 0,
                "completed": False,
            },
        )
        _, info = env.reset()
        np.testing.assert_array_equal(sim.true_pose, pose)
        assert info["timeout_recovery"]["blocked"]
        assert env.reference is not None
        np.testing.assert_allclose(env.reference.path[0], pose[:2])
        env.step(np.zeros(16))
        # Never project an actual penetration onto another side of a wall.
        with pytest.raises(ValueError, match="physical collision"):
            sampler.planning_pose(np.array([0.1, 2.0, 0.0]))
    finally:
        env.close()

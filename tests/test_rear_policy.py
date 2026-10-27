from dataclasses import replace

import numpy as np
import pytest

from waymark_sim.config import ObsConfig, SimConfig
from waymark_sim.core.frames import goal_in_robot_frame
from waymark_sim.env import WaymarkEnv
from waymark_sim.rl.env import SACNavigationEnv
from waymark_sim.rl.observations import SACConfig

torch = pytest.importorskip("torch")
rear_module = pytest.importorskip("waymark_sim.rl.rear_policy")
RearPolicy = rear_module.RearPolicy
rear_network = rear_module.rear_network
pytestmark = pytest.mark.rl


def rear_checkpoint(tmp_path):
    model = rear_network()
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    with torch.no_grad():
        model[-2].bias.copy_(torch.tensor([-0.5, 0.2] * 8))
    path = tmp_path / "rear.pt"
    torch.save({"format": "astar-rear-bc-v1", "state_dict": model.state_dict()}, path)
    return path


def test_rear_turn_starts_immediately_and_exits_without_translation(toy_world, tmp_path):
    sim = WaymarkEnv(world=toy_world, obs_config=ObsConfig(lidar=False, pose=False))
    sim.reset(seed=0, options={"goal_pose": (-2.0, 2.0, 0.0)})
    policy = RearPolicy(rear_checkpoint(tmp_path))
    start = sim.true_pose.copy()
    try:
        assert policy.select(sim)
        command = policy.command(sim)
        assert command[0] == 0 and command[1] > 0
        for _ in range(30):
            if not policy.select(sim):
                break
            sim.step(policy.command(sim))
        assert not policy.active
        np.testing.assert_allclose(sim.true_pose[:2], start[:2])
        goal = goal_in_robot_frame(sim.true_pose, sim.goal.pose)
        assert abs(np.arctan2(goal[1], goal[0])) <= np.pi / 3
        # 80 degrees does not re-enter; 100 degrees does.
        sim.apply_command(
            {
                "type": "set_goal",
                "pose": (
                    *(
                        sim.true_pose[:2]
                        + 2
                        * np.array(
                            [
                                np.cos(sim.true_pose[2] + np.deg2rad(80)),
                                np.sin(sim.true_pose[2] + np.deg2rad(80)),
                            ]
                        )
                    ),
                    0.0,
                ),
            }
        )
        assert not policy.select(sim)
    finally:
        sim.close()


def test_hybrid_env_skips_omnivla_and_residual_while_turning(toy_world, tmp_path):
    class FakeBase:
        calls = 0

        def predict_waypoints(self, obs, info):
            self.calls += 1
            return np.tile([4.0, 0.0, 1.0, 0.0], (8, 1))

    config = SACConfig(
        use_image=False,
        action_mode="residual",
        world_count=1,
        max_episode_steps=50,
        rear_checkpoint=str(rear_checkpoint(tmp_path)),
    )
    sim = WaymarkEnv(
        world=toy_world,
        obs_config=ObsConfig(lidar=False, pose=False),
        sim_config=SimConfig(max_episode_steps=100),
    )
    base = FakeBase()
    env = SACNavigationEnv(sim, config, base_policy=base, enable_rear=True)
    try:
        env.reset(seed=0, options={"start_pose": (5.0, 5.0, 0.0), "goal_pose": (2.0, 5.0, 0.0)})
        assert base.calls == 0
        for _ in range(20):
            _, _, terminated, truncated, info = env.step(np.ones(16))
            assert info["controller"] == "rear_bc"
            assert not terminated and not truncated
            np.testing.assert_allclose(sim.true_pose[:2], [5.0, 5.0])
            if base.calls:
                break
        assert base.calls == 1
        _, _, _, _, info = env.step(np.zeros(16))
        assert info["controller"] == "sac"
    finally:
        env.close()


def test_front_training_exit_is_failure_not_goal_success(toy_world):
    config = replace(SACConfig(use_image=False, world_count=1), front_start=True)
    sim = WaymarkEnv(world=toy_world, obs_config=ObsConfig(lidar=False, pose=False))
    env = SACNavigationEnv(sim, config)
    try:
        env.reset(seed=0, options={"start_pose": (5.0, 5.0, 0.0), "goal_pose": (2.0, 5.0, 0.0)})
        _, _, terminated, truncated, info = env.step(np.zeros(16))
        assert terminated and not truncated
        assert not info["is_success"] and info["front_exit"]
        assert info["reward_terms"]["front_exit"] < 0
        assert info["spl"] == 0
    finally:
        env.close()


def test_continuous_hybrid_exposes_rear_state_and_keeps_episode(toy_world, tmp_path):
    class FakeBase:
        def predict_waypoints(self, obs, info):
            return np.tile([4.0, 0.0, 1.0, 0.0], (8, 1))

    config = SACConfig(
        use_image=False,
        action_mode="residual",
        world_count=1,
        max_episode_steps=50,
        continuous_hybrid=True,
        rear_checkpoint=str(rear_checkpoint(tmp_path)),
    )
    sim = WaymarkEnv(world=toy_world, obs_config=ObsConfig(lidar=False, pose=False))
    env = SACNavigationEnv(sim, config, base_policy=FakeBase())
    try:
        obs, _ = env.reset(
            seed=0, options={"start_pose": (5.0, 5.0, 0.0), "goal_pose": (2.0, 5.0, 0.0)}
        )
        assert obs["rear_active"][0] == 1
        assert env.observation_space.contains(obs)
        for _ in range(20):
            obs, _, terminated, truncated, info = env.step(np.ones(16))
            assert not terminated and not truncated
            assert info["reward_terms"]["rear_recovery"] < 0
            if obs["rear_active"][0] == 0:
                break
        assert obs["rear_active"][0] == 0
        _, _, terminated, _, info = env.step(np.zeros(16))
        assert not terminated and info["controller"] == "sac"
        assert info["controller_switches"] == 1
    finally:
        env.close()

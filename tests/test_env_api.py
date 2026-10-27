import networkx as nx
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from waymark_sim.config import ObsConfig, SimConfig
from waymark_sim.env import WaymarkEnv


@pytest.fixture(scope="module")
def env():
    e = WaymarkEnv(recipe="supermarket")
    yield e
    e.close()


def test_gymnasium_env_checker(env):
    check_env(env, skip_render_check=True)


def test_obs_schema(env):
    obs, _info = env.reset(seed=3)
    assert set(obs) == {"lidar", "pose", "goal_local"}
    assert obs["lidar"].dtype == np.float32 and obs["lidar"].shape == (360,)
    assert obs["pose"].dtype == np.float32 and obs["pose"].shape == (3,)
    assert obs["goal_local"].dtype == np.float32 and obs["goal_local"].shape == (3,)
    assert obs in env.observation_space


def test_reset_info_completeness(env):
    _, info = env.reset(seed=3)
    for key in (
        "world_id",
        "episode_id",
        "instruction",
        "collision",
        "collision_count",
        "true_pose",
        "success",
        "distance_to_goal",
        "shortest_path_length",
        "floor_map_meta",
        "nav_graph",
        "nav_graph_json",
        "instruction_texts",
    ):
        assert key in info, key
    assert isinstance(info["nav_graph"], nx.Graph)
    assert info["shortest_path_length"] > 0
    assert {"origin", "resolution", "height_px"} <= set(info["floor_map_meta"])
    assert info["instruction"].strip()


def test_step_moves_robot(env):
    obs0, _ = env.reset(seed=3)
    obs1, _reward, terminated, _truncated, info = env.step(np.array([0.5, 0.0], dtype=np.float32))
    # 0.5 m/s for one control period (0.2 s) = 0.1 m forward.
    d = np.linalg.norm(obs1["pose"][:2] - obs0["pose"][:2])
    np.testing.assert_allclose(d, 0.1, atol=1e-5)
    assert not terminated
    assert info["collision_count"] == 0


def test_episode_reproducibility(env):
    rng = np.random.default_rng(0)
    actions = [rng.uniform([-0.2, -1.0], [1.0, 1.0]).astype(np.float32) for _ in range(30)]

    def rollout():
        obs, _ = env.reset(seed=7)
        seq = [obs]
        for a in actions:
            obs, *_ = env.step(a)
            seq.append(obs)
        return seq

    s0, s1 = rollout(), rollout()
    for o0, o1 in zip(s0, s1, strict=True):
        for k in o0:
            np.testing.assert_array_equal(o0[k], o1[k])


def test_collision_flag_and_count(env):
    env.reset(seed=3)
    hit = False
    for _ in range(200):
        _, _, terminated, truncated, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
        if info["collision"]:
            hit = True
            break
        if terminated or truncated:
            break
    assert hit and info["collision_count"] >= 1


def test_success_when_goal_reached(env):
    env.reset(seed=3)
    goal = env.goal
    env.apply_command({"type": "teleport", "pose": [goal.pose[0], goal.pose[1], 0.0]})
    _, reward, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
    assert terminated and info["success"] and reward == 1.0


def test_set_goal_command(env):
    obs, _ = env.reset(seed=3)
    env.apply_command({"type": "set_goal", "pose": [5.0, 5.0, 0.0]})
    obs2, *_ = env.step(np.zeros(2, dtype=np.float32))
    assert env.goal.pose[:2] == (5.0, 5.0)
    assert not np.allclose(obs["goal_local"], obs2["goal_local"])


@pytest.mark.parametrize("goal_pose", [(5.0, 5.0), (5.0, 5.0, 1.2)])
def test_reset_with_goal_pose(env, goal_pose):
    original_obs, original_info = env.reset(seed=3)
    original_goal = env.goal
    obs, info = env.reset(seed=3, options={"goal_pose": goal_pose})
    expected_pose = (*goal_pose[:2], goal_pose[2] if len(goal_pose) == 3 else 0.0)
    assert env.goal.pose == expected_pose
    assert env.goal.entity_id is None
    assert info["distance_to_goal"] == pytest.approx(
        np.linalg.norm(np.asarray(goal_pose[:2]) - env.true_pose[:2])
    )
    assert not np.allclose(obs["goal_local"], original_obs["goal_local"])
    step_obs, _, _, _, step_info = env.step(np.zeros(2, dtype=np.float32))
    np.testing.assert_array_equal(obs["goal_local"], step_obs["goal_local"])
    assert info["distance_to_goal"] == step_info["distance_to_goal"]
    restored_obs, restored_info = env.reset(seed=3)
    assert env.goal == original_goal
    np.testing.assert_array_equal(restored_obs["goal_local"], original_obs["goal_local"])
    assert restored_info["shortest_path_length"] == original_info["shortest_path_length"]


def test_begin_goal_episode_preserves_pose_and_resets_tracking(toy_world):
    with_env = WaymarkEnv(world=toy_world, sim_config=SimConfig(max_episode_steps=1))
    try:
        with_env.reset(seed=0)
        with_env.apply_command({"type": "teleport", "pose": [4.0, 2.0, 0.7]})
        with_env.step({"mode": "waypoints", "waypoints": [[1.0, 0.0, 0.0]]})
        old_pose = with_env.true_pose
        old_world = with_env.get_world()
        obs, info = with_env.begin_goal_episode((5.0, 2.0, 0.0))
        np.testing.assert_array_equal(with_env.true_pose, old_pose)
        assert with_env.get_world() is old_world
        assert with_env.active_path is None
        assert info["collision_count"] == 0
        assert info["instruction"] == "Navigate to the specified goal."
        assert info["shortest_path_length"] == pytest.approx(
            with_env.get_occupancy_grid()
            .inflated(with_env.robot_radius + 0.05)
            .shortest_path_length(old_pose[:2], (5.0, 2.0))
        )
        next_obs, _, _, truncated, _ = with_env.step({"mode": "waypoints"})
        assert truncated
        np.testing.assert_array_equal(next_obs["pose"], obs["pose"])
        _, next_info = with_env.begin_goal_episode((2.0, 2.0, 0.0))
        assert next_info["episode_id"] != info["episode_id"]
    finally:
        with_env.close()


def test_set_instruction_command(env):
    _, info = env.reset(seed=3)
    original = info["instruction"]
    assert original  # recipes always generate one

    env.apply_command({"type": "set_instruction", "text": "go to the ATM"})
    _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
    assert info["instruction"] == "go to the ATM"

    env.apply_command({"type": "set_instruction", "text": ""})  # empty restores
    _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
    assert info["instruction"] == original

    env.apply_command({"type": "set_instruction", "text": "temporary"})
    _, info = env.reset(seed=3)  # reset clears the override
    assert info["instruction"] == original


def test_waypoints_action_mode(env):
    obs, _ = env.reset(seed=3)
    start = obs["pose"][:2].copy()
    action = {
        "mode": "waypoints",
        "waypoints": np.array([[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
    }
    obs, *_ = env.step(action)
    for _ in range(20):  # keep following the stored path
        obs, *_ = env.step({"mode": "waypoints"})
    moved = np.linalg.norm(obs["pose"][:2] - start)
    assert moved > 0.5  # drove roughly a meter along the waypoints


def test_optional_obs_keys():
    env = WaymarkEnv(
        recipe="supermarket",
        obs_config=ObsConfig(
            floor_map_rgb=True, floor_map_semantic=True, instruction=True, collision=True
        ),
        sim_config=SimConfig(max_episode_steps=10),
    )
    try:
        obs, _ = env.reset(seed=1)
        assert obs["floor_map_rgb"].shape == (400, 600, 3)
        assert obs["floor_map_semantic"].shape[1:] == (400, 600)
        assert isinstance(obs["instruction"], str) and obs["instruction"]
        assert obs["collision"] in (0, 1)
        assert obs in env.observation_space
        # Static maps are the same array object across steps (rendered once).
        obs2, *_ = env.step(np.zeros(2, dtype=np.float32))
        assert obs2["floor_map_rgb"] is obs["floor_map_rgb"]
    finally:
        env.close()


def test_camera_obs_requires_renderer():
    with pytest.raises(ValueError, match="render_config"):
        WaymarkEnv(obs_config=ObsConfig(front_rgb=True))


def test_plaza_lidar_range_override():
    env = WaymarkEnv(recipe="plaza")
    try:
        assert env.lidar_config.range_max == 30.0
        obs, _ = env.reset(seed=0)
        assert float(obs["lidar"].max()) <= 30.0
    finally:
        env.close()

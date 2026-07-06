"""OmniVLA adapters: pure numpy, runnable without torch in the default env."""

import numpy as np
import pytest

from waymark_sim.policy.omnivla_adapters import (
    GOAL_MODALITIES,
    modality_id,
    to_language_instruction,
    to_omnivla_goal_pose,
    waypoints_action,
)


def test_goal_pose_one_meter_ahead():
    # 1 m straight ahead, aligned yaw -> [forward/0.1, left/0.1, cos 0, sin 0]
    vec = to_omnivla_goal_pose(np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(vec, [10.0, 0.0, 1.0, 0.0], atol=1e-6)


def test_goal_pose_left_and_yaw():
    vec = to_omnivla_goal_pose(np.array([0.0, 2.0, np.pi / 2]))
    np.testing.assert_allclose(vec, [0.0, 20.0, 0.0, 1.0], atol=1e-6)


def test_goal_pose_distance_clip():
    vec = to_omnivla_goal_pose(np.array([100.0, 0.0, 0.0]))
    np.testing.assert_allclose(vec[0], 300.0, atol=1e-4)  # clipped to 30 m / 0.1


def test_modality_ids_match_reference_table():
    # (satellite=False,) table from run_omnivla.py::run_forward_pass
    assert modality_id("pose") == 4
    assert modality_id("image+pose") == 5
    assert modality_id("image") == 6
    assert modality_id("language") == 7
    assert modality_id("language+pose") == 8
    with pytest.raises(ValueError):
        modality_id("satellite")


def test_all_goal_modalities_have_ids():
    for m in GOAL_MODALITIES:
        assert 0 <= modality_id(m) <= 8


def test_language_instruction_gating():
    assert to_language_instruction("go to the ATM", True) == "go to the ATM"
    assert to_language_instruction("go to the ATM", False) == "xxxx"
    assert to_language_instruction("", True) == "xxxx"
    assert to_language_instruction(None, True) == "xxxx"


def test_waypoints_action_shape_and_scale():
    chunk = np.zeros((8, 4), dtype=np.float32)
    chunk[:, 0] = np.arange(8)  # dx: 0..7 in 0.1 m units
    chunk[:, 2] = 0.0
    chunk[:, 3] = 1.0  # heading 90 deg
    action = waypoints_action(chunk)
    assert action["mode"] == "waypoints"
    wp = action["waypoints"]
    assert wp.shape == (8, 3) and wp.dtype == np.float32
    np.testing.assert_allclose(wp[:, 0], 0.1 * np.arange(8), atol=1e-6)
    np.testing.assert_allclose(wp[:, 2], np.pi / 2, atol=1e-6)


def test_waypoints_action_is_valid_env_action():
    """The adapter output actually drives the env's waypoints mode."""
    from waymark_sim.env import WaymarkEnv

    env = WaymarkEnv(recipe="supermarket")
    env.reset(seed=0)
    chunk = np.tile([5.0, 0.0, 1.0, 0.0], (8, 1)) * np.array([[1, 1, 1, 1]])
    chunk[:, 0] = np.linspace(2.0, 16.0, 8)  # forward ramp, 0.2..1.6 m
    _, _, _, _, info = env.step(waypoints_action(chunk))
    assert "collision" in info
    env.close()

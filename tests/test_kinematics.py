import numpy as np
import pytest

from waymark_sim.core.kinematics import unicycle_step, wrap_angle


def test_straight_line():
    pose = np.array([1.0, 2.0, np.pi / 4])
    out = unicycle_step(pose, v=2.0, omega=0.0, dt=0.5)
    np.testing.assert_allclose(
        out, [1.0 + np.cos(np.pi / 4), 2.0 + np.sin(np.pi / 4), np.pi / 4], atol=1e-12
    )


def test_arc_analytic():
    # v=1, omega=1 -> circle of radius 1 centered at (0, 1) starting from origin.
    pose = np.array([0.0, 0.0, 0.0])
    t = np.pi / 2
    out = unicycle_step(pose, v=1.0, omega=1.0, dt=t)
    np.testing.assert_allclose(out, [1.0, 1.0, np.pi / 2], atol=1e-12)


def test_full_circle_returns_to_start():
    pose = np.array([3.0, -2.0, 0.7])
    out = unicycle_step(pose, v=1.5, omega=0.5, dt=2 * np.pi / 0.5)
    np.testing.assert_allclose(out[:2], pose[:2], atol=1e-9)
    assert abs(wrap_angle(out[2] - pose[2])) < 1e-9


def test_pure_rotation():
    pose = np.array([1.0, 1.0, 0.0])
    out = unicycle_step(pose, v=0.0, omega=2.0, dt=0.25)
    np.testing.assert_allclose(out, [1.0, 1.0, 0.5], atol=1e-12)


def test_substep_composition_matches_single_step():
    # Exact integration: two half-steps equal one full step for constant inputs.
    pose = np.array([0.0, 0.0, 0.3])
    one = unicycle_step(pose, 1.0, 0.8, 0.4)
    two = unicycle_step(unicycle_step(pose, 1.0, 0.8, 0.2), 1.0, 0.8, 0.2)
    np.testing.assert_allclose(one, two, atol=1e-12)


@pytest.mark.parametrize("theta", [0.0, 3.5, -3.5, np.pi, -np.pi, 10.0])
def test_wrap_angle(theta):
    wrapped = wrap_angle(theta)
    assert -np.pi < wrapped <= np.pi
    np.testing.assert_allclose(np.sin(wrapped), np.sin(theta), atol=1e-12)
    np.testing.assert_allclose(np.cos(wrapped), np.cos(theta), atol=1e-12)

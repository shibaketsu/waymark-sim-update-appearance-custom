import numpy as np

from waymark_sim.core.collision import CollisionChecker

ROBOT_RADIUS = 0.30
WALL_INNER_X = 9.8  # east wall inner face of the toy world


def test_free_space_motion(toy_index):
    checker = CollisionChecker(toy_index, ROBOT_RADIUS)
    pose, collided = checker.move(
        np.array([2.0, 2.0, 0.0]), v=1.0, omega=0.0, dt=0.05, n_substeps=4
    )
    assert not collided
    np.testing.assert_allclose(pose, [2.2, 2.0, 0.0], atol=1e-12)


def test_wall_blocks_and_flags(toy_index):
    checker = CollisionChecker(toy_index, ROBOT_RADIUS)
    pose = np.array([9.0, 2.0, 0.0])  # 0.8 m from the east wall face, heading into it
    collided_once = False
    for _ in range(40):
        pose, collided = checker.move(pose, v=1.0, omega=0.0, dt=0.05, n_substeps=4)
        collided_once = collided_once or collided
    assert collided_once
    # Never penetrates: center stays at least robot_radius from the wall face.
    assert pose[0] <= WALL_INNER_X - ROBOT_RADIUS + 1e-9


def test_rollback_keeps_previous_substep_pose(toy_index):
    checker = CollisionChecker(toy_index, ROBOT_RADIUS)
    # Collision boundary is x = 9.5 (wall face 9.8 minus robot radius 0.3).
    start = np.array([9.3, 2.0, 0.0])
    pose, collided = checker.move(start, v=1.0, omega=0.0, dt=0.05, n_substeps=4)
    assert collided
    # Substeps land on 9.35, 9.40, 9.45 (free); 9.50 collides -> rollback to 9.45.
    np.testing.assert_allclose(pose, [9.45, 2.0, 0.0], atol=1e-9)
    assert not checker.in_collision(pose)


def test_box_collision(toy_index):
    checker = CollisionChecker(toy_index, ROBOT_RADIUS)
    pose = np.array([7.0, 5.0, np.pi / 2])  # south of the box, heading north
    collided_once = False
    for _ in range(40):
        pose, collided = checker.move(pose, v=1.0, omega=0.0, dt=0.05, n_substeps=4)
        collided_once = collided_once or collided
    assert collided_once
    assert pose[1] <= 6.5 - ROBOT_RADIUS + 1e-9  # box south face at y=6.5

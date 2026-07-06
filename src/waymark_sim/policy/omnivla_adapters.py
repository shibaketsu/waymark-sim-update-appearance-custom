"""Pure-numpy adapters between the env's obs schema and OmniVLA's model I/O.

No torch imports here: everything is unit-testable in the default env.
Conventions ported from third_party/OmniVLA/inference/run_omnivla.py.
"""

from __future__ import annotations

import numpy as np

# OmniVLA normalizes waypoint/goal positions by this spacing (meters).
METRIC_WAYPOINT_SPACING = 0.1
# Relative goals are clipped to this radius before normalization (meters).
GOAL_DIST_CLIP = 30.0

GOAL_MODALITIES = ("language", "image", "pose", "language+pose", "image+pose")

# (satellite, lan_prompt, pose_goal, image_goal) -> modality id, ported from
# run_omnivla.py::run_forward_pass. Only the ids reachable from
# GOAL_MODALITIES appear here (satellite is never used in the sim).
_MODALITY_TABLE = {
    ("language",): 7,
    ("image",): 6,
    ("pose",): 4,
    ("language", "pose"): 8,
    ("image", "pose"): 5,
}


def modality_id(goal_modality: str) -> int:
    """OmniVLA integer modality id for one of GOAL_MODALITIES."""
    key = tuple(sorted(goal_modality.split("+")))
    key = tuple(m for m in ("language", "image", "pose") if m in key)
    if goal_modality not in GOAL_MODALITIES or key not in _MODALITY_TABLE:
        raise ValueError(f"goal_modality must be one of {GOAL_MODALITIES}, got {goal_modality!r}")
    return _MODALITY_TABLE[key]


def uses_pose(goal_modality: str) -> bool:
    return "pose" in goal_modality.split("+")


def uses_image(goal_modality: str) -> bool:
    return "image" in goal_modality.split("+")


def uses_language(goal_modality: str) -> bool:
    return "language" in goal_modality.split("+")


def to_omnivla_goal_pose(goal_local: np.ndarray) -> np.ndarray:
    """Env `goal_local` [x_forward, y_left, dyaw] -> OmniVLA 4-vec.

    OmniVLA encodes the relative goal as [forward/s, left/s, cos dyaw,
    sin dyaw] with s = METRIC_WAYPOINT_SPACING, after clipping the distance
    to GOAL_DIST_CLIP -- the same x-forward/y-left convention as the model's
    waypoint output. Derivation from run_omnivla.py lines 127-153: the
    "inverted compass" heading (-c) fed to rotate_to_local_frame differs from
    the ENU yaw (pi/2 - c) by 90 deg, so rel_x/rel_y come out as right/
    forward, and [rel_y/s, -rel_x/s] is therefore [forward/s, left/s]
    (cross-checked against save_robot_behavior's plot axes).
    """
    dx, dy, dyaw = (float(v) for v in np.asarray(goal_local, dtype=np.float64))
    radius = float(np.hypot(dx, dy))
    if radius > GOAL_DIST_CLIP:
        dx *= GOAL_DIST_CLIP / radius
        dy *= GOAL_DIST_CLIP / radius
    return np.array(
        [
            dx / METRIC_WAYPOINT_SPACING,
            dy / METRIC_WAYPOINT_SPACING,
            np.cos(dyaw),
            np.sin(dyaw),
        ],
        dtype=np.float32,
    )


def to_language_instruction(instruction: str | None, use_language: bool) -> str:
    """The raw `inst` string fed to transform_datatype ("xxxx" disables language)."""
    inst = (instruction or "").strip()
    return inst if (use_language and inst) else "xxxx"


def waypoints_action(chunk: np.ndarray) -> dict:
    """Model output (8, 4) [dx, dy, cos, sin] (0.1 m units) -> env waypoints action."""
    wp = np.asarray(chunk, dtype=np.float32).reshape(-1, 4)
    xy = wp[:, :2] * METRIC_WAYPOINT_SPACING
    yaw = np.arctan2(wp[:, 3], wp[:, 2])
    return {
        "mode": "waypoints",
        "waypoints": np.column_stack([xy, yaw]).astype(np.float32),
    }

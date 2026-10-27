"""Frozen OmniVLA predictions shared by residual training and inference."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from waymark_sim.policy.omnivla_adapters import waypoints_action
from waymark_sim.rl.observations import SACConfig, validate_base_waypoints


class WaypointPredictor(Protocol):
    def predict_waypoints(self, obs: dict, info: dict) -> np.ndarray: ...


def make_base_policy(config: SACConfig) -> WaypointPredictor | None:
    if config.action_mode == "direct":
        return None
    from waymark_sim.render._gl import probe_gl

    probe_gl()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Residual SAC needs a CUDA GPU for frozen OmniVLA inference")
    from waymark_sim.policy.omnivla_policy import OmniVLAPolicy

    # predict_waypoints is stateless; training and validation share one 7B model.
    policy = OmniVLAPolicy(
        checkpoint=config.omnivla_checkpoint, goal_modality="pose", replan_every=1, recovery_steps=0
    )
    for module in (policy.vla, policy.pose_projector, policy.action_head):
        module.requires_grad_(False)
    return policy


def predict_base_waypoints(
    predictor: WaypointPredictor | None, obs: dict, info: dict
) -> np.ndarray | None:
    if predictor is None:
        return None
    chunk = np.asarray(predictor.predict_waypoints(obs, info))
    if chunk.shape != (8, 4) or not np.isfinite(chunk).all():
        raise ValueError("OmniVLA prediction must be a finite (8, 4) chunk")
    return validate_base_waypoints(waypoints_action(chunk)["waypoints"][:, :2]).copy()

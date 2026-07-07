"""Policy interface shared by oracles and learned policies.

A policy consumes the observation/info dicts and returns an action in one of
the env's two action forms: np.ndarray (2,) = (v, omega) or
{"mode": "waypoints", "waypoints": (K, 3)}.

`Policy` is the structural contract (reset + __call__). `BasePolicy` adds
default implementations of the optional viz/lifecycle hooks so callers never
have to probe with getattr/hasattr:

    planned_path : the path the policy currently intends to follow, for the
                   viewer to draw. Default None -- e.g. OmniVLA emits waypoint
                   actions tracked by the env's own pursuit, so the drawable
                   path lives on env.active_path, not the policy.
    cancel       : release any external resources (Nav2 action goals). No-op
                   by default.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Policy(Protocol):
    def reset(self, obs: dict[str, Any], info: dict[str, Any]) -> None: ...

    def __call__(self, obs: dict[str, Any], info: dict[str, Any]): ...


class BasePolicy:
    """Optional-hook defaults; concrete policies override reset/__call__."""

    def reset(self, obs: dict[str, Any], info: dict[str, Any]) -> None:
        raise NotImplementedError

    def __call__(self, obs: dict[str, Any], info: dict[str, Any]):
        raise NotImplementedError

    @property
    def planned_path(self) -> np.ndarray | None:
        """Path to draw for this policy; None means "use env.active_path"."""
        return None

    def cancel(self) -> None:
        """Release external resources (default no-op)."""

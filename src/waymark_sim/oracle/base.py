"""Policy interface shared by oracles and learned policies.

A policy consumes the observation/info dicts and returns an action in one of
the env's two action forms: np.ndarray (2,) = (v, omega) or
{"mode": "waypoints", "waypoints": (K, 3)}.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Policy(Protocol):
    def reset(self, obs: dict[str, Any], info: dict[str, Any]) -> None: ...

    def __call__(self, obs: dict[str, Any], info: dict[str, Any]): ...

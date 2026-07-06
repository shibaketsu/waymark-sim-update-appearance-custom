"""Learned policies. `OmniVLAPolicy` is exported lazily so that importing
this package never pulls torch (the sim core and default env stay torch-free)."""

from __future__ import annotations

__all__ = ["OmniVLAPolicy"]


def __getattr__(name: str):
    if name == "OmniVLAPolicy":
        from waymark_sim.policy.omnivla_policy import OmniVLAPolicy

        return OmniVLAPolicy
    raise AttributeError(name)

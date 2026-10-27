"""Forward SB3 scalar logs to W&B without a TensorBoard intermediary."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

from stable_baselines3.common.logger import KVWriter


class WandbOutputFormat(KVWriter):
    def __init__(self, run: Any):
        self.run = run
        self.run.define_metric("global_step")
        self.run.define_metric("*", step_metric="global_step")

    def write(
        self,
        key_values: dict[str, Any],
        key_excluded: dict[str, tuple[str, ...]],
        step: int = 0,
    ) -> None:
        metrics = {
            key: float(value)
            for key, value in key_values.items()
            if isinstance(value, Real)
            and math.isfinite(float(value))
            and "wandb" not in key_excluded.get(key, ())
        }
        if metrics:
            # W&B's internal event index is distinct from SAC timesteps.
            # Repeated eval/training dumps at the same timestep remain valid.
            self.run.log({**metrics, "global_step": step})

    def close(self) -> None:
        # The training entry point owns run.finish(), including exceptions.
        pass

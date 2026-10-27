"""Fixed-seed navigation validation, success-first selection and regression alerts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def navigation_score(metrics: dict) -> tuple[float, float, float, float]:
    """Never allow a higher return to outrank actual goal completion."""
    return (
        metrics["success_rate"],
        -metrics["mean_collisions"],
        metrics["mean_spl"],
        -metrics["mean_steps"],
    )


def evaluate_navigation(model, env, episodes: int, seed: int) -> tuple[dict, list[dict]]:
    rows = []
    for episode in range(episodes):
        continuous = getattr(
            getattr(getattr(env, "unwrapped", env), "config", None), "continuous_goals", False
        )
        episode_seed = None if continuous and episode else seed + episode
        obs, _ = env.reset(seed=episode_seed)
        total_reward = 0.0
        steps = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            if terminated or truncated:
                break
        rows.append(
            {
                "seed": episode_seed,
                "success": bool(info["is_success"]),
                "collisions": info["collision_count"],
                "spl": info["spl"],
                "steps": steps,
                "return": total_reward,
                "travelled": info["travelled"],
                "timeout": info["timeout"],
                "switches": info["controller_switches"],
                "rear_decisions": info["rear_decisions"],
                "distance": info["distance_to_goal"],
            }
        )
    metrics = {
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "mean_collisions": float(np.mean([r["collisions"] for r in rows])),
        "mean_spl": float(np.mean([r["spl"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "mean_switches": float(np.mean([r["switches"] for r in rows])),
        "mean_travelled": float(np.mean([r["travelled"] for r in rows])),
        "timeout_rate": float(np.mean([r["timeout"] for r in rows])),
        "stalled_rate": float(np.mean([r["travelled"] < 0.05 for r in rows])),
        "loop_rate": float(
            np.mean(
                [
                    (r["switches"] >= 6 and r["travelled"] < 0.5)
                    or (r["switches"] >= 10 and not r["success"])
                    for r in rows
                ]
            )
        ),
    }
    return metrics, rows


def regression_reasons(metrics: dict, best_success: float) -> list[str]:
    reasons = []
    if best_success - metrics["success_rate"] >= 0.4 - 1e-9:
        reasons.append("success rate dropped by at least 0.4")
    if metrics["stalled_rate"] >= 0.8:
        reasons.append("at least 80% of episodes travelled less than 5 cm")
    if metrics["loop_rate"] > 0:
        reasons.append("rear/SAC switching loop detected")
    return reasons


class NavigationEvalCallback(BaseCallback):
    def __init__(
        self,
        env,
        directory: Path,
        metadata: dict,
        frequency: int,
        episodes: int,
        seed: int,
        stop_on_regression: bool = False,
    ):
        super().__init__()
        self.env = env
        self.directory = directory
        self.metadata = metadata
        self.frequency = frequency
        self.episodes = episodes
        self.seed = seed
        self.stop_on_regression = stop_on_regression
        self.best_score: tuple[float, float, float, float] | None = None
        self.healthy = True

    def _evaluate(self) -> bool:
        metrics, rows = evaluate_navigation(self.model, self.env, self.episodes, self.seed)
        best_success = self.best_score[0] if self.best_score is not None else 0.0
        reasons = regression_reasons(metrics, best_success)
        record = {
            "timesteps": self.model.num_timesteps,
            "metrics": metrics,
            "episodes": rows,
            "warnings": reasons,
        }
        directory = self.directory / "evaluation"
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "metrics.jsonl").open("a") as output:
            output.write(json.dumps(record) + "\n")
        for name, value in metrics.items():
            self.logger.record(f"eval/{name}", value)
        self.logger.dump(self.model.num_timesteps)
        score = navigation_score(metrics)
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.model.save(self.directory / "best_model.zip")
            (self.directory / "best_model.json").write_text(json.dumps(self.metadata, indent=2))
            (directory / "best.json").write_text(json.dumps(record, indent=2))
        if reasons:
            print("NAVIGATION REGRESSION: " + "; ".join(reasons), flush=True)
        return not (reasons and self.stop_on_regression)

    def _on_training_start(self) -> None:
        # Include the unmodified OmniVLA initial policy as the baseline candidate.
        self.healthy = self._evaluate()

    def _on_step(self) -> bool:
        if not self.healthy:
            return False
        if self.n_calls % self.frequency == 0:
            self.healthy = self._evaluate()
        return self.healthy

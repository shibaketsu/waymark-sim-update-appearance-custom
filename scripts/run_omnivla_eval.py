"""Closed-loop OmniVLA evaluation: recipes x seeds -> success rate / SPL report.

The 7B model is loaded once and reused across recipes; the env provides
front_rgb / goal_rgb / instruction / goal_local per the policy's modality.

Usage:
    pixi run -e omnivla omnivla-eval -- --recipes supermarket mall plaza \
        --seeds 10 --goal-modality language
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_oracle_eval import evaluate
from waymark_sim.config import ObsConfig
from waymark_sim.env import WaymarkEnv
from waymark_sim.gen.recipes import available_recipes
from waymark_sim.oracle.astar_oracle import AStarOracle
from waymark_sim.policy.omnivla_adapters import GOAL_MODALITIES
from waymark_sim.render.config import RenderConfig


def make_env(recipe: str) -> WaymarkEnv:
    return WaymarkEnv(
        recipe=recipe,
        obs_config=ObsConfig(front_rgb=True, goal_rgb=True, instruction=True),
        render_config=RenderConfig(),
        lang="en",  # OmniVLA is trained on English instructions
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["omnivla", "oracle"], default="omnivla")
    parser.add_argument("--goal-modality", choices=GOAL_MODALITIES, default="language")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--replan-every", type=int, default=4)
    parser.add_argument("--recipes", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--save-all", action="store_true")
    args = parser.parse_args()

    recipes = args.recipes or available_recipes()
    out = args.out or Path(f"out/eval_omnivla/{args.goal_modality.replace('+', '_')}")

    if args.policy == "oracle":
        policy_factory = None  # evaluate() default: AStarOracle per env
    else:
        # Build one env first so EGL initializes before torch touches CUDA,
        # then load the model once and share it across recipes.
        make_env(recipes[0]).close()
        from waymark_sim.policy import OmniVLAPolicy

        policy = OmniVLAPolicy(
            checkpoint=args.checkpoint,
            goal_modality=args.goal_modality,
            replan_every=args.replan_every,
        )

        def policy_factory(env: WaymarkEnv):
            return policy

    report = evaluate(
        recipes,
        args.seeds,
        out,
        save_all=args.save_all,
        env_factory=make_env,
        policy_factory=policy_factory
        if args.policy == "omnivla"
        else (lambda env: AStarOracle(env)),
    )
    report["config"] = {
        "policy": args.policy,
        "goal_modality": args.goal_modality,
        "replan_every": args.replan_every,
        "seeds": args.seeds,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "recipes"} | report["recipes"], indent=2
        )
    )


if __name__ == "__main__":
    main()

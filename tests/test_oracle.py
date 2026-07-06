import sys
from pathlib import Path

import pytest

from waymark_sim.env import WaymarkEnv
from waymark_sim.gen.recipes import available_recipes
from waymark_sim.oracle.astar_oracle import AStarOracle

# Reuse the episode runner from the eval script instead of duplicating it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from run_oracle_eval import run_episode, save_trajectory_png

N_SEEDS = 20
MIN_SUCCESS_RATE = 0.95


@pytest.mark.slow
@pytest.mark.parametrize("recipe", available_recipes())
def test_oracle_success_rate(recipe):
    env = WaymarkEnv(recipe=recipe)
    policy = AStarOracle(env)
    failures = []
    try:
        for seed in range(N_SEEDS):
            episode = run_episode(env, policy, seed)
            if not episode["success"]:
                out = Path("out/eval/failures")
                save_trajectory_png(env, episode, out / f"{recipe}_seed{seed:04d}.png")
                failures.append(seed)
    finally:
        env.close()
    rate = 1.0 - len(failures) / N_SEEDS
    assert rate >= MIN_SUCCESS_RATE, (
        f"{recipe}: success rate {rate:.2f} < {MIN_SUCCESS_RATE} (failed seeds {failures}; "
        f"trajectories under out/eval/failures/)"
    )

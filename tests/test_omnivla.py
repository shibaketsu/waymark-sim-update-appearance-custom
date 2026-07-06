"""OmniVLA policy integration tests (omnivla env + GPU + downloaded checkpoint).

Run with: pixi run -e omnivla test-omnivla
"""

import numpy as np
import pytest

pytestmark = pytest.mark.omnivla

torch = pytest.importorskip("torch")

from waymark_sim.config import ObsConfig  # noqa: E402
from waymark_sim.env import WaymarkEnv  # noqa: E402
from waymark_sim.policy.omnivla_policy import resolve_checkpoint  # noqa: E402
from waymark_sim.render.config import RenderConfig  # noqa: E402

try:
    CHECKPOINT = resolve_checkpoint(None)
except FileNotFoundError:
    CHECKPOINT = None

needs_checkpoint = pytest.mark.skipif(
    CHECKPOINT is None or not torch.cuda.is_available(),
    reason="requires a downloaded OmniVLA checkpoint and a CUDA GPU",
)


def make_env() -> WaymarkEnv:
    return WaymarkEnv(
        recipe="supermarket",
        obs_config=ObsConfig(front_rgb=True, goal_rgb=True, instruction=True),
        render_config=RenderConfig(),
        lang="en",
    )


@pytest.fixture(scope="module")
def policy():
    env = make_env()  # EGL before torch CUDA init
    env.close()
    from waymark_sim.policy import OmniVLAPolicy

    return OmniVLAPolicy(checkpoint=CHECKPOINT, goal_modality="language", replan_every=4)


@needs_checkpoint
def test_policy_returns_valid_waypoints_action(policy):
    env = make_env()
    try:
        obs, info = env.reset(seed=0)
        policy.reset(obs, info)
        action = policy(obs, info)
        assert action["mode"] == "waypoints"
        wp = action["waypoints"]
        assert wp.shape == (8, 3) and wp.dtype == np.float32
        assert np.isfinite(wp).all()
        # Between replans the policy keeps following the stored chunk.
        obs, *_, info = env.step(action)
        follow = policy(obs, info)
        assert follow == {"mode": "waypoints"}
    finally:
        env.close()


@needs_checkpoint
def test_closed_loop_episode_completes(policy):
    """One full episode runs without exceptions (success is not a CI gate)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_oracle_eval import run_episode

    env = make_env()
    try:
        ep = run_episode(env, policy, seed=0)
        assert ep["steps"] > 0
        assert np.isfinite(ep["distance_to_goal"])
        print(f"episode: success={ep['success']} steps={ep['steps']} spl={ep['spl']:.2f}")
    finally:
        env.close()

import pytest

pytest.importorskip("stable_baselines3")

from waymark_sim.rl.evaluation import (
    evaluate_navigation,
    navigation_score,
    regression_reasons,
)

pytestmark = pytest.mark.rl


def test_success_outranks_return_and_collision_tiebreak():
    failed = dict(
        success_rate=0.0, mean_collisions=0.0, mean_spl=0.0, mean_steps=500.0, mean_return=100.0
    )
    arrived = dict(
        success_rate=1.0, mean_collisions=1.0, mean_spl=0.8, mean_steps=30.0, mean_return=-10.0
    )
    assert navigation_score(arrived) > navigation_score(failed)
    assert navigation_score(dict(arrived, mean_collisions=0.0)) > navigation_score(arrived)


@pytest.mark.parametrize("continuous", [False, True])
def test_fixed_seeds_and_loop_alert(continuous):
    from types import SimpleNamespace

    class Model:
        def predict(self, obs, deterministic):
            assert deterministic
            return 0, None

    class Env:
        def __init__(self):
            self.seeds = []
            self.config = SimpleNamespace(continuous_goals=continuous)

        def reset(self, seed):
            self.seeds.append(seed)
            return 0, {}

        def step(self, action):
            return (
                0,
                10.0,
                False,
                True,
                dict(
                    is_success=False,
                    collision_count=0,
                    spl=0.0,
                    travelled=0.0,
                    timeout=True,
                    controller_switches=50,
                    rear_decisions=50,
                    distance_to_goal=3.0,
                ),
            )

    env = Env()
    metrics, _ = evaluate_navigation(Model(), env, 2, 100)
    evaluate_navigation(Model(), env, 2, 100)
    assert env.seeds == ([100, None, 100, None] if continuous else [100, 101, 100, 101])
    assert metrics["loop_rate"] == 1
    assert len(regression_reasons(metrics, 0.8)) == 3


def test_callback_preserves_successful_best_and_stops_on_failure(tmp_path):
    from types import SimpleNamespace

    from waymark_sim.rl.evaluation import NavigationEvalCallback

    class Env:
        success = True

        def reset(self, seed):
            return 0, {}

        def step(self, action):
            return (
                0,
                1.0 if self.success else 100.0,
                self.success,
                not self.success,
                dict(
                    is_success=self.success,
                    collision_count=0,
                    spl=float(self.success),
                    travelled=3.0 if self.success else 0.0,
                    timeout=not self.success,
                    controller_switches=0 if self.success else 50,
                    rear_decisions=0,
                    distance_to_goal=0.0 if self.success else 3.0,
                ),
            )

    saved = []
    model = SimpleNamespace(
        predict=lambda obs, deterministic: (0, None),
        num_timesteps=0,
        save=lambda path: saved.append(path),
        logger=SimpleNamespace(record=lambda *a: None, dump=lambda *a: None),
    )
    env = Env()
    callback = NavigationEvalCallback(env, tmp_path, {}, 1, 1, 100, True)
    callback.model = model
    assert callback._evaluate()
    env.success = False
    model.num_timesteps = 1
    assert not callback._evaluate()
    assert len(saved) == 1
    import json

    assert (
        json.loads((tmp_path / "evaluation/best.json").read_text())["metrics"]["success_rate"] == 1
    )

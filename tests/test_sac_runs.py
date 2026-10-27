import runpy
import sys
from datetime import datetime
from pathlib import Path

import pytest

from waymark_sim.policy.sac_policy import latest_checkpoint


@pytest.mark.rl
@pytest.mark.parametrize(
    ("arguments", "expected_episodes", "expected_timesteps"),
    [([], 1000000, None), (["--episodes", "3"], 3, None), (["--timesteps", "8"], None, 8)],
)
def test_training_budget_cli(arguments, expected_episodes, expected_timesteps, monkeypatch):
    pytest.importorskip("torch")
    helpers = runpy.run_path(str(Path(__file__).parents[1] / "scripts/run_sac.py"))
    main = helpers["main"]
    captured = []
    monkeypatch.setitem(main.__globals__, "train", captured.append)
    monkeypatch.setattr(sys, "argv", ["run_sac.py", "train", *arguments])
    main()
    assert captured[0].episodes == expected_episodes
    assert captured[0].timesteps == expected_timesteps


def test_timestamp_run_directories_do_not_overwrite_existing_runs(tmp_path, monkeypatch):
    helpers = runpy.run_path(str(Path(__file__).parents[1] / "scripts/run_sac.py"))
    create_directory = helpers["create_run_directory"]

    class FixedClock:
        @staticmethod
        def now(timezone):
            assert str(timezone) == "Asia/Tokyo"
            return datetime(2026, 10, 14, 12, 34, 56, tzinfo=timezone)

    monkeypatch.setitem(create_directory.__globals__, "datetime", FixedClock)
    first = create_directory(None, root=tmp_path)
    (first / "model.zip").write_text("existing model")
    second = create_directory(None, root=tmp_path)
    assert first.name == "2026-10-14_12-34-56"
    assert second.name == "2026-10-14_12-34-56_01"
    assert (first / "model.zip").read_text() == "existing model"
    explicit = tmp_path / "custom"
    assert create_directory(explicit) == explicit


def test_latest_checkpoint_skips_incomplete_runs_and_supports_legacy(tmp_path):
    with pytest.raises(FileNotFoundError, match="No completed SAC model"):
        latest_checkpoint(tmp_path)
    legacy = tmp_path / "model.zip"
    legacy.touch()
    legacy.with_suffix(".json").touch()
    assert latest_checkpoint(tmp_path) == legacy
    for name in ("2026-10-13_12-00-00", "2026-10-14_12-00-00", "2026-10-15_12-00-00"):
        (tmp_path / name).mkdir()
    earlier = tmp_path / "2026-10-13_12-00-00/model.zip"
    earlier.touch()
    earlier.with_suffix(".json").touch()
    latest = tmp_path / "2026-10-14_12-00-00/model.zip"
    latest.touch()
    assert latest_checkpoint(tmp_path) == earlier
    latest.with_suffix(".json").touch()
    assert latest_checkpoint(tmp_path) == latest


def test_control_modes_override_saved_hybrid_without_requiring_rear_file(tmp_path):
    from waymark_sim.policy.sac_policy import select_control_mode
    from waymark_sim.rl.observations import SACConfig

    saved = SACConfig(
        action_mode="residual", rear_checkpoint=str(tmp_path / "missing.pt"), front_start=True
    )
    baseline = select_control_mode(saved, "residual", training=True)
    assert baseline.rear_checkpoint is None
    assert not baseline.front_start
    assert saved.front_start
    with pytest.raises(FileNotFoundError):
        select_control_mode(saved, "hybrid")
    checkpoint = tmp_path / "rear.pt"
    checkpoint.touch()
    hybrid = select_control_mode(saved, "hybrid", checkpoint, training=True)
    assert hybrid.front_start
    assert hybrid.rear_checkpoint == str(checkpoint)
    evaluation = select_control_mode(hybrid, "auto")
    assert not evaluation.front_start
    assert evaluation.rear_checkpoint == str(checkpoint)


def test_control_modes_reject_missing_teacher_and_direct_models():
    from waymark_sim.policy.sac_policy import select_control_mode
    from waymark_sim.rl.observations import SACConfig

    with pytest.raises(ValueError, match="requires --rear-checkpoint"):
        select_control_mode(SACConfig(action_mode="residual"), "hybrid")
    for mode in ("hybrid", "residual"):
        with pytest.raises(ValueError, match="require a residual"):
            select_control_mode(SACConfig(), mode)


def test_baseline_task_presets_are_explicit(monkeypatch):
    import shlex
    import tomllib

    root = Path(__file__).parents[1]
    manifest = tomllib.loads((root / "pixi.toml").read_text())
    command = manifest["feature"]["rl"]["tasks"]["sac-train-baseline"]["cmd"]
    helpers = runpy.run_path(str(root / "scripts/run_sac.py"))
    main = helpers["main"]
    captured = []
    monkeypatch.setitem(main.__globals__, "train", captured.append)
    monkeypatch.setattr(sys, "argv", shlex.split(command)[1:])
    main()
    args = captured[0]
    assert args.action_mode == "residual"
    assert args.control_mode == "residual"
    assert args.residual_max_ratio == -1
    assert args.render_quality == "high"
    assert args.rear_checkpoint is None
    for feature, task in (("rl", "sim-sac-baseline"), ("omnivla", "sim-omnivla-baseline")):
        command = manifest["feature"][feature]["tasks"][task]["cmd"]
        assert "--independent-goals" in command
        assert "--timeout-recovery none" in command


@pytest.mark.rl
def test_training_exception_preserves_model_and_error_metadata(tmp_path, monkeypatch):
    import json

    sb3 = pytest.importorskip("stable_baselines3")
    helpers = runpy.run_path(str(Path(__file__).parents[1] / "scripts/run_sac.py"))

    def fail_during_reset(self, *args, **kwargs):
        raise RuntimeError("simulated automatic reset failure")

    monkeypatch.setattr(sb3.SAC, "learn", fail_during_reset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_sac.py",
            "train",
            "--no-image",
            "--device",
            "cpu",
            "--threads",
            "1",
            "--timesteps",
            "1",
            "--eval-every",
            "0",
            "--buffer-size",
            "32",
            "--batch-size",
            "4",
            "--world-count",
            "1",
            "--out",
            str(tmp_path),
            "--save-replay",
        ],
    )
    with pytest.raises(RuntimeError, match="simulated automatic reset failure"):
        helpers["main"]()
    assert (tmp_path / "model.zip").is_file()
    assert (tmp_path / "model.replay.pkl").is_file()
    metadata = json.loads((tmp_path / "model.json").read_text())
    assert metadata["training_status"] == "error"
    assert "simulated automatic reset failure" in metadata["training_error"]
    sb3.SAC.load(tmp_path / "model.zip", device="cpu")

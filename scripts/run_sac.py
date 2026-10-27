"""Train/evaluate SAC waypoint policies: pixi run -e rl sac-train / sac-eval."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from waymark_sim.policy.sac_policy import latest_checkpoint, load_config, select_control_mode
from waymark_sim.rl.base_policy import make_base_policy
from waymark_sim.rl.env import SACNavigationEnv, make_training_sim
from waymark_sim.rl.observations import SACConfig
from waymark_sim.rl.rewards import RewardWeights


def save_metadata(path: Path, metadata: dict) -> None:
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


def create_run_directory(out: Path | None, root: Path = Path("out/sac")) -> Path:
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        return out
    timestamp = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d_%H-%M-%S")
    suffix = 0
    while True:
        directory = root / (timestamp if suffix == 0 else f"{timestamp}_{suffix:02d}")
        try:
            directory.mkdir(parents=True, exist_ok=False)
            return directory
        except FileExistsError:
            suffix += 1


def train(args) -> None:
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor

    config = SACConfig(
        use_image=not args.no_image,
        render_quality=args.render_quality,
        action_repeat=args.action_repeat,
        max_episode_steps=args.episode_max_steps,
        min_goal_distance=args.goal_min_distance,
        max_goal_distance=args.goal_max_distance,
        world_seed_offset=args.world_seed_offset,
        world_count=args.world_count,
        action_mode=args.action_mode or "direct",
        residual_scale=args.residual_scale if args.residual_scale is not None else 0.8,
        omnivla_checkpoint=str(args.omnivla_checkpoint) if args.omnivla_checkpoint else None,
    )
    weights = RewardWeights()
    reward_changed = False
    if args.resume:
        config = load_config(args.resume)
        if args.action_mode is not None and args.action_mode != config.action_mode:
            raise ValueError(
                "direct and residual SAC have different inputs; start a new residual run"
            )
        if args.residual_scale is not None and args.residual_scale != config.residual_scale:
            raise ValueError("resume must preserve the saved residual scale")
        if (
            args.omnivla_checkpoint is not None
            and str(args.omnivla_checkpoint.resolve()) != config.omnivla_checkpoint
        ):
            raise ValueError("resume must use the saved OmniVLA checkpoint")
        source = json.loads(args.resume.with_suffix(".json").read_text())
        if source["recipe"] != args.recipe:
            raise ValueError("resume recipe must match the checkpoint recipe")
        weights = RewardWeights(**source["reward"])
    old_protocol = (config.continuous_goals, config.contact_recovery_steps)
    if args.continuous_goals is not None:
        config = replace(config, continuous_goals=args.continuous_goals)
    if args.contact_recovery_steps is not None:
        config = replace(config, contact_recovery_steps=args.contact_recovery_steps)
    protocol_changed = old_protocol != (config.continuous_goals, config.contact_recovery_steps)
    if args.path_change_weight is not None:
        weights = replace(weights, path_change=args.path_change_weight)
    weights = replace(weights, collision=args.collision_weight)
    if args.residual_max_ratio is not None:
        config = replace(
            config,
            residual_max_ratio=(None if args.residual_max_ratio == -1 else args.residual_max_ratio),
        )
    elif not args.resume and config.action_mode == "residual":
        config = replace(config, residual_max_ratio=0.2)
    config = select_control_mode(config, args.control_mode, args.rear_checkpoint, training=True)
    if config.rear_checkpoint:
        if args.resume and not config.continuous_hybrid:
            raise ValueError(
                "legacy hybrid observations lack rear_active; start a new hybrid run "
                "instead of resuming the front-exit policy"
            )
        config = replace(config, continuous_hybrid=True, front_start=False)
    if config.rear_checkpoint:
        if config.action_mode != "residual":
            raise ValueError("rear imitation requires --action-mode residual for the front policy")
        if not Path(config.rear_checkpoint).is_file():
            raise FileNotFoundError(config.rear_checkpoint)
    if args.resume:
        reward_changed = (
            protocol_changed
            or asdict(weights) != source["reward"]
            or config.front_start != source["env"].get("front_start", False)
        )
        reward_changed = reward_changed or config.residual_max_ratio != source["env"].get(
            "residual_max_ratio"
        )
    if config.action_mode == "residual":
        from waymark_sim.policy.omnivla_policy import resolve_checkpoint

        config = replace(
            config, omnivla_checkpoint=str(resolve_checkpoint(config.omnivla_checkpoint).resolve())
        )
    base_policy = make_base_policy(config)
    metadata = {
        "algorithm": "SAC",
        "env": asdict(config),
        "reward": asdict(weights),
        "recipe": args.recipe,
        "seed": args.seed,
        "training_budget": {"episodes": args.episodes, "timesteps": args.timesteps},
    }
    args.out = create_run_directory(args.out)
    print(f"Run directory: {args.out.resolve()}", flush=True)
    sim = make_training_sim(args.recipe, config)
    evaluation_config = replace(
        config,
        world_seed_offset=config.world_seed_offset + config.world_count,
        world_count=4,
        front_start=False,
    )
    evaluation_sim = make_training_sim(args.recipe, evaluation_config)
    env = Monitor(SACNavigationEnv(sim, config, weights, base_policy=base_policy))
    eval_env = Monitor(
        SACNavigationEnv(
            evaluation_sim, evaluation_config, weights, base_policy=base_policy, enable_rear=True
        )
    )
    eval_env.reset(seed=args.seed + 10000)
    save_metadata(args.out / "best_model.zip", metadata)

    class SaveCheckpoint(BaseCallback):
        def __init__(self):
            super().__init__()
            self.completed_episodes = 0

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                for name, value in info.get("reward_terms", {}).items():
                    self.logger.record_mean(f"reward/{name}", value)
                self.logger.record_mean("navigation/route_deviation", info["route_deviation"])
                self.logger.record_mean("navigation/distance_to_goal", info["distance_to_goal"])
                if "episode" in info:
                    self.completed_episodes += 1
                    self.logger.record("time/completed_episodes", self.completed_episodes)
                    self.logger.record_mean("episode/collisions", info["collision_events"])
                    self.logger.record_mean("episode/collision_steps", info["collision_count"])
                    self.logger.record_mean("episode/spl", info["spl"])
                    self.logger.record_mean("episode/timeout", float(info["timeout"]))
                    self.logger.record_mean("episode/front_exit", float(info["front_exit"]))
                    self.logger.record_mean("episode/switches", info["controller_switches"])
                    self.logger.record_mean("episode/travelled", info["travelled"])
            if self.n_calls % args.tensorboard_log_every == 0 or (
                args.wandb and self.n_calls % args.wandb_log_every == 0
            ):
                self.logger.dump(self.num_timesteps)
            if self.n_calls % args.checkpoint_every == 0:
                checkpoint = args.out / f"checkpoint_{self.num_timesteps}.zip"
                self.model.save(checkpoint)
                save_metadata(checkpoint, metadata)
            return args.episodes is None or self.completed_episodes < args.episodes

        def _on_training_end(self) -> None:
            self.logger.dump(self.num_timesteps)

    wandb_run = None
    logger = None
    try:
        if args.resume:
            model = SAC.load(args.resume, env=env, device=args.device)
            replay_path = args.resume.with_suffix(".replay.pkl")
            if replay_path.exists() and not reward_changed:
                model.load_replay_buffer(replay_path)
            else:
                model.learning_starts = model.num_timesteps + args.learning_starts
                if reward_changed:
                    print(
                        "Reward or training domain changed; "
                        "starting a fresh replay buffer and warmup."
                    )
        else:
            model = SAC(
                "MultiInputPolicy",
                env,
                seed=args.seed,
                device=args.device,
                learning_rate=3e-4,
                gamma=config.gamma,
                tau=0.005,
                buffer_size=args.buffer_size,
                learning_starts=args.learning_starts,
                batch_size=args.batch_size,
                ent_coef="auto",
                train_freq=1,
                gradient_steps=1,
                policy_kwargs={"net_arch": [256, 256]},
                verbose=1,
            )
            if config.action_mode == "residual":
                import torch

                # Deterministic inference starts from the unmodified OmniVLA path.
                torch.nn.init.zeros_(model.actor.mu.weight)
                torch.nn.init.zeros_(model.actor.mu.bias)
        logger = configure(str(args.out / "logs"), ["stdout", "csv", "tensorboard"])
        if args.wandb:
            import wandb

            from waymark_sim.rl.wandb_logging import WandbOutputFormat

            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_name,
                mode=args.wandb_mode,
                id=args.wandb_run_id,
                resume="allow" if args.wandb_run_id else None,
                dir=str(args.out.resolve()),
                config={
                    **metadata,
                    "training": {
                        "timesteps": args.timesteps,
                        "buffer_size": model.buffer_size,
                        "batch_size": model.batch_size,
                        "learning_rate": model.learning_rate,
                        "learning_starts": model.learning_starts,
                        "tau": model.tau,
                        "device": str(model.device),
                        "resume_checkpoint": str(args.resume) if args.resume else None,
                    },
                },
            )
            logger.output_formats.append(WandbOutputFormat(wandb_run))
            (args.out / "wandb_run.json").write_text(
                json.dumps(
                    {
                        "id": wandb_run.id,
                        "url": wandb_run.url,
                        "mode": args.wandb_mode,
                    },
                    indent=2,
                )
                + "\n"
            )
        model.set_logger(logger)
        callbacks = [SaveCheckpoint()]
        if args.eval_every:
            from waymark_sim.rl.evaluation import NavigationEvalCallback

            callbacks.append(
                NavigationEvalCallback(
                    eval_env,
                    args.out,
                    metadata,
                    args.eval_every,
                    args.eval_episodes,
                    args.seed + 10000,
                    stop_on_regression=args.stop_on_regression,
                )
            )
        try:
            model.learn(
                total_timesteps=(
                    args.timesteps
                    if args.timesteps is not None
                    else args.episodes * config.max_episode_steps
                ),
                callback=callbacks,
                reset_num_timesteps=not bool(args.resume),
                log_interval=1,
            )
        except KeyboardInterrupt:
            metadata["training_status"] = "interrupted"
            print("Interrupted; saving the current SAC policy.")
            logger.dump(model.num_timesteps)
        except Exception as error:
            metadata["training_status"] = "error"
            metadata["training_error"] = f"{type(error).__name__}: {error}"
            raise
        else:
            metadata["training_status"] = "finished"
        finally:
            # DummyVecEnv can raise during automatic reset, before callbacks run.
            # Preserve learned weights even when recovery cannot safely continue.
            model.save(args.out / "model.zip")
            save_metadata(args.out / "model.zip", metadata)
            if args.save_replay:
                model.save_replay_buffer(args.out / "model.replay.pkl")
            print(f"saved {args.out / 'model.zip'}", flush=True)
    finally:
        env.close()
        eval_env.close()
        if logger is not None:
            logger.close()
        if wandb_run is not None:
            wandb_run.finish(exit_code=1 if sys.exc_info()[0] is not None else 0)


def evaluate(args) -> None:
    from stable_baselines3 import SAC

    args.checkpoint = args.checkpoint or latest_checkpoint()
    print(f"Evaluating {args.checkpoint}", flush=True)
    source = json.loads(args.checkpoint.with_suffix(".json").read_text())
    config = replace(
        load_config(args.checkpoint),
        world_seed_offset=args.world_seed_offset,
        world_count=args.world_count,
        front_start=False,
    )
    if args.omnivla_checkpoint is not None:
        config = replace(config, omnivla_checkpoint=str(args.omnivla_checkpoint))
    config = select_control_mode(config, args.control_mode, args.rear_checkpoint)
    if args.residual_max_ratio is not None:
        config = replace(
            config,
            residual_max_ratio=(None if args.residual_max_ratio == -1 else args.residual_max_ratio),
        )
    report_mode = "hybrid" if config.rear_checkpoint else config.action_mode
    args.out = args.out or args.checkpoint.parent / (
        "report_omnivla.json" if args.base_only else f"report_{report_mode}.json"
    )
    if args.base_only and config.action_mode != "residual":
        raise ValueError("--base-only requires a residual checkpoint with OmniVLA configuration")
    base_policy = make_base_policy(config)
    sim = make_training_sim(source["recipe"], config)
    # Evaluate legacy checkpoints with their original reward definition.
    saved_weights = {"path_change": 0.0, **source["reward"]}
    env = SACNavigationEnv(
        sim,
        config,
        RewardWeights(**saved_weights),
        base_policy=base_policy,
        enable_rear=not args.base_only,
    )
    model = None if args.base_only else SAC.load(args.checkpoint, device=args.device)
    rows = []
    viewer = None
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(
                seed=None if config.continuous_goals and episode else args.seed + episode
            )
            if args.view and viewer is None:
                from waymark_sim.rl.evaluation_viewer import EvaluationViewer

                viewer = EvaluationViewer(sim, port=args.port, quality=args.view_quality)
                env.step_observer = viewer.update
            if viewer is not None:
                viewer.start_episode(episode + 1, args.episodes)
                if env.reference is not None:
                    viewer.viz.update_reference_path(env.reference.path)
            total_reward = 0.0
            path_change_penalty = 0.0
            path_bending_penalty = 0.0
            rear_steps = 0
            while True:
                if viewer is not None:
                    viewer.before_decision()
                if model is None:
                    action = np.zeros(env.action_space.shape, dtype=np.float32)
                else:
                    action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                rear_steps += int(info.get("controller") == "rear_bc")
                path_change_penalty += info["reward_terms"]["path_change"]
                path_bending_penalty += info["reward_terms"]["path_bending"]
                if terminated or truncated:
                    break
            rows.append(
                {
                    "episode": episode,
                    "success": info["is_success"],
                    "spl": info["spl"],
                    "steps": env.decisions,
                    "rear_decisions": rear_steps,
                    "collisions": info["collision_count"],
                    "distance": info["distance_to_goal"],
                    "return": total_reward,
                    "travelled": info["travelled"],
                    "mean_path_change_penalty": path_change_penalty / env.decisions,
                    "mean_path_bending_penalty": path_bending_penalty / env.decisions,
                    "world_id": info["world_id"],
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    finally:
        if viewer is not None:
            viewer.close()
        env.close()
    report = {
        "checkpoint": str(args.checkpoint),
        "controller": (
            "omnivla"
            if args.base_only
            else "hybrid_residual_rear_bc"
            if config.rear_checkpoint
            else f"sac_{config.action_mode}"
        ),
        "env": asdict(config),
        "episodes": rows,
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "mean_spl": float(np.mean([row["spl"] for row in rows])),
        "mean_collisions": float(np.mean([row["collisions"] for row in rows])),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--recipe", default="supermarket")
    training.add_argument(
        "--out",
        type=Path,
        default=None,
        help="exact run directory (default: out/sac/JST timestamp)",
    )
    training.add_argument(
        "--tensorboard-log-every",
        type=int,
        default=100,
        help="flush learning metrics every N decisions",
    )
    budget = training.add_mutually_exclusive_group()
    budget.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="training episodes (default: 1000000; additional episodes on resume)",
    )
    budget.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="stop after N SAC decisions instead of counting episodes",
    )
    training.add_argument("--buffer-size", type=int, default=10000)
    training.add_argument("--learning-starts", type=int, default=1000)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument(
        "--no-image",
        action="store_true",
        help="omit SAC's image encoder; residual OmniVLA still requires images",
    )
    training.add_argument(
        "--action-mode",
        choices=("direct", "residual"),
        default=None,
        help="direct SAC or frozen OmniVLA + SAC correction (new runs: direct)",
    )
    training.add_argument(
        "--residual-scale",
        type=float,
        default=None,
        help="maximum per-axis waypoint correction in metres (default: 0.8)",
    )
    training.add_argument(
        "--render-quality",
        choices=("fast", "high"),
        default="fast",
        help="policy camera quality for new runs; saved in checkpoint metadata",
    )
    training.add_argument(
        "--continuous-goals",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="continue from previous goal position on one map",
    )
    training.add_argument(
        "--contact-recovery-steps",
        type=int,
        default=None,
        help="scripted reverse control steps after contact (new runs: 0)",
    )
    training.add_argument("--action-repeat", type=int, default=2)
    training.add_argument("--episode-max-steps", type=int, default=500)
    training.add_argument("--goal-min-distance", type=float, default=2.0)
    training.add_argument("--goal-max-distance", type=float, default=6.0)
    training.add_argument("--world-seed-offset", type=int, default=0)
    training.add_argument("--world-count", type=int, default=16)
    training.add_argument("--checkpoint-every", type=int, default=10000)
    training.add_argument("--eval-every", type=int, default=1000, help="0 disables periodic eval")
    training.add_argument(
        "--stop-on-regression",
        action="store_true",
        help="save and stop if fixed-seed validation detects collapse",
    )
    training.add_argument("--eval-episodes", type=int, default=5)
    training.add_argument("--resume", type=Path)
    training.add_argument("--save-replay", action="store_true")
    training.add_argument(
        "--collision-weight",
        type=float,
        default=10.0,
        help="penalty per collided control step (also applies on resume)",
    )
    training.add_argument(
        "--path-change-weight",
        type=float,
        default=None,
        help="penalty for sudden path changes (new runs: 0.5; 0 disables)",
    )
    training.add_argument("--wandb", action="store_true", help="log learning metrics to W&B")
    training.add_argument("--wandb-project", default="waymark-sim")
    training.add_argument("--wandb-entity", default=None, help="W&B account or team")
    training.add_argument("--wandb-name", default=None, help="display name for this run")
    training.add_argument("--wandb-mode", choices=("online", "offline"), default="online")
    training.add_argument("--wandb-run-id", default=None, help="resume an existing W&B run")
    training.add_argument("--wandb-log-every", type=int, default=100, help="log every N decisions")
    evaluation = commands.add_parser("eval")
    evaluation.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="model.zip (default: latest completed timestamp run)",
    )
    evaluation.add_argument(
        "--out", type=Path, default=None, help="report JSON (default: next to checkpoint)"
    )
    evaluation.add_argument("--episodes", type=int, default=20)
    evaluation.add_argument("--world-seed-offset", type=int, default=10000)
    evaluation.add_argument("--world-count", type=int, default=20)
    evaluation.add_argument(
        "--base-only",
        action="store_true",
        help="evaluate uncorrected OmniVLA using a residual run's conditions",
    )
    evaluation.add_argument(
        "--view", action="store_true", help="watch evaluation in a browser at 1x"
    )
    evaluation.add_argument(
        "--view-quality",
        choices=("fast", "high"),
        default="high",
        help="browser scene quality; policy camera inputs stay unchanged",
    )
    evaluation.add_argument("--port", type=int, default=8080, help="evaluation viewer port")
    for command in (training, evaluation):
        command.add_argument(
            "--residual-max-ratio",
            type=float,
            default=None,
            help="correction norm / base waypoint norm in [0,1); -1 disables; new runs: 0.2",
        )
        command.add_argument(
            "--control-mode",
            choices=("auto", "residual", "hybrid"),
            default="auto",
            help="auto: saved settings; residual: VLA + SAC only; hybrid: add rear BC",
        )
        command.add_argument(
            "--rear-checkpoint",
            type=Path,
            default=None,
            help="A*-imitated rear turn policy; enables hybrid evaluation",
        )
        command.add_argument(
            "--omnivla-checkpoint",
            type=Path,
            default=None,
            help="frozen OmniVLA checkpoint directory for residual SAC",
        )
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--device", default="auto")
        command.add_argument("--threads", type=int, default=4)
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != "--"])
    if args.residual_max_ratio is not None and (
        not np.isfinite(args.residual_max_ratio)
        or not (args.residual_max_ratio == -1 or 0 <= args.residual_max_ratio < 1)
    ):
        parser.error("--residual-max-ratio must be -1 or in [0, 1)")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.command == "train":
        if not np.isfinite(args.collision_weight) or args.collision_weight < 0:
            parser.error("--collision-weight must be finite and nonnegative")
        if args.episodes is None and args.timesteps is None:
            args.episodes = 1000000
        if (args.episodes is not None and args.episodes < 1) or (
            args.timesteps is not None and args.timesteps < 1
        ):
            parser.error("--episodes and --timesteps must be positive")
        if args.path_change_weight is not None and (
            not np.isfinite(args.path_change_weight) or args.path_change_weight < 0
        ):
            parser.error("--path-change-weight must be finite and nonnegative")
        if (
            min(
                args.buffer_size,
                args.batch_size,
                args.checkpoint_every,
                args.eval_episodes,
                args.wandb_log_every,
                args.tensorboard_log_every,
            )
            < 1
            or args.learning_starts < 0
            or args.eval_every < 0
        ):
            parser.error("training sizes must be positive; learning-starts/eval-every >= 0")
    elif args.episodes < 1:
        parser.error("--episodes must be positive")
    import torch

    torch.set_num_threads(args.threads)
    if args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

"""OmniVLA (7B, OpenVLA-OFT-based) as a waymark-sim policy.

Conforms to the `Policy` protocol (`reset(obs, info)` / `__call__(obs, info)`)
and returns `waypoints` actions tracked by the env's built-in pure pursuit.
The model I/O pipeline is ported from third_party/OmniVLA/inference/
run_omnivla.py (unmodified upstream code, imported via _prismatic_loader),
with the file/GPS plumbing replaced by the env's obs schema:

    front_rgb -> current image      goal_rgb -> goal image
    instruction -> language prompt  goal_local -> normalized goal pose 4-vec

Requires the `omnivla` pixi environment and a downloaded checkpoint
(`pixi run -e omnivla omnivla-download`).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from waymark_sim.oracle.base import BasePolicy
from waymark_sim.policy._prismatic_loader import REPO_ROOT, install_prismatic
from waymark_sim.policy.omnivla_adapters import (
    modality_id,
    to_language_instruction,
    to_omnivla_goal_pose,
    uses_image,
    uses_language,
    uses_pose,
    waypoints_action,
)

DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "omnivla-original"
IGNORE_INDEX = -100


def resolve_checkpoint(checkpoint: str | Path | None) -> Path:
    """Explicit arg > WAYMARK_OMNIVLA_CHECKPOINT env var > checkpoints/ default."""
    path = Path(checkpoint or os.environ.get("WAYMARK_OMNIVLA_CHECKPOINT") or DEFAULT_CHECKPOINT)
    if not path.is_dir():
        raise FileNotFoundError(
            f"OmniVLA checkpoint not found at {path}; run: pixi run -e omnivla omnivla-download"
        )
    return path


def _resume_step(checkpoint: Path) -> int:
    """Step encoded in the side-module filenames (action_head--<step>_checkpoint.pt)."""
    steps = sorted(
        int(p.name.split("--")[1].split("_")[0])
        for p in checkpoint.glob("action_head--*_checkpoint.pt")
    )
    if not steps:
        raise FileNotFoundError(f"no action_head--<step>_checkpoint.pt in {checkpoint}")
    return steps[-1]


class OmniVLAPolicy(BasePolicy):
    """`policy(obs, info) -> action` wrapper around OmniVLA.

    goal_modality: which goal conditioning the model receives --
        "language" | "image" | "pose" | "language+pose" | "image+pose".
    replan_every: run the 7B forward every N env steps; between replans the
        env's pure pursuit keeps following the last predicted waypoint chunk.
    recovery_steps: on collision, back up for this many steps before
        replanning (same escape behavior as AStarOracle; the model itself has
        no recovery and otherwise deadlocks against the rollback collision
        handling). 0 disables.
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        goal_modality: str = "language",
        replan_every: int = 4,
        recovery_steps: int = 5,
        device: str = "cuda",
    ):
        self.goal_modality = goal_modality
        self._modality_id_int = modality_id(goal_modality)  # validates early
        self.replan_every = max(1, int(replan_every))
        self.recovery_steps = max(0, int(recovery_steps))
        checkpoint = resolve_checkpoint(checkpoint)

        # EGL must be initialized before torch touches CUDA (shared GPU).
        from waymark_sim.render._gl import probe_gl

        probe_gl()

        import torch  # deferred: keep the sim core torch-free

        install_prismatic()
        from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
        from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction_MMNv1
        from prismatic.extern.hf.processing_prismatic import (
            PrismaticImageProcessor,
            PrismaticProcessor,
        )
        from prismatic.models.action_heads import L1RegressionActionHead_idcat
        from prismatic.models.backbones.llm.prompting import PurePromptBuilder
        from prismatic.models.projectors import ProprioProjector
        from prismatic.vla.action_tokenizer import ActionTokenizer
        from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, POSE_DIM
        from transformers import (
            AutoConfig,
            AutoImageProcessor,
            AutoModelForVision2Seq,
            AutoProcessor,
        )

        self._torch = torch
        self._prompt_builder_cls = PurePromptBuilder
        self._num_actions_chunk = NUM_ACTIONS_CHUNK
        self._action_dim = ACTION_DIM
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Mirror run_omnivla.py::define_model (HF Auto registration + loading).
        try:
            AutoConfig.register("openvla", OpenVLAConfig)
            AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
            AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
            AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction_MMNv1)
        except ValueError:
            pass  # already registered in this process

        self.processor = AutoProcessor.from_pretrained(str(checkpoint), trust_remote_code=True)
        self.vla = AutoModelForVision2Seq.from_pretrained(
            str(checkpoint),
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",  # flash-attn is not installed
        ).to(self.device)
        self.vla.vision_backbone.set_num_images_in_input(2)  # current + goal image
        self.vla.eval()

        step = _resume_step(checkpoint)
        self.pose_projector = self._load_module(
            ProprioProjector,
            ("pose_projector", "proprio_projector"),
            checkpoint,
            step,
            {"llm_dim": self.vla.llm_dim, "proprio_dim": POSE_DIM},
        )
        self.action_head = self._load_module(
            L1RegressionActionHead_idcat,
            ("action_head",),
            checkpoint,
            step,
            {
                "input_dim": self.vla.llm_dim,
                "hidden_dim": self.vla.llm_dim,
                "action_dim": ACTION_DIM,
            },
            to_bf16=True,
        )

        # +1 patch for the goal-pose token injected by the ProprioProjector.
        self.num_patches = (
            self.vla.vision_backbone.get_num_patches()
            * self.vla.vision_backbone.get_num_images_in_input()
            + 1
        )
        self.action_tokenizer = ActionTokenizer(self.processor.tokenizer)
        # Constant dummy action chunk: tokenized into the prompt only to mark
        # the action-token positions (reference uses np.random.rand(8, 4)).
        self._dummy_actions = np.zeros((NUM_ACTIONS_CHUNK, ACTION_DIM), dtype=np.float64)
        self._steps_since_replan: int | None = None

    # -- loading ------------------------------------------------------------------

    def _load_module(self, cls, names, checkpoint: Path, step: int, kwargs, to_bf16=False):
        torch = self._torch
        module = cls(**kwargs)
        path = next(
            (p for n in names if (p := checkpoint / f"{n}--{step}_checkpoint.pt").exists()),
            None,
        )
        if path is None:
            raise FileNotFoundError(f"none of {names} --{step}_checkpoint.pt in {checkpoint}")
        state = torch.load(path, map_location="cpu")
        state = {k.removeprefix("module."): v for k, v in state.items()}
        module.load_state_dict(state)
        if to_bf16:
            module = module.to(torch.bfloat16)
        return module.to(self.device).eval()

    # -- Policy protocol ------------------------------------------------------------

    def reset(self, obs: dict, info: dict) -> None:
        self._steps_since_replan = None
        self._recover_left = 0

    def __call__(self, obs: dict, info: dict):
        if self.recovery_steps and info.get("collision") and self._recover_left == 0:
            self._recover_left = self.recovery_steps
        if self._recover_left > 0:
            self._recover_left -= 1
            self._steps_since_replan = None  # force a fresh plan after backing up
            return np.array([-0.3, 0.0], dtype=np.float32)
        if self._steps_since_replan is None or self._steps_since_replan >= self.replan_every:
            chunk = self.predict_waypoints(obs, info)
            self._steps_since_replan = 1
            return waypoints_action(chunk)
        self._steps_since_replan += 1
        return {"mode": "waypoints"}  # keep following the stored chunk

    # -- inference ------------------------------------------------------------

    def predict_waypoints(self, obs: dict, info: dict) -> np.ndarray:
        """One model forward -> (NUM_ACTIONS_CHUNK, 4) [dx, dy, cos, sin] (0.1 m units)."""
        from PIL import Image

        current = Image.fromarray(np.asarray(obs["front_rgb"]))
        if uses_image(self.goal_modality) or "goal_rgb" in obs:
            # The reference always feeds a real goal image; for non-image
            # modalities the modality id masks it inside the model, but
            # feeding the actual goal view matches the training distribution.
            goal_img = Image.fromarray(np.asarray(obs["goal_rgb"]))
        else:
            goal_img = current
        inst = to_language_instruction(
            info.get("instruction") or obs.get("instruction"),
            uses_language(self.goal_modality),
        )
        if uses_pose(self.goal_modality):
            goal_pose = to_omnivla_goal_pose(obs["goal_local"])
        else:
            goal_pose = np.zeros(4, dtype=np.float32)
        batch = self._build_batch(current, goal_img, inst, goal_pose)
        return self._forward(batch)

    def _build_batch(self, current_img, goal_img, inst: str, goal_pose: np.ndarray) -> dict:
        """Port of run_omnivla.py transform_datatype + collator_custom (batch of 1)."""
        torch = self._torch
        tokenizer = self.processor.tokenizer
        image_transform = self.processor.image_processor.apply_transform

        chunk_string = self.action_tokenizer(self._dummy_actions[0]) + "".join(
            self.action_tokenizer(self._dummy_actions[1:])
        )
        human = (
            "No language instruction"
            if inst == "xxxx"
            else f"What action should the robot take to {inst}?"
        )
        prompt_builder = self._prompt_builder_cls("openvla")
        prompt_builder.add_turn("human", human)
        prompt_builder.add_turn("gpt", chunk_string)

        input_ids = torch.tensor(
            tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
        )[: tokenizer.model_max_length].unsqueeze(0)
        labels = input_ids.clone()
        labels[0, : -(len(chunk_string) + 1)] = IGNORE_INDEX
        pixel_values = torch.cat(
            (image_transform(current_img), image_transform(goal_img)), dim=0
        ).unsqueeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": input_ids.ne(tokenizer.pad_token_id),
            "labels": labels,
            "pixel_values": pixel_values,
            "goal_pose": torch.from_numpy(np.copy(goal_pose)).unsqueeze(0),
        }

    def _forward(self, batch: dict) -> np.ndarray:
        """Port of run_omnivla.py run_forward_pass (L1 regression head path)."""
        torch = self._torch
        from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask

        device = self.device
        mod_id = torch.as_tensor([self._modality_id_int], dtype=torch.float32)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.vla(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device),
                modality_id=mod_id.to(torch.bfloat16).to(device),
                labels=batch["labels"].to(device),
                output_hidden_states=True,
                proprio=batch["goal_pose"].to(torch.bfloat16).to(device),
                proprio_projector=self.pose_projector,
                use_film=False,
            )
            ground_truth = batch["labels"][:, 1:].to(device)
            mask = get_current_action_mask(ground_truth) | get_next_actions_mask(ground_truth)
            text_hidden = output.hidden_states[-1][:, self.num_patches : -1]
            actions_hidden = (
                text_hidden[mask]
                .reshape(1, self._num_actions_chunk * self._action_dim, -1)
                .to(torch.bfloat16)
            )
            predicted = self.action_head.predict_action(
                actions_hidden, mod_id.to(torch.bfloat16).to(device)
            )
        return predicted.float().cpu().numpy().reshape(self._num_actions_chunk, self._action_dim)

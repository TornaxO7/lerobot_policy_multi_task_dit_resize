"""A small Multi-Task DiT on CPU, with two cameras of different sizes.

Building the full policy loads CLIP's vision and text models. Tests that need it use the `clip`
fixture, which skips them unless the model is already in the Hugging Face cache, so the suite never
downloads anything; everything else runs without it.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from huggingface_hub import try_to_load_from_cache
from lerobot.configs.types import FeatureType, PolicyFeature

from lerobot_policy_multi_task_dit_resize import MultiTaskDiTResizeConfig, MultiTaskDiTResizePolicy

HEAD = "observation.images.head"
WRIST = "observation.images.wrist"
HEAD_SHAPE = (3, 72, 128)  # 16:9, like the head camera
WRIST_SHAPE = (3, 48, 64)  # 4:3, like the wrist cameras
RESIZE_SHAPE = (24, 32)
STATE_DIM = 4
ACTION_DIM = 4
N_OBS_STEPS = 2
HORIZON = 8
N_ACTION_STEPS = 4
TOKENS = 8
CLIP_MODEL = "openai/clip-vit-base-patch16"


def make_features(head_shape: tuple[int, ...] = HEAD_SHAPE) -> dict[str, PolicyFeature]:
    return {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
        HEAD: PolicyFeature(type=FeatureType.VISUAL, shape=head_shape),
        WRIST: PolicyFeature(type=FeatureType.VISUAL, shape=WRIST_SHAPE),
    }


def make_config(**overrides: Any) -> MultiTaskDiTResizeConfig:
    settings: dict[str, Any] = {
        "input_features": make_features(),
        "output_features": {"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        "device": "cpu",
        "push_to_hub": False,
        "n_obs_steps": N_OBS_STEPS,
        "horizon": HORIZON,
        "n_action_steps": N_ACTION_STEPS,
        "num_train_timesteps": 4,
        "hidden_dim": 32,
        "num_layers": 1,
        "num_heads": 2,
        "timestep_embed_dim": 16,
        "image_resize_shape": RESIZE_SHAPE,
        "image_crop_shape": None,
    }
    settings.update(overrides)
    return MultiTaskDiTResizeConfig(**settings)


def language(batch_size: int) -> dict[str, torch.Tensor]:
    return {
        "observation.language.tokens": torch.randint(0, 1000, (batch_size, TOKENS)),
        "observation.language.attention_mask": torch.ones(batch_size, TOKENS, dtype=torch.long),
    }


def make_observation(batch_size: int = 1) -> dict[str, torch.Tensor]:
    """One observation, as `select_action` receives it."""
    return {
        "observation.state": torch.randn(batch_size, STATE_DIM),
        HEAD: torch.rand(batch_size, *HEAD_SHAPE),
        WRIST: torch.rand(batch_size, *WRIST_SHAPE),
        **language(batch_size),
    }


def make_training_batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    """A training batch: `n_obs_steps` observations and `horizon` actions per sample."""
    return {
        "observation.state": torch.randn(batch_size, N_OBS_STEPS, STATE_DIM),
        HEAD: torch.rand(batch_size, N_OBS_STEPS, *HEAD_SHAPE),
        WRIST: torch.rand(batch_size, N_OBS_STEPS, *WRIST_SHAPE),
        **language(batch_size),
        "action": torch.randn(batch_size, HORIZON, ACTION_DIM),
        "action_is_pad": torch.zeros(batch_size, HORIZON, dtype=torch.bool),
    }


def bare_policy(config: MultiTaskDiTResizeConfig) -> MultiTaskDiTResizePolicy:
    """The policy without its models: enough for `_prepare_batch`, which only reads the config."""
    policy = MultiTaskDiTResizePolicy.__new__(MultiTaskDiTResizePolicy)
    torch.nn.Module.__init__(policy)
    policy.config = config
    return policy


def record_vision_sizes(policy: MultiTaskDiTResizePolicy) -> list[tuple[int, ...]]:
    """Collect the shape of every image batch the vision encoder receives, in call order."""
    shapes: list[tuple[int, ...]] = []

    def hook(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        shapes.append(tuple(args[0].shape))

    policy.observation_encoder.vision_encoder.register_forward_pre_hook(hook)
    return shapes


@pytest.fixture
def clip() -> None:
    """Skip the test unless CLIP is in the local Hugging Face cache."""
    for filename in ("config.json", "pytorch_model.bin"):  # the repo has no safetensors
        if not isinstance(try_to_load_from_cache(CLIP_MODEL, filename), str):
            pytest.skip(f"{CLIP_MODEL} is not in the Hugging Face cache")

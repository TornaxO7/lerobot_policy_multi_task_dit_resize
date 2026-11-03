from __future__ import annotations

import pytest
import torch
from conftest import (
    HEAD,
    HEAD_SHAPE,
    N_OBS_STEPS,
    RESIZE_SHAPE,
    WRIST,
    bare_policy,
    make_config,
    make_observation,
    make_training_batch,
    record_vision_sizes,
)
from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy

from lerobot_policy_multi_task_dit_resize import MultiTaskDiTResizePolicy
from lerobot_policy_multi_task_dit_resize.modeling_multi_task_dit_resize import resize_cameras, resize_image

CHANNELS = HEAD_SHAPE[0]


# -- Without CLIP --


def test_training_batch_stacks_cameras_of_different_sizes():
    prepared = bare_policy(make_config())._prepare_batch(make_training_batch(batch_size=2))

    assert prepared["observation.images"].shape == (2, N_OBS_STEPS, 2, CHANNELS, *RESIZE_SHAPE)


def test_observation_stacks_cameras_of_different_sizes():
    prepared = bare_policy(make_config())._prepare_batch(make_observation(batch_size=1))

    assert prepared["observation.images"].shape == (1, 2, CHANNELS, *RESIZE_SHAPE)


def test_the_callers_batch_is_not_modified():
    batch = make_training_batch()
    head = batch[HEAD]

    bare_policy(make_config())._prepare_batch(batch)

    assert batch[HEAD] is head
    assert "observation.images" not in batch


def test_no_resize_shape_leaves_the_batch_itself():
    batch = make_observation()

    assert resize_cameras(batch, [HEAD, WRIST], None) is batch


def test_resize_keeps_leading_dimensions():
    image = torch.rand(2, 3, 3, 72, 128)

    assert resize_image(image, 24, 32).shape == (2, 3, 3, 24, 32)


def test_resize_at_the_target_size_returns_the_image_itself():
    image = torch.rand(1, 3, 24, 32)

    assert resize_image(image, 24, 32) is image


def test_resize_matches_upstreams_resize():
    """Multi-Task DiT's own resize, used when every camera already has one size."""
    import torchvision

    image = torch.rand(2, 3, 72, 128)
    upstream = torchvision.transforms.Resize(
        size=RESIZE_SHAPE, interpolation=torchvision.transforms.InterpolationMode.BILINEAR, antialias=True
    )

    assert torch.allclose(resize_image(image, *RESIZE_SHAPE), upstream(image), atol=1e-6)


def test_upstream_cannot_stack_them():
    """Upstream's validation aside, its stack itself fails on these cameras."""
    with pytest.raises(RuntimeError, match="stack"):
        MultiTaskDiTPolicy._prepare_batch(bare_policy(make_config()), make_training_batch())


# -- With CLIP --


def test_training_runs_and_clip_sees_one_size(clip):
    torch.manual_seed(0)
    policy = MultiTaskDiTResizePolicy(make_config(image_resize_shape=(224, 224), image_crop_shape=(224, 224)))
    sizes = record_vision_sizes(policy)
    policy.train()

    loss, _ = policy.forward(make_training_batch(batch_size=2))
    loss.backward()

    assert sizes == [(2 * N_OBS_STEPS * 2, CHANNELS, 224, 224)]


def test_inference_runs_and_returns_an_action(clip):
    torch.manual_seed(0)
    policy = MultiTaskDiTResizePolicy(make_config(image_resize_shape=(240, 320), image_crop_shape=(224, 224)))
    sizes = record_vision_sizes(policy)
    policy.reset()

    action = policy.select_action(make_observation())

    assert action.shape == (1, 4)
    assert sizes == [(N_OBS_STEPS * 2, CHANNELS, 224, 224)]


def test_a_checkpoint_loads_as_this_policy_and_resizes_the_same(clip, tmp_path):
    config = make_config(image_resize_shape=(240, 320), image_crop_shape=(224, 224))
    MultiTaskDiTResizePolicy(config).save_pretrained(tmp_path)

    loaded = MultiTaskDiTResizePolicy.from_pretrained(tmp_path)
    loaded.reset()

    assert isinstance(loaded, MultiTaskDiTResizePolicy)
    assert tuple(loaded.config.image_resize_shape) == (240, 320)
    assert loaded.select_action(make_observation()).shape == (1, 4)

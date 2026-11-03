from __future__ import annotations

from dataclasses import dataclass

import draccus
import pytest
from conftest import HEAD_SHAPE, RESIZE_SHAPE, WRIST_SHAPE, make_config, make_features
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.multi_task_dit.configuration_multi_task_dit import MultiTaskDiTConfig

from lerobot_policy_multi_task_dit_resize import MultiTaskDiTResizeConfig


@dataclass
class TrainLike:
    """The shape of lerobot-train's config as far as the policy is concerned: a `policy` choice field."""

    policy: PreTrainedConfig | None = None


def test_command_line_selects_the_policy_and_parses_the_shape():
    config = draccus.parse(
        TrainLike,
        args=["--policy.type=multi_task_dit_resize", "--policy.image_resize_shape=[240, 320]"],
    )

    assert isinstance(config.policy, MultiTaskDiTResizeConfig)
    assert config.policy.type == "multi_task_dit_resize"
    assert config.policy.image_resize_shape == (240, 320)


def test_upstream_refuses_cameras_of_different_sizes_even_with_a_resize_shape():
    """The reason this plugin exists; if this starts passing, upstream may have fixed it."""
    config = MultiTaskDiTConfig(
        input_features=make_features(), image_resize_shape=RESIZE_SHAPE, device="cpu", push_to_hub=False
    )

    with pytest.raises(ValueError, match="shape"):
        config.validate_features()


def test_cameras_of_different_sizes_are_accepted_with_a_resize_shape():
    make_config().validate_features()


def test_cameras_of_different_sizes_without_a_resize_shape_are_refused_with_a_hint():
    config = make_config(image_resize_shape=None)

    with pytest.raises(ValueError, match="image_resize_shape"):
        config.validate_features()


def test_cameras_of_one_size_need_no_resize_shape():
    make_config(image_resize_shape=None, input_features=make_features(head_shape=WRIST_SHAPE)).validate_features()


def test_a_crop_larger_than_the_resize_shape_is_disabled():
    assert make_config(image_resize_shape=(24, 32), image_crop_shape=(224, 224)).image_crop_shape is None


def test_a_crop_within_the_resize_shape_is_kept():
    assert make_config(image_resize_shape=(240, 320), image_crop_shape=(224, 224)).image_crop_shape == (224, 224)


@pytest.mark.parametrize("shape", [[240], [240, 320, 3], [0, 320], [-1, 320], [240.5, 320], [True, 320], "240x320"])
def test_a_shape_that_is_not_two_positive_integers_is_refused(shape):
    with pytest.raises(ValueError, match=r"\[height, width\]"):
        make_config(image_resize_shape=shape)


def test_the_config_survives_a_checkpoint(tmp_path):
    make_config()._save_pretrained(tmp_path)

    loaded = PreTrainedConfig.from_pretrained(tmp_path)

    assert isinstance(loaded, MultiTaskDiTResizeConfig)
    assert tuple(loaded.image_resize_shape) == RESIZE_SHAPE
    assert tuple(loaded.input_features["observation.images.head"].shape) == HEAD_SHAPE

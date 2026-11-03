"""Configuration for Multi-Task DiT with cameras of different sizes.

No `from __future__ import annotations` here: draccus reads the field types to parse the command
line and `config.json`, and resolves them from the class itself.
"""

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.multi_task_dit.configuration_multi_task_dit import MultiTaskDiTConfig

SHAPE_DIMS = 2


def check_resize_shape(shape: object) -> tuple[int, int]:
    """Check that a resize shape is two positive integers.

    Args:
        shape: The configured `image_resize_shape`.

    Returns:
        The shape as `(height, width)`.

    Raises:
        ValueError: If it is not two positive integers.
    """
    values = list(shape) if isinstance(shape, list | tuple) else []
    # bool is an int to Python, and `[true, 320]` is a typo, not a size.
    valid = len(values) == SHAPE_DIMS and all(
        isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in values
    )
    if not valid:
        raise ValueError(f"image_resize_shape must be [height, width] as two positive integers, got {shape!r}")
    return int(values[0]), int(values[1])


@PreTrainedConfig.register_subclass("multi_task_dit_resize")
@dataclass
class MultiTaskDiTResizeConfig(MultiTaskDiTConfig):
    """Multi-Task DiT, with every camera resized to `image_resize_shape` before the cameras are stacked.

    Multi-Task DiT stacks its cameras into one tensor before it resizes them, so it refuses a
    dataset whose cameras differ in size, even with `image_resize_shape` set. This config takes
    every setting of Multi-Task DiT unchanged, adds none, and accepts such a dataset when
    `image_resize_shape` is set. The policy then resizes each camera on its own, before stacking.
    The resize is part of the policy, so it is saved in the checkpoint's `config.json` and a
    deployed policy resizes exactly as the trained one did, from whatever size the camera delivers.

    From the command line:

        lerobot-train --policy.type=multi_task_dit_resize --policy.image_resize_shape='[240, 320]' ...
    """

    def __post_init__(self) -> None:
        """Validate the resize shape as soon as the config exists, before any dataset is loaded."""
        if self.image_resize_shape is not None:
            self.image_resize_shape = check_resize_shape(self.image_resize_shape)
        super().__post_init__()

    def validate_features(self) -> None:
        """Accept cameras of different sizes when they are all resized to one.

        Called once the dataset's features are known. Multi-Task DiT's own check does two things:
        it disables a crop that does not fit the images, and it requires every camera to have the
        same size. With `image_resize_shape` set, every camera has that size once the policy has
        resized it, and `__post_init__` has already fitted the crop to it, so neither is left to do.

        Raises:
            ValueError: If the cameras differ in size and `image_resize_shape` is not set.
        """
        if self.image_resize_shape is not None:
            return
        try:
            super().validate_features()
        except ValueError as error:
            raise ValueError(
                f"{error}. Set --policy.image_resize_shape='[height, width]' to resize every camera to one size."
            ) from error

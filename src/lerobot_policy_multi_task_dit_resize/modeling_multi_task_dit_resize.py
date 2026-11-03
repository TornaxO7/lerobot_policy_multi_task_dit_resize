"""Multi-Task DiT with every camera resized to one size before the cameras are stacked.

Multi-Task DiT stacks its cameras into one tensor in `_prepare_batch`, which both `forward`
(training) and `select_action` (inference) go through, and resizes them only afterwards. Resizing
each camera there, before the stack, lets cameras of different sizes through, in training and in
deployment alike. Multi-Task DiT's own resize then finds every image at its target size already.
"""

from __future__ import annotations

from collections.abc import Iterable

from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy
from torch import Tensor
from torch.nn import functional

from .configuration_multi_task_dit_resize import MultiTaskDiTResizeConfig

IMAGE_DIMS = 3  # channels, height, width


def resize_image(image: Tensor, height: int, width: int) -> Tensor:
    """Resize the last two dimensions of an image tensor.

    Bilinear with antialiasing, which is what Multi-Task DiT's own `image_resize_shape` resize
    (torchvision's `Resize` on a tensor) computes.

    Args:
        image: `(..., C, H, W)`, any number of leading dimensions.
        height: Target height.
        width: Target width.

    Returns:
        `(..., C, height, width)`, or `image` itself when it already has that size.
    """
    if tuple(image.shape[-2:]) == (height, width):
        return image
    leading = image.shape[:-IMAGE_DIMS]
    flat = image.reshape(-1, *image.shape[-IMAGE_DIMS:])
    resized = functional.interpolate(flat, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
    return resized.reshape(*leading, *resized.shape[-IMAGE_DIMS:])


def resize_cameras(
    batch: dict[str, Tensor], cameras: Iterable[str], shape: tuple[int, int] | None
) -> dict[str, Tensor]:
    """Resize the given cameras of a batch to one shape.

    Args:
        batch: A training or observation batch.
        cameras: The image feature keys to resize.
        shape: `(height, width)`, or None to leave the batch as it is.

    Returns:
        A shallow copy of `batch` with the cameras resized, or `batch` itself when `shape` is None.
    """
    if shape is None:
        return batch
    height, width = shape
    resized = dict(batch)
    for key in cameras:
        resized[key] = resize_image(batch[key], height, width)
    return resized


class MultiTaskDiTResizePolicy(MultiTaskDiTPolicy):
    """Multi-Task DiT that resizes every camera to `config.image_resize_shape` before stacking them."""

    config_class = MultiTaskDiTResizeConfig
    name = "multi_task_dit_resize"

    config: MultiTaskDiTResizeConfig

    def _prepare_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Resize every camera, then stack them as Multi-Task DiT does.

        Args:
            batch: A training or observation batch.

        Returns:
            The batch with the stacked cameras under `observation.images`.
        """
        resized = resize_cameras(batch, self.config.image_features, self.config.image_resize_shape)
        prepared: dict[str, Tensor] = super()._prepare_batch(resized)
        return prepared

"""Pre- and post-processors for Multi-Task DiT with resizing.

Resizing happens inside the policy, so the processors are Multi-Task DiT's own. LeRobot looks this
function up by naming convention (`processor_<type>.make_<type>_pre_post_processors`) for policies
it does not know, which is why it exists even though it only delegates.
"""

from __future__ import annotations

from typing import Any

from lerobot.policies.multi_task_dit.processor_multi_task_dit import make_multi_task_dit_pre_post_processors
from lerobot.processor import PolicyProcessorPipeline
from torch import Tensor

from .configuration_multi_task_dit_resize import MultiTaskDiTResizeConfig


def make_multi_task_dit_resize_pre_post_processors(
    config: MultiTaskDiTResizeConfig,
    dataset_stats: dict[str, dict[str, Tensor]] | None = None,
) -> tuple[PolicyProcessorPipeline[Any, Any], PolicyProcessorPipeline[Any, Any]]:
    """Build Multi-Task DiT's processors for this policy.

    Args:
        config: The policy config.
        dataset_stats: Normalization statistics of the dataset.

    Returns:
        The pre-processor and post-processor.
    """
    processors: tuple[PolicyProcessorPipeline[Any, Any], PolicyProcessorPipeline[Any, Any]] = (
        make_multi_task_dit_pre_post_processors(config, dataset_stats=dataset_stats)
    )
    return processors

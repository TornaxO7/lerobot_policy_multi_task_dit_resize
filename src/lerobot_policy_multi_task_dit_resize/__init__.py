"""LeRobot Multi-Task DiT policy that resizes every camera to one size before stacking them.

Importing this package registers the policy type `multi_task_dit_resize`. `lerobot-train` imports
it by itself (any installed distribution named `lerobot_policy_*`); anything else that loads a
checkpoint must import it, or call `lerobot.utils.import_utils.register_third_party_plugins()`,
first.
"""

from .configuration_multi_task_dit_resize import MultiTaskDiTResizeConfig
from .modeling_multi_task_dit_resize import MultiTaskDiTResizePolicy
from .processor_multi_task_dit_resize import make_multi_task_dit_resize_pre_post_processors

__all__ = [
    "MultiTaskDiTResizeConfig",
    "MultiTaskDiTResizePolicy",
    "make_multi_task_dit_resize_pre_post_processors",
]

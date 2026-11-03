"""lerobot-train finds plugins on its own; these check that it finds this one.

Importing the package in the test process would register the policy whether or not discovery
works, so discovery is checked in a fresh interpreter that never imports it directly.
"""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys

DISCOVER = """
from lerobot.configs.policies import PreTrainedConfig
from lerobot.utils.import_utils import register_third_party_plugins

assert "multi_task_dit_resize" not in PreTrainedConfig.get_known_choices()
register_third_party_plugins()
assert "multi_task_dit_resize" in PreTrainedConfig.get_known_choices()
"""


def test_the_installed_name_is_one_lerobot_looks_for():
    names = {dist.metadata["Name"] for dist in importlib.metadata.distributions()}

    assert "lerobot_policy_multi_task_dit_resize" in names


def test_register_third_party_plugins_finds_the_policy():
    result = subprocess.run([sys.executable, "-c", DISCOVER], capture_output=True, text=True, check=False)  # noqa: S603

    assert result.returncode == 0, result.stderr


def test_lerobot_resolves_the_policy_class_by_its_type():
    from lerobot.policies.factory import get_policy_class

    from lerobot_policy_multi_task_dit_resize import MultiTaskDiTResizePolicy

    assert get_policy_class("multi_task_dit_resize") is MultiTaskDiTResizePolicy

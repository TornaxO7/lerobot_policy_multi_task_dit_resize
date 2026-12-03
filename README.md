# lerobot_policy_multi_task_dit_resize

This plugin gives an option to resize every image from a dataset to be the same size
before a Multi-Task DiT policy gets it.

## Install

Into the same environment as LeRobot (0.6.x):

```bash
uv pip install git+https://github.com/TornaxO7/lerobot_policy_multi_task_dit_resize
```

## Train

```bash
lerobot-train \
  --policy.type=multi_task_dit_resize \
  --policy.image_resize_shape='[240, 320]' \
  ...   # every other Multi-Task DiT argument, unchanged
```

- The size is `[height, width]`, the same for every camera. Cameras with another aspect ratio are stretched to it.
- Without `image_resize_shape`, cameras of different sizes are refused as before, with a hint to set it. Cameras of one
  size need no `image_resize_shape`, and the policy then behaves exactly like `multi_task_dit`.

`lerobot-train` finds the plugin by itself: it imports every installed distribution whose name starts with
`lerobot_policy_`.

## Deploy

`image_resize_shape` is saved in the checkpoint's `config.json`, and the resize is part of the policy, so a loaded
checkpoint resizes exactly as it did in training, from whatever size the camera delivers.

The plugin has to be installed wherever the checkpoint is loaded, and imported before loading, because only
`lerobot-train` imports plugins by itself:

```python
import lerobot_policy_multi_task_dit_resize  # registers the policy type "multi_task_dit_resize"
```

or, for every installed plugin at once:

```python
from lerobot.utils.import_utils import register_third_party_plugins

register_third_party_plugins()
```

Without either, loading fails on the unknown policy type rather than running at the wrong size.

## Develop

```bash
uv sync
uv run pytest
uv run mypy
uv run ruff check && uv run ruff format --check
```

The tests that build the full policy need CLIP (`openai/clip-vit-base-patch16`) in the Hugging Face cache and are
skipped without it; the suite never downloads anything.

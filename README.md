# lerobot_policy_multi_task_dit_resize

[LeRobot](https://github.com/huggingface/lerobot)'s Multi-Task DiT policy for datasets whose cameras differ in size, such
as a 1280×720 head camera and 640×480 wrist cameras.

Multi-Task DiT stacks all cameras into one tensor before it resizes them. A dataset with cameras of different sizes is
therefore refused when training starts, even with `image_resize_shape` set:

```
ValueError: Image 'observation.images.wrist_left' shape (3, 480, 640) != 'observation.images.head' shape (3, 720, 1280)
```

This plugin resizes every camera to `image_resize_shape` on its own, before the stack. It adds no setting and leaves
everything else Multi-Task DiT does unchanged.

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
- The crop (`image_crop_shape`, default `[224, 224]`, the input size of CLIP) is then taken from the resized image. With
  `[240, 320]`, a crop of 224×224 covers most of each image. A crop larger than `image_resize_shape` is disabled, as in
  Multi-Task DiT itself, and CLIP then receives the resized image, so without a crop `image_resize_shape` should be
  `[224, 224]`.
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

## How it works

Multi-Task DiT stacks its cameras in `_prepare_batch`, which both `forward` (training) and `select_action` (inference)
go through. `MultiTaskDiTResizePolicy` overrides it to resize each camera first, with the same bilinear, antialiased
resize Multi-Task DiT uses for `image_resize_shape`, and then stacks them as before. Multi-Task DiT's own resize then
finds every image at its target size already. Its vision encoder (CLIP's class token) and everything after it does not
depend on the camera size.

`MultiTaskDiTResizeConfig.validate_features` skips Multi-Task DiT's check that all cameras have one size when
`image_resize_shape` is set, since after the resize they do.

`_prepare_batch` is private to LeRobot, which is why the dependency is pinned to `lerobot>=0.6,<0.7`.

## Develop

```bash
uv sync
uv run pytest
uv run mypy
uv run ruff check && uv run ruff format --check
```

The tests that build the full policy need CLIP (`openai/clip-vit-base-patch16`) in the Hugging Face cache and are
skipped without it; the suite never downloads anything.

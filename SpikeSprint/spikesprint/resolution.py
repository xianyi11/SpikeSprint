from __future__ import annotations

from collections.abc import Mapping


DEFAULT_IMAGE_SIZE = (224, 224)


def image_size_from_config(config: Mapping[str, object]) -> tuple[int, int]:
    """Return the requested content resolution as ``(height, width)``."""

    if "image_height" in config or "image_width" in config:
        if "image_height" not in config or "image_width" not in config:
            raise ValueError("image_height and image_width must be configured together")
        height = int(config["image_height"])
        width = int(config["image_width"])
    elif "image_size" in config:
        value = config["image_size"]
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError("image_size sequence must contain height and width")
            height, width = map(int, value)
        else:
            height = width = int(value)
    else:
        height, width = DEFAULT_IMAGE_SIZE
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")
    return height, width


def patch_aligned_size(
    image_size: tuple[int, int], patch_size: int = 16
) -> tuple[int, int]:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    return tuple(((value + patch_size - 1) // patch_size) * patch_size for value in image_size)


def token_geometry(
    image_size: tuple[int, int], patch_size: int = 16
) -> dict[str, object]:
    padded = patch_aligned_size(image_size, patch_size)
    grid = (padded[0] // patch_size, padded[1] // patch_size)
    return {
        "content_size": list(image_size),
        "padded_size": list(padded),
        "right_bottom_padding": [padded[1] - image_size[1], padded[0] - image_size[0]],
        "patch_size": patch_size,
        "patch_grid": list(grid),
        "tokens_with_cls": grid[0] * grid[1] + 1,
    }

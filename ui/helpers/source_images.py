"""Extra source images for multi-face swap (the "More Source Images" upload)."""

import logging
from typing import Any, List, Optional, Sequence

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger("FaceOff")

MAX_EXTRA_SOURCES = 16


def load_extra_source_images(files: Optional[Sequence[Any]]) -> List[np.ndarray]:
    """Read the uploaded extra source images as RGB arrays, in upload order."""
    if not files:
        return []
    if not isinstance(files, (list, tuple)):
        files = [files]
    if len(files) > MAX_EXTRA_SOURCES:
        raise gr.Error(
            f"Too many extra source images ({len(files)}); the limit is "
            f"{MAX_EXTRA_SOURCES}."
        )

    from utils.validation import resolve_gradio_file_path, validate_safe_path

    images = []
    for file_obj in files:
        path = resolve_gradio_file_path(file_obj)
        try:
            validate_safe_path(path)
            with Image.open(path) as img:
                # Phone photos carry rotation in EXIF; apply it like gr.Image does.
                images.append(np.array(ImageOps.exif_transpose(img).convert("RGB")))
        except Exception as exc:
            name = path.rsplit("/", 1)[-1]
            logger.warning("Could not read extra source image %s: %s", path, exc)
            raise gr.Error(f"Could not read source image '{name}': {exc}") from exc
    return images

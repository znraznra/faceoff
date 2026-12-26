"""
Face detection helpers for UI.
Consolidates duplicate face detection logic across UI components.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.face_processor import filter_faces_by_confidence, sort_faces_by_position
from core.media_processor import MediaProcessor
from utils.config_manager import config

logger = logging.getLogger("FaceOff")

_ui_processor: Optional[MediaProcessor] = None


def _get_ui_processor() -> MediaProcessor:
    """Reuse preloaded model-pool processor (TensorRT when enabled)."""
    global _ui_processor
    if _ui_processor is None:
        _ui_processor = MediaProcessor(
            device_id=0,
            use_tensorrt=config.tensorrt_enabled,
            optimize_models=False,
        )
        logger.debug(
            "UI face-detection processor initialized (TensorRT=%s)",
            config.tensorrt_enabled,
        )
    else:
        _ui_processor._ensure_bound()
    return _ui_processor


def _pil_to_rgb_array(pil_image: Image.Image) -> np.ndarray:
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    return np.array(pil_image)


def add_index_overlay(face_pil: Image.Image, index: int) -> Image.Image:
    """
    Add index number overlay to face thumbnail.

    Args:
        face_pil: Face thumbnail as PIL Image
        index: Face index number

    Returns:
        Face image with index overlay
    """
    draw = ImageDraw.Draw(face_pil)
    font_size = max(24, int(face_pil.width * 0.15))

    # Try to load a nice font
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", font_size)
        except:
            font = ImageFont.load_default()

    text = str(index)

    # Get text size (handle both old and new PIL versions)
    try:
        bbox_text = draw.textbbox((0, 0), text, font=font)
        text_width = bbox_text[2] - bbox_text[0]
        text_height = bbox_text[3] - bbox_text[1]
    except:
        text_width, text_height = draw.textsize(text, font=font)

    # Draw background rectangle
    padding_text = 8
    x, y = padding_text, padding_text
    bg_rect = [x - 4, y - 4, x + text_width + 4, y + text_height + 4]
    draw.rectangle(bg_rect, fill=(0, 0, 0, 180))

    # Draw text
    draw.text((x, y), text, fill=(255, 255, 255), font=font)

    return face_pil


def extract_face_thumbnails(
    image_rgb: "np.ndarray", faces_raw: List, with_index: bool = True
) -> List[Image.Image]:
    """
    Extract face thumbnails from image with optional index overlays.

    Args:
        image_rgb: Image as RGB numpy array
        faces_raw: List of detected face objects
        with_index: Whether to add index number overlays

    Returns:
        List of face thumbnails as PIL Images
    """
    face_thumbnails = []

    for idx, face in enumerate(faces_raw):
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]

        # Add padding
        padding = 20
        h, w = image_rgb.shape[:2]
        x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
        x2, y2 = min(w, x2 + padding), min(h, y2 + padding)

        # Crop face
        face_crop = image_rgb[y1:y2, x1:x2]
        face_pil = Image.fromarray(face_crop)

        # Add index overlay if requested
        if with_index:
            face_pil = add_index_overlay(face_pil, idx)

        face_thumbnails.append(face_pil)

    return face_thumbnails


def source_face_gallery(
    processor, source_img, extra_sources, face_confidence: float
) -> List[Tuple[Image.Image, str]]:
    """
    Source face thumbnails from the main source image plus any extra ones,
    numbered in the same order the swap uses (see processing.source_faces).
    """
    from processing.source_faces import detect_source_face_groups, source_image_list
    from ui.helpers.source_images import load_extra_source_images

    extras = load_extra_source_images(extra_sources)
    images = source_image_list(_pil_to_rgb_array(source_img), extras)
    groups = detect_source_face_groups(processor.get_faces, images, face_confidence)
    gallery: List[Tuple[Image.Image, str]] = []
    for image_idx, (image, faces) in enumerate(groups):
        for face in faces:
            idx = len(gallery)
            thumb = extract_face_thumbnails(image, [face], with_index=False)[0]
            where = "main image" if image_idx == 0 else f"extra image {image_idx}"
            gallery.append(
                (add_index_overlay(thumb, idx), f"Source Face {idx} · {where}")
            )
    return gallery


def detect_faces_simple(pil_image: Image.Image, confidence: float = 0.5) -> str:
    """
    Simple face detection for UI preview (just returns status text).

    Args:
        pil_image: PIL Image to detect faces in
        confidence: Detection confidence threshold

    Returns:
        Status text describing detection results
    """
    if pil_image is None:
        return ""

    try:
        processor = _get_ui_processor()
        faces = processor.get_faces(_pil_to_rgb_array(pil_image))
        faces = filter_faces_by_confidence(faces, confidence)
        if not faces:
            return "No faces detected"
        scores = ", ".join(f"{getattr(f, 'det_score', 0):.2f}" for f in faces[:5])
        return f"Detected {len(faces)} face(s) (scores: {scores})"
    except Exception as e:
        logger.error("Face detection error: %s", e)
        return f"❌ Error: {str(e)}"


def detect_faces_for_mapping(
    source_img: Image.Image,
    target_img: Image.Image,
    face_confidence: float,
    extra_sources=None,
) -> Tuple[List[Image.Image], List[Image.Image], str, dict, dict, dict, dict]:
    """
    Detect faces in both images for mapping UI.

    Args:
        source_img: Source PIL Image
        target_img: Target PIL Image
        face_confidence: Detection confidence threshold

    Returns:
        Tuple of (src_faces, tgt_faces, status, src_dropdown, tgt_dropdown,
                 src_visibility, tgt_visibility)
    """
    if source_img is None or target_img is None:
        return (
            [],
            [],
            "Upload both images first",
            gr.update(choices=[]),
            gr.update(choices=[]),
            gr.update(visible=False),
            gr.update(visible=False),
        )

    processor = _get_ui_processor()

    try:
        tgt_rgb = _pil_to_rgb_array(target_img)
        src_faces = source_face_gallery(
            processor, source_img, extra_sources, face_confidence
        )

        tgt_faces_raw = processor.get_faces(tgt_rgb)
        tgt_faces_raw = filter_faces_by_confidence(tgt_faces_raw, face_confidence)
        tgt_faces_raw = sort_faces_by_position(tgt_faces_raw)
        tgt_faces = extract_face_thumbnails(tgt_rgb, tgt_faces_raw, with_index=True)

        # Check if faces were detected
        if not src_faces or not tgt_faces:
            status = f"⚠️ Detection failed - Source: {len(src_faces)} faces, Target: {len(tgt_faces)} faces"
            return (
                [],
                [],
                status,
                gr.update(choices=[]),
                gr.update(choices=[]),
                gr.update(visible=False),
                gr.update(visible=False),
            )

        # Create dropdown choices
        src_choices = [f"Source Face {i}" for i in range(len(src_faces))]
        tgt_choices = [f"Target Face {i}" for i in range(len(tgt_faces))]
        status = f"✅ Detected {len(src_faces)} source face(s) and {len(tgt_faces)} target face(s)"

        return (
            src_faces,
            tgt_faces,
            status,
            gr.update(
                choices=src_choices, value=src_choices[0] if src_choices else None
            ),
            gr.update(
                choices=tgt_choices, value=tgt_choices[0] if tgt_choices else None
            ),
            gr.update(visible=True),
            gr.update(visible=True),
        )

    except Exception as e:
        logger.error(f"Face detection for mapping failed: {e}")
        return (
            [],
            [],
            f"❌ Error: {str(e)}",
            gr.update(choices=[]),
            gr.update(choices=[]),
            gr.update(visible=False),
            gr.update(visible=False),
        )


# ---------------------------------------------------------------------------
# Whole-clip scan (Video and GIF tabs)
# ---------------------------------------------------------------------------

_THUMB_MAX_SIDE = 256


def _video_scan_plan(duration: float, source_fps: float) -> Tuple[float, int]:
    """Pick (decode fps, expected sample count) to cover the whole clip."""
    per_second = float(
        config.get("face_detection", "video_scan_samples_per_second", default=2.0)
    )
    max_samples = int(config.get("face_detection", "video_scan_max_samples", default=240))
    min_samples = 12
    if duration <= 0:
        return max(per_second, 0.1), max_samples
    samples = int(round(duration * per_second))
    samples = max(min_samples, min(max_samples, samples))
    sample_fps = samples / duration
    if source_fps > 0:
        sample_fps = min(sample_fps, source_fps)
    return sample_fps, samples


def _format_timestamp(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def _identity_thumbnail(crop: np.ndarray, index: int) -> Image.Image:
    thumb = Image.fromarray(crop)
    if max(thumb.size) > _THUMB_MAX_SIDE:
        thumb.thumbnail((_THUMB_MAX_SIDE, _THUMB_MAX_SIDE))
    elif max(thumb.size) < 128:
        scale = 128 / max(thumb.size)
        thumb = thumb.resize(
            (max(1, int(thumb.width * scale)), max(1, int(thumb.height * scale)))
        )
    return add_index_overlay(thumb, index)


def scan_video_identities(
    video_path: str,
    face_confidence: float,
    progress=None,
    processor: Optional[MediaProcessor] = None,
):
    """
    Detect faces in frames sampled across the whole video and group them
    into people. Returns ``(identities, frames_scanned)``.
    """
    from core.face_identity import cluster_identities, observations_from_frame
    from utils import video_io

    meta = video_io.probe_video(video_path)
    duration = float(meta.get("duration") or 0.0)
    sample_fps, expected = _video_scan_plan(duration, float(meta.get("fps") or 0.0))
    processor = processor or _get_ui_processor()
    threshold = float(
        config.get("face_detection", "identity_cluster_threshold", default=0.42)
    )

    observations = []
    scanned = 0
    with video_io.StreamingFrameReader(
        video_path, fps=sample_fps, hwaccel=False
    ) as reader:
        while True:
            frames = reader.read_chunk(8)
            if not frames:
                break
            for frame in frames:
                timestamp = scanned / sample_fps
                faces = processor.get_faces(frame)
                faces = filter_faces_by_confidence(faces, face_confidence)
                observations.extend(observations_from_frame(frame, faces, timestamp))
                scanned += 1
                if progress is not None:
                    progress(
                        min(scanned / max(expected, 1), 1.0),
                        desc=f"Scanning for faces ({scanned}/{expected} frames)",
                    )

    logger.info(
        "Video face scan: %d frame(s) at %.2f fps, %d face(s) detected",
        scanned,
        sample_fps,
        len(observations),
    )
    return cluster_identities(observations, threshold=threshold), scanned


def detect_faces_video(
    source_img,
    target_file,
    face_confidence,
    extra_sources=None,
    progress=gr.Progress(),
):
    """Video tab "Detect Faces": scan the whole video, one entry per person."""
    return _detect_faces_whole_clip(
        "video", source_img, target_file, face_confidence, progress, extra_sources
    )


def detect_faces_gif(
    source_img,
    target_file,
    face_confidence,
    extra_sources=None,
    progress=gr.Progress(),
):
    """GIF tab "Detect Faces": scan every part of the GIF, one entry per person."""
    return _detect_faces_whole_clip(
        "gif", source_img, target_file, face_confidence, progress, extra_sources
    )


def _detect_faces_whole_clip(
    media_kind: str,
    source_img,
    target_file,
    face_confidence,
    progress=None,
    extra_sources=None,
):
    """
    Scan the WHOLE target clip (video or GIF), one gallery entry per person.

    Returns 8 values: (src_gallery, tgt_gallery, status, src_dropdown,
    tgt_dropdown, src_visible, tgt_visible, mappings_text). The previous
    mappings are cleared because target indices now refer to the new scan.
    """
    from ui.handlers.processing_handlers import get_face_mapping_manager
    from utils.validation import resolve_gradio_file_path

    manager = get_face_mapping_manager(media_kind)
    noun = "GIF" if media_kind == "gif" else "video"

    def _fail(status: str):
        manager.set_target_identities(None)
        manager.clear()
        return (
            [],
            [],
            status,
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
            gr.update(visible=False),
            gr.update(visible=False),
            "No mappings",
        )

    if source_img is None or target_file is None:
        return _fail(f"Upload both source image and target {noun} first")

    try:
        processor = _get_ui_processor()
        src_faces = source_face_gallery(
            processor, source_img, extra_sources, face_confidence
        )

        from utils.server_lifecycle import busy

        target_path = resolve_gradio_file_path(target_file)
        with busy():  # long clips: idle auto-shutdown must wait
            identities, scanned = scan_video_identities(
                target_path, face_confidence, progress=progress, processor=processor
            )

        if not src_faces or not identities:
            return _fail(
                f"⚠️ Detection failed - Source: {len(src_faces)} face(s), "
                f"Target {noun}: {len(identities)} person(s) in {scanned} frame(s)"
            )

        tgt_gallery = []
        for idx, ident in enumerate(identities):
            share = 100.0 * ident.appearances / max(scanned, 1)
            caption = (
                f"Target Face {idx} · on screen {share:.0f}% · "
                f"first seen {_format_timestamp(ident.first_seen)}"
            )
            tgt_gallery.append((_identity_thumbnail(ident.thumbnail, idx), caption))

        manager.clear()
        manager.set_target_identities([ident.embedding for ident in identities])

        src_choices = [f"Source Face {i}" for i in range(len(src_faces))]
        tgt_choices = [f"Target Face {i}" for i in range(len(identities))]
        status = (
            f"✅ {len(src_faces)} source face(s); {len(identities)} different "
            f"people found across the whole {noun} ({scanned} frames scanned). "
            "Pick a source face, then click the target person to swap."
        )
        return (
            src_faces,
            tgt_gallery,
            status,
            gr.update(choices=src_choices, value=src_choices[0]),
            gr.update(choices=tgt_choices, value=tgt_choices[0]),
            gr.update(visible=True),
            gr.update(visible=True),
            "No mappings",
        )

    except Exception as e:
        logger.error("%s face scan failed: %s", noun, e, exc_info=True)
        return _fail(f"❌ Error: {str(e)}")

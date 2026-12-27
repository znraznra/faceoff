"""
FaceOff "studio" UI (ui.layout: studio, the default).

One screen: a create panel on the left (Image / GIF / Video switch, face and
target uploads, who-goes-where, settings in four sections, Swap at the foot)
and a result canvas on the right. Library, Models, Settings and Logs reuse
the existing pages; the header nav (a burger menu below 820 px) selects them.

The swap itself goes through the same code as the classic UI:
``ui.handlers.processing_handlers._process_input`` (validation, then
``processing.orchestrator.process_media``). Options that the pipeline reads
from config at use time (swap model, mouth, occlusion, pixel boost, mask
smoothing, DFM file) are set in memory with ``config.update`` just before
each swap, so the panel controls apply to that swap. They are not written
to config.yaml: the Settings page still holds the saved defaults.

All help text follows ASD-STE100: short sentences, active voice, one
instruction per sentence, simple approved words.
"""

# Suppress third-party warnings BEFORE imports that trigger them (as ui/app.py).
import warnings

warnings.filterwarnings(
    "ignore", message=r".*`rcond` parameter will change.*", category=FutureWarning
)
warnings.filterwarnings(
    "ignore", message=r".*parameter 'pretrained' is deprecated.*", category=UserWarning
)
warnings.filterwarnings(
    "ignore", message=r".*Arguments other than a weight enum.*", category=UserWarning
)

import logging  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import gradio as gr  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from processing.job_control import request_job_cancel  # noqa: E402
from processing.model_manager import get_model_status  # noqa: E402
from ui import studio_pages  # noqa: E402
from ui.handlers.preset_handlers import (  # noqa: E402
    get_preset_choices,
    get_preset_manager,
)
from ui.helpers.gpu_utils import get_gpu_options  # noqa: E402
from utils import server_lifecycle  # noqa: E402
from utils.config_manager import config  # noqa: E402
from utils.constants import (  # noqa: E402
    DEFAULT_FACE_CONFIDENCE,
    DEFAULT_GFPGAN_ENABLED,
    DEFAULT_GFPGAN_WEIGHT,
    DEFAULT_HAT_MODEL,
    DEFAULT_MODEL,
    DEFAULT_OUTSCALE,
    DEFAULT_PRE_PAD,
    DEFAULT_SWINIR_MODEL,
    DEFAULT_TILE_SIZE,
    DEFAULT_USE_FP32,
    HAT_MODEL_OPTIONS,
    MODEL_OPTIONS,
    SWINIR_MODEL_OPTIONS,
)
from utils.logging_setup import setup_logging  # noqa: E402

setup_logging()
logger = logging.getLogger("FaceOff")

for _sub in ("", "image", "gif", "video"):
    (Path("outputs") / _sub).mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Choices and help text (ASD-STE100)
# ---------------------------------------------------------------------------

MODES = ["Image", "GIF", "Video"]
MODE_KIND = {"Image": "image", "GIF": "gif", "Video": "video"}
MODE_TARGET = {
    "Image": ("Into image", "The image that gets the new face."),
    "GIF": ("Into GIF", "The GIF that gets the new face."),
    "Video": ("Into video", "The video that gets the new face."),
}

# display name: (config value, resolution, download size, detail, likeness, skin, speed, text)
# Ratings 1-5 are relative to the other models in this list.
SWAP_MODELS: Dict[str, Tuple] = {
    "HyperSwap 1A": (
        "hyperswap_1a_256",
        "256 px",
        "400 MB",
        3,
        3,
        4,
        4,
        "Gives clean, natural skin and a good likeness. Use this model for most files.",
    ),
    "HyperSwap 1B": (
        "hyperswap_1b_256",
        "256 px",
        "400 MB",
        3,
        4,
        4,
        4,
        "Keeps more of the skin tone and lips from your face photo than 1A.",
    ),
    "HyperSwap 1C": (
        "hyperswap_1c_256",
        "256 px",
        "400 MB",
        3,
        5,
        4,
        4,
        "Gives the strongest likeness of the HyperSwap models.",
    ),
    "GHOST 3": (
        "ghost_3_256",
        "256 px",
        "850 MB",
        3,
        5,
        2,
        3,
        "Gives a strong likeness. The skin texture can look rough.",
    ),
    "SimSwap 512": (
        "simswap_unofficial_512",
        "512 px",
        "240 MB",
        5,
        3,
        3,
        3,
        "Gives the most detail. The skin colour can change a little. "
        "Use it for large, sharp faces.",
    ),
    "inswapper 128": (
        "inswapper_128",
        "128 px",
        "530 MB",
        1,
        3,
        3,
        5,
        "The original model. It is the fastest. Large faces can look soft.",
    ),
    "DeepFaceLab (DFM)": (
        "dfm",
        "varies",
        "varies",
        4,
        5,
        4,
        3,
        "Uses a model that you trained for 1 person. It ignores your face photo.",
    ),
}
SWAP_VALUE_TO_NAME = {v[0]: k for k, v in SWAP_MODELS.items()}

QUALITY = {
    "Fast": "Uses inswapper 128. No repair. No upscale. Use it for quick tests.",
    "Balanced": "Uses HyperSwap 1A and GFPGAN at 50 %. Gives a good result for most files.",
    "Best": "Uses HyperSwap 1C, detail boost 2, CodeFormer and 2× upscale. It is slow. "
    "It downloads models on first use.",
    "Custom": "The settings below do not match a preset. FaceOff uses them as they are.",
}
# quality: (swap model, pixel boost, restore, upscaler, scale)
QUALITY_VALUES = {
    "Fast": ("inswapper 128", 1, "Off", "Off", "2×"),
    "Balanced": ("HyperSwap 1A", 1, "GFPGAN", "Off", "2×"),
    "Best": ("HyperSwap 1C", 2, "CodeFormer", "Real-ESRGAN", "2×"),
}

RESTORE = {
    "Off": "Does not repair the face after the swap.",
    "GFPGAN": "Makes the swapped face sharper. It is fast. Skin can look too smooth.",
    "CodeFormer": "Repairs blurred or damaged faces. Keeps more of the face shape. "
    "It is slower than GFPGAN.",
}
# display name: (keep_original_mouth, mouth_retention, text)
MOUTH = {
    "From face photo": (
        True,
        "source",
        "Uses the lips from the swap. Uses the teeth from your face photo if they show. "
        "Food and objects at the mouth stay.",
    ),
    "Keep target mouth": (
        True,
        "full",
        "Keeps the lips, teeth and tongue of the target. Use it when the target talks or eats.",
    ),
    "Auto": (
        True,
        "auto",
        "Keeps the target mouth only when it is open or when an object is at the mouth.",
    ),
    "Keep target teeth": (
        True,
        "inner",
        "Swaps the lips. Keeps the teeth and tongue of the target.",
    ),
    "Swap whole mouth": (
        False,
        "source",
        "Swaps the lips, teeth and tongue. The teeth can look blurred or wrong.",
    ),
}
OCCLUDER = {
    "Face parsing": ("none", "Finds hair, hands and glasses in front of the face."),
    "Face parsing + XSeg": (
        "xseg",
        "Also finds microphones, cups, forks and food. "
        "Downloads 70 MB on first use.",
    ),
}
# display: (framework passed to the pipeline, model options, default model, text)
UPSCALERS = {
    "Off": (None, {}, None, "Keeps the original resolution."),
    "Real-ESRGAN": (
        "RealESRGAN",
        MODEL_OPTIONS,
        DEFAULT_MODEL,
        "Fast. Good for photos. Has models for anime and for noise control.",
    ),
    "SwinIR": (
        "SwinIR",
        SWINIR_MODEL_OPTIONS,
        DEFAULT_SWINIR_MODEL,
        "Gives sharper fine detail than Real-ESRGAN. It is slower.",
    ),
    "HAT": (
        "HAT",
        HAT_MODEL_OPTIONS,
        DEFAULT_HAT_MODEL,
        "Gives the most detail. It is the slowest. It uses the most GPU memory.",
    ),
}
SCALES = ["2×", "3×", "4×"]
NAV = {
    "Create": "create",
    "Library": "library",
    "Models": "models",
    "Settings": "settings",
    "Logs": "logs",
}


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------


def gallery_paths(value: Any) -> List[str]:
    """File paths from a Gallery value: [(path, caption), ...] or [path, ...]."""
    paths = []
    for item in value or []:
        if isinstance(item, (list, tuple)):
            item = item[0] if item else None
        if isinstance(item, dict):
            item = item.get("path") or item.get("name")
        if item:
            paths.append(str(getattr(item, "path", item)))
    return paths


def build_mappings(
    choices: Dict[Any, str], n_people: int
) -> Optional[List[Tuple[int, int]]]:
    """
    Turn who-goes-where choices into (source, target) index pairs.

    ``choices`` maps a person index to "Face N" (1-based) or "Keep"; a
    person with no entry uses Face 1. Returns None when every person gets
    Face 1: the pipeline then swaps all faces with the first source face,
    which is the same result. Returns [] when every person is "Keep".
    """
    picks = []
    for person in range(n_people):
        choice = choices.get(person, choices.get(str(person), "Face 1"))
        if choice == "Keep":
            continue
        try:
            face = int(str(choice).split()[-1]) - 1
        except (ValueError, IndexError):
            face = 0
        picks.append((max(face, 0), person))
    if len(picks) == n_people and all(src == 0 for src, _ in picks):
        return None
    return picks


def people_text(n: int) -> str:
    return f"{n} {'person' if n == 1 else 'people'}"


def scale_value(label: str) -> int:
    try:
        return int(str(label).rstrip("×x"))
    except ValueError:
        return DEFAULT_OUTSCALE


def scale_label(value: Any) -> str:
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = DEFAULT_OUTSCALE
    return f"{min(max(value, 2), 4)}×"


def swap_overrides(
    model: str,
    boost: int,
    dfm_path: Optional[str],
    mouth: str,
    occlusion: bool,
    occluder: str,
    smoothing: float,
) -> Dict[Tuple[str, str], Any]:
    """The config values (face_detection.*) that this swap uses."""
    keep_mouth, retention, _ = MOUTH.get(mouth, MOUTH["From face photo"])
    out = {
        ("face_detection", "swap_model"): SWAP_MODELS.get(
            model, SWAP_MODELS["HyperSwap 1A"]
        )[0],
        ("face_detection", "swap_pixel_boost"): int(boost or 1),
        ("face_detection", "keep_original_mouth"): bool(keep_mouth),
        ("face_detection", "mouth_retention"): retention,
        ("face_detection", "occlusion_mask"): bool(occlusion),
        ("face_detection", "occluder_model"): OCCLUDER.get(
            occluder, OCCLUDER["Face parsing + XSeg"]
        )[0],
        ("face_detection", "occlusion_temporal_smoothing"): float(smoothing),
    }
    if dfm_path:
        out[("face_detection", "dfm_model_path")] = dfm_path
    return out


def model_display_for(framework_label: str, stored: Optional[str]) -> Optional[str]:
    """Find an upscale model's display name from a display name or an internal name."""
    options = UPSCALERS.get(framework_label, UPSCALERS["Off"])[1]
    if not options:
        return None
    if stored in options:
        return stored
    for display, info in options.items():
        if info.get("model_name") == stored:
            return display
    return UPSCALERS[framework_label][2]


def config_mouth_name() -> str:
    if not config.get("face_detection", "keep_original_mouth", default=True):
        return "Swap whole mouth"
    retention = str(config.get("face_detection", "mouth_retention", default="source"))
    for name, (keep, value, _) in MOUTH.items():
        if keep and value == retention:
            return name
    return "From face photo"


def match_quality(model: str, boost: int, restore: str, upscaler: str) -> str:
    for name, (q_model, q_boost, q_restore, q_up, _) in QUALITY_VALUES.items():
        if (model, int(boost), restore, upscaler) == (
            q_model,
            q_boost,
            q_restore,
            q_up,
        ):
            return name
    return "Custom"


# ---------------------------------------------------------------------------
# HTML pieces
# ---------------------------------------------------------------------------


def model_card(name: str) -> str:
    _, res, size, detail, like, skin, speed, text = SWAP_MODELS[name]

    def bar(label, n, tip):
        cells = "".join(f'<i class="{"on" if k < n else ""}"></i>' for k in range(5))
        return f'<div class="fo-rate" title="{tip}"><span>{label}</span><b>{cells}</b></div>'

    return f"""
<div class="fo-card">
  <div class="fo-card-top"><b>{name}</b><span>{res} · {size}</span></div>
  <p>{text}</p>
  <div class="fo-rates">
    {bar("Detail", detail, "How sharp the face is. Higher model resolution gives more detail.")}
    {bar("Likeness", like, "How much the result looks like your face photo.")}
    {bar("Skin", skin, "How clean and natural the skin texture is.")}
    {bar("Speed", speed, "How fast the model swaps a face.")}
  </div>
</div>"""


def empty_canvas(mode: str) -> str:
    article = "an" if mode == "Image" else "a"
    noun = mode.lower() if mode != "GIF" else "GIF"
    return f"""
<div class="fo-empty">
  <div class="fo-empty-icon">⇄</div>
  <h2>Swap a face into {article} {noun}</h2>
  <ol>
    <li><b>1</b>Add a photo of the face that you want</li>
    <li><b>2</b>Add the {noun} that gets the face</li>
    <li><b>3</b>Push <span class="fo-kbd">Swap</span></li>
  </ol>
  <p>The settings are optional. The default values give a good result.</p>
</div>"""


def progress_html(frac: float, desc: str, started: float, moving: bool = True) -> str:
    """Progress card. The time estimate shows only while the percentage moves:
    some stages hold one percentage for a long time (for example 40 % while
    frames are swapped), and an estimate from a held value is wrong."""
    frac = min(max(float(frac or 0.0), 0.0), 1.0)
    pct = frac * 100
    elapsed = time.time() - started
    eta = ""
    if moving and 0.05 < frac < 0.99:
        eta = f" · approx. {elapsed / frac - elapsed:.0f} s left"
    desc = (desc or "Working").strip()
    return f"""
<div class="fo-run">
  <div class="fo-run-top"><span>{desc}</span><span>{pct:.0f} %{eta}</span></div>
  <div class="fo-bar"><span style="width:{pct:.0f}%"></span></div>
</div>"""


def error_html(message: str, info: bool = False) -> str:
    title = "Note" if info else "The swap did not complete"
    return (
        f'<div class="fo-err {"info" if info else ""}"><b>{title}.</b> {message}</div>'
    )


_gpu_name_cache: Optional[str] = None


def _gpu_summary() -> str:
    global _gpu_name_cache
    try:
        from utils import torch_device as tdev

        if not tdev.is_available():
            return "CPU"
        if _gpu_name_cache is None:
            _gpu_name_cache = (
                tdev.device_name(0).replace("Intel(R) ", "").replace("(TM) ", " ")
            )
            _gpu_name_cache = _gpu_name_cache.replace(" Graphics", "")
        free, total = tdev.mem_get_info(0)
        used, total_gb = (total - free) / 1024**3, total / 1024**3
        pct = used / total_gb * 100 if total_gb else 0
        return (
            f"{_gpu_name_cache} · {used:.1f}/{total_gb:.0f} GB"
            f'<span class="fo-meter"><span style="width:{pct:.0f}%"></span></span>'
        )
    except Exception as exc:  # status must never break the page
        logger.debug("GPU status unavailable: %s", exc)
        return _gpu_name_cache or "GPU"


def status_html() -> str:
    busy = server_lifecycle.busy_jobs() > 0
    dot = '<i class="busy"></i>Working' if busy else "<i></i>Ready"
    missing = [row[0] for row in get_model_status() if "Missing" in str(row[2])]
    warn = (
        f'<span class="fo-dot" style="color:#ffb020" title="Open Models to download them">'
        f'Missing: {", ".join(missing)}</span>'
        if missing
        else ""
    )
    return (
        f'<div class="fo-status">{warn}<span class="fo-dot">{dot}</span>'
        f'<span class="fo-vram" title="GPU memory in use">{_gpu_summary()}</span></div>'
    )


# ---------------------------------------------------------------------------
# Face detection for the panel
# ---------------------------------------------------------------------------


def _open_rgb(path: str) -> Image.Image:
    with Image.open(path) as img:
        img.seek(0)
        return ImageOps.exif_transpose(img).convert("RGB")


def _video_first_frame(path: str) -> Optional[Image.Image]:
    try:
        import cv2

        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        if ok:
            return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    except Exception as exc:
        logger.debug("First frame read failed for %s: %s", path, exc)
    return None


def detect_source_faces(paths: Sequence[str], confidence: float) -> List[Image.Image]:
    """One thumbnail per source face, in the order the swap numbers them."""
    import numpy as np

    from processing.source_faces import detect_source_face_groups, source_image_list
    from ui.helpers.face_detection import _get_ui_processor, extract_face_thumbnails
    from ui.helpers.source_images import load_extra_source_images

    if not paths:
        return []
    main = np.array(_open_rgb(paths[0]))
    extras = load_extra_source_images(list(paths[1:]))
    processor = _get_ui_processor()
    groups = detect_source_face_groups(
        processor.get_faces, source_image_list(main, extras), confidence
    )
    thumbs = []
    for image, faces in groups:
        for face in faces:
            thumbs.append(extract_face_thumbnails(image, [face], with_index=False)[0])
    return thumbs


def detect_image_people(path: str, confidence: float) -> List[Image.Image]:
    """People in a target image, left to right (the order the swap uses)."""
    import numpy as np

    from core.face_processor import filter_faces_by_confidence, sort_faces_by_position
    from ui.helpers.face_detection import _get_ui_processor, extract_face_thumbnails

    rgb = np.array(_open_rgb(path))
    faces = _get_ui_processor().get_faces(rgb)
    faces = sort_faces_by_position(filter_faces_by_confidence(faces, confidence))
    return extract_face_thumbnails(rgb, faces, with_index=False)


# ---------------------------------------------------------------------------
# Background work with live progress
# ---------------------------------------------------------------------------


class _Job:
    """Run ``fn(progress=cb)`` in a thread; the caller polls ``frac``/``desc``."""

    def __init__(self, fn):
        self.frac, self.desc = 0.0, "Starting…"
        self.frac_changed = time.time()
        self.result: Any = None
        self.error: Optional[str] = None
        self.cancelled = False
        self.done = False
        self.started = time.time()
        self._thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self._thread.start()

    def progress(self, frac, desc=None, **_):
        try:
            value = float(frac)
        except (TypeError, ValueError):
            value = self.frac
        if value != self.frac:
            self.frac, self.frac_changed = value, time.time()
        if desc:
            self.desc = str(desc)

    @property
    def moving(self) -> bool:
        return time.time() - self.frac_changed < 3.0

    def _run(self, fn):
        try:
            with server_lifecycle.busy():  # idle auto-shutdown waits for this job
                self.result = fn(progress=self.progress)
        except gr.Error as exc:
            message = getattr(exc, "message", None) or str(exc)
            self.cancelled = "cancelled" in message.lower()
            self.error = message
        except Exception as exc:
            logger.error("Studio job failed: %s", exc, exc_info=True)
            self.error = f"Unexpected error: {exc}. Open Logs to see the details."
        finally:
            self.done = True


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


def on_faces(value, confidence):
    """Relabel the face photos, then find and number the faces in them."""
    paths = gallery_paths(value)
    labelled = [(p, f"{i + 1}") for i, p in enumerate(paths)]
    note = ""
    thumbs: List[Image.Image] = []
    if paths:
        try:
            thumbs = detect_source_faces(paths, float(confidence))
        except gr.Error as exc:
            note = getattr(exc, "message", str(exc))
        except Exception as exc:
            logger.error("Source face detection failed: %s", exc, exc_info=True)
            note = f"FaceOff could not read the photos: {exc}"
        if not thumbs and not note:
            note = "FaceOff found no face in the photos. Use a clear photo of 1 face."
    show_strip = len(thumbs) > 1
    strip = [(t, str(i + 1)) for i, t in enumerate(thumbs)]
    note_html = (
        f'<div class="fo-note warn">{note}</div>'
        if note
        else (
            f'<div class="fo-note">FaceOff found {len(thumbs)} faces. They have the numbers below.</div>'
            if show_strip
            else ""
        )
    )
    return (
        labelled,
        gr.update(value=strip, visible=show_strip),
        note_html,
        len(thumbs),
        {},
    )


def on_target(path, mode, confidence):
    """New target: find people in an image; for GIF/video, offer the scan."""
    kind = MODE_KIND[mode]
    from ui.handlers.processing_handlers import get_face_mapping_manager

    manager = get_face_mapping_manager(kind)
    manager.clear()
    manager.set_target_identities(None)
    scan_visible = gr.update(visible=bool(path) and kind != "image")
    if not path:
        return [], {}, "", scan_visible
    if kind != "image":
        return (
            [],
            {},
            (
                '<div class="fo-note">To swap only some people, push <b>Find people</b>. '
                "FaceOff then scans the whole clip. Without a scan, FaceOff swaps all faces "
                "with face 1.</div>"
            ),
            scan_visible,
        )
    try:
        with Image.open(path) as img:
            if getattr(img, "n_frames", 1) > 1:
                return (
                    [],
                    {},
                    (
                        '<div class="fo-note warn">This file is an animated GIF. '
                        "Select <b>GIF</b> at the top of the panel.</div>"
                    ),
                    scan_visible,
                )
        people = detect_image_people(path, float(confidence))
    except Exception as exc:
        logger.error("Target face detection failed: %s", exc, exc_info=True)
        return (
            [],
            {},
            f'<div class="fo-note warn">FaceOff could not read the image: {exc}</div>',
            scan_visible,
        )
    if not people:
        return (
            [],
            {},
            '<div class="fo-note warn">FaceOff found no face in this image.</div>',
            scan_visible,
        )
    return people, {}, "", scan_visible


def scan_people(mode, tgt_img, tgt_vid, confidence, grouping):
    """Scan a whole GIF or video for people (generator: live progress)."""
    from ui.handlers.processing_handlers import get_face_mapping_manager
    from ui.helpers.face_detection import _get_ui_processor, scan_video_identities
    from utils.validation import resolve_gradio_file_path

    kind = MODE_KIND[mode]
    path = tgt_vid if kind == "video" else tgt_img
    if not path:
        yield gr.skip(), gr.skip(), '<div class="fo-note warn">Add a file first.</div>', gr.update(
            interactive=True
        )
        return
    config.update("face_detection", "identity_cluster_threshold", value=float(grouping))
    target = resolve_gradio_file_path(path)
    job = _Job(
        lambda progress: scan_video_identities(
            target, float(confidence), progress=progress, processor=_get_ui_processor()
        )
    )
    while not job.done:
        yield gr.skip(), gr.skip(), (
            f'<div class="fo-note">{job.desc} · {job.frac * 100:.0f} %</div>'
        ), gr.update(interactive=False)
        time.sleep(0.3)
    manager = get_face_mapping_manager(kind)
    manager.clear()
    if job.error:
        manager.set_target_identities(None)
        yield [], {}, f'<div class="fo-note warn">{job.error}</div>', gr.update(
            interactive=True
        )
        return
    identities, scanned = job.result
    if not identities:
        manager.set_target_identities(None)
        yield [], {}, (
            f'<div class="fo-note warn">FaceOff found no face in {scanned} frames.</div>'
        ), gr.update(interactive=True)
        return
    manager.set_target_identities([ident.embedding for ident in identities])
    people = []
    for ident in identities:
        thumb = Image.fromarray(ident.thumbnail)
        thumb.thumbnail((256, 256))
        people.append(thumb)
    yield people, {}, (
        f'<div class="fo-note">FaceOff found {people_text(len(people))} in {scanned} frames.</div>'
    ), gr.update(interactive=True)


def run_swap(
    mode,
    faces,
    tgt_img,
    tgt_vid,
    mapping,
    people,
    n_src,
    model,
    dfm_file,
    boost,
    restore,
    strength,
    mouth,
    occlusion,
    occluder,
    upscaler,
    up_model,
    up_scale,
    denoise,
    tile,
    fp32,
    prepad,
    smoothing,
    confidence,
    gpu,
    trt,
    history,
):
    """Run the real swap in a thread and stream its progress to the canvas."""
    from ui.handlers.processing_handlers import _process_input, get_face_mapping_manager

    kind = MODE_KIND[mode]
    keep = gr.skip()
    hide = gr.update(visible=False)
    go_off, go_on = gr.update(interactive=False), gr.update(interactive=True)

    def fail(message, info=False):
        return (
            hide,
            keep,
            gr.update(value=error_html(message, info), visible=True),
            keep,
            keep,
            keep,
            keep,
            keep,
            go_on,
        )

    paths = gallery_paths(faces)
    target = tgt_vid if kind == "video" else tgt_img
    if not paths:
        yield fail("Add a photo of the face first.")
        return
    if not target:
        yield fail(
            f"Add the {mode if mode == 'GIF' else mode.lower()} that gets the face."
        )
        return
    if model == "DeepFaceLab (DFM)" and not (
        dfm_file or config.get("face_detection", "dfm_model_path")
    ):
        yield fail("Select a DFM model file in Swap settings.")
        return

    # Panel settings that the pipeline reads from config at use time.
    dfm_path = None
    if dfm_file:
        from utils.validation import resolve_gradio_file_path

        dfm_path = resolve_gradio_file_path(dfm_file)
    for keys, value in swap_overrides(
        model, boost, dfm_path, mouth, occlusion, occluder, smoothing
    ).items():
        config.update(*keys, value=value)

    # Who goes where.
    manager = get_face_mapping_manager(kind)
    manager.clear()
    pairs = build_mappings(mapping or {}, len(people or []))
    if pairs is not None:
        if not pairs:
            yield fail(
                'All people are set to "Keep". Select a face for 1 or more people.'
            )
            return
        if any(src >= int(n_src or 0) for src, _ in pairs):
            yield fail("A face number is not in your photos. Select the faces again.")
            return
        if kind != "image" and not manager.get_target_identities():
            yield fail("Push Find people again. The scan does not match this file.")
            return
        for src, tgt in pairs:
            manager.add(src, tgt)

    # Inputs for the pipeline.
    try:
        source_pil = _open_rgb(paths[0])
        target_pil = _open_rgb(target) if kind == "image" else None
    except Exception as exc:
        yield fail(f"FaceOff could not read a file: {exc}")
        return
    framework, _, default_model, _ = UPSCALERS.get(upscaler, UPSCALERS["Off"])

    def work(progress):
        return _process_input(
            source_pil,
            target_image_path=target_pil,
            target_video_path=target if kind != "image" else None,
            enhance=framework is not None,
            confidence=float(confidence),
            gpu_selection=gpu,
            model_selection=up_model or default_model,
            denoise_strength=float(denoise),
            tile_size=int(tile),
            outscale=scale_value(up_scale),
            use_fp32=bool(fp32),
            pre_pad=int(prepad),
            restore_faces=restore != "Off",
            restoration_weight=float(strength),
            tensorrt_fp16=bool(trt),
            enhancement_model=framework or "RealESRGAN",
            restoration_model=restore if restore != "Off" else "GFPGAN",
            progress=progress,
            extra_sources=list(paths[1:]) or None,
            media_kind=kind,
            expected_media_type=kind,
        )

    job = _Job(work)
    yield (
        gr.update(value=progress_html(0, "Starting…", job.started), visible=True),
        hide,
        hide,
        keep,
        keep,
        keep,
        keep,
        keep,
        go_off,
    )
    while not job.done:
        time.sleep(0.3)
        yield (
            gr.update(value=progress_html(job.frac, job.desc, job.started, job.moving)),
            keep,
            keep,
            keep,
            keep,
            keep,
            keep,
            keep,
            keep,
        )

    if job.error:
        if job.cancelled:
            yield fail(
                "You stopped the swap. FaceOff did not keep the partial result.",
                info=True,
            )
        else:
            yield fail(job.error)
        return

    result = job.result
    took = time.time() - job.started
    logger.info("Studio swap done in %.1f s: %s", took, result)
    history = [(result, f"{mode} · {time.strftime('%H:%M')} · {took:.0f} s")] + list(
        history or []
    )
    yield (
        hide,
        hide,
        hide,
        gr.update(value=(target, result), visible=kind == "image"),
        gr.update(value=result if kind == "gif" else None, visible=kind == "gif"),
        gr.update(value=result if kind == "video" else None, visible=kind == "video"),
        gr.update(value=history[:30], visible=True),
        history,
        go_on,
    )


def stop_swap():
    request_job_cancel()
    gr.Info("FaceOff stops the swap at the next safe point.")


def show_history_item(history, evt: gr.SelectData):
    """Show a result from the history strip on the canvas."""
    try:
        path = history[evt.index][0]
    except (IndexError, TypeError):
        return gr.skip(), gr.skip(), gr.skip()
    is_video = Path(str(path)).suffix.lower() in {
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
        ".avi",
        ".m4v",
    }
    return (
        gr.update(visible=False),
        gr.update(value=None if is_video else path, visible=not is_video),
        gr.update(value=path if is_video else None, visible=is_video),
    )


def switch_mode(mode):
    label, hint = MODE_TARGET[mode]
    kind = MODE_KIND[mode]
    from ui.handlers.processing_handlers import get_face_mapping_manager

    manager = get_face_mapping_manager(kind)
    manager.clear()
    manager.set_target_identities(None)
    hidden = gr.update(visible=False, value=None)
    moving = kind != "image"
    return (
        gr.update(visible=kind != "video", value=None),
        gr.update(visible=kind == "video", value=None),
        f'<div class="fo-label">{label}<span>{hint}</span></div>',
        gr.update(visible=moving),  # steady edges
        gr.update(visible=moving),  # person grouping
        gr.update(value=empty_canvas(mode), visible=True),
        [],
        {},
        "",
        gr.update(visible=False),  # scan button
        hidden,
        hidden,
        hidden,
        gr.update(visible=False),  # error
    )


def apply_quality(q):
    if q not in QUALITY_VALUES:
        return (gr.update(info=QUALITY[q]),) + (gr.skip(),) * 5
    model, boost, restore, upscaler, scale = QUALITY_VALUES[q]
    return gr.update(info=QUALITY[q]), model, boost, restore, upscaler, scale


def on_model(name):
    return model_card(name), gr.update(visible=name == "DeepFaceLab (DFM)")


def on_upscaler(label):
    _, options, default, text = UPSCALERS[label]
    on = label != "Off"
    return (
        gr.update(info=text),
        gr.update(choices=list(options), value=default, visible=on),
        gr.update(visible=on),
        gr.update(visible=on),
        gr.update(visible=on),
        gr.update(visible=on),
    )


def on_up_model(label, model):
    options = UPSCALERS.get(label, UPSCALERS["Off"])[1]
    info = options.get(model, {}) if options else {}
    return (
        gr.update(
            info=info.get("description")
            or "Each model has a different look. Try one on a short file first."
        ),
        gr.update(visible=bool(info.get("supports_denoise"))),
    )


# ---------------------------------------------------------------------------
# Presets (saved with the preset manager; old presets load too)
# ---------------------------------------------------------------------------

PRESET_FIELDS = (
    "model",
    "boost",
    "restore",
    "strength",
    "mouth",
    "occlusion",
    "occluder",
    "upscaler",
    "up_model",
    "up_scale",
    "denoise",
    "tile",
    "fp32",
    "prepad",
    "smoothing",
    "confidence",
)


def preset_to_values(settings: Dict[str, Any]) -> List[Any]:
    """Panel values from a saved preset. Reads studio keys and classic keys."""
    s = settings or {}
    model = s.get("swap_model")
    model = SWAP_VALUE_TO_NAME.get(model, model)
    if model not in SWAP_MODELS:
        model = SWAP_VALUE_TO_NAME.get(
            str(config.get("face_detection", "swap_model")), "HyperSwap 1A"
        )
    restore = s.get("restore")
    if restore not in RESTORE:
        restore = (
            s.get("restoration_model", "GFPGAN")
            if (s.get("restore_faces") or s.get("restore"))
            else "Off"
        )
        restore = restore if restore in RESTORE else "GFPGAN"
    upscaler = s.get("upscaler")
    if upscaler not in UPSCALERS:
        framework = s.get("enhancement_model", "RealESRGAN")
        upscaler = (
            {"SwinIR": "SwinIR", "HAT": "HAT"}.get(framework, "Real-ESRGAN")
            if s.get("enhance")
            else "Off"
        )
    up_model = model_display_for(
        upscaler, s.get("upscale_model") or s.get("model_name") or s.get("model")
    )
    mouth = s.get("mouth") if s.get("mouth") in MOUTH else config_mouth_name()
    occluder = (
        s.get("occluder") if s.get("occluder") in OCCLUDER else "Face parsing + XSeg"
    )
    return [
        model,
        int(s.get("pixel_boost", 1)),
        restore,
        float(s.get("restoration_weight", DEFAULT_GFPGAN_WEIGHT)),
        mouth,
        bool(s.get("occlusion", True)),
        occluder,
        upscaler,
        up_model,
        scale_label(s.get("outscale", DEFAULT_OUTSCALE)),
        float(s.get("denoise_strength", 0.5)),
        int(s.get("tile_size", DEFAULT_TILE_SIZE)),
        bool(s.get("use_fp32", DEFAULT_USE_FP32)),
        int(s.get("pre_pad", DEFAULT_PRE_PAD)),
        float(
            s.get(
                "smoothing",
                config.get(
                    "face_detection", "occlusion_temporal_smoothing", default=0.3
                ),
            )
        ),
        float(s.get("face_confidence", DEFAULT_FACE_CONFIDENCE)),
    ]


def values_to_preset(values: Sequence[Any]) -> Dict[str, Any]:
    v = dict(zip(PRESET_FIELDS, values))
    framework = UPSCALERS.get(v["upscaler"], UPSCALERS["Off"])[0]
    options = UPSCALERS.get(v["upscaler"], UPSCALERS["Off"])[1]
    internal = options.get(v["up_model"], {}).get("model_name") if options else None
    return {
        # Studio keys
        "swap_model": SWAP_MODELS[v["model"]][0],
        "pixel_boost": int(v["boost"]),
        "restore": v["restore"],
        "mouth": v["mouth"],
        "occlusion": bool(v["occlusion"]),
        "occluder": v["occluder"],
        "upscaler": v["upscaler"],
        "upscale_model": v["up_model"],
        "smoothing": float(v["smoothing"]),
        # Classic keys, so the classic UI can load the preset too
        "enhance": framework is not None,
        "enhancement_model": framework or "RealESRGAN",
        "model_name": internal or "RealESRGAN_x4plus",
        "restore_faces": v["restore"] != "Off",
        "restoration_model": v["restore"] if v["restore"] != "Off" else "GFPGAN",
        "restoration_weight": float(v["strength"]),
        "outscale": scale_value(v["up_scale"]),
        "denoise_strength": float(v["denoise"]),
        "tile_size": int(v["tile"]),
        "use_fp32": bool(v["fp32"]),
        "pre_pad": int(v["prepad"]),
        "face_confidence": float(v["confidence"]),
    }


def load_preset(name):
    if not name:
        return [gr.skip()] * (len(PRESET_FIELDS) + 1) + [
            '<div class="fo-note warn">Select a preset.</div>'
        ]
    settings = get_preset_manager().load_preset(name) or {}
    values = preset_to_values(settings)
    return (
        [gr.update(value="Custom", info=QUALITY["Custom"])]
        + values
        + [f'<div class="fo-note">Loaded "{name}".</div>']
    )


def save_preset(name, *values):
    name = (name or "").strip()
    if not name:
        return (
            gr.skip(),
            gr.skip(),
            '<div class="fo-note warn">Type a name for the preset.</div>',
        )
    try:
        get_preset_manager().save_preset(
            name, values_to_preset(values), description="Saved from the studio UI"
        )
    except Exception as exc:
        return (
            gr.skip(),
            gr.skip(),
            f'<div class="fo-note warn">FaceOff could not save the preset: {exc}</div>',
        )
    return (
        gr.update(choices=get_preset_choices(), value=name),
        "",
        f'<div class="fo-note">Saved "{name}".</div>',
    )


def delete_preset(name):
    if not name:
        return gr.skip(), '<div class="fo-note warn">Select a preset.</div>'
    try:
        get_preset_manager().delete_preset(name)
    except Exception as exc:
        return (
            gr.skip(),
            f'<div class="fo-note warn">FaceOff could not delete the preset: {exc}</div>',
        )
    choices = get_preset_choices()
    return (
        gr.update(choices=choices, value=choices[0] if choices else None),
        f'<div class="fo-note">Deleted "{name}".</div>',
    )


# ---------------------------------------------------------------------------
# Shut down
# ---------------------------------------------------------------------------


def ask_power():
    text = (
        "<b>Restart</b> stops FaceOff and starts it again. Use it when FaceOff stops "
        "working or shows the same error again and again. <b>Shut down</b> stops FaceOff "
        "and releases the GPU memory."
    )
    if server_lifecycle.busy_jobs() > 0:
        text += (
            "<br><br><b>A swap runs now.</b> Both actions stop it, and FaceOff loses "
            "the result."
        )
    return (
        gr.update(visible=True),
        f'<div class="fo-note" style="font-size:13px">{text}</div>',
    )


def confirm_restart():
    server_lifecycle.request_restart("Restart button in the studio UI")
    return gr.update(visible=False), gr.update(
        visible=True,
        value=(
            '<div class="fo-bye"><div><b>FaceOff restarts…</b><span>This page loads '
            "again when FaceOff is ready. This can take up to 1 minute.</span></div></div>"
        ),
    )


# Wait for the old server to go away, then for the new one to answer, then reload.
RESTART_WAIT_JS = """async () => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const up = async () => {
    try { const r = await fetch(window.location.href, {cache: 'no-store'}); return r.ok; }
    catch (e) { return false; }
  };
  for (let i = 0; i < 40 && await up(); i++) await sleep(750);
  for (let i = 0; i < 160; i++) {
    if (await up()) { window.location.reload(); return; }
    await sleep(1500);
  }
}"""


def confirm_shutdown():
    server_lifecycle.request_shutdown("Shut down button in the studio UI")
    return gr.update(visible=False), gr.update(
        visible=True,
        value=(
            '<div class="fo-bye"><div><b>FaceOff has shut down.</b><span>The GPU memory is free. '
            "You can close this tab. To use FaceOff again, start it from the app menu.</span></div></div>"
        ),
    )


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def create_studio_app() -> gr.Blocks:
    """Build the studio UI. Theme, CSS and head go to ``launch()`` (Gradio 6)."""
    cfg_model = SWAP_VALUE_TO_NAME.get(
        str(config.get("face_detection", "swap_model", default="hyperswap_1a_256")),
        "HyperSwap 1A",
    )
    cfg_boost = int(config.get("face_detection", "swap_pixel_boost", default=1) or 1)
    cfg_restore = "GFPGAN" if DEFAULT_GFPGAN_ENABLED else "Off"
    cfg_mouth = config_mouth_name()
    cfg_occlusion = bool(config.get("face_detection", "occlusion_mask", default=True))
    cfg_occluder = (
        "Face parsing + XSeg"
        if str(config.get("face_detection", "occluder_model", default="xseg")) == "xseg"
        else "Face parsing"
    )
    cfg_smoothing = float(
        config.get("face_detection", "occlusion_temporal_smoothing", default=0.3)
    )
    cfg_grouping = float(
        config.get("face_detection", "identity_cluster_threshold", default=0.42)
    )
    cfg_quality = match_quality(cfg_model, cfg_boost, cfg_restore, "Off")
    gpu_choices = get_gpu_options() or ["Auto"]

    with gr.Blocks(title="FaceOff", fill_width=True) as demo:
        n_src = gr.State(0)
        people = gr.State([])
        mapping = gr.State({})
        history = gr.State([])

        # ---- header ----------------------------------------------------------
        with gr.Row(elem_id="fo-top"):
            gr.HTML(
                '<div class="fo-brand"><i>⇄</i>FaceOff</div>', elem_id="fo-brand-wrap"
            )
            nav = gr.Radio(
                list(NAV),
                value="Create",
                show_label=False,
                container=False,
                elem_id="fo-nav",
                interactive=True,
            )
            status = gr.HTML(status_html(), elem_id="fo-status-wrap")
            power = gr.Button("⏻", elem_id="fo-power", size="sm")
            burger = gr.Button("Menu", elem_id="fo-burger", size="sm")
        with gr.Column(visible=False, elem_id="fo-confirm") as confirm_box:
            confirm_text = gr.HTML()
            with gr.Row():
                confirm_restart_btn = gr.Button(
                    "Restart", elem_id="fo-confirm-restart", size="sm"
                )
                confirm_yes = gr.Button(
                    "Shut down", elem_id="fo-confirm-yes", size="sm"
                )
                confirm_no = gr.Button("Cancel", elem_id="fo-confirm-no", size="sm")
        goodbye = gr.HTML(visible=False)
        # Timer-only handler: server_lifecycle treats it as passive (no idle reset).
        gr.Timer(3.0).tick(status_html, outputs=status, show_progress="hidden")

        with gr.Tabs(elem_id="fo-pages", selected="create") as pages:
            # ---- CREATE ------------------------------------------------------
            with gr.Tab("Create", id="create", elem_id="fo-create-page"):
                with gr.Row(elem_id="fo-main"):
                    with gr.Column(elem_id="fo-panel"):
                        with gr.Column(elem_id="fo-scroll"):
                            mode = gr.Radio(
                                MODES,
                                value="Image",
                                show_label=False,
                                container=False,
                                elem_id="fo-mode",
                                interactive=True,
                            )
                            with gr.Row(elem_id="fo-inputs"):
                                with gr.Column(min_width=0):
                                    gr.HTML(
                                        '<div class="fo-label">Face<span>Photo of the face to use. '
                                        "Add 1 or more.</span></div>"
                                    )
                                    faces = gr.Gallery(
                                        type="filepath",
                                        interactive=True,
                                        file_types=["image"],
                                        show_label=False,
                                        columns=2,
                                        height=150,
                                        object_fit="cover",
                                        allow_preview=False,
                                        elem_id="fo-faces",
                                        elem_classes="fo-up",
                                    )
                                with gr.Column(min_width=0):
                                    tgt_label = gr.HTML(
                                        f'<div class="fo-label">{MODE_TARGET["Image"][0]}'
                                        f'<span>{MODE_TARGET["Image"][1]}</span></div>'
                                    )
                                    tgt_img = gr.Image(
                                        type="filepath",
                                        image_mode=None,
                                        show_label=False,
                                        height=150,
                                        sources=["upload"],
                                        elem_classes="fo-up",
                                        interactive=True,
                                    )
                                    tgt_vid = gr.Video(
                                        show_label=False,
                                        height=150,
                                        sources=["upload"],
                                        visible=False,
                                        elem_classes="fo-up",
                                        interactive=True,
                                    )
                            src_note = gr.HTML()
                            src_strip = gr.Gallery(
                                show_label=False,
                                visible=False,
                                height="auto",
                                allow_preview=False,
                                object_fit="cover",
                                container=False,
                                elem_id="fo-srcfaces",
                            )
                            tgt_note = gr.HTML()
                            scan_btn = gr.Button(
                                "Find people",
                                visible=False,
                                elem_id="fo-scan",
                                size="sm",
                            )

                            @gr.render(inputs=[people, n_src])
                            def who_goes_where(people_imgs, nf):
                                nf = int(nf or 0)
                                if (
                                    not people_imgs
                                    or not nf
                                    or (len(people_imgs) == 1 and nf == 1)
                                ):
                                    return
                                gr.HTML(
                                    f'<div class="fo-label">Who goes where<span>FaceOff found '
                                    f"{people_text(len(people_imgs))}. "
                                    'Select the face for each person. "Keep" does not change that person.'
                                    "</span></div>"
                                )
                                with gr.Row(elem_classes="fo-people"):
                                    for i, img in enumerate(people_imgs):
                                        with gr.Column(
                                            min_width=0, elem_classes="fo-person"
                                        ):
                                            gr.Image(
                                                img,
                                                show_label=False,
                                                interactive=False,
                                                container=False,
                                                height=84,
                                                buttons=[],
                                            )
                                            choices = [
                                                f"Face {k + 1}" for k in range(nf)
                                            ] + ["Keep"]
                                            dd = gr.Dropdown(
                                                choices,
                                                value="Face 1",
                                                show_label=False,
                                                container=False,
                                                interactive=True,
                                                key=f"map-{i}",
                                            )
                                            dd.change(
                                                lambda v, m, i=i: {**(m or {}), i: v},
                                                [dd, mapping],
                                                mapping,
                                            )

                            quality = gr.Radio(
                                list(QUALITY),
                                value=cfg_quality,
                                label="Quality preset",
                                info=QUALITY[cfg_quality],
                                elem_id="fo-quality",
                                interactive=True,
                            )

                            with gr.Tabs(elem_id="fo-settings"):
                                with gr.Tab("Swap"):
                                    model = gr.Dropdown(
                                        list(SWAP_MODELS),
                                        value=cfg_model,
                                        label="Swap model",
                                        info="The AI model that puts your face on the target.",
                                        interactive=True,
                                    )
                                    card = gr.HTML(model_card(cfg_model))
                                    dfm_file = gr.File(
                                        label="DFM model file",
                                        file_types=[".dfm"],
                                        visible=cfg_model == "DeepFaceLab (DFM)",
                                        interactive=True,
                                        height=80,
                                    )
                                    boost = gr.Slider(
                                        1,
                                        4,
                                        cfg_boost,
                                        step=1,
                                        label="Detail boost",
                                        interactive=True,
                                        info="Swaps the face at a higher resolution in N × N parts. "
                                        "Gives sharper lips and teeth on large faces. "
                                        "The time increases by N × N.",
                                    )
                                with gr.Tab("Face"):
                                    restore = gr.Radio(
                                        list(RESTORE),
                                        value=cfg_restore,
                                        label="Face repair",
                                        info=RESTORE[cfg_restore],
                                        interactive=True,
                                        elem_classes="fo-grid",
                                    )
                                    strength = gr.Slider(
                                        0,
                                        1,
                                        DEFAULT_GFPGAN_WEIGHT,
                                        step=0.05,
                                        label="Repair strength",
                                        interactive=True,
                                        visible=cfg_restore != "Off",
                                        info="0 = no repair. 1 = full repair. "
                                        "Values from 0.3 to 0.6 look natural.",
                                    )
                                    mouth = gr.Dropdown(
                                        list(MOUTH),
                                        value=cfg_mouth,
                                        label="Mouth",
                                        info=MOUTH[cfg_mouth][2],
                                        interactive=True,
                                    )
                                    occlusion = gr.Checkbox(
                                        cfg_occlusion,
                                        label="Keep objects in front of the face",
                                        interactive=True,
                                        info="Keeps hair, hands, food and other objects "
                                        "that are in front of the face.",
                                    )
                                    occluder = gr.Radio(
                                        list(OCCLUDER),
                                        value=cfg_occluder,
                                        label="Object detection",
                                        info=OCCLUDER[cfg_occluder][1],
                                        interactive=True,
                                        visible=cfg_occlusion,
                                        elem_classes=["fo-grid", "fo-grid-wide"],
                                    )
                                with gr.Tab("Output"):
                                    upscaler = gr.Radio(
                                        list(UPSCALERS),
                                        value="Off",
                                        label="Upscale",
                                        info=UPSCALERS["Off"][3],
                                        interactive=True,
                                        elem_classes="fo-grid",
                                    )
                                    up_model = gr.Dropdown(
                                        [],
                                        label="Upscale model",
                                        visible=False,
                                        interactive=True,
                                    )
                                    up_scale = gr.Radio(
                                        SCALES,
                                        value=scale_label(DEFAULT_OUTSCALE),
                                        label="Scale",
                                        visible=False,
                                        interactive=True,
                                        elem_classes="fo-grid",
                                        info="2× makes the width and the height 2 times larger.",
                                    )
                                    denoise = gr.Slider(
                                        0,
                                        1,
                                        0.5,
                                        step=0.05,
                                        label="Noise removal",
                                        visible=False,
                                        interactive=True,
                                        info="0 = keep the grain. 1 = remove the most noise.",
                                    )
                                    tile = gr.Slider(
                                        128,
                                        512,
                                        DEFAULT_TILE_SIZE,
                                        step=64,
                                        label="Tile size",
                                        visible=False,
                                        interactive=True,
                                        info="Upscales large frames in parts. "
                                        "Use a smaller value if the GPU memory is full.",
                                    )
                                    prepad = gr.Slider(
                                        0,
                                        20,
                                        DEFAULT_PRE_PAD,
                                        step=5,
                                        label="Edge padding",
                                        visible=False,
                                        interactive=True,
                                        info="Adds pixels at the edges before the upscale. "
                                        "Stops lines at the tile edges.",
                                    )
                                    fp32 = gr.Checkbox(
                                        DEFAULT_USE_FP32,
                                        label="High precision (FP32)",
                                        visible=False,
                                        interactive=True,
                                        info="Uses 32-bit math for the upscale. "
                                        "It is slower. Use it if you see colour bands.",
                                    )
                                    smoothing = gr.Slider(
                                        0,
                                        0.8,
                                        cfg_smoothing,
                                        step=0.05,
                                        label="Steady edges",
                                        visible=False,
                                        interactive=True,
                                        info="Smooths the face mask from frame to frame. Stops "
                                        "flicker at the hair edge. 0 = off. Above 0.6 the "
                                        "mask can lag.",
                                    )
                                with gr.Tab("Advanced"):
                                    confidence = gr.Slider(
                                        0.3,
                                        1,
                                        DEFAULT_FACE_CONFIDENCE,
                                        step=0.05,
                                        label="Face detection confidence",
                                        interactive=True,
                                        info="The minimum score to accept a face. Use a lower "
                                        "value to find small or turned faces. Use a higher "
                                        "value to ignore false faces.",
                                    )
                                    grouping = gr.Slider(
                                        0.3,
                                        0.7,
                                        cfg_grouping,
                                        step=0.01,
                                        label="Person grouping",
                                        visible=False,
                                        interactive=True,
                                        info="Sets how Find people groups faces into people. "
                                        "Higher: 1 person can show 2 times. "
                                        "Lower: 2 people can show as 1.",
                                    )
                                    gpu = gr.Dropdown(
                                        gpu_choices,
                                        value=gpu_choices[0],
                                        label="GPU",
                                        info="The graphics card that does the work.",
                                        interactive=True,
                                    )
                                    trt = gr.Checkbox(
                                        bool(config.tensorrt_fp16),
                                        label="Half precision (FP16)",
                                        interactive=True,
                                        info="Uses 16-bit math on NVIDIA TensorRT. It is faster and "
                                        "uses less memory. Turn it off only if you see colour "
                                        "errors.",
                                    )
                                    choices = get_preset_choices()
                                    preset_dd = gr.Dropdown(
                                        choices,
                                        value=choices[0] if choices else None,
                                        label="Saved presets",
                                        interactive=True,
                                        info="Loads all settings that you saved before.",
                                    )
                                    with gr.Row(elem_classes="fo-preset-row"):
                                        preset_load = gr.Button("Load", size="sm")
                                        preset_delete = gr.Button("Delete", size="sm")
                                    with gr.Row(elem_classes="fo-preset-row"):
                                        preset_name = gr.Textbox(
                                            label="Save these settings as",
                                            placeholder="Name",
                                            interactive=True,
                                        )
                                        preset_save = gr.Button("Save", size="sm")
                                    preset_note = gr.HTML()

                        with gr.Row(elem_id="fo-foot"):
                            go = gr.Button("Swap", elem_id="fo-go", scale=1)
                            stop = gr.Button(
                                "■", elem_id="fo-stop", scale=0, min_width=50
                            )

                    with gr.Column(elem_id="fo-canvas", min_width=0):
                        progress = gr.HTML(visible=False, elem_id="fo-progress")
                        empty = gr.HTML(empty_canvas("Image"), elem_id="fo-empty-wrap")
                        res_img = gr.ImageSlider(
                            type="filepath",
                            show_label=False,
                            visible=False,
                            interactive=False,
                            container=False,
                            elem_classes="fo-stage",
                        )
                        res_single = gr.Image(
                            type="filepath",
                            show_label=False,
                            visible=False,
                            interactive=False,
                            container=False,
                            elem_classes="fo-stage",
                        )
                        res_vid = gr.Video(
                            show_label=False,
                            visible=False,
                            interactive=False,
                            container=False,
                            elem_classes="fo-stage",
                        )
                        error = gr.HTML(visible=False, elem_id="fo-error")
                        recent = gr.Gallery(
                            show_label=False,
                            visible=False,
                            height="auto",
                            allow_preview=False,
                            object_fit="cover",
                            container=False,
                            elem_id="fo-history",
                        )

            # ---- other pages (ui/studio_pages.py) ---------------------------
            with gr.Tab("Library", id="library", elem_classes="fo-page"):
                library = studio_pages.build_library()
            with gr.Tab("Models", id="models", elem_classes="fo-page"):
                studio_pages.build_models()
            with gr.Tab("Settings", id="settings", elem_classes="fo-page"):
                studio_pages.build_settings()
            with gr.Tab("Logs", id="logs", elem_classes="fo-page"):
                logs = studio_pages.build_logs()

        # ---- wiring ------------------------------------------------------------
        def go_to(page, kind, limit):
            if page == "Library":
                return (gr.Tabs(selected=NAV[page]),) + studio_pages.library_load(
                    kind, limit
                )
            skips = (gr.skip(),) * len(library["load_outputs"])
            return (gr.Tabs(selected=NAV[page]),) + skips

        nav.change(
            go_to,
            [nav, library["kind"], library["limit"]],
            [pages] + library["load_outputs"],
            show_progress="hidden",
        )
        # The log view refreshes only while the Logs page is open.
        nav.change(
            lambda page, lv, text: (gr.Timer(active=page == "Logs"),)
            + (
                studio_pages.logs_view(lv, text)
                if page == "Logs"
                else (gr.skip(), gr.skip())
            ),
            [nav, logs["level"], logs["search"]],
            [logs["timer"], logs["box"], logs["stats"]],
            show_progress="hidden",
        )
        burger.click(
            None,
            js="() => document.querySelector('#fo-top').classList.toggle('fo-menu')",
        )

        power.click(ask_power, outputs=[confirm_box, confirm_text], queue=False)
        # Unqueued: a stuck swap can hold the queue; Restart must still answer.
        confirm_restart_btn.click(
            confirm_restart, outputs=[confirm_box, goodbye], queue=False
        ).then(None, js=RESTART_WAIT_JS)
        confirm_no.click(
            lambda: gr.update(visible=False), outputs=confirm_box, queue=False
        )
        # Unqueued: must still answer while a long swap holds the queue.
        confirm_yes.click(confirm_shutdown, outputs=[confirm_box, goodbye], queue=False)

        mode.change(
            switch_mode,
            mode,
            [
                tgt_img,
                tgt_vid,
                tgt_label,
                smoothing,
                grouping,
                empty,
                people,
                mapping,
                tgt_note,
                scan_btn,
                res_img,
                res_single,
                res_vid,
                error,
            ],
        )

        faces.change(
            on_faces,
            [faces, confidence],
            [faces, src_strip, src_note, n_src, mapping],
            show_progress="hidden",
        )
        tgt_img.change(
            on_target,
            [tgt_img, mode, confidence],
            [people, mapping, tgt_note, scan_btn],
            show_progress="hidden",
        )
        tgt_vid.change(
            on_target,
            [tgt_vid, mode, confidence],
            [people, mapping, tgt_note, scan_btn],
            show_progress="hidden",
        )
        scan_btn.click(
            scan_people,
            [mode, tgt_img, tgt_vid, confidence, grouping],
            [people, mapping, tgt_note, scan_btn],
            show_progress="hidden",
        )

        quality.change(
            apply_quality, quality, [quality, model, boost, restore, upscaler, up_scale]
        )
        for comp in (
            model,
            boost,
            restore,
            strength,
            mouth,
            occlusion,
            occluder,
            upscaler,
            up_model,
            up_scale,
            denoise,
            tile,
            prepad,
            fp32,
        ):
            comp.input(lambda: "Custom", outputs=quality)

        model.change(on_model, model, [card, dfm_file])
        restore.change(
            lambda r: (gr.update(info=RESTORE[r]), gr.update(visible=r != "Off")),
            restore,
            [restore, strength],
        )
        mouth.change(lambda m: gr.update(info=MOUTH[m][2]), mouth, mouth)
        occlusion.change(lambda on: gr.update(visible=on), occlusion, occluder)
        occluder.change(lambda o: gr.update(info=OCCLUDER[o][1]), occluder, occluder)
        upscaler.change(
            on_upscaler, upscaler, [upscaler, up_model, up_scale, tile, prepad, fp32]
        )
        up_model.change(on_up_model, [upscaler, up_model], [up_model, denoise])

        preset_values = [
            model,
            boost,
            restore,
            strength,
            mouth,
            occlusion,
            occluder,
            upscaler,
            up_model,
            up_scale,
            denoise,
            tile,
            fp32,
            prepad,
            smoothing,
            confidence,
        ]
        # Load sets the upscaler first (its change event resets the model list), then the model.
        preset_load.click(
            load_preset, preset_dd, [quality] + preset_values + [preset_note]
        ).then(
            lambda name: gr.update(
                value=preset_to_values(get_preset_manager().load_preset(name) or {})[8]
            ),
            preset_dd,
            up_model,
        )
        preset_save.click(
            save_preset,
            [preset_name] + preset_values,
            [preset_dd, preset_name, preset_note],
        )
        preset_delete.click(delete_preset, preset_dd, [preset_dd, preset_note])

        run = go.click(
            run_swap,
            [
                mode,
                faces,
                tgt_img,
                tgt_vid,
                mapping,
                people,
                n_src,
                model,
                dfm_file,
                boost,
                restore,
                strength,
                mouth,
                occlusion,
                occluder,
                upscaler,
                up_model,
                up_scale,
                denoise,
                tile,
                fp32,
                prepad,
                smoothing,
                confidence,
                gpu,
                trt,
                history,
            ],
            [progress, empty, error, res_img, res_single, res_vid, recent, history, go],
            show_progress="hidden",
            concurrency_limit=1,
        )
        # On phones the result is below the panel: bring it into view.
        go.click(
            None,
            js="() => { if (innerWidth <= 820) document.querySelector('#fo-canvas')"
            ".scrollIntoView({behavior: 'smooth'}); }",
        )
        # Unqueued so it answers while the swap holds the queue.
        stop.click(stop_swap, queue=False)
        recent.select(show_history_item, history, [res_img, res_single, res_vid])

    return demo

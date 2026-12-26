"""Occlusion-aware compositing for face swaps.

inswapper pastes a fixed face-shaped region, so anything in front of the target
face (hair blown by wind, hands, food, a cup, a microphone) is painted over by
the new face. This module runs a face-parsing network (BiSeNet, CelebAMask-HQ
labels, shipped with facexlib) on the *original* target face and keeps the
swapped pixels only where the target's own face is visible. Everything else in
the face region (hair, hats, hands, objects) is restored from the original.

BiSeNet was trained on unobstructed portraits, so it "fills in" a mouth or
skin under a microphone or a hand held over the mouth. An XSeg occluder model
(DeepFaceLab, GPL-3.0 weights, ONNX build from FaceFusion) is trained on
exactly those cases; when enabled its mask is combined with BiSeNet's by
minimum (a pixel stays swapped only if both models see visible face). The
XSeg weights are downloaded on first use, never committed (see NOTICE).

It runs after any paste path (InsightFace's, core.face_paste, or portable
profiles). BiSeNet runs on PyTorch CUDA/XPU/CPU via utils.torch_device; XSeg
runs on ONNX Runtime with the swapper's providers (OpenVINO on Intel).
"""

import hashlib
import logging
import threading
import urllib.request
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, Optional

import cv2
import numpy as np
import torch

from utils import torch_device as tdev
from utils.config_manager import config

logger = logging.getLogger("FaceOff")

PARSE_SIZE = 512
# CelebAMask-HQ labels used by facexlib's BiSeNet:
# 0 background, 1 skin, 2 l_brow, 3 r_brow, 4 l_eye, 5 r_eye, 6 eyeglasses,
# 7 l_ear, 8 r_ear, 9 earring, 10 nose, 11 inner mouth, 12 upper lip,
# 13 lower lip, 14 neck, 15 necklace, 16 cloth, 17 hair, 18 hat.
# Hands and food are not face classes, so they fall outside the kept set.
FACE_CLASSES = (1, 2, 3, 4, 5, 10, 11, 12, 13)
INNER_MOUTH = 11
MOUTH_CLASSES = (11, 12, 13)
UPPER_FACE_CLASSES = tuple(c for c in FACE_CLASSES if c not in MOUTH_CLASSES)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ArcFace 5-point template (112x112), as used by InsightFace alignment.
_ARCFACE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
# Face occupies ~half the parse crop, leaving room for hair, hands and food
# around it, close to the framing BiSeNet was trained on.
_FACE_ZOOM = 0.5

_models: Dict[str, torch.nn.Module] = {}
_lock = threading.Lock()

# XSeg occluder (DeepFaceLab, GPL-3.0 weights; ONNX build published by FaceFusion).
XSEG_SIZE = 256
XSEG_URL = (
    "https://github.com/facefusion/facefusion-assets/releases/download/"
    "models-3.1.0/xseg_1.onnx"
)
XSEG_SHA256 = "c4d1498b8a03b5fe2a3a5d2ef2a0402ab03bd51edaf5b2d8d5fb764702a97dd3"
XSEG_PATH = Path(__file__).resolve().parent.parent / "models" / "occluder" / "xseg_1.onnx"
_xseg_sessions: Dict[int, object] = {}
_xseg_failed = False


def occlusion_enabled() -> bool:
    return bool(config.get("face_detection", "occlusion_mask", default=True))


def keep_original_mouth() -> bool:
    """Keep the target's teeth/tongue: inswapper redraws them from the source
    identity at 128 px (blurry, often the wrong teeth), while the target's own
    are sharp and already match the open mouth, food or microphone."""
    return bool(config.get("face_detection", "keep_original_mouth", default=True))


MOUTH_RETENTION_MODES = ("source", "full", "auto", "inner")


def mouth_retention() -> str:
    """Whose mouth ends up in the swap.

    source: the source's (default). Lips come from the swap model (the source
           identity, in the target's expression); teeth are the source
           photo's own when it shows them (``core.mouth_transplant``), else
           the target's. Food or a utensil at the mouth stays the target's,
           padded past its edge so the lips don't smear over it.
    full:  always keep the target's own lips, teeth and mouth (default).
           inswapper works at 128 px and redraws the mouth as a smeared,
           usually closed one: over food it reads as the face pasted over the
           bite, and its teeth are the source's, blurred. Constant across
           frames, so video never switches between the two mouths.
    auto:  keep the whole mouth only while it is open or something (food, a
           spoon, a hand) is at it; a closed, unobstructed mouth is swapped.
    inner: only teeth/tongue (legacy); lips are always swapped.
    Off entirely (lips and teeth swapped) when ``keep_original_mouth`` is off.
    """
    if not keep_original_mouth():
        return "inner"
    value = str(config.get("face_detection", "mouth_retention", default="source"))
    return value if value in MOUTH_RETENTION_MODES else "source"


def _face_classes() -> tuple:
    if keep_original_mouth():
        return tuple(c for c in FACE_CLASSES if c != INNER_MOUTH)
    return FACE_CLASSES


def occluder_model() -> str:
    """'xseg' (BiSeNet + XSeg occluder) or 'none' (BiSeNet only)."""
    value = str(config.get("face_detection", "occluder_model", default="xseg"))
    return value if value in ("xseg", "none") else "xseg"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _ensure_xseg() -> Path:
    if XSEG_PATH.is_file() and _sha256(XSEG_PATH) == XSEG_SHA256:
        return XSEG_PATH
    XSEG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = XSEG_PATH.with_suffix(".onnx.part")
    logger.info("Downloading XSeg occluder model (~70 MB, GPL-3.0) from %s", XSEG_URL)
    req = urllib.request.Request(XSEG_URL, headers={"User-Agent": "FaceOff"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:  # noqa: S310
        for block in iter(lambda: resp.read(1 << 20), b""):
            fh.write(block)
    if _sha256(tmp) != XSEG_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("XSeg occluder download failed its SHA-256 check")
    tmp.replace(XSEG_PATH)
    return XSEG_PATH


def _get_xseg(gpu_id: int):
    """ONNX session for XSeg on the swapper's providers, or None if unavailable."""
    global _xseg_failed
    if occluder_model() != "xseg" or _xseg_failed:
        return None
    with _lock:
        session = _xseg_sessions.get(gpu_id)
        if session is not None:
            return session
        try:
            import onnxruntime as ort

            from utils.onnx_providers import build_swapper_providers

            session = ort.InferenceSession(
                str(_ensure_xseg()), providers=build_swapper_providers(gpu_id)
            )
        except Exception as e:
            _xseg_failed = True  # warn once; keep swapping with BiSeNet only
            logger.warning(
                "XSeg occluder unavailable (%s); microphones/hands over the mouth "
                "may be painted over. Using BiSeNet only.",
                e,
            )
            return None
        _xseg_sessions[gpu_id] = session
        logger.info("Occlusion mask: XSeg occluder on %s", session.get_providers()[0])
        return session


def _xseg_template() -> np.ndarray:
    # inswapper's own 128 px crop (insightface norm_crop: template + 8 px x
    # offset), scaled to XSeg's input. The XSeg window is then exactly the
    # region inswapper can change, so nothing outside it needs a decision.
    return (_ARCFACE_112 + np.array([8.0, 0.0], dtype=np.float32)) * (XSEG_SIZE / 128.0)


def _xseg_masks(session, frame_rgb: np.ndarray, landmarks) -> list:
    """Per face: (M_xseg, mask 256x256 float, 1 = visible face)."""
    crops, transforms = [], []
    for kps in landmarks:
        M, _ = cv2.estimateAffinePartial2D(
            np.asarray(kps, dtype=np.float32), _xseg_template(), method=cv2.LMEDS
        )
        transforms.append(M)
        crop = cv2.warpAffine(
            frame_rgb, M, (XSEG_SIZE, XSEG_SIZE), borderMode=cv2.BORDER_REFLECT
        )
        crops.append(crop[:, :, ::-1])  # XSeg expects BGR, NHWC, [0, 1]
    batch = np.stack(crops).astype(np.float32) / 255.0
    out = session.run(None, {session.get_inputs()[0].name: batch})[0][..., 0]
    masks = []
    for M, mask in zip(transforms, out):
        mask = cv2.GaussianBlur(np.clip(mask, 0, 1).astype(np.float32), (0, 0), 5)
        masks.append((M, (np.clip(mask, 0.5, 1.0) - 0.5) * 2.0))
    return masks


def clear_xseg_cache() -> None:
    global _xseg_failed
    with _lock:
        _xseg_sessions.clear()
        _xseg_failed = False


def _parse_template() -> np.ndarray:
    centered = (_ARCFACE_112 - 56.0) / 112.0  # roughly [-0.5, 0.5]
    return centered * (PARSE_SIZE * _FACE_ZOOM) + PARSE_SIZE / 2.0


def _get_model(device: torch.device) -> torch.nn.Module:
    key = str(device)
    with _lock:
        model = _models.get(key)
        if model is None:
            from facexlib.parsing import init_parsing_model

            model = init_parsing_model(model_name="bisenet", device=device)
            _models[key] = model
            logger.info("Occlusion mask: BiSeNet face parsing loaded on %s", device)
        return model


def clear_occlusion_cache() -> None:
    with _lock:
        _models.clear()
    clear_xseg_cache()
    tdev.empty_cache()


def _face_transform(kps: np.ndarray) -> Optional[np.ndarray]:
    M, _ = cv2.estimateAffinePartial2D(
        np.asarray(kps, dtype=np.float32), _parse_template(), method=cv2.LMEDS
    )
    return M


def _parse(crops_rgb: np.ndarray, device: torch.device):
    """crops_rgb: (N, 512, 512, 3) uint8 -> (face, upper, other, inner), each (N, 512, 512).

    face:  P(visible face) over the kept classes (``_face_classes``).
    upper: P(skin, brows, eyes, nose), i.e. visible face that is not mouth;
           1 - upper inside the mouth zone is "mouth or something over it".
    other: P(no face class at all): hands, food, utensils, background.
    inner: P(inner mouth: teeth, tongue, the dark of the mouth).

    Soft probabilities, not argmax labels: hard labels flip between frames at
    hair edges, which is the main source of shimmer in video. A bare array
    (face only) is also accepted by callers; mouth retention is then skipped.
    """
    x = (crops_rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(device)
    with torch.no_grad():
        probs = torch.softmax(_get_model(device)(x)[0].float(), dim=1)
        face = probs[:, list(_face_classes())].sum(dim=1)
        upper = probs[:, list(UPPER_FACE_CLASSES)].sum(dim=1)
        other = 1.0 - probs[:, list(FACE_CLASSES)].sum(dim=1)
        inner = probs[:, INNER_MOUTH]
    return tuple(
        t.cpu().numpy().astype(np.float32) for t in (face, upper, other, inner)
    )


# Mouth zone, in units of the mouth width (distance between the mouth-corner
# landmarks): up to just under the nose, down past a wide-open jaw.
_MOUTH_UP, _MOUTH_DOWN, _MOUTH_SIDE = 0.6, 1.25, 0.95
# Area (in mouth-width^2) of non-face pixels at the mouth before "auto"
# retention starts, and where it is fully on. Ramped so video doesn't pop.
_MOUTH_OCC_START, _MOUTH_OCC_FULL = 0.02, 0.08
_MOUTH_CORE = 0.7  # fraction of the zone searched for something at the mouth


def _mouth_radius(M: np.ndarray, kps: np.ndarray):
    """Normalised distance from the mouth (1 = zone edge) in parse-crop space,
    and the mouth width in pixels."""
    corners = cv2.transform(
        np.asarray(kps, dtype=np.float32)[None, 3:5], M
    )[0]
    width = float(np.linalg.norm(corners[1] - corners[0]))
    if width < 4.0:
        return None, width
    centre = corners.mean(axis=0)
    # Mouth axis follows the corners, so a tilted head tilts the zone.
    ax = (corners[1] - corners[0]) / width
    ay = np.array([-ax[1], ax[0]], dtype=np.float32)
    yy, xx = np.mgrid[0:PARSE_SIZE, 0:PARSE_SIZE].astype(np.float32)
    dx, dy = xx - centre[0], yy - centre[1]
    u = (dx * ax[0] + dy * ax[1]) / (_MOUTH_SIDE * width)
    v = dx * ay[0] + dy * ay[1]
    v = np.where(v < 0, v / (_MOUTH_UP * width), v / (_MOUTH_DOWN * width))
    return np.sqrt(u * u + v * v).astype(np.float32), width


def _mouth_zone(M: np.ndarray, kps: np.ndarray):
    """Soft (512, 512) mouth zone in parse-crop space, and the mouth width."""
    r, width = _mouth_radius(M, kps)
    if r is None:
        return None, width
    # 1 inside, fading to 0 over the outer fifth so the zone has no hard edge.
    return np.clip((1.0 - r) / 0.2, 0.0, 1.0).astype(np.float32), width


def _retain_mouth(
    keep: np.ndarray,
    upper: np.ndarray,
    occluder: np.ndarray,
    M: np.ndarray,
    kps: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Lower ``keep`` over the mouth (lips, cavity, bite) when it should stay
    original.

    occluder: P(not face) from BiSeNet and XSeg. In "auto" it also decides
    whether: food, a utensil, or an open mouth (XSeg calls the cavity "not
    face"; BiSeNet often calls food in the mouth "lips" or "mouth", so the
    two can't be told apart reliably, and inswapper ruins both anyway).
    """
    r, width = _mouth_radius(M, kps)
    if r is None:
        return keep
    zone = np.clip((1.0 - r) / 0.2, 0.0, 1.0)
    if mode == "source":
        strength = 1.0  # region below is the occluders alone; lips stay swapped
    elif mode == "full":
        strength = 1.0
    else:
        # Core of the zone only: past it a narrow chin gives way to neck or
        # background, which is "not face" without anything being eaten.
        core = r < _MOUTH_CORE
        occluded = float(((occluder > 0.5) & core).sum()) / (width * width)
        strength = float(
            np.clip(
                (occluded - _MOUTH_OCC_START) / (_MOUTH_OCC_FULL - _MOUTH_OCC_START),
                0.0,
                1.0,
            )
        )
    if strength <= 0.0:
        return keep
    # Mouth, plus anything in front of it, padded so the lip line and the
    # food's edge come from the original too, then feathered into the swap.
    if mode == "source":
        region = np.clip(occluder, 0.0, 1.0)
    else:
        region = np.clip(np.maximum(1.0 - upper, occluder), 0.0, 1.0)
    pad = max(3, int(round(width * 0.12))) | 1
    region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad, pad)))
    soft = max(3, int(round(width * 0.25))) | 1
    region = cv2.GaussianBlur(region, (soft, soft), 0)
    return np.minimum(keep, 1.0 - strength * region * zone)


def _smoothing_strength() -> float:
    value = config.get("face_detection", "occlusion_temporal_smoothing", default=0.3)
    return float(min(max(value or 0.0, 0.0), 0.8))


class _MaskTracker:
    """Per-face temporal smoothing of parse masks, in face-aligned coordinates.

    Faces are matched to the previous call's faces by landmark centre and
    scale. Each pixel moves toward the new mask by ``1 - strength`` plus its
    own change, so small flicker at hair edges is averaged while large changes
    (hair blowing across, food coming up, a cut) pass through at once.
    """

    MAX_IDLE = 30  # calls a track survives without a matching face
    CUT_THRESHOLD = 0.25  # mean mask change treated as a scene cut

    def __init__(self):
        self._tracks: Dict[int, list] = {}
        self._calls: Dict[int, int] = {}
        self.last_track: Dict[int, dict] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._calls.clear()

    @staticmethod
    def _geometry(kps: np.ndarray):
        kps = np.asarray(kps, dtype=np.float32)
        return kps.mean(axis=0), float(np.linalg.norm(kps[1] - kps[0])) + 1e-3

    def smooth(self, gpu_id: int, kps: np.ndarray, mask: np.ndarray) -> np.ndarray:
        strength = _smoothing_strength()
        if strength <= 0:
            return mask
        centre, scale = self._geometry(kps)
        with self._lock:
            call = self._calls.get(gpu_id, 0) + 1
            self._calls[gpu_id] = call
            tracks = [
                t
                for t in self._tracks.get(gpu_id, [])
                if call - t["last"] <= self.MAX_IDLE
            ]
            best, best_dist = None, None
            for t in tracks:
                if t["last"] == call:
                    continue  # already matched this call
                dist = float(np.linalg.norm(centre - t["centre"]))
                ratio = scale / t["scale"]
                if dist < 0.6 * scale and 0.75 < ratio < 1.33:
                    if best_dist is None or dist < best_dist:
                        best, best_dist = t, dist
            if best is None:
                out = mask
                best = {"centre": centre, "scale": scale, "mask": mask, "last": call}
                tracks.append(best)
            else:
                prev = best["mask"]
                diff = mask - prev
                if float(np.abs(diff).mean()) > self.CUT_THRESHOLD:
                    out = mask
                else:
                    alpha = np.clip((1.0 - strength) + np.abs(diff), 0.0, 1.0)
                    out = prev + alpha * diff
                best.update(centre=centre, scale=scale, mask=out, last=call)
            self._tracks[gpu_id] = tracks
            # The face's track, for other per-face state (the teeth fit).
            self.last_track[gpu_id] = best
        return out


# One tracker per job: set by start_occlusion_job() on the job's thread, so
# concurrent jobs never share masks. Unset (no job, or multi-GPU worker threads
# that split frames out of order) means no temporal smoothing.
_job_tracker: ContextVar[Optional[_MaskTracker]] = ContextVar(
    "faceoff_occlusion_tracker", default=None
)


def start_occlusion_job() -> None:
    """Begin a job with fresh temporal mask state (call once per job)."""
    _job_tracker.set(_MaskTracker())


def visible_face_mask(
    frame_rgb: np.ndarray, faces: Iterable, gpu_id: int = 0, smooth: bool = True
) -> Optional[np.ndarray]:
    """Float mask (H, W) in [0, 1]: 1 = keep swapped pixel, 0 = keep original.

    Pixels outside every face's parse window are 1, so this only ever restores
    occluders inside a face region and never touches the rest of the frame.
    """
    keep, _ = _face_masks(frame_rgb, faces, gpu_id, smooth)
    return keep


def _face_masks(
    frame_rgb: np.ndarray, faces: Iterable, gpu_id: int, smooth: bool,
    mouth_from_swap: bool = False,
):
    """(keep mask or None, per-face parse info for the mouth transplant)."""
    h, w = frame_rgb.shape[:2]
    transforms, crops, landmarks = [], [], []
    for face in faces:
        kps = getattr(face, "kps", None)
        if kps is None:
            continue
        M = _face_transform(kps)
        if M is None:
            continue
        transforms.append(M)
        landmarks.append(kps)
        crops.append(
            cv2.warpAffine(
                frame_rgb,
                M,
                (PARSE_SIZE, PARSE_SIZE),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
        )
    if not crops:
        return None, []

    parsed = _parse(np.stack(crops), tdev.device(gpu_id))
    if isinstance(parsed, tuple):
        probs, upper, other, inner = (np.array(p, dtype=np.float32) for p in parsed)
    else:  # face probability only: no mouth retention
        probs = np.array(parsed, dtype=np.float32)
        upper = other = inner = None
    xseg = _get_xseg(gpu_id)
    if xseg is not None:
        try:
            for i, (Mx, xmask) in enumerate(_xseg_masks(xseg, frame_rgb, landmarks)):
                # Bring the XSeg mask into this face's parse crop and keep a pixel
                # only where both models see visible face. The XSeg window is
                # inswapper's crop, so outside it nothing was swapped (0); this
                # stops BiSeNet's "hand = skin" leaking in below the chin.
                to_parse = transforms[i] @ np.vstack(
                    [cv2.invertAffineTransform(Mx), [0, 0, 1]]
                )
                xmask_parse = cv2.warpAffine(
                    xmask,
                    to_parse,
                    (PARSE_SIZE, PARSE_SIZE),
                    flags=cv2.INTER_LINEAR,
                    borderValue=0.0,
                )
                probs[i] = np.minimum(probs[i], xmask_parse)
                if other is not None:
                    # XSeg's occluders count as "not face" for the mouth too
                    # (food BiSeNet calls lips). Outside its window is not an
                    # occluder, just undecided.
                    inside = cv2.warpAffine(
                        np.ones_like(xmask),
                        to_parse,
                        (PARSE_SIZE, PARSE_SIZE),
                        flags=cv2.INTER_NEAREST,
                        borderValue=0.0,
                    )
                    other[i] = np.maximum(other[i], (1.0 - xmask_parse) * inside)
        except Exception as e:
            logger.warning("XSeg occluder failed on a frame: %s", e)
    mode = mouth_retention()
    if mouth_from_swap and inner is not None and mode == "source" and keep_original_mouth():
        # The swap model renders the source's own teeth (a trained DFM): keep
        # its inner mouth instead of the target's.
        probs = np.clip(probs + inner, 0.0, 1.0)
    infos = []
    if upper is not None:
        infos = [
            {"M": M, "kps": kps, "inner": inner[i], "other": other[i], "upper": upper[i]}
            for i, (M, kps) in enumerate(zip(transforms, landmarks))
        ]
    keep = np.ones((h, w), dtype=np.float32)
    window = np.full((PARSE_SIZE, PARSE_SIZE), 255, dtype=np.uint8)
    feather = max(3, PARSE_SIZE // 128) | 1
    for i, (M, kps) in enumerate(zip(transforms, landmarks)):
        prob = probs[i]
        zone = None
        if upper is not None and mode != "inner":
            prob = _retain_mouth(prob, upper[i], other[i], M, kps, mode)
            zone, _ = _mouth_zone(M, kps)
        tracker = _job_tracker.get() if smooth else None
        if tracker is not None:
            prob = tracker.smooth(gpu_id, kps, prob)
            if i < len(infos):
                infos[i]["track"] = tracker.last_track.get(gpu_id)
        crop_mask = np.clip(prob * 255.0 + 0.5, 0, 255).astype(np.uint8)
        # Close pinholes (pores, reflections) and pull the edge in slightly so
        # strands of hair stay crisp instead of getting a face-colored halo.
        # Not at the mouth: there a "pinhole" is a gap between the teeth or the
        # sliver of food between the lips, and must stay original.
        closed = cv2.morphologyEx(crop_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if zone is not None:
            closed = np.where(zone > 0, crop_mask, closed)
        crop_mask = cv2.erode(closed, np.ones((3, 3), np.uint8))
        crop_mask = cv2.GaussianBlur(crop_mask, (feather, feather), 0)
        IM = cv2.invertAffineTransform(M)
        face_keep = cv2.warpAffine(
            crop_mask, IM, (w, h), flags=cv2.INTER_LINEAR, borderValue=0
        ).astype(np.float32) / 255.0
        in_window = (
            cv2.warpAffine(window, IM, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
            > 0
        )
        keep[in_window] = np.minimum(keep[in_window], face_keep[in_window])
    return keep, infos


SOURCE_MOUTH_ATTR = "faceoff_source_mouth"


def prepare_source_mouth(source_rgb: np.ndarray, faces: Iterable, gpu_id: int = 0) -> None:
    """Read each source face's teeth once, before any swap.

    Attaches a ``core.mouth_transplant.SourceMouth`` (or None) to each face as
    ``faceoff_source_mouth``; ``apply_occlusion`` uses it in "source" mode.
    """
    faces = [f for f in faces if getattr(f, "kps", None) is not None]
    if not faces or not occlusion_enabled() or mouth_retention() != "source":
        return
    from core import mouth_transplant as mt

    try:
        transforms = [_face_transform(f.kps) for f in faces]
        crops = [
            cv2.warpAffine(
                source_rgb, M, (PARSE_SIZE, PARSE_SIZE), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
            for M in transforms
        ]
        _, upper, other, inner = _parse(np.stack(crops), tdev.device(gpu_id))
        for i, (face, M) in enumerate(zip(faces, transforms)):
            mouth = mt.build_source_mouth(
                source_rgb, face.kps, M, inner[i], upper[i], other[i]
            )
            setattr(face, SOURCE_MOUTH_ATTR, mouth)
            logger.info(
                "Source face %d: %s",
                i,
                "teeth visible, using the source's teeth"
                if mouth is not None and mouth.has_teeth
                else "no teeth visible, keeping the target's teeth",
            )
    except Exception as e:
        logger.warning("Source teeth unavailable, keeping the target's: %s", e)


def apply_occlusion(
    original_rgb: np.ndarray,
    swapped_rgb: np.ndarray,
    faces: Iterable,
    gpu_id: int = 0,
    source_face=None,
    mouth_from_swap: bool = False,
) -> np.ndarray:
    """Restore occluders (hair, hands, food) from the original over the swap,
    and in "source" mouth mode fit the source's teeth into the mouth."""
    faces = list(faces)
    if not faces or not occlusion_enabled():
        return swapped_rgb
    if original_rgb.shape != swapped_rgb.shape:
        return swapped_rgb
    try:
        keep, infos = _face_masks(
            original_rgb, faces, gpu_id, smooth=True, mouth_from_swap=mouth_from_swap
        )
    except Exception as e:  # never lose a swap because the mask failed
        logger.warning("Occlusion mask skipped: %s", e)
        return swapped_rgb
    if keep is None:
        return swapped_rgb
    keep = keep[..., None]
    out = swapped_rgb.astype(np.float32) * keep + original_rgb.astype(
        np.float32
    ) * (1.0 - keep)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    mouth = getattr(source_face, SOURCE_MOUTH_ATTR, None) if source_face is not None else None
    if mouth is not None and mouth.has_teeth and mouth_retention() == "source":
        from core import mouth_transplant as mt

        try:
            for info in infos:
                out = mt.transplant(
                    out, original_rgb, info["kps"], info["M"], info["inner"],
                    info["other"], info["upper"], mouth, state=info.get("track"),
                    smoothing=_smoothing_strength(),
                )
        except Exception as e:
            logger.warning("Source teeth skipped on a frame: %s", e)
    return out


def reapply_occlusion(
    before_rgb: np.ndarray,
    restored_rgb: np.ndarray,
    landmarks_5: Iterable,
    gpu_id: int = 0,
) -> np.ndarray:
    """Undo a face restorer's paste where the swap was not kept.

    GFPGAN/CodeFormer regenerate the whole face and paste it back with their
    own face mask, which repaints the mouth (lips, teeth, the bite) and
    anything in front of the face. ``before_rgb`` is the frame they were
    given: its mouth and occluders are already the target's, so the same
    mask computed on it says where restoration may change pixels.
    ``landmarks_5`` are the restorer's own 5-point landmarks (facexlib order
    matches InsightFace: eyes, nose, mouth corners), in ``before_rgb`` pixels.
    """
    faces = [
        SimpleNamespace(kps=np.asarray(lm, dtype=np.float32).reshape(5, 2))
        for lm in (landmarks_5 or [])
    ]
    if not faces or not occlusion_enabled():
        return restored_rgb
    if before_rgb.shape != restored_rgb.shape:
        return restored_rgb
    try:
        # No temporal smoothing: this frame's swap mask is already tracked.
        keep = visible_face_mask(before_rgb, faces, gpu_id, smooth=False)
    except Exception as e:
        logger.warning("Occlusion mask after restoration skipped: %s", e)
        return restored_rgb
    if keep is None:
        return restored_rgb
    keep = keep[..., None]
    out = restored_rgb.astype(np.float32) * keep + before_rgb.astype(np.float32) * (
        1.0 - keep
    )
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)

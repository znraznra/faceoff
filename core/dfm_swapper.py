"""DeepFaceLab / DeepFaceLive DFM models as a FaceOff swapper.

A DFM is a per-person model exported by DeepFaceLab (SAEHD, AMP, ...): it was
trained on footage of one source person and renders that person's own face,
lips and teeth in the target's pose and expression. The source identity is
baked into the model, so the source photo's embedding is not used.

Format (ONNX): input ``in_face:0`` (N, S, S, 3) BGR float in [0, 1]; AMP models
also take ``morph_value:0`` (1,). Outputs ``out_celeb_face:0`` (the swapped
face, same layout) and two masks, ``out_face_mask:0`` and
``out_celeb_face_mask:0`` (N, S, S, 1); the paste uses their minimum.

Alignment: DFL crops faces with its own 68-landmark aligner. FaceOff has
InsightFace's 5 landmarks, so the templates below put those 5 points where
DFL's crops put them. They were measured, not copied: InsightFace was run on
faces DFL extracted (whole face: 291, full face and head: 211 each) and the
mean positions mirror-averaged. The head template is the least certain
(spread 0.09 of the crop vs 0.04).

Runs on ONNX Runtime with the swapper's providers (OpenVINO on the Arc B580:
about 60 ms per 256 px face). ``get`` keeps INSwapper's signature (BGR in,
BGR out).
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from utils.config_manager import config

logger = logging.getLogger("FaceOff")

DFM_NAME = "dfm"
FACE_TYPES = ("whole_face", "full_face", "head")
COLOR_TRANSFERS = ("none", "rct")

TEMPLATES = {
    "whole_face": np.array(
        [[0.37764, 0.40085], [0.62236, 0.40085], [0.5, 0.54695],
         [0.39608, 0.68004], [0.60392, 0.68004]],
        dtype=np.float32,
    ),
    "full_face": np.array(
        [[0.33272, 0.32034], [0.66728, 0.32034], [0.5, 0.51925],
         [0.36706, 0.7128], [0.63294, 0.7128]],
        dtype=np.float32,
    ),
    "head": np.array(
        [[0.41457, 0.5737], [0.58543, 0.5737], [0.5, 0.67317],
         [0.43236, 0.77478], [0.56764, 0.77478]],
        dtype=np.float32,
    ),
}


def dfm_path() -> Optional[Path]:
    value = config.get("face_detection", "dfm_model_path", default="") or ""
    return Path(value).expanduser() if str(value).strip() else None


def dfm_face_type() -> str:
    value = str(config.get("face_detection", "dfm_face_type", default="whole_face"))
    return value if value in FACE_TYPES else "whole_face"


def dfm_morph() -> float:
    try:
        value = float(config.get("face_detection", "dfm_morph", default=0.75))
    except (TypeError, ValueError):
        return 0.75
    return min(max(value, 0.0), 1.0)


def dfm_color_transfer() -> str:
    value = str(config.get("face_detection", "dfm_color_transfer", default="none"))
    return value if value in COLOR_TRANSFERS else "none"


def require_dfm_path() -> Path:
    path = dfm_path()
    if path is None:
        raise ValueError(
            "swap_model is 'dfm' but face_detection.dfm_model_path is empty: "
            "set it to a .dfm file exported by DeepFaceLab"
        )
    if not path.is_file():
        raise FileNotFoundError(f"DFM model not found: {path}")
    return path


def _rct(face: np.ndarray, target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Reinhard colour transfer in LAB, statistics taken inside the mask."""
    sel = mask > 0.5
    if int(sel.sum()) < 50:
        return face
    f = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    t = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    fm, fs = f[sel].mean(0), f[sel].std(0) + 1e-6
    tm, ts = t[sel].mean(0), t[sel].std(0) + 1e-6
    out = (f - fm) * np.clip(ts / fs, 0.5, 2.0) + tm
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


class DFMSwapper:
    """INSwapper-compatible wrapper around a DFM session."""

    is_hyperswap = True  # per-face portable path in the model pool
    is_dfm = True
    emap = None

    def __init__(self, session, face_type: str = "whole_face", morph: float = 0.75,
                 color_transfer: str = "none"):
        self.session = session
        self.face_type = face_type if face_type in FACE_TYPES else "whole_face"
        self.morph = morph
        self.color_transfer = color_transfer
        inputs = {i.name: i for i in session.get_inputs()}
        self._face = next(n for n, i in inputs.items() if len(i.shape) == 4)
        self._morph = next((n for n in inputs if "morph" in n), None)
        shape = inputs[self._face].shape
        self.size = int(shape[1]) if isinstance(shape[1], int) else 256
        outs = [o.name for o in session.get_outputs()]
        self._out_face = next(n for n in outs if "celeb_face" in n and "mask" not in n)
        self._out_masks = [n for n in outs if "mask" in n]
        self.input_size = (self.size, self.size)
        self.input_shape = [1, self.size, self.size, 3]
        # Run once now. On the Arc B580 (OpenVINO GPU plugin), a DFM whose
        # first inference comes after face detection has run on the same GPU
        # faults with CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST on every
        # call; one inference straight after loading avoids it.
        feeds = {self._face: np.zeros((1, self.size, self.size, 3), np.float32)}
        if self._morph is not None:
            feeds[self._morph] = np.array([self.morph], dtype=np.float32)
        session.run(None, feeds)

    def align(self, img, kps):
        dst = TEMPLATES[self.face_type] * self.size
        M, _ = cv2.estimateAffinePartial2D(
            np.asarray(kps, dtype=np.float32), dst, method=cv2.RANSAC,
            ransacReprojThreshold=100,
        )
        aimg = cv2.warpAffine(
            img, M, (self.size, self.size), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aimg, M

    def predict(self, aimg_bgr: np.ndarray):
        """Aligned BGR crop -> (swapped BGR crop uint8, mask float [0, 1])."""
        feeds = {self._face: (aimg_bgr.astype(np.float32) / 255.0)[None]}
        if self._morph is not None:
            feeds[self._morph] = np.array([self.morph], dtype=np.float32)
        names = [self._out_face] + self._out_masks
        res = dict(zip(names, self.session.run(names, feeds)))
        face = np.clip(res[self._out_face][0], 0.0, 1.0)
        face = (face * 255.0 + 0.5).astype(np.uint8)
        mask = np.ones(face.shape[:2], np.float32)
        for n in self._out_masks:
            mask = np.minimum(mask, np.clip(res[n][0][..., 0], 0.0, 1.0))
        if self.color_transfer == "rct":
            face = _rct(face, aimg_bgr, mask)
        return face, mask

    def get(self, img, target_face, source_face=None, paste_back=True):
        aimg, M = self.align(img, target_face.kps)
        face, mask = self.predict(aimg)
        if not paste_back:
            return face, M
        # Pull the model's mask in a little and feather it, so the edge of
        # the rendered face fades into the frame instead of a hard seam.
        k = max(3, self.size // 64) | 1
        mask = cv2.erode(mask, np.ones((k, k), np.uint8))
        mask = cv2.GaussianBlur(mask, (2 * k + 1, 2 * k + 1), 0)
        h, w = img.shape[:2]
        IM = cv2.invertAffineTransform(M)
        face_full = cv2.warpAffine(face, IM, (w, h), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
        mask_full = cv2.warpAffine(mask, IM, (w, h), flags=cv2.INTER_LINEAR,
                                   borderValue=0.0)[..., None]
        out = img.astype(np.float32) * (1 - mask_full) + face_full.astype(np.float32) * mask_full
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

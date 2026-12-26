"""ONNX face swappers from FaceFusion's model set, drop-ins for INSwapper.

inswapper_128 works on a 128 px face crop, so swaps are soft and read as a
pasted-on face. These models work on 256 or 512 px:

- hyperswap_1a/1b/1c_256: FaceFusion Labs' HyperSwap. 1a is the default; 1b
  and 1c are later trainings of the same network with different trade-offs
  between identity strength and how closely the target's expression and
  mouth are followed.
- ghost_3_256: GHOST (sber-swap) v3, with the ``crossface_ghost`` converter
  that maps an InsightFace ArcFace embedding to GHOST's own.
- simswap_unofficial_512: SimSwap at 512 px, with ``crossface_simswap``.

All run on ONNX Runtime with the swapper's providers (OpenVINO on the Arc
B580). ``HyperSwapper.get`` keeps INSwapper's signature and channel
convention (BGR in, BGR out), so every caller of ``swapper.get`` works
unchanged; callers fall back to per-face ``get`` when ``is_hyperswap`` is set.

Pixel boost (``face_detection.swap_pixel_boost``, 1 = off) crops the face at
N times the model size and swaps it as N x N interleaved sub-images (every
N-th pixel at each phase), each covering the whole face, then interleaves the
results back. The paste then carries N times more detail (lip edges, teeth,
skin texture) at N^2 the inference cost.

Weights: FaceFusion assets, with use restrictions (see NOTICE). Downloaded to
models/swapper/ on first use with a SHA-256 check, never committed.
"""

import hashlib
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from utils.config_manager import config

logger = logging.getLogger("FaceOff")

_ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download/"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "swapper"

# FaceFusion warp templates (fractions of the crop size).
TEMPLATES = {
    "arcface_128": np.array(
        [
            [0.36167656, 0.40387734],
            [0.63696719, 0.40235469],
            [0.50019687, 0.56044219],
            [0.38710391, 0.72160547],
            [0.61507734, 0.72034453],
        ],
        dtype=np.float32,
    ),
    "arcface_112_v1": np.array(
        [
            [0.35473214, 0.45658929],
            [0.64526786, 0.45658929],
            [0.50000000, 0.61154464],
            [0.37913393, 0.77687500],
            [0.62086607, 0.77687500],
        ],
        dtype=np.float32,
    ),
}


@dataclass(frozen=True)
class Asset:
    file: str
    release: str
    sha256: str

    @property
    def url(self) -> str:
        return f"{_ASSETS}{self.release}/{self.file}"

    @property
    def path(self) -> Path:
        return MODEL_DIR / self.file


@dataclass(frozen=True)
class SwapSpec:
    name: str
    kind: str  # hyperswap | ghost | simswap
    template: str
    size: int
    mean: float
    std: float
    model: Asset
    converter: Optional[Asset] = None
    label: str = ""


_CROSSFACE_GHOST = Asset(
    "crossface_ghost.onnx",
    "models-3.4.0",
    "9ec5862d9ff1f723a7380ea89baf87cddec9c56670d4db766702657939284957",
)
_CROSSFACE_SIMSWAP = Asset(
    "crossface_simswap.onnx",
    "models-3.4.0",
    "6452a261ec30cc30afdbe4a426d82c3b10a476f2df794e3494071c02574e6829",
)

SPECS = {
    s.name: s
    for s in (
        SwapSpec(
            "hyperswap_1a_256", "hyperswap", "arcface_128", 256, 0.5, 0.5,
            Asset("hyperswap_1a_256.onnx", "models-3.3.0",
                  "c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add"),
            label="HyperSwap 1a (256 px)",
        ),
        SwapSpec(
            "hyperswap_1b_256", "hyperswap", "arcface_128", 256, 0.5, 0.5,
            Asset("hyperswap_1b_256.onnx", "models-3.3.0",
                  "5124031789c42f71b9558fb71954ef7aedb6da7ed9fac79293e23c61a792a73e"),
            label="HyperSwap 1b (256 px)",
        ),
        SwapSpec(
            "hyperswap_1c_256", "hyperswap", "arcface_128", 256, 0.5, 0.5,
            Asset("hyperswap_1c_256.onnx", "models-3.3.0",
                  "5528c2d76fe9986c99d829278987ef9f3a630cb606db7628d02b57b330f406a5"),
            label="HyperSwap 1c (256 px)",
        ),
        SwapSpec(
            "ghost_3_256", "ghost", "arcface_112_v1", 256, 0.5, 0.5,
            Asset("ghost_3_256.onnx", "models-3.0.0",
                  "308d87f565e881b8872a5cbe711f97faeda6643e5d2b95ef757cc92a58662abd"),
            converter=_CROSSFACE_GHOST,
            label="GHOST 3 (256 px)",
        ),
        SwapSpec(
            "simswap_unofficial_512", "simswap", "arcface_112_v1", 512, 0.0, 1.0,
            Asset("simswap_unofficial_512.onnx", "models-3.0.0",
                  "fe805d1ce7d9e66322e2a8811f593a821e7d92f9ff861dd233794bdb2bb7a586"),
            converter=_CROSSFACE_SIMSWAP,
            label="SimSwap (512 px, unofficial)",
        ),
    )
}

HYPERSWAP_NAME = "hyperswap_1a_256"
INSWAPPER_NAME = "inswapper_128"
DFM_NAME = "dfm"  # a DeepFaceLab model file, see core.dfm_swapper
SWAP_MODELS = tuple(SPECS) + (INSWAPPER_NAME, DFM_NAME)
PIXEL_BOOSTS = (1, 2, 3, 4)

# Backwards-compatible names for the default model.
HYPERSWAP_SIZE = 256
HYPERSWAP_PATH = SPECS[HYPERSWAP_NAME].model.path
HYPERSWAP_URL = SPECS[HYPERSWAP_NAME].model.url
HYPERSWAP_SHA256 = SPECS[HYPERSWAP_NAME].model.sha256


def swap_model() -> str:
    """Configured swap model; anything unknown falls back to HyperSwap 1a."""
    value = str(config.get("face_detection", "swap_model", default=HYPERSWAP_NAME))
    return value if value in SWAP_MODELS else HYPERSWAP_NAME


def pixel_boost() -> int:
    """Pixel boost factor (1 = off): the face is swapped at N x model size."""
    try:
        value = int(config.get("face_detection", "swap_pixel_boost", default=1) or 1)
    except (TypeError, ValueError):
        return 1
    return value if value in PIXEL_BOOSTS else 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_asset(asset: Asset, path: Optional[Path] = None, url: Optional[str] = None) -> Path:
    """Return the verified file, downloading it if needed (SHA-256 checked)."""
    path = path or asset.path
    url = url or asset.url
    if path.is_file() and _sha256(path) == asset.sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    logger.info("Downloading %s (FaceFusion assets, use restrictions) from %s", path.name, url)
    req = urllib.request.Request(url, headers={"User-Agent": "FaceOff"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
        fh.writelines(iter(lambda: resp.read(1 << 20), b""))
    if _sha256(tmp) != asset.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{path.name} download failed its SHA-256 check")
    tmp.replace(path)
    return path


def ensure_hyperswap() -> Path:
    """Default model path (module-level names kept patchable for tests)."""
    asset = SPECS[HYPERSWAP_NAME].model
    return ensure_asset(
        Asset(asset.file, asset.release, HYPERSWAP_SHA256), HYPERSWAP_PATH, HYPERSWAP_URL
    )


def ensure_model(name: str) -> tuple[Path, Optional[Path]]:
    """(model path, converter path or None) for a swap model, downloaded if needed."""
    spec = SPECS[name]
    model = ensure_hyperswap() if name == HYPERSWAP_NAME else ensure_asset(spec.model)
    return model, ensure_asset(spec.converter) if spec.converter else None


def implode_pixel_boost(crop: np.ndarray, size: int, boost: int) -> np.ndarray:
    """(size*boost)^2 crop -> boost^2 interleaved sub-images of size^2."""
    return (
        crop.reshape(size, boost, size, boost, 3)
        .transpose(1, 3, 0, 2, 4)
        .reshape(boost * boost, size, size, 3)
    )


def explode_pixel_boost(tiles: np.ndarray, size: int, boost: int) -> np.ndarray:
    """Inverse of ``implode_pixel_boost``."""
    return (
        np.asarray(tiles)
        .reshape(boost, boost, size, size, 3)
        .transpose(2, 0, 3, 1, 4)
        .reshape(size * boost, size * boost, 3)
    )


class HyperSwapper:
    """INSwapper-compatible wrapper around one FaceFusion swap model."""

    is_hyperswap = True
    emap = None

    def __init__(self, session, spec: Optional[SwapSpec] = None, converter=None, boost: int = 1):
        self.spec = spec or SPECS[HYPERSWAP_NAME]
        self.session = session
        self.converter = converter
        self.boost = boost if boost in PIXEL_BOOSTS else 1
        inputs = session.get_inputs()
        # source: (1, 512) embedding; target: (1, 3, S, S).
        self._source = next(i.name for i in inputs if len(i.shape) == 2)
        self._target = next(i.name for i in inputs if len(i.shape) == 4)
        self.input_names = [self._target, self._source]
        self.output_names = [o.name for o in session.get_outputs()]
        size = self.spec.size
        self.input_size: tuple[int, int] = (size, size)
        self.input_shape = [1, 3, size, size]
        self.input_mean = 255.0 * self.spec.mean
        self.input_std = 255.0 * self.spec.std

    def source_embedding(self, source_face) -> np.ndarray:
        """The model's source vector for an InsightFace face (cached on it)."""
        key = f"faceoff_embedding_{self.spec.name}"
        cached = getattr(source_face, key, None)
        if cached is not None:
            return cached
        if self.spec.kind == "hyperswap":
            emb = np.asarray(source_face.normed_embedding, dtype=np.float32).reshape(1, -1)
        else:
            raw = np.asarray(source_face.embedding, dtype=np.float32).reshape(1, -1)
            name = self.converter.get_inputs()[0].name
            emb = self.converter.run(None, {name: raw})[0].astype(np.float32).reshape(1, -1)
            if self.spec.kind == "simswap":
                emb = emb / max(float(np.linalg.norm(emb)), 1e-6)
        try:
            setattr(source_face, key, emb)
        except Exception:
            pass
        return emb

    def predict(self, aimg_bgr: np.ndarray, source_face) -> np.ndarray:
        """Swap an aligned BGR crop (model size, or N x it with pixel boost);
        returns the swapped BGR crop (uint8) of the same size."""
        size = self.spec.size
        boost = aimg_bgr.shape[0] // size
        tiles = (
            implode_pixel_boost(aimg_bgr, size, boost) if boost > 1 else aimg_bgr[None]
        )
        src = self.source_embedding(source_face)
        outs = []
        for tile in tiles:
            rgb = tile[:, :, ::-1].astype(np.float32)
            x = ((rgb - self.input_mean) / self.input_std).transpose(2, 0, 1)[None]
            out = self.session.run(
                [self.output_names[0]], {self._target: x, self._source: src}
            )[0][0].transpose(1, 2, 0)
            if self.spec.kind != "simswap":
                out = out * self.spec.std + self.spec.mean
            outs.append(np.clip(out, 0.0, 1.0)[:, :, ::-1] * 255.0)
        fake = explode_pixel_boost(np.stack(outs), size, boost) if boost > 1 else outs[0]
        return np.ascontiguousarray(np.clip(fake + 0.5, 0, 255)).astype(np.uint8)

    def align(self, img, kps) -> tuple[np.ndarray, np.ndarray]:
        crop = self.spec.size * self.boost
        dst = TEMPLATES[self.spec.template] * crop
        M, _ = cv2.estimateAffinePartial2D(
            np.asarray(kps, dtype=np.float32), dst, method=cv2.RANSAC,
            ransacReprojThreshold=100,
        )
        aimg = cv2.warpAffine(
            img, M, (crop, crop), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE
        )
        return aimg, M

    def get(self, img, target_face, source_face, paste_back=True):
        from core.face_paste import paste_swapped_face

        aimg, M = self.align(img, target_face.kps)
        bgr_fake = self.predict(aimg, source_face)
        if not paste_back:
            return bgr_fake, M
        return paste_swapped_face(img.copy(), bgr_fake, aimg, M)

"""Put the source face's own teeth into the swapped mouth.

Swap models (HyperSwap 256, inswapper 128) render the mouth interior from an
identity embedding: the teeth they draw are generic, blurry and not the
source's. When the source photo shows teeth, this module lifts them from the
source and fits them into the target's open mouth; when it does not, the
target's own teeth stay (``face_occlusion`` keeps BiSeNet's inner mouth).

Both mouths are brought into one canonical frame fixed by the two mouth-corner
landmarks (corners at (80, 120) and (176, 120) in a 256 px square), so the
mouths match in position, width and tilt. The jaws are fitted separately:
upper teeth hang from the target's upper inner lip and lower teeth sit on its
lower inner lip, column by column, so a target mouth opened wider than the
source's shows its own dark cavity, tongue or food between the rows instead
of stretched teeth. Food and anything else in front of the mouth stays the
target's. Lighting is matched from the skin around each mouth.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import median_filter

logger = logging.getLogger("FaceOff")

CANON = 256
_CORNERS = np.array([[80.0, 120.0], [176.0, 120.0]], dtype=np.float32)
_WIDTH = float(_CORNERS[1, 0] - _CORNERS[0, 0])
# Rows of the canonical crop where a mouth opening can be.
_ROW_MIN, _ROW_MAX = 70, 235
# Visible teeth (in canonical px^2, i.e. relative to a 96 px mouth) needed to
# call the source's teeth usable; a sliver between the lips is not enough.
MIN_TEETH_AREA = 0.04 * _WIDTH * _WIDTH


@dataclass
class SourceMouth:
    crop: np.ndarray  # (256, 256, 3) uint8 RGB, canonical mouth frame
    cavity: np.ndarray  # (256, 256) bool, inner mouth
    teeth: np.ndarray  # (256, 256) bool, teeth inside the cavity
    skin_lab: np.ndarray  # (3,) median LAB of the skin around the mouth
    teeth_area: float

    @property
    def has_teeth(self) -> bool:
        return self.teeth_area >= MIN_TEETH_AREA


def canonical_transform(kps) -> Optional[np.ndarray]:
    """Similarity (2x3) mapping the face's mouth corners to the canonical ones."""
    kps = np.asarray(kps, dtype=np.float32)
    corners = kps[3:5]
    if float(np.linalg.norm(corners[1] - corners[0])) < 4.0:
        return None
    M, _ = cv2.estimateAffinePartial2D(corners, _CORNERS)
    return M


def _to_canon(parse_map: np.ndarray, M_parse: np.ndarray, M_canon: np.ndarray):
    """Warp a parse-crop map into the canonical mouth frame."""
    to_canon = np.vstack([M_canon, [0, 0, 1]]) @ np.vstack(
        [cv2.invertAffineTransform(M_parse), [0, 0, 1]]
    )
    return cv2.warpAffine(
        parse_map.astype(np.float32),
        to_canon[:2],
        (CANON, CANON),
        flags=cv2.INTER_LINEAR,
        borderValue=0.0,
    )


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)


def _skin_lab(lab: np.ndarray, skin: np.ndarray) -> np.ndarray:
    if int(skin.sum()) < 50:
        return np.median(lab.reshape(-1, 3), axis=0)
    return np.median(lab[skin], axis=0)


def _teeth_mask(lab: np.ndarray, cavity: np.ndarray, skin_lab: np.ndarray) -> np.ndarray:
    """Teeth: the part of the mouth clearly lighter and less red than the skin.

    Judged against the skin around the mouth, not absolute colour, so a warm
    or dim scene (yellow teeth under tungsten light) still works. Tongue and
    lips are redder than skin, the dark of the mouth is darker; both drop out.
    Searched a little past BiSeNet's cavity, which tends to give the top row
    of teeth to the upper lip.
    """
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    sL, sa, sb = (float(v) for v in skin_lab)
    search = cv2.dilate(cavity.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    light = L > max(0.8 * sL, 55.0)
    less_red = a < sa - max(6.0, 0.3 * (sa - 128.0))
    not_yellower = b < sb + 12.0
    teeth = search & light & less_red & not_yellower
    teeth = cv2.morphologyEx(teeth.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return teeth.astype(bool)


def _skin_ring(upper_canon: np.ndarray) -> np.ndarray:
    """Visible skin around the mouth (cheeks, chin, above the lip)."""
    ring = np.zeros((CANON, CANON), bool)
    ring[60:230, 30:226] = True
    return ring & (upper_canon > 0.8)


def build_source_mouth(
    image_rgb: np.ndarray,
    kps,
    M_parse: np.ndarray,
    inner: np.ndarray,
    upper: np.ndarray,
    other: Optional[np.ndarray] = None,
) -> Optional[SourceMouth]:
    """Canonical mouth of the source face, from its parse maps. Food, a
    utensil or a hand at the source's mouth (``other``) is never taken."""
    M = canonical_transform(kps)
    if M is None:
        return None
    crop = cv2.warpAffine(
        image_rgb, M, (CANON, CANON), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT
    )
    cavity = _to_canon(inner, M_parse, M) > 0.5
    cavity[:_ROW_MIN] = cavity[_ROW_MAX:] = False
    lab = _lab(crop)
    skin_lab = _skin_lab(lab, _skin_ring(_to_canon(upper, M_parse, M)))
    teeth = _teeth_mask(lab, cavity, skin_lab)
    if other is not None:
        foreign = cv2.dilate(
            (_to_canon(other, M_parse, M) > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)
        ) > 0
        teeth &= ~foreign
    return SourceMouth(crop, cavity | teeth, teeth, skin_lab, float(teeth.sum()))


def _extents(mask: np.ndarray):
    """Per column: first and last row of the mask, NaN where it is empty."""
    rows = np.arange(CANON, dtype=np.float32)[:, None]
    has = mask.any(axis=0)
    top = np.where(has, np.where(mask, rows, np.inf).min(axis=0), np.nan)
    bot = np.where(has, np.where(mask, rows, -np.inf).max(axis=0), np.nan)
    # Smooth along the mouth so the fitted rows don't zig-zag with the mask.
    for arr in (top, bot):
        ok = ~np.isnan(arr)
        if ok.sum() >= 3:
            arr[ok] = median_filter(arr[ok], size=7, mode="nearest")
    return top, bot


def _smooth_extents(state: dict, top: np.ndarray, bot: np.ndarray, strength: float):
    """Blend this frame's lip rows with the previous frame's, per column.

    Big moves (the mouth opening or closing, more than 6 px of 256) pass at
    once; small ones, which are mask noise, are damped.
    """
    prev = state.get("mouth_extents")
    state["mouth_extents"] = (top.copy(), bot.copy())
    if prev is None or strength <= 0:
        return top, bot
    out = []
    for cur, old in zip((top, bot), prev):
        both = ~np.isnan(cur) & ~np.isnan(old)
        step = np.abs(np.where(both, cur - old, 0.0))
        keep = np.where(both & (step < 6.0), strength, 0.0)
        out.append(np.where(both, keep * old + (1.0 - keep) * cur, cur))
    state["mouth_extents"] = (out[0].copy(), out[1].copy())
    return out[0], out[1]


def transplant(
    out_rgb: np.ndarray,
    original_rgb: np.ndarray,
    kps,
    M_parse: np.ndarray,
    inner: np.ndarray,
    other: np.ndarray,
    upper: np.ndarray,
    source: SourceMouth,
    state: Optional[dict] = None,
    smoothing: float = 0.0,
) -> np.ndarray:
    """Return ``out_rgb`` with the source's teeth fitted into the target mouth.

    ``state`` is a per-face dict that survives across video frames (the
    occlusion tracker's track); with ``smoothing`` > 0 the fitted lip rows
    are averaged over time so the teeth don't jitter with the parse mask.
    """
    M = canonical_transform(kps)
    if M is None or not source.has_teeth:
        return out_rgb
    t_cavity = _to_canon(inner, M_parse, M) > 0.5
    t_cavity[:_ROW_MIN] = t_cavity[_ROW_MAX:] = False
    if int(t_cavity.sum()) < 0.01 * _WIDTH * _WIDTH:
        return out_rgb  # closed mouth: nothing to fill
    occluded = _to_canon(other, M_parse, M) > 0.5
    occluded = cv2.dilate(occluded.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    t_top, t_bot = _extents(t_cavity)
    if state is not None:
        t_top, t_bot = _smooth_extents(state, t_top, t_bot, smoothing)
    s_top, s_bot = _extents(source.cavity)
    s_mid = (s_top + s_bot) / 2.0
    t_mid = (t_top + t_bot) / 2.0

    ys = np.arange(CANON, dtype=np.float32)[:, None].repeat(CANON, axis=1)
    xs = np.arange(CANON, dtype=np.float32)[None, :].repeat(CANON, axis=0)
    upper_jaw = ys < t_mid[None, :]
    sy = np.where(upper_jaw, ys - t_top + s_top, ys - t_bot + s_bot)
    # Each jaw only brings its own half of the source mouth; where the target
    # opens wider, the rows in between keep the target's cavity.
    valid = np.where(upper_jaw, sy < s_mid[None, :], sy > s_mid[None, :])
    valid &= ~np.isnan(sy)
    sy = np.nan_to_num(sy, nan=-1.0).astype(np.float32)

    src = cv2.remap(source.crop, xs, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    # Only the source's teeth come across: its tongue, the dark of its mouth
    # and anything it was eating stay behind. A slight grow keeps the gum
    # line and the shading between teeth.
    src_teeth = cv2.remap(
        cv2.dilate(source.teeth.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32),
        xs, sy, cv2.INTER_LINEAR, borderValue=0.0,
    )
    t_room = cv2.dilate(t_cavity.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    weight = (t_room & valid & ~occluded & (src_teeth > 0.5)).astype(np.float32)
    if float(weight.sum()) < 20.0:
        return out_rgb

    # Lighting: carry the source teeth over in the target's light, judged by
    # the skin around each mouth (teeth keep their own shade and colour).
    t_crop = cv2.warpAffine(
        original_rgb, M, (CANON, CANON), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    t_skin = _skin_lab(_lab(t_crop), _skin_ring(_to_canon(upper, M_parse, M)))
    lab = _lab(src)
    gain = float(np.clip(t_skin[0] / max(float(source.skin_lab[0]), 1.0), 0.6, 1.4))
    lab[..., 0] = np.clip(lab[..., 0] * gain, 0, 255)
    # A light touch of the scene's colour cast, so the teeth aren't the only
    # neutral thing in a warm room; their own shade stays the source's.
    lab[..., 1:] += 0.2 * (t_skin[1:] - source.skin_lab[1:])
    src = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    weight = cv2.GaussianBlur(weight, (5, 5), 0) * t_room
    IM = cv2.invertAffineTransform(M)
    h, w = out_rgb.shape[:2]
    src_full = cv2.warpAffine(src, IM, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    w_full = cv2.warpAffine(weight, IM, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)[..., None]
    blended = out_rgb.astype(np.float32) * (1.0 - w_full) + src_full.astype(np.float32) * w_full
    return np.clip(blended + 0.5, 0, 255).astype(np.uint8)

"""Source teeth: detection in the source mouth, fitting into the target's."""

import numpy as np
import pytest

from core import mouth_transplant as mt


def _lab_img(L, a, b, shape=(mt.CANON, mt.CANON)):
    lab = np.zeros(shape + (3,), np.float32)
    lab[..., 0], lab[..., 1], lab[..., 2] = L, a, b
    return lab


def _cavity(top=110, bot=140, left=85, right=171):
    cav = np.zeros((mt.CANON, mt.CANON), bool)
    cav[top:bot, left:right] = True
    return cav


@pytest.mark.parametrize(
    "skin, teeth, expected",
    [
        ((170, 149, 147), (245, 127, 132), True),  # daylight: white teeth
        ((110, 156, 161), (150, 143, 164), True),  # warm cast: yellowish teeth
        ((150, 150, 145), (150, 175, 150), False),  # tongue: redder than skin
        ((150, 150, 145), (40, 135, 135), False),  # the dark of the mouth
    ],
)
def test_teeth_are_judged_against_the_skin(skin, teeth, expected):
    lab = _lab_img(*skin)
    cav = _cavity()
    lab[cav] = teeth
    mask = mt._teeth_mask(lab, cav, np.array(skin, np.float32))
    assert (mask[cav].mean() > 0.9) == expected


def _source(teeth_rows=(110, 122)):
    crop = np.full((mt.CANON, mt.CANON, 3), 120, np.uint8)
    cav = _cavity()
    teeth = np.zeros_like(cav)
    teeth[teeth_rows[0]:teeth_rows[1], 90:166] = True
    crop[teeth] = 250
    crop[cav & ~teeth] = 20
    skin = mt._lab(np.full((1, 1, 3), 120, np.uint8))[0, 0]
    return mt.SourceMouth(crop, cav, teeth, skin, float(teeth.sum()))


def _identity_target(open_rows=(100, 160)):
    """A target already in canonical space: kps put the corners on _CORNERS,
    and the parse maps are given in that same space (M_parse = identity)."""
    kps = np.array([[0, 0], [0, 0], [0, 0], mt._CORNERS[0], mt._CORNERS[1]], np.float32)
    ident = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    inner = np.zeros((mt.CANON, mt.CANON), np.float32)
    inner[open_rows[0]:open_rows[1], 85:171] = 1.0
    other = np.zeros_like(inner)
    upper = 1.0 - inner
    return kps, ident, inner, other, upper


def test_transplant_hangs_source_teeth_from_the_upper_lip():
    kps, ident, inner, other, upper = _identity_target(open_rows=(100, 160))
    frame = np.full((mt.CANON, mt.CANON, 3), 120, np.uint8)
    frame[100:160, 85:171] = 30  # the target's dark open mouth
    out = mt.transplant(frame.copy(), frame, kps, ident, inner, other, upper, _source())
    col = out[:, 128].mean(axis=1)
    assert col[103] > 200  # source upper teeth, moved up to the target's lip
    assert col[140] < 60  # mouth opened wider than the source: target cavity
    assert np.array_equal(out[20:60], frame[20:60])  # nose untouched


def test_transplant_leaves_food_and_closed_mouths_alone():
    kps, ident, inner, other, upper = _identity_target(open_rows=(100, 160))
    other[95:165, 120:140] = 1.0  # a popsicle in the middle of the mouth
    frame = np.full((mt.CANON, mt.CANON, 3), 120, np.uint8)
    frame[100:160, 85:171] = 30
    out = mt.transplant(frame.copy(), frame, kps, ident, inner, other, upper, _source())
    assert np.array_equal(out[95:165, 124:136], frame[95:165, 124:136])
    assert out[103, 100].mean() > 200

    kps, ident, inner, other, upper = _identity_target(open_rows=(120, 121))
    out = mt.transplant(frame.copy(), frame, kps, ident, inner, other, upper, _source())
    assert np.array_equal(out, frame)


def test_transplant_skipped_without_source_teeth():
    kps, ident, inner, other, upper = _identity_target()
    frame = np.full((mt.CANON, mt.CANON, 3), 120, np.uint8)
    src = _source(teeth_rows=(110, 111))  # a sliver: not usable
    assert not src.has_teeth
    out = mt.transplant(frame.copy(), frame, kps, ident, inner, other, upper, src)
    assert np.array_equal(out, frame)


def test_extents_smoothing_damps_jitter_but_follows_real_moves():
    state = {}
    top = np.full(mt.CANON, 100.0)
    bot = np.full(mt.CANON, 150.0)
    mt._smooth_extents(state, top, bot, 0.5)
    t2, _ = mt._smooth_extents(state, top + 2.0, bot, 0.5)
    assert np.allclose(t2, 101.0)  # 2 px of mask noise: halved
    t3, _ = mt._smooth_extents(state, top + 30.0, bot, 0.5)
    assert np.allclose(t3, 130.0)  # the mouth really moved: follow at once

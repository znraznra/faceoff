"""Occlusion mask: keep originals where the target face is covered."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def occ(monkeypatch):
    from core import face_occlusion
    from utils.config_manager import config

    monkeypatch.setattr(config, "_config", copy.deepcopy(config._config))
    config.update("face_detection", "occlusion_mask", value=True)
    config.update("face_detection", "occluder_model", value="none")
    face_occlusion.clear_xseg_cache()
    yield face_occlusion
    face_occlusion.clear_xseg_cache()


def _face(cx=100.0, cy=100.0, s=40.0):
    # Rough 5-point layout (eyes, nose, mouth corners) around (cx, cy).
    kps = np.array(
        [[cx - s * 0.3, cy - s * 0.2], [cx + s * 0.3, cy - s * 0.2], [cx, cy + s * 0.05],
         [cx - s * 0.25, cy + s * 0.35], [cx + s * 0.25, cy + s * 0.35]],
        dtype=np.float32,
    )
    return SimpleNamespace(kps=kps)


def _labels_top_half_hair(crops, device):
    """P(visible face): hair over the top half, skin below."""
    probs = np.ones((len(crops), 512, 512), dtype=np.float32)
    probs[:, :256] = 0.0
    return probs


def test_occluded_region_restores_original(occ, monkeypatch):
    monkeypatch.setattr(occ, "_parse", _labels_top_half_hair)
    original = np.zeros((200, 200, 3), np.uint8)
    swapped = np.full((200, 200, 3), 200, np.uint8)
    out = occ.apply_occlusion(original, swapped, [_face()])
    # Well above the face centre: inside the parse window, labelled hair.
    assert out[70, 100].max() < 20
    # Below the face centre: skin, keeps the swap.
    assert out[125, 100].min() > 180
    # Far corner: outside the parse window, untouched swap.
    assert out[0, 199].min() == 200 or out[199, 199].min() == 200


def test_disabled_returns_swap_unchanged(occ, monkeypatch):
    from utils.config_manager import config

    config.update("face_detection", "occlusion_mask", value=False)
    called = []
    monkeypatch.setattr(occ, "_parse", lambda *a: called.append(1))
    swapped = np.full((50, 50, 3), 7, np.uint8)
    out = occ.apply_occlusion(np.zeros_like(swapped), swapped, [_face(25, 25, 10)])
    assert out is swapped and not called


def test_parse_failure_keeps_swap(occ, monkeypatch):
    def boom(*a):
        raise RuntimeError("no weights")

    monkeypatch.setattr(occ, "_parse", boom)
    swapped = np.full((200, 200, 3), 9, np.uint8)
    out = occ.apply_occlusion(np.zeros_like(swapped), swapped, [_face()])
    assert out is swapped


def test_faces_without_landmarks_are_skipped(occ, monkeypatch):
    monkeypatch.setattr(occ, "_parse", _labels_top_half_hair)
    swapped = np.full((60, 60, 3), 5, np.uint8)
    out = occ.apply_occlusion(np.zeros_like(swapped), swapped, [SimpleNamespace(kps=None)])
    assert out is swapped


def test_tracker_damps_small_changes_and_passes_large(occ, monkeypatch):
    from utils.config_manager import config

    config.update("face_detection", "occlusion_temporal_smoothing", value=0.5)
    tracker = occ._MaskTracker()
    kps = _face().kps
    base = np.full((8, 8), 0.5, np.float32)
    assert np.allclose(tracker.smooth(0, kps, base), 0.5)
    # Small wobble (+0.1) is damped: alpha = 0.5 + 0.1 = 0.6 -> 0.56
    out = tracker.smooth(0, kps, base + 0.1)
    assert np.allclose(out, 0.56, atol=1e-5)
    # Large change on some pixels passes straight through there.
    jump = out.copy()
    jump[0, 0] = out[0, 0] + 0.6
    out2 = tracker.smooth(0, kps, jump)
    assert out2[0, 0] == pytest.approx(jump[0, 0])


def test_tracker_resets_on_scene_cut_and_new_face(occ):
    tracker = occ._MaskTracker()
    kps = _face().kps
    tracker.smooth(0, kps, np.zeros((8, 8), np.float32))
    cut = np.ones((8, 8), np.float32)
    assert np.allclose(tracker.smooth(0, kps, cut), 1.0)  # cut: no blending
    far = _face(cx=400.0).kps
    other = np.full((8, 8), 0.2, np.float32)
    assert np.allclose(tracker.smooth(0, far, other), 0.2)  # different face


def test_smoothing_is_per_job(occ, monkeypatch):
    seen = []
    real = occ._MaskTracker.smooth

    def spy(self, *a):
        seen.append(id(self))
        return real(self, *a)

    monkeypatch.setattr(occ._MaskTracker, "smooth", spy)
    monkeypatch.setattr(occ, "_parse", _labels_top_half_hair)
    frame = np.zeros((200, 200, 3), np.uint8)
    occ._job_tracker.set(None)
    occ.visible_face_mask(frame, [_face()])
    assert seen == []  # no job: no smoothing state at all
    occ.start_occlusion_job()
    occ.visible_face_mask(frame, [_face()])
    occ.start_occlusion_job()
    occ.visible_face_mask(frame, [_face()])
    assert len(seen) == 2 and seen[0] != seen[1]


class _FakeXSeg:
    """XSeg stand-in: marks the lower third of its crop as occluded (a mic)."""

    def __init__(self):
        self.batches = []

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, _outputs, feeds):
        batch = feeds["input"]
        self.batches.append(batch)
        out = np.ones(batch.shape[:3] + (1,), dtype=np.float32)
        out[:, 2 * batch.shape[1] // 3 :] = 0.0
        return [out]


def _all_face(crops, device):
    return np.ones((len(crops), 512, 512), dtype=np.float32)


def test_xseg_occluder_restores_object_bisenet_misses(occ, monkeypatch):
    from utils.config_manager import config

    config.update("face_detection", "occluder_model", value="xseg")
    fake = _FakeXSeg()
    monkeypatch.setattr(occ, "_parse", _all_face)  # BiSeNet "sees through" the mic
    monkeypatch.setattr(occ, "_get_xseg", lambda gpu_id: fake)
    original = np.zeros((200, 200, 3), np.uint8)
    swapped = np.full((200, 200, 3), 200, np.uint8)
    out = occ.apply_occlusion(original, swapped, [_face()])
    # Input contract: one NHWC float crop per face, scaled to [0, 1].
    (batch,) = fake.batches
    assert batch.shape == (1, 256, 256, 3) and batch.dtype == np.float32
    assert batch.max() <= 1.0
    assert out[100, 100].min() > 180  # face centre: both models agree, swapped
    assert out[150, 100].max() < 20  # below the mouth: XSeg occluder wins


def test_xseg_window_bounds_bisenet(occ, monkeypatch):
    """Outside inswapper's crop, BiSeNet's 'hand = skin' must not add swap."""
    from utils.config_manager import config

    config.update("face_detection", "occluder_model", value="xseg")

    class _AllVisible(_FakeXSeg):
        def run(self, _outputs, feeds):
            return [np.ones(feeds["input"].shape[:3] + (1,), np.float32)]

    monkeypatch.setattr(occ, "_parse", _all_face)
    monkeypatch.setattr(occ, "_get_xseg", lambda gpu_id: _AllVisible())
    mask = occ.visible_face_mask(np.zeros((300, 300, 3), np.uint8), [_face(150, 150, 40)])
    assert mask[150, 150] > 0.9
    # Well below the chin: inside BiSeNet's 512 window, outside inswapper's crop.
    assert mask[200, 150] < 0.05


def test_xseg_none_uses_bisenet_only(occ, monkeypatch):
    monkeypatch.setattr(occ, "_ensure_xseg", lambda: pytest.fail("must not download"))
    assert occ._get_xseg(0) is None


def test_xseg_unavailable_falls_back_once(occ, monkeypatch):
    from utils.config_manager import config

    config.update("face_detection", "occluder_model", value="xseg")
    calls = []

    def boom():
        calls.append(1)
        raise OSError("offline")

    monkeypatch.setattr(occ, "_ensure_xseg", boom)
    assert occ._get_xseg(0) is None
    assert occ._get_xseg(0) is None
    assert calls == [1]  # no retry storm per frame


def test_xseg_download_rejects_bad_hash(occ, monkeypatch, tmp_path):
    import io

    monkeypatch.setattr(occ, "XSEG_PATH", tmp_path / "occluder" / "xseg_1.onnx")
    monkeypatch.setattr(
        occ.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"not the model")
    )
    with pytest.raises(RuntimeError, match="SHA-256"):
        occ._ensure_xseg()
    assert not (tmp_path / "occluder" / "xseg_1.onnx").exists()
    assert not (tmp_path / "occluder" / "xseg_1.onnx.part").exists()


def test_keep_original_mouth_drops_inner_mouth_class(occ):
    from utils.config_manager import config

    assert occ.INNER_MOUTH not in occ._face_classes()  # default: keep target teeth
    assert {12, 13} <= set(occ._face_classes())  # lips still swapped
    config.update("face_detection", "keep_original_mouth", value=False)
    assert occ.INNER_MOUTH in occ._face_classes()


def _mouth_parse(occluder_at_mouth=False):
    """Fake BiSeNet (face, upper, other): lips/teeth in a band where the parse
    template puts the mouth, optionally food over it (no face class)."""

    def parse(crops, device):
        n = len(crops)
        face = np.ones((n, 512, 512), np.float32)
        upper = np.ones((n, 512, 512), np.float32)
        other = np.zeros((n, 512, 512), np.float32)
        upper[:, 325:355, 225:290] = 0.0  # lips + teeth
        if occluder_at_mouth:
            face[:, 330:420, 240:275] = 0.0  # a popsicle into the mouth
            upper[:, 330:420, 240:275] = 0.0
            other[:, 330:420, 240:275] = 1.0
        return face, upper, other, np.zeros_like(face)

    return parse


def _mouth_point(face):
    return [int(round(v)) for v in face.kps[3:5].mean(axis=0)][::-1]  # (y, x)


@pytest.mark.parametrize("mode, mouth_original", [("full", True), ("inner", False)])
def test_mouth_retention_keeps_target_lips(occ, monkeypatch, mode, mouth_original):
    from utils.config_manager import config

    config.update("face_detection", "mouth_retention", value=mode)
    monkeypatch.setattr(occ, "_parse", _mouth_parse())
    face = _face()
    keep = occ.visible_face_mask(np.zeros((200, 200, 3), np.uint8), [face])
    y, x = _mouth_point(face)
    assert (keep[y, x] < 0.1) == mouth_original
    assert keep[96, 75] > 0.9  # cheek: always swapped


def test_mouth_retention_auto_only_when_something_is_at_the_mouth(occ, monkeypatch):
    from utils.config_manager import config

    config.update("face_detection", "mouth_retention", value="auto")
    face = _face()
    y, x = _mouth_point(face)
    frame = np.zeros((200, 200, 3), np.uint8)

    monkeypatch.setattr(occ, "_parse", _mouth_parse(occluder_at_mouth=False))
    assert occ.visible_face_mask(frame, [face])[y, x] > 0.9  # closed mouth: swapped

    monkeypatch.setattr(occ, "_parse", _mouth_parse(occluder_at_mouth=True))
    keep = occ.visible_face_mask(frame, [face])
    assert keep[y, x - 6] < 0.1  # lip beside the popsicle: original too
    assert keep[96, 75] > 0.9


def test_mouth_retention_off_with_keep_original_mouth(occ):
    from utils.config_manager import config

    assert occ.mouth_retention() == "source"
    config.update("face_detection", "mouth_retention", value="bogus")
    assert occ.mouth_retention() == "source"
    config.update("face_detection", "keep_original_mouth", value=False)
    assert occ.mouth_retention() == "inner"


def test_reapply_occlusion_undoes_restorer_paste_at_mouth(occ, monkeypatch):
    monkeypatch.setattr(occ, "_parse", _mouth_parse(occluder_at_mouth=True))
    face = _face()
    before = np.full((200, 200, 3), 50, np.uint8)
    restored = np.full((200, 200, 3), 220, np.uint8)
    out = occ.reapply_occlusion(before, restored, [face.kps], 0)
    y, x = _mouth_point(face)
    assert out[y, x].max() < 60  # mouth/bite: restorer's paste undone
    assert out[96, 75].min() > 210  # cheek: restored
    assert out[0, 199].min() == 220  # outside the face: untouched
    assert occ.reapply_occlusion(before, restored, [], 0) is restored


def test_reapply_occlusion_does_not_touch_tracker(occ, monkeypatch):
    calls = []
    monkeypatch.setattr(occ._MaskTracker, "smooth", lambda *a: calls.append(1))
    monkeypatch.setattr(occ, "_parse", _mouth_parse())
    occ.start_occlusion_job()
    frame = np.zeros((200, 200, 3), np.uint8)
    occ.reapply_occlusion(frame, frame.copy(), [_face().kps], 0)
    assert calls == []


def test_restoration_session_masks_with_restorer_landmarks(monkeypatch):
    from types import SimpleNamespace

    import core.face_occlusion as fo
    from processing import restoration_session as rs_mod

    seen = []
    monkeypatch.setattr(
        fo, "reapply_occlusion", lambda before, out, lms, gpu: seen.append(lms) or out
    )
    session = rs_mod.RestorationSession.__new__(rs_mod.RestorationSession)
    lms = [np.zeros((5, 2), np.float32)]
    gfpgan = SimpleNamespace(face_helper=SimpleNamespace(all_landmarks_5=lms))
    session._restorer = SimpleNamespace(_restorer=gfpgan)
    session._fn = lambda bgr, w: bgr
    session.restoration_weight, session.gpu_id = 0.5, 0
    session.restore_rgb_frames([np.zeros((8, 8, 3), np.uint8)])
    assert seen == [lms]
    session._restorer = SimpleNamespace(_face_helper=SimpleNamespace(all_landmarks_5=[]))
    session.restore_rgb_frames([np.zeros((8, 8, 3), np.uint8)])
    assert seen[-1] == []


def test_source_mode_swaps_lips_but_keeps_food_at_the_mouth(occ, monkeypatch):
    from utils.config_manager import config

    config.update("face_detection", "mouth_retention", value="source")
    face = _face()
    y, x = _mouth_point(face)
    frame = np.zeros((200, 200, 3), np.uint8)
    monkeypatch.setattr(occ, "_parse", _mouth_parse(occluder_at_mouth=False))
    assert occ.visible_face_mask(frame, [face])[y, x] > 0.9  # lips: the swap's
    monkeypatch.setattr(occ, "_parse", _mouth_parse(occluder_at_mouth=True))
    keep = occ.visible_face_mask(frame, [face])
    assert keep[y + 3, x] < 0.1  # the popsicle: the target's
    assert keep[96, 75] > 0.9


def test_apply_occlusion_fits_source_teeth_only_in_source_mode(occ, monkeypatch):
    from types import SimpleNamespace

    from core import mouth_transplant as mt
    from utils.config_manager import config

    calls = []
    monkeypatch.setattr(mt, "transplant", lambda out, *a, **k: calls.append(k) or out)
    monkeypatch.setattr(occ, "_parse", _mouth_parse())
    frame = np.zeros((200, 200, 3), np.uint8)
    source = SimpleNamespace(**{occ.SOURCE_MOUTH_ATTR: SimpleNamespace(has_teeth=True)})
    occ.apply_occlusion(frame, frame.copy(), [_face()], 0, source_face=source)
    assert len(calls) == 1
    no_teeth = SimpleNamespace(**{occ.SOURCE_MOUTH_ATTR: SimpleNamespace(has_teeth=False)})
    occ.apply_occlusion(frame, frame.copy(), [_face()], 0, source_face=no_teeth)
    config.update("face_detection", "mouth_retention", value="full")
    occ.apply_occlusion(frame, frame.copy(), [_face()], 0, source_face=source)
    assert len(calls) == 1  # no source teeth: the target's stay


def test_prepare_source_mouth_attaches_to_faces(occ, monkeypatch):
    from core import mouth_transplant as mt

    monkeypatch.setattr(occ, "_parse", _mouth_parse())
    monkeypatch.setattr(mt, "build_source_mouth", lambda *a, **k: "mouth")
    face = _face()
    occ.prepare_source_mouth(np.zeros((200, 200, 3), np.uint8), [face], 0)
    assert getattr(face, occ.SOURCE_MOUTH_ATTR) == "mouth"


def test_dfm_keeps_the_models_own_mouth_in_source_mode(occ, monkeypatch):
    def parse(crops, device):
        face, upper, other, inner = _mouth_parse()(crops, device)
        inner = np.zeros_like(face)
        inner[:, 330:350, 235:280] = 1.0  # open mouth
        face = face * (1.0 - inner)  # kept classes exclude the inner mouth
        return face, upper, other, inner

    monkeypatch.setattr(occ, "_parse", parse)
    face = _face()
    y, x = _mouth_point(face)
    frame = np.zeros((200, 200, 3), np.uint8)
    swapped = np.full((200, 200, 3), 200, np.uint8)
    target_teeth = occ.apply_occlusion(frame, swapped, [face])
    model_teeth = occ.apply_occlusion(frame, swapped, [face], mouth_from_swap=True)
    assert model_teeth[y + 1, x].min() > target_teeth[y + 1, x].min() + 50

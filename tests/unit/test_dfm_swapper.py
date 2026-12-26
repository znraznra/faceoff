"""DFM (DeepFaceLab) swapper: contract, alignment, paste, config."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def dfm(monkeypatch):
    from core import dfm_swapper
    from utils.config_manager import config

    monkeypatch.setattr(config, "_config", copy.deepcopy(config._config))
    return dfm_swapper


class _FakeDFM:
    """Renders a flat grey face with a mask over the middle of the crop."""

    def __init__(self, morph=False, size=256):
        self.size, self.calls, self.morph = size, [], morph

    def get_inputs(self):
        ins = [SimpleNamespace(name="in_face:0", shape=["batch", self.size, self.size, 3])]
        if self.morph:
            ins.append(SimpleNamespace(name="morph_value:0", shape=[1]))
        return ins

    def get_outputs(self):
        return [SimpleNamespace(name=n) for n in
                ("out_face_mask:0", "out_celeb_face:0", "out_celeb_face_mask:0")]

    def run(self, names, feeds):
        self.calls.append(feeds)
        n = feeds["in_face:0"].shape[0]
        s = self.size
        face = np.full((n, s, s, 3), 0.5, np.float32)
        mask = np.zeros((n, s, s, 1), np.float32)
        mask[:, s // 4: 3 * s // 4, s // 4: 3 * s // 4] = 1.0
        out = {"out_face_mask:0": mask, "out_celeb_face:0": face,
               "out_celeb_face_mask:0": np.ones_like(mask)}
        return [out[k] for k in (names or out)]


def _target(cx=300.0, cy=300.0, s=120.0):
    kps = np.array([[cx - 0.3 * s, cy - 0.2 * s], [cx + 0.3 * s, cy - 0.2 * s], [cx, cy],
                    [cx - 0.22 * s, cy + 0.3 * s], [cx + 0.22 * s, cy + 0.3 * s]], np.float32)
    return SimpleNamespace(kps=kps)


def test_contract_warms_up_and_feeds_bgr_unit_range(dfm):
    session = _FakeDFM(morph=True)
    sw = dfm.DFMSwapper(session, morph=0.4)
    assert len(session.calls) == 1  # warm-up on load (B580 OpenVINO fault)
    crop = np.zeros((256, 256, 3), np.uint8)
    crop[..., 0] = 255  # blue, BGR
    face, mask = sw.predict(crop)
    feeds = session.calls[-1]
    x = feeds["in_face:0"]
    assert x.shape == (1, 256, 256, 3) and x.dtype == np.float32
    assert np.allclose(x[0, ..., 0], 1.0) and np.allclose(x[0, ..., 2], 0.0)
    assert np.allclose(feeds["morph_value:0"], 0.4)
    assert face.dtype == np.uint8 and abs(int(face[0, 0, 0]) - 128) <= 1
    assert mask[128, 128] == 1.0 and mask[5, 5] == 0.0  # min of both masks


@pytest.mark.parametrize("face_type", ["whole_face", "full_face", "head"])
def test_alignment_puts_landmarks_on_the_template(dfm, face_type):
    import cv2

    sw = dfm.DFMSwapper(_FakeDFM(), face_type=face_type)
    target = _target()
    _, M = sw.align(np.zeros((600, 600, 3), np.uint8), target.kps)
    mapped = cv2.transform(target.kps[None], M)[0] / 256.0
    # A similarity fit of a generic face: close to the measured template.
    assert np.abs(mapped - dfm.TEMPLATES[face_type]).max() < 0.08


def test_get_pastes_only_inside_the_mask(dfm):
    sw = dfm.DFMSwapper(_FakeDFM())
    frame = np.zeros((600, 600, 3), np.uint8)
    out = sw.get(frame, _target())
    assert out.shape == frame.shape
    assert 100 < out[300, 300].mean() < 140  # face centre: the rendered face
    assert out[10, 10].max() == 0  # far corner: untouched


def test_rct_matches_target_colour(dfm):
    face = np.full((64, 64, 3), (40, 40, 200), np.uint8)
    target = np.full((64, 64, 3), (120, 140, 160), np.uint8)
    out = dfm._rct(face, target, np.ones((64, 64), np.float32))
    assert np.abs(out.astype(int) - target).max() <= 3


def test_config_and_missing_model(dfm, tmp_path):
    from utils.config_manager import config

    assert dfm.dfm_face_type() == "whole_face" and dfm.dfm_color_transfer() == "none"
    with pytest.raises(ValueError, match="dfm_model_path"):
        dfm.require_dfm_path()
    config.update("face_detection", "dfm_model_path", value=str(tmp_path / "x.dfm"))
    with pytest.raises(FileNotFoundError):
        dfm.require_dfm_path()
    config.update("face_detection", "dfm_face_type", value="bogus")
    assert dfm.dfm_face_type() == "whole_face"
    config.update("face_detection", "dfm_morph", value=3)
    assert dfm.dfm_morph() == 1.0


def test_pool_skips_teeth_transplant_and_reloads_on_dfm_change(dfm, tmp_path):
    from core import hyperswap
    from core.model_pool import GPUModelInstance, _dfm_settings
    from utils.config_manager import config

    assert "dfm" in hyperswap.SWAP_MODELS
    config.update("face_detection", "swap_model", value="dfm")
    inst = GPUModelInstance.__new__(GPUModelInstance)
    inst.face_app, inst.swapper = object(), dfm.DFMSwapper(_FakeDFM())
    inst.swap_model_name, inst.dfm_settings = "dfm", _dfm_settings()
    assert inst.models_ready()
    assert inst._teeth_source("src") is None and inst._renders_source_mouth()
    config.update("face_detection", "dfm_model_path", value=str(tmp_path / "other.dfm"))
    assert not inst.models_ready()

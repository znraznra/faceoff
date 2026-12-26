"""HyperSwap 1a: INSwapper-compatible wrapper, config, download checks."""

import copy
import io
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def hs(monkeypatch):
    from core import hyperswap
    from utils.config_manager import config

    monkeypatch.setattr(config, "_config", copy.deepcopy(config._config))
    return hyperswap


class _FakeSession:
    """Echoes the target crop back, so the round trip is checkable."""

    def __init__(self):
        self.feeds = None

    def get_inputs(self):
        return [
            SimpleNamespace(name="source", shape=[1, 512]),
            SimpleNamespace(name="target", shape=[1, 3, 256, 256]),
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="output"), SimpleNamespace(name="mask")]

    def run(self, names, feeds):
        self.feeds = feeds
        return [feeds["target"].copy()]


def test_swap_model_default_and_fallback(hs):
    from utils.config_manager import config

    assert hs.swap_model() == "hyperswap_1a_256"
    config.update("face_detection", "swap_model", value="inswapper_128")
    assert hs.swap_model() == "inswapper_128"
    config.update("face_detection", "swap_model", value="bogus")
    assert hs.swap_model() == "hyperswap_1a_256"


def test_predict_normalises_rgb_and_returns_bgr(hs):
    session = _FakeSession()
    swapper = hs.HyperSwapper(session)
    assert swapper.input_names == ["target", "source"]
    crop = np.zeros((256, 256, 3), np.uint8)
    crop[..., 0] = 255  # pure blue in BGR
    face = SimpleNamespace(normed_embedding=np.ones(512, np.float32))
    out = swapper.predict(crop, face)

    x = session.feeds["target"]
    assert x.shape == (1, 3, 256, 256) and x.dtype == np.float32
    # RGB order, scaled to [-1, 1]: blue is the last channel.
    assert np.allclose(x[0, 2], 1.0) and np.allclose(x[0, 0], -1.0)
    assert session.feeds["source"].shape == (1, 512)
    # The echo comes back as the same BGR crop.
    assert out.dtype == np.uint8 and np.array_equal(out, crop)


def test_get_pastes_back_full_frame(hs):
    swapper = hs.HyperSwapper(_FakeSession())
    frame = np.full((300, 300, 3), 90, np.uint8)
    kps = np.array(
        [[130, 130], [170, 130], [150, 150], [135, 170], [165, 170]], np.float32
    )
    target = SimpleNamespace(kps=kps)
    source = SimpleNamespace(normed_embedding=np.ones(512, np.float32))
    out = swapper.get(frame, target, source, paste_back=True)
    assert out.shape == frame.shape and out.dtype == np.uint8
    crop, M = swapper.get(frame, target, source, paste_back=False)
    assert crop.shape == (256, 256, 3) and M.shape == (2, 3)


def test_download_rejects_bad_hash(hs, monkeypatch, tmp_path):
    monkeypatch.setattr(hs, "HYPERSWAP_PATH", tmp_path / "swapper" / "h.onnx")
    monkeypatch.setattr(
        hs.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"not the model")
    )
    with pytest.raises(RuntimeError, match="SHA-256"):
        hs.ensure_hyperswap()
    assert not list((tmp_path / "swapper").iterdir())


def test_instance_reloads_when_swap_model_changes(hs):
    from core.model_pool import GPUModelInstance
    from utils.config_manager import config

    inst = GPUModelInstance.__new__(GPUModelInstance)
    inst.face_app, inst.swapper = object(), object()
    inst.swap_model_name = "hyperswap_1a_256"
    assert inst.models_ready()
    config.update("face_detection", "swap_model", value="inswapper_128")
    assert not inst.models_ready()


def test_pixel_boost_round_trip_interleaves(hs):
    crop = np.random.default_rng(0).integers(0, 255, (512, 512, 3), dtype=np.uint8)
    tiles = hs.implode_pixel_boost(crop, 256, 2)
    assert tiles.shape == (4, 256, 256, 3)
    # Each tile is one phase of every-other-pixel sampling, covering the face.
    assert np.array_equal(tiles[1], crop[0::2, 1::2])
    assert np.array_equal(hs.explode_pixel_boost(tiles, 256, 2), crop)


def test_pixel_boost_runs_one_inference_per_tile(hs):
    session = _FakeSession()
    calls = []
    run = session.run
    session.run = lambda names, feeds: calls.append(1) or run(names, feeds)
    swapper = hs.HyperSwapper(session, boost=2)
    frame = np.full((600, 600, 3), 90, np.uint8)
    kps = np.array([[260, 260], [340, 260], [300, 300], [270, 340], [330, 340]], np.float32)
    source = SimpleNamespace(normed_embedding=np.ones(512, np.float32))
    crop, M = swapper.get(frame, SimpleNamespace(kps=kps), source, paste_back=False)
    assert crop.shape == (512, 512, 3) and len(calls) == 4


@pytest.mark.parametrize("kind, normed", [("ghost", False), ("simswap", True)])
def test_converted_source_embedding(hs, kind, normed):
    name = "ghost_3_256" if kind == "ghost" else "simswap_unofficial_512"
    spec = hs.SPECS[name]

    class _Conv:
        def get_inputs(self):
            return [SimpleNamespace(name="in")]

        def run(self, _names, feeds):
            return [feeds["in"] * 3.0]

    session = _FakeSession()
    swapper = hs.HyperSwapper(session, spec, converter=_Conv())
    face = SimpleNamespace(embedding=np.full(512, 2.0, np.float32))
    emb = swapper.source_embedding(face)
    assert emb.shape == (1, 512)
    norm = float(np.linalg.norm(emb))
    assert np.isclose(norm, 1.0) if normed else np.isclose(emb[0, 0], 6.0)
    assert swapper.source_embedding(face) is emb  # cached per source face


def test_swap_model_choices_and_pixel_boost_config(hs):
    from utils.config_manager import config

    for name in ("hyperswap_1b_256", "hyperswap_1c_256", "ghost_3_256", "simswap_unofficial_512"):
        config.update("face_detection", "swap_model", value=name)
        assert hs.swap_model() == name
    assert hs.pixel_boost() == 1
    config.update("face_detection", "swap_pixel_boost", value=2)
    assert hs.pixel_boost() == 2
    config.update("face_detection", "swap_pixel_boost", value=7)
    assert hs.pixel_boost() == 1


def test_instance_reloads_when_pixel_boost_changes(hs):
    from core.model_pool import GPUModelInstance
    from utils.config_manager import config

    inst = GPUModelInstance.__new__(GPUModelInstance)
    inst.face_app, inst.swapper = object(), object()
    inst.swap_model_name, inst.swap_pixel_boost = "hyperswap_1a_256", 1
    assert inst.models_ready()
    config.update("face_detection", "swap_pixel_boost", value=2)
    assert not inst.models_ready()

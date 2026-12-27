"""Studio UI: the logic between the panel controls and the swap pipeline."""

import gradio as gr
import pytest

from ui import studio_app as studio
from utils.config_manager import Config

# --- who goes where -> face mappings ---------------------------------------


def test_all_people_face_1_sends_no_mapping():
    # The pipeline swaps every face with source face 0 when there is no mapping.
    assert studio.build_mappings({}, 3) is None
    assert studio.build_mappings({0: "Face 1", 1: "Face 1"}, 2) is None


def test_mapping_pairs_are_zero_based_source_and_person_index():
    assert studio.build_mappings({0: "Face 2", 1: "Face 1"}, 2) == [(1, 0), (0, 1)]


def test_keep_leaves_a_person_out():
    assert studio.build_mappings({0: "Keep"}, 2) == [(0, 1)]


def test_every_person_keep_gives_empty_list():
    assert studio.build_mappings({0: "Keep", 1: "Keep"}, 2) == []


def test_string_keys_from_state_are_accepted():
    assert studio.build_mappings({"0": "Face 3"}, 1) == [(2, 0)]


# --- panel values -> config overrides --------------------------------------


def test_swap_overrides_map_display_names_to_config_values():
    out = studio.swap_overrides(
        "SimSwap 512", 2, None, "Keep target mouth", True, "Face parsing", 0.4
    )
    assert out[("face_detection", "swap_model")] == "simswap_unofficial_512"
    assert out[("face_detection", "swap_pixel_boost")] == 2
    assert out[("face_detection", "mouth_retention")] == "full"
    assert out[("face_detection", "keep_original_mouth")] is True
    assert out[("face_detection", "occluder_model")] == "none"
    assert out[("face_detection", "occlusion_temporal_smoothing")] == 0.4
    assert ("face_detection", "dfm_model_path") not in out


def test_swap_whole_mouth_turns_keep_original_mouth_off():
    out = studio.swap_overrides(
        "HyperSwap 1A", 1, None, "Swap whole mouth", True, "Face parsing + XSeg", 0.3
    )
    assert out[("face_detection", "keep_original_mouth")] is False
    assert out[("face_detection", "occluder_model")] == "xseg"


def test_dfm_path_is_passed_when_given():
    out = studio.swap_overrides(
        "DeepFaceLab (DFM)", 1, "/tmp/x.dfm", "Auto", False, "Face parsing", 0
    )
    assert out[("face_detection", "swap_model")] == "dfm"
    assert out[("face_detection", "dfm_model_path")] == "/tmp/x.dfm"


def test_every_swap_model_value_is_known_to_the_pipeline():
    from core.hyperswap import SWAP_MODELS

    for name, spec in studio.SWAP_MODELS.items():
        assert spec[0] in SWAP_MODELS or spec[0] == "dfm", name


# --- presets --------------------------------------------------------------


def _panel_values():
    return [
        "HyperSwap 1C",
        2,
        "CodeFormer",
        0.6,
        "Auto",
        True,
        "Face parsing",
        "Real-ESRGAN",
        studio.DEFAULT_MODEL,
        "3×",
        0.4,
        384,
        True,
        10,
        0.25,
        0.55,
    ]


def test_preset_round_trip_keeps_every_panel_value():
    values = _panel_values()
    saved = studio.values_to_preset(values)
    assert studio.preset_to_values(saved) == values


def test_saved_preset_still_has_classic_keys():
    saved = studio.values_to_preset(_panel_values())
    assert saved["enhance"] is True
    assert saved["restore_faces"] is True
    assert saved["outscale"] == 3
    assert (
        saved["model_name"] == studio.MODEL_OPTIONS[studio.DEFAULT_MODEL]["model_name"]
    )


def test_classic_preset_loads_into_the_panel():
    classic = {
        "enhance": True,
        "tile_size": 512,
        "outscale": 4,
        "model_name": "RealESRGAN_x4plus",
        "denoise_strength": 0.3,
        "use_fp32": True,
        "pre_pad": 10,
        "restore_faces": True,
        "restoration_weight": 0.5,
        "face_confidence": 0.5,
    }
    v = dict(zip(studio.PRESET_FIELDS, studio.preset_to_values(classic)))
    assert v["upscaler"] == "Real-ESRGAN"
    assert studio.MODEL_OPTIONS[v["up_model"]]["model_name"] == "RealESRGAN_x4plus"
    assert v["restore"] == "GFPGAN"
    assert v["up_scale"] == "4×"
    assert v["tile"] == 512 and v["prepad"] == 10 and v["fp32"] is True


def test_classic_preset_without_enhance_turns_upscale_off():
    v = dict(zip(studio.PRESET_FIELDS, studio.preset_to_values({"enhance": False})))
    assert v["upscaler"] == "Off"
    assert v["up_model"] is None


# --- small helpers ------------------------------------------------------------


@pytest.mark.parametrize("label,value", [("2×", 2), ("4×", 4), ("3x", 3)])
def test_scale_value(label, value):
    assert studio.scale_value(label) == value


def test_scale_label_clamps_to_the_slider_range():
    assert studio.scale_label(8) == "4×"
    assert studio.scale_label(1) == "2×"
    assert studio.scale_label(None) == f"{studio.DEFAULT_OUTSCALE}×"


def test_gallery_paths_reads_every_gallery_value_shape():
    value = [("/a.png", "Photo 1"), "/b.png", {"path": "/c.png"}, (None, "x")]
    assert studio.gallery_paths(value) == ["/a.png", "/b.png", "/c.png"]
    assert studio.gallery_paths(None) == []


def test_quality_matches_its_own_values():
    for name, (model, boost, restore, upscaler, _) in studio.QUALITY_VALUES.items():
        assert studio.match_quality(model, boost, restore, upscaler) == name
    assert studio.match_quality("GHOST 3", 1, "Off", "Off") == "Custom"


def test_progress_html_clamps_fraction():
    assert "100 %" in studio.progress_html(1.7, "Saving", 0)
    assert "0 %" in studio.progress_html(-1, "", 0)


# --- layout setting -----------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("studio", "studio"),
        ("Classic", "classic"),
        ("bogus", "studio"),
        (None, "studio"),
    ],
)
def test_ui_layout_setting(monkeypatch, raw, expected):
    cfg = Config()
    monkeypatch.setitem(cfg._config.setdefault("ui", {}), "layout", raw)
    assert cfg.ui_layout == expected


def test_studio_app_builds():
    demo = studio.create_studio_app()
    assert isinstance(demo, gr.Blocks)
    labels = {getattr(b, "label", None) for b in demo.blocks.values()}
    assert {"Swap model", "Face repair", "Upscale", "Quality preset"} <= labels

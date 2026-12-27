"""Studio Library/Models/Settings/Logs pages and the restart action."""

import json

import gradio as gr

from ui import studio_pages as pages
from utils import server_lifecycle
from utils.output_metadata import current_swap_settings, metadata_path_for


def test_describe_output_without_metadata(tmp_path):
    out = tmp_path / "swapped_1.png"
    out.write_bytes(b"x")
    text = pages.describe_output(str(out))
    assert "swapped_1.png" in text
    assert "Not recorded" in text


def test_describe_output_reads_swap_section(tmp_path):
    out = tmp_path / "swapped_2.png"
    out.write_bytes(b"x")
    metadata_path_for(out).write_text(
        json.dumps(
            {
                "created_at": "2026-12-27T02:13:04+00:00",
                "settings": {
                    "restore_faces": True,
                    "restoration_model": "CodeFormer",
                    "restoration_weight": 0.6,
                    "enhance": False,
                    "face_confidence": 0.5,
                    "face_mappings": [[1, 0]],
                },
                "swap": {
                    "swap_model": "simswap_unofficial_512",
                    "swap_pixel_boost": 2,
                    "keep_original_mouth": True,
                    "mouth_retention": "full",
                    "occlusion_mask": True,
                    "occluder_model": "xseg",
                },
            }
        )
    )
    text = pages.describe_output(str(out))
    for expected in (
        "SimSwap 512",
        "CodeFormer at 60 %",
        "Keep target mouth",
        "Face parsing + XSeg",
        "person 1 ← face 2",
        "Detail boost",
    ):
        assert expected in text, expected


def test_describe_output_escapes_file_names(tmp_path):
    out = tmp_path / "<b>x.png"
    out.write_bytes(b"x")
    assert "<b>x.png" not in pages.describe_output(str(out))


def test_current_swap_settings_lists_the_config_keys():
    swap = current_swap_settings()
    assert "swap_model" in swap
    assert "occlusion_mask" in swap


def test_request_restart_uses_the_restart_terminator(monkeypatch):
    seen = {}

    def fake_shutdown(reason, delay=1.5, terminate=None):
        seen.update(reason=reason, terminate=terminate)
        return True

    monkeypatch.setattr(server_lifecycle, "request_shutdown", fake_shutdown)
    assert server_lifecycle.request_restart("test") is True
    assert seen["terminate"] is server_lifecycle._restart_terminate
    assert "restart" in seen["reason"]


def test_restart_terminate_starts_the_helper_then_stops(monkeypatch):
    calls = []
    monkeypatch.setattr(
        server_lifecycle.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd)
    )
    monkeypatch.setattr(
        server_lifecycle, "_default_terminate", lambda: calls.append("terminate")
    )
    server_lifecycle._restart_terminate()
    helper = calls[0]
    assert helper[1] == "-c" and "subprocess.Popen(cmd" in helper[2]
    assert (
        helper[-len(server_lifecycle.relaunch_command()) :]
        == server_lifecycle.relaunch_command()
    )
    assert calls[-1] == "terminate"


def test_logs_view_filters_by_level_and_text(monkeypatch):
    from ui.components import terminal_tab

    handler = terminal_tab.TerminalLogHandler(capacity=10)
    for level, line in (
        ("INFO", "loaded model"),
        ("WARNING", "slow disk"),
        ("ERROR", "model failed"),
    ):
        handler._lines.append((level, line))
        handler._level_counts[level] += 1
    monkeypatch.setattr(terminal_tab, "terminal_handler", handler)
    body, stats = pages.logs_view("Warnings", "")
    assert body.splitlines() == ["slow disk", "model failed"]
    body, _ = pages.logs_view("All", "model")
    assert body.splitlines() == ["loaded model", "model failed"]
    assert "2 shown" in pages.logs_view("All", "model")[1]


def test_pages_build():
    with gr.Blocks() as demo:
        pages.build_library()
        pages.build_models()
        pages.build_settings()
        pages.build_logs()
    assert len(demo.fns) > 10


def test_library_items_lists_newest_files(tmp_path, monkeypatch):
    from ui.helpers import gallery_utils

    calls = {}

    def fake(max_files=50):
        calls["max_files"] = max_files
        return [(str(tmp_path / "a.gif"), "long caption")]

    monkeypatch.setattr(gallery_utils, "get_gif_files", fake)
    items = pages.library_items("GIFs", "12")
    assert calls["max_files"] == 12
    assert items[0][0].endswith("a.gif")


def test_library_load_returns_one_value_per_output(monkeypatch):
    monkeypatch.setattr(pages, "library_items", lambda kind, limit: [])
    assert len(pages.library_load("Images", "24")) == 12

"""Tests for multi-image source faces (the "More Source Images" upload)."""

from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
import numpy as np
import pytest
from PIL import Image

from processing.source_faces import (
    detect_source_face_groups,
    detect_source_faces,
    source_image_list,
)


def _face(x, score=0.9, tag=""):
    return SimpleNamespace(
        bbox=np.array([x, 10.0, x + 40.0, 50.0], dtype=np.float32),
        det_score=score,
        tag=tag,
    )


def _fake_detector(faces_by_marker):
    """Each test image carries a marker value in pixel [0, 0, 0]."""

    def get_faces(image):
        return list(faces_by_marker[int(image[0, 0, 0])])

    return get_faces


def _img(marker, w=200, h=100):
    img = np.zeros((h, w, 3), np.uint8)
    img[0, 0, 0] = marker
    return img


class TestSourceImageList:
    def test_main_first_then_extras_in_order(self):
        main, a, b = _img(1), _img(2), _img(3)
        images = source_image_list(main, [a, None, b])
        assert [int(i[0, 0, 0]) for i in images] == [1, 2, 3]

    def test_no_extras(self):
        assert len(source_image_list(_img(1), None)) == 1


class TestDetectSourceFaces:
    def test_numbering_spans_images_each_sorted_left_to_right(self):
        detector = _fake_detector(
            {
                1: [_face(120, tag="main-right"), _face(10, tag="main-left")],
                2: [_face(50, tag="extra1")],
                3: [_face(90, tag="extra2-right"), _face(5, tag="extra2-left")],
            }
        )
        images = [_img(1), _img(2), _img(3)]

        with patch("core.face_occlusion.prepare_source_mouth") as mouth:
            faces = detect_source_faces(detector, images, 0.5, device_id=0)

        assert [f.tag for f in faces] == [
            "main-left",
            "main-right",
            "extra1",
            "extra2-left",
            "extra2-right",
        ]
        # Mouth data is prepared against the image each face came from.
        assert mouth.call_count == 3
        assert [int(c.args[0][0, 0, 0]) for c in mouth.call_args_list] == [1, 2, 3]

    def test_low_confidence_faces_dropped_per_image(self):
        detector = _fake_detector({1: [_face(10, score=0.2)], 2: [_face(10)]})
        groups = detect_source_face_groups(detector, [_img(1), _img(2)], 0.5)
        assert [len(f) for _, f in groups] == [0, 1]

    def test_image_without_faces_skips_mouth_prep(self):
        detector = _fake_detector({1: [], 2: [_face(10)]})
        with patch("core.face_occlusion.prepare_source_mouth") as mouth:
            faces = detect_source_faces(detector, [_img(1), _img(2)], 0.5)
        assert len(faces) == 1
        assert mouth.call_count == 1


class TestLoadExtraSourceImages:
    def test_reads_files_in_order_as_rgb(self, tmp_path):
        from ui.helpers.source_images import load_extra_source_images

        paths = []
        for i, mode in enumerate(["RGB", "RGBA", "L"]):
            p = tmp_path / f"s{i}.png"
            Image.new(mode, (10 + i, 8)).save(p)
            paths.append(str(p))

        with patch("utils.validation.validate_safe_path"):
            images = load_extra_source_images(paths)

        assert [im.shape for im in images] == [(8, 10, 3), (8, 11, 3), (8, 12, 3)]

    def test_empty(self):
        from ui.helpers.source_images import load_extra_source_images

        assert load_extra_source_images(None) == []
        assert load_extra_source_images([]) == []

    def test_unreadable_file_is_a_friendly_error(self, tmp_path):
        from ui.helpers.source_images import load_extra_source_images

        bad = tmp_path / "broken.png"
        bad.write_bytes(b"not an image")
        with patch("utils.validation.validate_safe_path"):
            with pytest.raises(gr.Error, match="broken.png"):
                load_extra_source_images([str(bad)])

    def test_too_many(self):
        from ui.helpers.source_images import (
            MAX_EXTRA_SOURCES,
            load_extra_source_images,
        )

        with pytest.raises(gr.Error, match="Too many"):
            load_extra_source_images(["x.png"] * (MAX_EXTRA_SOURCES + 1))


class TestSourceFaceGallery:
    def test_gallery_matches_swap_numbering(self):
        from ui.helpers import face_detection

        detector = _fake_detector(
            {1: [_face(100), _face(10)], 2: [_face(30)]}
        )
        processor = SimpleNamespace(get_faces=detector)
        main = Image.fromarray(_img(1))

        with patch(
            "ui.helpers.source_images.load_extra_source_images",
            return_value=[_img(2)],
        ):
            gallery = face_detection.source_face_gallery(
                processor, main, ["extra.png"], 0.5
            )

        assert [caption for _, caption in gallery] == [
            "Source Face 0 · main image",
            "Source Face 1 · main image",
            "Source Face 2 · extra image 1",
        ]
        assert all(isinstance(thumb, Image.Image) for thumb, _ in gallery)


def test_handler_passes_extra_sources_to_processing(tmp_path):
    """The Swap button hands the extra images to ProcessOptions."""
    from ui.handlers import processing_handlers as handlers

    target = tmp_path / "t.png"
    Image.new("RGB", (64, 64)).save(target)
    extra = np.zeros((5, 5, 3), np.uint8)
    seen = {}

    def fake_process_media(opts, stage_cb=None):
        seen["extras"] = opts.extra_source_images
        return "done.png", None

    with (
        patch.object(handlers, "process_media", side_effect=fake_process_media),
        patch.object(handlers, "invalidate_gallery_for_new_file"),
        patch.object(handlers, "load_extra_source_images", return_value=[extra]),
    ):
        handlers.process_image(
            Image.new("RGB", (64, 64)),
            str(target),
            False, 0.5, None, None, 0.5, 256, 4, False, 0, False, 0.5,
            extra_sources=["extra.png"],
        )

    assert len(seen["extras"]) == 1
    assert seen["extras"][0] is extra

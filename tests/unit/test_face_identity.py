"""Tests for whole-video face identities (scan clustering + per-frame matching)."""

from types import SimpleNamespace

import numpy as np
import pytest

from core.face_identity import (
    FaceObservation,
    IdentityFaceTracker,
    cluster_identities,
    observations_from_frame,
)
from core.face_processor import FaceMappingManager, FaceTracker

DIM = 512


def _person(seed: int) -> np.ndarray:
    vec = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _jitter(base: np.ndarray, seed: int, amount: float = 0.35) -> np.ndarray:
    noise = np.random.default_rng(1000 + seed).standard_normal(DIM).astype(np.float32)
    noise /= np.linalg.norm(noise)
    vec = base + amount * noise
    return vec / np.linalg.norm(vec)


def _face(emb, x=0.0, size=50.0, score=0.9):
    return SimpleNamespace(
        bbox=np.array([x, 10.0, x + size, 10.0 + size], dtype=np.float32),
        det_score=score,
        normed_embedding=emb,
    )


def _obs(emb, t, quality=1.0):
    return FaceObservation(
        embedding=emb, crop=np.zeros((4, 4, 3), np.uint8), timestamp=t, quality=quality
    )


class TestClusterIdentities:
    def test_groups_same_person_and_separates_others(self):
        a, b, c = _person(1), _person(2), _person(3)
        obs = []
        for i in range(10):
            obs.append(_obs(_jitter(a, i), t=i))
        # B only shows up in the second half of the clip.
        for i in range(5):
            obs.append(_obs(_jitter(b, 50 + i), t=20 + i))
        for i in range(3):
            obs.append(_obs(_jitter(c, 80 + i), t=40 + i))

        people = cluster_identities(obs)

        assert len(people) == 3
        assert [p.appearances for p in people] == [10, 5, 3]
        assert people[1].first_seen == 20
        assert float(np.dot(people[0].embedding, a)) > 0.9
        assert float(np.dot(people[1].embedding, b)) > 0.9

    def test_drops_single_sightings_as_noise_when_enough_samples(self):
        a = _person(1)
        obs = [_obs(_jitter(a, i), t=i) for i in range(12)]
        obs.append(_obs(_person(99), t=5))  # one-off false detection

        people = cluster_identities(obs)

        assert len(people) == 1

    def test_keeps_single_sightings_for_short_scans(self):
        obs = [_obs(_person(1), t=0), _obs(_person(2), t=1)]
        assert len(cluster_identities(obs)) == 2

    def test_keeps_highest_quality_thumbnail(self):
        a = _person(1)
        best = np.full((4, 4, 3), 7, np.uint8)
        obs = [_obs(_jitter(a, i), t=i, quality=1.0) for i in range(3)]
        obs.append(
            FaceObservation(embedding=_jitter(a, 9), crop=best, timestamp=3, quality=5.0)
        )

        people = cluster_identities(obs)

        assert people[0].thumbnail is best

    def test_empty(self):
        assert cluster_identities([]) == []


class TestObservationsFromFrame:
    def test_skips_faces_without_embedding(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        no_emb = SimpleNamespace(bbox=np.array([0, 0, 10, 10]), det_score=0.9)
        faces = [_face(_person(1), x=20), no_emb]

        obs = observations_from_frame(frame, faces, timestamp=1.5)

        assert len(obs) == 1
        assert obs[0].timestamp == 1.5
        assert obs[0].crop.size > 0


class TestIdentityFaceTracker:
    def test_assigns_faces_to_people_regardless_of_position(self):
        a, b = _person(1), _person(2)
        tracker = IdentityFaceTracker([a, b])
        # B stands on the left this frame; A on the right.
        face_b = _face(_jitter(b, 1), x=0)
        face_a = _face(_jitter(a, 2), x=300)

        slots = tracker.track_faces([face_b, face_a])

        assert slots[0] is face_a
        assert slots[1] is face_b

    def test_absent_person_gets_none_slot(self):
        a, b = _person(1), _person(2)
        tracker = IdentityFaceTracker([a, b])

        slots = tracker.track_faces([_face(_jitter(b, 3))])

        assert slots[0] is None
        assert slots[1] is not None

    def test_stranger_is_not_assigned(self):
        tracker = IdentityFaceTracker([_person(1)])
        assert tracker.track_faces([_face(_person(42))]) == [None]

    def test_one_face_per_person(self):
        a = _person(1)
        tracker = IdentityFaceTracker([a, _person(2)])
        f1, f2 = _face(_jitter(a, 1, 0.1)), _face(_jitter(a, 2, 0.5))

        slots = tracker.track_faces([f1, f2])

        assert slots[0] is f1
        assert slots[1] is None

    def test_no_faces(self):
        tracker = IdentityFaceTracker([_person(1), _person(2)])
        assert tracker.track_faces([]) == [None, None]

    def test_spawn_keeps_people_but_not_motion_state(self):
        a = _person(1)
        tracker = IdentityFaceTracker([a])
        tracker.track_faces([_face(_jitter(a, 1), x=10)])

        child = tracker.spawn()

        assert child is not tracker
        assert child.identity_count == 1
        # A weak match only coasts on the parent, which saw the previous frame.
        weak = _face(_jitter(a, 2, amount=3.0), x=12)
        assert child.track_faces([weak]) == [None]

    def test_head_turn_coasts_on_overlap(self):
        a = _person(1)
        tracker = IdentityFaceTracker([a])
        tracker.track_faces([_face(_jitter(a, 1), x=10)])

        # Profile view: embedding is only loosely like A, face barely moved.
        turned = _face(_jitter(a, 2, amount=3.0), x=12)
        assert 0.15 <= float(np.dot(turned.normed_embedding, a)) < 0.35

        assert tracker.track_faces([turned]) == [turned]

    def test_no_coast_onto_a_different_person(self):
        a = _person(1)
        tracker = IdentityFaceTracker([a])
        tracker.track_faces([_face(_jitter(a, 1), x=10)])

        stranger = _face(_person(77), x=12)  # same spot, someone else

        assert tracker.track_faces([stranger]) == [None]

    def test_coasting_is_limited(self):
        from core.face_identity import CONTINUITY_MAX_FRAMES

        a = _person(1)
        tracker = IdentityFaceTracker([a])
        tracker.track_faces([_face(_jitter(a, 1), x=10)])
        turned = _face(_jitter(a, 2, amount=3.0), x=10)

        results = [tracker.track_faces([turned])[0] for _ in range(CONTINUITY_MAX_FRAMES + 1)]

        assert all(r is turned for r in results[:CONTINUITY_MAX_FRAMES])
        assert results[-1] is None

    def test_mapping_follows_person_in_swap(self):
        """End-to-end with _swap_frame: mapping hits the right person."""
        from processing.frame_batch import _swap_frame

        a, b = _person(1), _person(2)
        tracker = IdentityFaceTracker([a, b])
        face_b = _face(_jitter(b, 1), x=0)
        face_a = _face(_jitter(a, 2), x=300)
        dst = tracker.track_faces([face_b, face_a])

        calls = []

        class Proc:
            def swap_face(self, frame, target, source):
                calls.append((target, source))
                return frame

        _swap_frame(
            np.zeros((8, 8, 3), np.uint8),
            dst,
            ["src0", "src1"],
            [(1, 0)],  # source 1 replaces person 0 (A)
            processor=Proc(),
        )

        assert calls == [(face_a, "src1")]


class TestFaceTrackerSpawn:
    def test_spawn_copies_settings_not_state(self):
        tracker = FaceTracker(
            iou_threshold=0.4,
            embedding_threshold=0.5,
            embedding_enabled=False,
            embedding_ema=0.1,
        )
        tracker.track_faces([_face(_person(1))])

        child = tracker.spawn()

        assert child is not tracker
        assert child.iou_threshold == 0.4
        assert child.embedding_threshold == 0.5
        assert child.embedding_enabled is False
        assert child.previous_faces == []


class TestMappingManagerIdentities:
    def test_remapping_target_replaces_source(self):
        manager = FaceMappingManager()
        manager.add(0, 1)
        manager.add(2, 1)
        assert manager.get() == [(2, 1)]

    def test_identity_storage(self):
        manager = FaceMappingManager()
        assert manager.get_target_identities() is None
        manager.set_target_identities([_person(1), _person(2)])
        assert len(manager.get_target_identities()) == 2
        manager.clear()  # clearing mappings keeps the scan
        assert len(manager.get_target_identities()) == 2
        manager.set_target_identities(None)
        assert manager.get_target_identities() is None


class TestScanPlan:
    @pytest.mark.parametrize(
        "duration,fps,expected_samples",
        [(60.0, 30.0, 120), (3.0, 30.0, 12), (3600.0, 30.0, 240)],
    )
    def test_covers_whole_clip(self, duration, fps, expected_samples):
        from ui.helpers.face_detection import _video_scan_plan

        sample_fps, samples = _video_scan_plan(duration, fps)

        assert samples == expected_samples
        assert sample_fps * duration == pytest.approx(samples)

    def test_never_faster_than_source(self):
        from ui.helpers.face_detection import _video_scan_plan

        sample_fps, _ = _video_scan_plan(1.0, 5.0)
        assert sample_fps == 5.0


def test_new_target_gif_drops_old_scan():
    from ui.handlers.processing_handlers import (
        get_face_mapping_manager,
        reset_face_scan_gif,
    )

    manager = get_face_mapping_manager("gif")
    manager.set_target_identities([_person(1)])
    manager.add(0, 0)

    _, text = reset_face_scan_gif()

    assert manager.get_target_identities() is None
    assert manager.get() is None
    assert text == "No mappings"

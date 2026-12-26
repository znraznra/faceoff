"""
Whole-video face identities.

A first-frame scan only sees who is on screen at t=0. Instead, sample frames
across the whole clip, group the detected faces into people by their
recognition embeddings (buffalo_l, already computed by detection), and let the
user map source faces to those people. At swap time every frame's faces are
matched to the people by embedding, so a mapping follows the person and not
their left-to-right position in one frame.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from core.face_processor import calculate_iou, normalized_face_embedding

logger = logging.getLogger("FaceOff")

# Same-person ArcFace similarity across frames is usually 0.45-0.8; different
# people rarely pass 0.3. Clustering is stricter than per-frame matching so two
# people are not merged into one entry.
DEFAULT_CLUSTER_THRESHOLD = 0.42
DEFAULT_MATCH_THRESHOLD = 0.35
# Head turns can push the same person under DEFAULT_MATCH_THRESHOLD for a few
# frames. Keep them if the face barely moved and still looks vaguely like them.
CONTINUITY_IOU = 0.4
CONTINUITY_MIN_SIM = 0.15
CONTINUITY_MAX_FRAMES = 24


@dataclass
class FaceObservation:
    """One detected face in one sampled frame."""

    embedding: np.ndarray
    crop: np.ndarray
    timestamp: float
    quality: float


@dataclass
class TargetIdentity:
    """One person found in the target video."""

    embedding: np.ndarray
    thumbnail: np.ndarray
    first_seen: float
    appearances: int = 1
    best_quality: float = 0.0
    _sum: np.ndarray = field(default=None, repr=False)

    def absorb(self, obs: FaceObservation) -> None:
        self._sum = self._sum + obs.embedding
        norm = float(np.linalg.norm(self._sum))
        if norm > 0:
            self.embedding = self._sum / norm
        self.appearances += 1
        self.first_seen = min(self.first_seen, obs.timestamp)
        if obs.quality > self.best_quality:
            self.best_quality = obs.quality
            self.thumbnail = obs.crop

    def merge(self, other: "TargetIdentity") -> None:
        self._sum = self._sum + other._sum
        norm = float(np.linalg.norm(self._sum))
        if norm > 0:
            self.embedding = self._sum / norm
        self.appearances += other.appearances
        self.first_seen = min(self.first_seen, other.first_seen)
        if other.best_quality > self.best_quality:
            self.best_quality = other.best_quality
            self.thumbnail = other.thumbnail


def face_crop(image_rgb: np.ndarray, face, padding: float = 0.25) -> np.ndarray:
    """Crop a face with proportional padding, clamped to the frame."""
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in face.bbox[:4])
    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding
    left = max(0, int(x1 - pad_x))
    top = max(0, int(y1 - pad_y))
    right = min(w, int(x2 + pad_x))
    bottom = min(h, int(y2 + pad_y))
    if right <= left or bottom <= top:
        return image_rgb[0:1, 0:1].copy()
    return image_rgb[top:bottom, left:right].copy()


def face_quality(face) -> float:
    """Score for picking the clearest thumbnail: confident and large."""
    x1, y1, x2, y2 = (float(v) for v in face.bbox[:4])
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return float(getattr(face, "det_score", 0.5) or 0.5) * np.sqrt(area)


def observations_from_frame(
    image_rgb: np.ndarray, faces: Sequence, timestamp: float
) -> List[FaceObservation]:
    """Turn one frame's detections into observations (faces w/o embedding skipped)."""
    out = []
    for face in faces:
        emb = normalized_face_embedding(face)
        if emb is None:
            continue
        out.append(
            FaceObservation(
                embedding=emb,
                crop=face_crop(image_rgb, face),
                timestamp=timestamp,
                quality=face_quality(face),
            )
        )
    return out


def cluster_identities(
    observations: Sequence[FaceObservation],
    threshold: float = DEFAULT_CLUSTER_THRESHOLD,
    min_appearances: Optional[int] = None,
) -> List[TargetIdentity]:
    """
    Group face observations into people.

    Greedy online clustering against running mean embeddings, then a merge
    pass for clusters whose centroids drifted together. Clusters seen fewer
    than ``min_appearances`` times are dropped as detector noise (defaults to
    2 when there are enough samples, else 1). Result is sorted by how often
    the person appears, most first.
    """
    identities: List[TargetIdentity] = []
    for obs in observations:
        best_idx, best_sim = -1, threshold
        for idx, ident in enumerate(identities):
            sim = float(np.dot(ident.embedding, obs.embedding))
            if sim >= best_sim:
                best_idx, best_sim = idx, sim
        if best_idx >= 0:
            identities[best_idx].absorb(obs)
        else:
            identities.append(
                TargetIdentity(
                    embedding=obs.embedding.copy(),
                    thumbnail=obs.crop,
                    first_seen=obs.timestamp,
                    best_quality=obs.quality,
                    _sum=obs.embedding.astype(np.float64).copy(),
                )
            )

    merged = True
    while merged and len(identities) > 1:
        merged = False
        for i in range(len(identities)):
            for j in range(i + 1, len(identities)):
                sim = float(np.dot(identities[i].embedding, identities[j].embedding))
                if sim >= threshold:
                    identities[i].merge(identities[j])
                    del identities[j]
                    merged = True
                    break
            if merged:
                break

    if min_appearances is None:
        min_appearances = 2 if len(observations) >= 10 else 1
    kept = [i for i in identities if i.appearances >= min_appearances]
    if not kept and identities:
        kept = identities
    kept.sort(key=lambda i: (-i.appearances, i.first_seen))
    logger.info(
        "Face scan: %d observation(s) → %d person(s) (%d dropped as noise)",
        len(observations),
        len(kept),
        len(identities) - len(kept),
    )
    return kept


class IdentityFaceTracker:
    """
    Per-frame face assignment to fixed, pre-scanned identities.

    ``track_faces`` returns a list with one slot per identity: slot ``i`` holds
    the face in this frame that is person ``i`` (or ``None`` when they are not
    on screen), so index-based mappings ``(src_idx, identity_idx)`` keep
    working in the swap code unchanged.

    Matching is by embedding. The only per-frame state is a short motion
    fallback: a person whose embedding dips (head turn, blur) stays assigned
    to the face that overlaps where they just were, for a limited run of
    frames. Use ``spawn()`` for each separate frame stream (GPU worker).
    """

    def __init__(
        self,
        identity_embeddings: Sequence[np.ndarray],
        threshold: float = DEFAULT_MATCH_THRESHOLD,
    ):
        anchors = []
        for emb in identity_embeddings:
            vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            anchors.append(vec / norm if norm > 0 else vec)
        self._anchors = np.stack(anchors) if anchors else np.zeros((0, 512))
        self.threshold = float(threshold)
        self._prev: List = [None] * self.identity_count
        self._coasting: List[int] = [0] * self.identity_count

    @property
    def identity_count(self) -> int:
        return int(self._anchors.shape[0])

    def reset(self) -> None:
        self._prev = [None] * self.identity_count
        self._coasting = [0] * self.identity_count

    def spawn(self) -> "IdentityFaceTracker":
        """Same people, fresh motion state, for another frame stream."""
        return IdentityFaceTracker(self._anchors, threshold=self.threshold)

    def track_faces(self, current_faces) -> List:
        slots: List = [None] * self.identity_count
        if not current_faces or self.identity_count == 0:
            self.reset()
            return slots

        embs, face_idx = [], []
        for idx, face in enumerate(current_faces):
            emb = normalized_face_embedding(face)
            if emb is not None and emb.shape[0] == self._anchors.shape[1]:
                embs.append(emb)
                face_idx.append(idx)
        sims = (
            self._anchors @ np.stack(embs).T
            if embs
            else np.zeros((self.identity_count, 0))
        )  # identities x faces
        # Global greedy: strongest pairs first, each face/person used once.
        order = np.argsort(sims, axis=None)[::-1]
        used_faces: set = set()
        for flat in order:
            ident, col = divmod(int(flat), sims.shape[1])
            if sims[ident, col] < self.threshold:
                break
            if slots[ident] is not None or col in used_faces:
                continue
            slots[ident] = current_faces[face_idx[col]]
            used_faces.add(col)

        matched = {i for i, face in enumerate(slots) if face is not None}
        used = {face_idx[c] for c in used_faces}
        self._coast(current_faces, slots, used, sims, face_idx)
        for ident in range(self.identity_count):
            if ident in matched:
                self._coasting[ident] = 0
            elif slots[ident] is not None:
                self._coasting[ident] += 1
            else:
                self._coasting[ident] = 0
        self._prev = list(slots)
        return slots

    def _coast(self, current_faces, slots, used, sims, face_idx) -> None:
        col_of = {fi: c for c, fi in enumerate(face_idx)}
        for ident, prev in enumerate(self._prev):
            if slots[ident] is not None or prev is None:
                continue
            if self._coasting[ident] >= CONTINUITY_MAX_FRAMES:
                continue
            best, best_iou = -1, CONTINUITY_IOU
            for fi, face in enumerate(current_faces):
                if fi in used:
                    continue
                col = col_of.get(fi)
                if col is not None and sims[ident, col] < CONTINUITY_MIN_SIM:
                    continue
                iou = calculate_iou(prev.bbox, face.bbox)
                if iou >= best_iou:
                    best, best_iou = fi, iou
            if best >= 0:
                slots[ident] = current_faces[best]
                used.add(best)

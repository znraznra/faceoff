"""
Source faces from one or more source images.

Multi-face swap numbers source faces across all source images in upload
order: the main image's faces first (left to right), then each extra image's
faces. The Detect Faces gallery and the swap both use this one numbering, so
"Source Face 3" means the same face in both places.
"""

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from core.face_processor import filter_faces_by_confidence, sort_faces_by_position


def source_image_list(
    source_image, extra_source_images: Optional[Sequence] = None
) -> List[np.ndarray]:
    """Main source image followed by any extra ones, as RGB arrays."""
    images = [np.asarray(source_image)]
    for extra in extra_source_images or []:
        if extra is not None:
            images.append(np.asarray(extra))
    return images


def detect_source_face_groups(
    get_faces: Callable[[np.ndarray], list],
    images: Sequence[np.ndarray],
    face_confidence: float,
) -> List[Tuple[np.ndarray, list]]:
    """Per source image: (image, its faces sorted left to right)."""
    groups = []
    for image in images:
        faces = get_faces(np.ascontiguousarray(image))
        faces = filter_faces_by_confidence(faces, face_confidence)
        groups.append((image, sort_faces_by_position(faces)))
    return groups


def detect_source_faces(
    get_faces: Callable[[np.ndarray], list],
    images: Sequence[np.ndarray],
    face_confidence: float,
    device_id: int = 0,
) -> list:
    """All source faces in multi-face numbering, mouth data prepared per image."""
    from core.face_occlusion import prepare_source_mouth

    all_faces: list = []
    for image, faces in detect_source_face_groups(get_faces, images, face_confidence):
        if faces:
            prepare_source_mouth(np.asarray(image), faces, device_id)
        all_faces.extend(faces)
    return all_faces

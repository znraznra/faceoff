"""Cached face-restoration session for streaming jobs."""

import logging
from typing import List

import cv2
import numpy as np

logger = logging.getLogger("FaceOff")


class RestorationSession:
    """Reuse one restorer for an entire streaming/image job."""

    def __init__(
        self,
        restoration_model: str,
        gpu_id: int,
        restoration_weight: float = 0.5,
    ):
        self.restoration_model = restoration_model
        self.gpu_id = gpu_id
        self.restoration_weight = restoration_weight
        self._restorer = None
        self._fn = None
        self._init_restorer()

    def _init_restorer(self) -> None:
        if self.restoration_model == "CodeFormer":
            from processing.codeformer_restoration import _get_codeformer_restorer

            self._restorer = _get_codeformer_restorer(device_id=self.gpu_id)
            self._fn = lambda bgr, w: self._restorer.restore_faces_in_frame(
                bgr, fidelity_weight=w
            )
        else:
            from processing.face_restoration import FaceRestorer

            self._restorer = FaceRestorer(device_id=self.gpu_id)
            self._fn = lambda bgr, w: self._restorer.restore_faces_in_frame(
                bgr, weight=w
            )

    def _landmarks(self) -> list:
        """5-point landmarks of the faces the restorer just pasted."""
        restorer = self._restorer
        helper = getattr(restorer, "_face_helper", None)  # CodeFormer
        if helper is None:  # GFPGAN: FaceRestorer -> GFPGANer.face_helper
            helper = getattr(getattr(restorer, "_restorer", None), "face_helper", None)
        return list(getattr(helper, "all_landmarks_5", None) or [])

    def restore_rgb_frames(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        from core.face_occlusion import reapply_occlusion

        restored = []
        for frame in frames:
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out_bgr = self._fn(bgr, self.restoration_weight)
            out = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
            # Restorers repaint the whole face, mouth and food included; keep
            # their output only where the swap itself was kept.
            restored.append(
                reapply_occlusion(frame, out, self._landmarks(), self.gpu_id)
            )
        return restored

    def restore_rgb_frame(self, frame: np.ndarray) -> np.ndarray:
        return self.restore_rgb_frames([frame])[0]

    def close(self) -> None:
        if self._restorer is None:
            return
        if self.restoration_model == "CodeFormer":
            return
        try:
            self._restorer.cleanup()
        except Exception as exc:
            logger.debug("Restoration session cleanup: %s", exc)
        self._restorer = None

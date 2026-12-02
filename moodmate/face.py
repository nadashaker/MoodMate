"""Face detection and FER-2013-style face cropping, shared by the live demo and webcam evaluation."""
from __future__ import annotations

import math
import urllib.request

import cv2
import numpy as np

from .config import CACHE_DIR

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = CACHE_DIR / "face_detection_yunet_2023mar.onnx"
LIGHTING = ("none", "equalize", "clahe")
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


class FaceDetector:
    """Returns faces as rows [x, y, w, h, right_eye_x, right_eye_y, left_eye_x, left_eye_y, ...].

    The eye landmarks come from YuNet. They are NaN when the Haar fallback is used.
    """

    def __init__(self) -> None:
        self.yunet = None
        try:
            if not YUNET_PATH.exists():
                urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
            self.yunet = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), 0.7)
        except Exception as e:  # offline or old OpenCV
            print(f"YuNet unavailable ({e}); using Haar cascade")
            self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def __call__(self, frame: np.ndarray) -> list[np.ndarray]:
        if self.yunet is not None:
            h, w = frame.shape[:2]
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(frame)
            return [] if faces is None else [f.astype(np.float64) for f in faces]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        out = []
        for x, y, w, h in self.haar.detectMultiScale(gray, 1.2, 5, minSize=(60, 60)):
            out.append(np.array([x, y, w, h] + [np.nan] * 4, dtype=np.float64))
        return out

    def largest(self, frame: np.ndarray) -> np.ndarray | None:
        faces = self(frame)
        return max(faces, key=lambda f: f[2] * f[3]) if faces else None


# FER-2013 framing, measured by running YuNet on (upscaled) FER-2013 test faces:
# the eyes are 36.7% of the image width apart and sit 39% from the top, centred horizontally.
FER_EYE_DIST = 0.367
FER_EYE_Y = 0.39


def crop_face(gray: np.ndarray, face: np.ndarray, margin: float = -0.05, align: bool = True,
              lighting: str = "none", anchor: str = "eyes") -> np.ndarray:
    """48x48 grey crop framed like FER-2013, optionally rotated so the eyes are level.

    anchor="eyes": size and position come from the eye landmarks (matches FER-2013 framing best).
    anchor="box":  a square of the box's larger side x (1 + margin), centred on the box.
    margin also scales the eye-based crop. Without landmarks (Haar fallback), "box" is used.
    Pixels outside the frame are filled by edge replication, so the face is never squashed.
    """
    x, y, w, h = face[:4]
    has_eyes = not np.isnan(face[4])
    (rx, ry), (lx, ly) = (face[4:6], face[6:8]) if has_eyes else ((0, 0), (0, 0))
    angle = math.degrees(math.atan2(ly - ry, lx - rx)) if align and has_eyes else 0.0
    if anchor == "eyes" and has_eyes:
        side = max(8, int(round(math.hypot(lx - rx, ly - ry) / FER_EYE_DIST * (1 + margin))))
        px, py = (rx + lx) / 2, (ry + ly) / 2  # eye midpoint -> (side/2, FER_EYE_Y*side)
        tx, ty = side / 2, (FER_EYE_Y + margin / 2) * side / (1 + margin)
    else:
        side = max(8, int(round(max(w, h) * (1 + margin))))
        px, py = x + w / 2, y + h / 2
        tx, ty = side / 2, side / 2
    m = cv2.getRotationMatrix2D((px, py), angle, 1.0)
    m[:, 2] += (tx - px, ty - py)
    crop = cv2.warpAffine(gray, m, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    crop = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
    if lighting == "equalize":
        crop = cv2.equalizeHist(crop)
    elif lighting == "clahe":
        crop = _CLAHE.apply(crop)
    return crop

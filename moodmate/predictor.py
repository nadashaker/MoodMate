"""One object that turns a camera frame into emotion probabilities (face detection + crop + ensemble).

Used by the web app. Same models, weights choice and crop settings as moodmate.live.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
import time

import cv2
import numpy as np
import torch

from . import models
from .config import EMOTIONS, RUNS_DIR
from .face import FaceDetector, crop_face
from .infer import predict_probs

WEIGHT_FILES = {"people": "people.pt", "personal": "personal.pt", "general": "best.pt"}


class EmotionPredictor:
    def __init__(self, names=("vgg16", "resnet50", "xception"), weights: str = "auto", tta: bool = True) -> None:
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tta = tta
        self.names = list(names)
        self.ckpts = {n: self._ckpt(n, weights) for n in self.names}
        self.nets = [models.load(n, self.ckpts[n], self.dev) for n in self.names]
        f = RUNS_DIR / "crop_settings.json"
        s = json.loads(f.read_text()) if f.exists() else {}
        self.crop = dict(margin=s.get("margin", -0.05), align=s.get("align", True),
                         lighting=s.get("lighting", "none"), anchor=s.get("anchor", "eyes"))
        self.detector = FaceDetector()
        # All inference runs on ONE long-lived worker thread: GPU libraries (cuDNN) set up per-thread state,
        # and recreating it for every web request costs seconds per frame on Windows.
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._pool.submit(self._warmup).result()

    def _warmup(self) -> None:
        """Run each model once on the worker thread so the first real frame is not slow."""
        x = torch.zeros(1, 48, 48, dtype=torch.uint8, device=self.dev)
        for m in self.nets:
            predict_probs(m, x, tta=self.tta)

    @staticmethod
    def _ckpt(name: str, weights: str):
        order = list(WEIGHT_FILES) if weights == "auto" else [weights]
        for w in order:
            path = RUNS_DIR / name / WEIGHT_FILES[w]
            if path.exists():
                return path
        raise FileNotFoundError(f"No {weights} weights for {name} in {RUNS_DIR / name}")

    def info(self) -> dict:
        return {"emotions": EMOTIONS, "models": self.names,
                "weights": {n: p.name for n, p in self.ckpts.items()}, "device": self.dev}

    def __call__(self, frame_bgr: np.ndarray) -> dict:
        return self._pool.submit(self._predict, frame_bgr).result()

    def _predict(self, frame_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        face = self.detector.largest(frame_bgr)
        if face is None:
            return {"face": False, "ms": round((time.perf_counter() - t0) * 1000, 1)}
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        crop = crop_face(gray, face, **self.crop)
        x = torch.from_numpy(crop).unsqueeze(0).to(self.dev)
        probs = np.mean([predict_probs(m, x, tta=self.tta)[0] for m in self.nets], 0)
        return {
            "face": True,
            "box": [round(float(v), 1) for v in face[:4]],
            "probs": [round(float(p), 4) for p in probs],
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }

"""Live emotion detection from a webcam (or a video file) with one model or an ensemble.

    python -m moodmate.live                                   # VGG16 + ResNet50 + Reg. Xception
    python -m moodmate.live --models all                      # all 4 models (most accurate, ~8 FPS)
    python -m moodmate.live --models resnet50                 # a single model
    python -m moodmate.live --source clip.mp4                 # a video file

Keys:
    q / Esc     quit
    1 ... 7     (hold) record labelled frames of your face for moodmate.webcam_eval:
                1 Angry  2 Disgust  3 Fear  4 Happy  5 Sad  6 Surprise  7 Neutral

Faces are found with OpenCV's YuNet detector, rotated so the eyes are level, cropped to 48x48 grey
like FER-2013 and classified. The crop the model sees is shown in the top-right corner.
Crop settings come from runs/crop_settings.json (written by moodmate.webcam_eval) unless given as flags.
Probabilities are smoothed over time (exponential moving average) so the label does not flicker.
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import torch

from . import models
from .config import DATA_DIR, EMOTIONS, RUNS_DIR
from .face import LIGHTING, FaceDetector, crop_face
from .infer import predict_probs

WEBCAM_DIR = DATA_DIR / "webcam"
CROP_SETTINGS = RUNS_DIR / "crop_settings.json"
COLORS = {  # BGR
    "Angry": (40, 40, 220), "Disgust": (40, 140, 40), "Fear": (160, 60, 160), "Happy": (0, 200, 255),
    "Sad": (200, 120, 40), "Surprise": (0, 140, 255), "Neutral": (180, 180, 180),
}


def draw(frame, face, probs, fps, crop, counts) -> None:
    x, y, w, h = (int(v) for v in face[:4])
    top = int(probs.argmax())
    label = EMOTIONS[top]
    color = COLORS[label]
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, f"{label} {probs[top]*100:.0f}%", (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    for i, (e, p) in enumerate(zip(EMOTIONS, probs)):
        yy = 20 + i * 20
        cv2.rectangle(frame, (10, yy - 12), (10 + int(p * 150), yy + 2), COLORS[e], -1)
        n = f" [{counts[e]}]" if counts.get(e) else ""
        cv2.putText(frame, f"{i+1} {e} {p*100:.0f}%{n}", (170, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    # what the model actually sees, enlarged 3x
    big = cv2.cvtColor(cv2.resize(crop, (144, 144), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    frame[10:154, frame.shape[1] - 154 : frame.shape[1] - 10] = big
    cv2.putText(frame, f"{fps:.0f} FPS", (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main() -> None:
    saved = json.loads(CROP_SETTINGS.read_text()) if CROP_SETTINGS.exists() else {}
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["vgg16", "resnet50", "xception"],
                    help="model names, or 'all' for every trained model in runs/")
    ap.add_argument("--source", default="0", help="camera index or video file path")
    ap.add_argument("--smooth", type=float, default=0.6, help="EMA factor 0..1 (0 = no smoothing)")
    ap.add_argument("--weights", choices=("auto", "people", "personal", "general"), default="auto",
                    help="people = fine-tuned on several people (moodmate.people train), personal = on one person "
                         "(moodmate.personalize), general = FER-2013 only; auto = first that exists in that order")
    ap.add_argument("--no-tta", action="store_true", help="skip the flipped-face pass (faster)")
    ap.add_argument("--anchor", choices=("eyes", "box"), default=saved.get("anchor", "eyes"),
                    help="frame the crop from the eye landmarks (FER-2013 framing) or the face box")
    ap.add_argument("--margin", type=float, default=saved.get("margin", -0.05), help="make the crop this much larger (+) or tighter (-)")
    ap.add_argument("--no-align", action="store_true", default=not saved.get("align", True), help="don't level the eyes")
    ap.add_argument("--lighting", choices=LIGHTING, default=saved.get("lighting", "none"))
    args = ap.parse_args()

    names = args.models
    if names == ["all"]:
        names = [n for n in models.MODELS if (RUNS_DIR / n / "best.pt").exists()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = {"people": "people.pt", "personal": "personal.pt", "general": "best.pt"}

    def ckpt(n):
        order = list(files) if args.weights == "auto" else [args.weights]
        for w in order:
            if (RUNS_DIR / n / files[w]).exists():
                return RUNS_DIR / n / files[w]
        raise SystemExit(f"No {args.weights} weights for {n}")
    nets = [models.load(n, ckpt(n), dev) for n in names]
    print("Checkpoints: " + ", ".join(f"{n}={ckpt(n).name}" for n in names))
    print(f"Models: {', '.join(names)} on {dev} | crop: anchor={args.anchor} margin={args.margin} align={not args.no_align} "
          f"lighting={args.lighting}")

    detector = FaceDetector()
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source {args.source!r}")

    counts = {e: len(list((WEBCAM_DIR / e).glob("*.jpg"))) for e in EMOTIONS}
    ema, fps, t_prev, t_saved = None, 0.0, time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if isinstance(src, int):
            frame = cv2.flip(frame, 1)  # mirror view for webcams
        raw = frame.copy()
        face = detector.largest(frame)
        if face is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            crop = crop_face(gray, face, args.margin, not args.no_align, args.lighting, args.anchor)
            x = torch.from_numpy(crop).unsqueeze(0).to(dev)
            probs = np.mean([predict_probs(m, x, tta=not args.no_tta)[0] for m in nets], 0)
            ema = probs if ema is None else args.smooth * ema + (1 - args.smooth) * probs
            draw(frame, face, ema, fps, crop, counts)
        else:
            ema = None
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(1e-6, now - t_prev)
        t_prev = now
        cv2.imshow("MoodMate - live emotion", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if ord("1") <= key <= ord("7") and face is not None and now - t_saved > 0.25:
            emo = EMOTIONS[key - ord("1")]
            (WEBCAM_DIR / emo).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(WEBCAM_DIR / emo / f"{int(now * 1000)}.jpg"), raw)
            counts[emo] += 1
            print(f"saved {emo} ({counts[emo]})", flush=True)
            t_saved = now
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

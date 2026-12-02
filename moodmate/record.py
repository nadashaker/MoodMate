"""Guided recording of your own labelled faces, used by moodmate.webcam_eval. No keys needed.

    python -m moodmate.record                     # all 7 emotions, 10 s each
    python -m moodmate.record --emotions Angry Disgust Neutral --seconds 15
    python -m moodmate.record --person sara       # someone else (ask first!) -> data/people/sara/

For each emotion it shows the name with a 3-second countdown, then saves a frame every 0.25 s while a
face is visible. Move your head a little while recording. Esc skips to the end.
Frames are saved to data/webcam/<Emotion>/ (added to any earlier recordings).
"""
from __future__ import annotations

import argparse
import time

import cv2

from .config import DATA_DIR, EMOTIONS
from .face import FaceDetector

WEBCAM_DIR = DATA_DIR / "webcam"


def show(frame, lines, color=(255, 255, 255)) -> bool:
    for i, (text, scale) in enumerate(lines):
        cv2.putText(frame, text, (20, 50 + i * 50), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 6)
        cv2.putText(frame, text, (20, 50 + i * 50), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
    cv2.imshow("MoodMate - recording", frame)
    return (cv2.waitKey(1) & 0xFF) == 27


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emotions", nargs="+", default=EMOTIONS, choices=EMOTIONS)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--dir", default="webcam", help="folder under data/ (use e.g. webcam_test for a test session)")
    ap.add_argument("--person", help="record this person into data/people/<person>/ (for moodmate.people)")
    args = ap.parse_args()
    if args.person:
        args.dir = f"people/{args.person.strip().lower()}"

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open the camera")
    det = FaceDetector()
    stop = False
    for emo in args.emotions:
        out = DATA_DIR / args.dir / emo
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while not stop and time.time() - t0 < 3:  # get ready
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            stop = show(frame, [(f"Next: {emo.upper()}", 1.4), (f"starting in {3 - int(time.time() - t0)}", 1.0)])
        saved, t0, t_last = 0, time.time(), 0.0
        while not stop and time.time() - t0 < args.seconds:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # same mirrored view as the live demo
            raw = frame.copy()
            face = det.largest(frame)
            now = time.time()
            if face is not None and now - t_last >= 0.25:
                cv2.imwrite(str(out / f"{int(now * 1000)}.jpg"), raw)
                saved, t_last = saved + 1, now
            if face is not None:
                x, y, w, h = (int(v) for v in face[:4])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            msg = "" if face is not None else "  (no face found!)"
            stop = show(frame, [(f"REC {emo.upper()}  {args.seconds - (now - t0):.0f}s", 1.2),
                                (f"saved {saved}{msg}", 0.8)], (60, 60, 255))
        total = len(list(out.glob("*.jpg")))
        print(f"{emo}: saved {saved} frames this time ({total} in total)", flush=True)
    cap.release()
    cv2.destroyAllWindows()
    nxt = "python -m moodmate.people eval" if args.person else f"python -m moodmate.webcam_eval --dir {args.dir}"
    print(f"Done. Next: {nxt}")


if __name__ == "__main__":
    main()

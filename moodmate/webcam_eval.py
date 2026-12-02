"""Measure the models on YOUR webcam faces and pick the best face-crop settings.

    1. python -m moodmate.record      guided: shows each emotion and records it (or hold 1..7 in moodmate.live;
                                      aim for ~40+ frames each, vary head angle and lighting a little)
    2. python -m moodmate.webcam_eval

It tries every crop setting (margin x eye alignment x lighting fix) on the recorded frames and reports
the accuracy of each model and ensemble per emotion. The best setting for the live ensemble is saved to
runs/crop_settings.json, and live.py uses it from then on.
Writes reports/webcam_<dir>[_personal].md and a matching _crops.png (your crops next to FER-2013 faces of the same emotion).
"""
from __future__ import annotations

import argparse
import itertools
import json

import cv2
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from . import models
from .config import DATA_DIR, EMOTIONS, REPORTS_DIR, RUNS_DIR
from .face import LIGHTING, FaceDetector, crop_face
from .infer import predict_probs

WEBCAM_DIR = DATA_DIR / "webcam"
MARGINS = (-0.1, -0.05, 0.0, 0.1, 0.2)
ANCHORS = ("eyes", "box")
LABEL = {"vgg16": "VGG16", "resnet50": "ResNet50", "xception": "Reg. Xception", "convnext_tiny": "ConvNeXt-T"}


def load_frames(folder=WEBCAM_DIR):
    det = FaceDetector()
    grays, faces, labels = [], [], []
    for k, emo in enumerate(EMOTIONS):
        for f in sorted((folder / emo).glob("*.jpg")):
            img = cv2.imread(str(f))
            face = det.largest(img)
            if face is None:
                continue
            grays.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            faces.append(face)
            labels.append(k)
    return grays, faces, np.array(labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-models", nargs="+", default=["vgg16", "resnet50", "xception"],
                    help="ensemble whose accuracy decides the saved crop setting")
    ap.add_argument("--dir", default="webcam", help="folder under data/ with the recorded faces")
    ap.add_argument("--personal", action="store_true",
                    help="use the personalised models (runs/<model>/personal.pt); crop settings are not changed")
    args = ap.parse_args()
    folder = DATA_DIR / args.dir

    grays, faces, y = load_frames(folder)
    if len(y) == 0:
        raise SystemExit(f"No recorded faces in {folder}. Record with: python -m moodmate.live (hold keys 1..7)")
    present = sorted(set(y.tolist()))
    print(f"{len(y)} faces: " + ", ".join(f"{EMOTIONS[k]} {int((y == k).sum())}" for k in present))

    ckpt = "personal.pt" if args.personal else "best.pt"
    names = [n for n in models.MODELS if (RUNS_DIR / n / ckpt).exists()]
    nets = {n: models.load(n, RUNS_DIR / n / ckpt, "cuda") for n in names}
    args.live_models = [n for n in args.live_models if n in nets]
    ensembles = {"live: " + " + ".join(LABEL[n] for n in args.live_models): args.live_models,
                 "all models": names}

    rows, probs_by_variant = [], {}
    for anchor, margin, align, light in itertools.product(ANCHORS, MARGINS, (True, False), LIGHTING):
        crops = np.stack([crop_face(g, f, margin, align, light, anchor) for g, f in zip(grays, faces)])
        x = torch.from_numpy(crops).cuda()
        P = {n: predict_probs(m, x) for n, m in nets.items()}
        for en, members in ensembles.items():
            P[en] = np.mean([P[n] for n in members], 0)
        key = (anchor, margin, align, light)
        probs_by_variant[key] = (P, crops)
        # balanced accuracy = mean per-emotion recall, so emotions with more frames don't dominate
        acc = {n: float(np.mean([(p.argmax(1)[y == k] == k).mean() for k in present])) for n, p in P.items()}
        rows.append((key, acc))

    live_key = next(iter(ensembles))
    rows.sort(key=lambda r: -r[1][live_key])
    best_key = rows[0][0]

    settings = {"anchor": best_key[0], "margin": best_key[1], "align": best_key[2], "lighting": best_key[3]}
    if not args.personal:  # personalised models were trained with the saved crop; keep it
        (RUNS_DIR / "crop_settings.json").write_text(json.dumps(settings, indent=2))

    cols = names + list(ensembles)
    L = [f"# MoodMate on your webcam ({'personalised' if args.personal else 'general'} models, data/{args.dir})", "",
         f"{len(y)} recorded faces: " + ", ".join(f"{EMOTIONS[k]} {int((y == k).sum())}" for k in present) + ".",
         "Scores are *balanced accuracy* (average of the per-emotion hit rates).", "",
         "## Crop settings (best 15 of " + str(len(rows)) + ")", "",
         "| Anchor | Margin | Align eyes | Lighting | " + " | ".join(LABEL.get(c, c) for c in cols) + " |",
         "|---|---|---|---|" + "---|" * len(cols)]
    for (an, m, a, li), acc in rows[:15]:
        L.append(f"| {an} | {m} | {'yes' if a else 'no'} | {li} | " + " | ".join(f"{acc[c]*100:.1f}%" for c in cols) + " |")

    report_key, which = best_key, "best setting"
    saved_file = RUNS_DIR / "crop_settings.json"
    if args.personal and saved_file.exists():
        # personal models were trained with the saved crop: report that one, not a setting picked on this test data
        s = json.loads(saved_file.read_text())
        report_key, which = (s["anchor"], s["margin"], s["align"], s["lighting"]), "trained crop setting"
    P_best, crops_best = probs_by_variant[report_key]
    acc_r = dict(rows)[report_key]
    L += ["", f"Best setting: {settings}" + ("" if args.personal else " (saved to runs/crop_settings.json)"),
          f"Reported below: {which} {report_key}, live ensemble balanced accuracy {acc_r[live_key]*100:.1f}%", "",
          f"## Per emotion with the {which} (hit rate)", "",
          "| Model | " + " | ".join(EMOTIONS[k] for k in present) + " |", "|---" * (len(present) + 1) + "|"]
    for c in cols:
        pred = P_best[c].argmax(1)
        L.append(f"| {LABEL.get(c, c)} | " + " | ".join(f"{(pred[y == k] == k).mean()*100:.0f}%" for k in present) + " |")

    pred = P_best[live_key].argmax(1)
    cm = confusion_matrix(y, pred, labels=range(len(EMOTIONS)))
    L += ["", f"## What each emotion was mistaken for ({live_key}, {which})", "",
          "Rows = what you acted, columns = what the model said.", "",
          "| acted \\ predicted | " + " | ".join(e[:4] for e in EMOTIONS) + " |", "|---" * (len(EMOTIONS) + 1) + "|"]
    for k in present:
        L.append(f"| {EMOTIONS[k]} | " + " | ".join(str(v) if v else "·" for v in cm[k]) + " |")
    stem = f"webcam_{args.dir}" + ("_personal" if args.personal else "")
    L += ["", f"![crops]({stem}_crops.png)", ""]
    (REPORTS_DIR / f"{stem}.md").write_text("\n".join(L), encoding="utf-8")
    save_crop_sheet(crops_best, y, present, path=REPORTS_DIR / f"{stem}_crops.png")
    print((REPORTS_DIR / f"{stem}.md").read_text(encoding="utf-8"))


def save_crop_sheet(crops, y, present, n=8, path=None) -> None:
    """One row per emotion: your crops (left) | FER-2013 training faces of the same emotion (right)."""
    from .data import load_fer2013

    fx, fy = load_fer2013()["train"]
    rng = np.random.default_rng(0)
    gap = np.full((48, 12), 255, np.uint8)
    rows = []
    for k in present:
        mine = crops[y == k]
        mine = mine[rng.choice(len(mine), min(n, len(mine)), replace=False)]
        mine = list(mine) + [np.zeros((48, 48), np.uint8)] * (n - len(mine))
        fer = fx[rng.choice(np.flatnonzero(fy == k), n, replace=False)]
        row = np.hstack(mine + [gap] + list(fer))
        label = np.full((48, 90), 255, np.uint8)
        cv2.putText(label, EMOTIONS[k], (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)
        rows.append(np.hstack([label, row]))
    sheet = cv2.resize(np.vstack(rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path or REPORTS_DIR / "webcam_crops.png"), sheet)


if __name__ == "__main__":
    main()

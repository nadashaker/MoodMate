"""Adapt the trained models to one person's face, camera and room, using faces recorded with moodmate.record.

    python -m moodmate.personalize                       # VGG16 + ResNet50 + Reg. Xception (the live default)
    python -m moodmate.personalize --models vgg16 convnext_tiny

Each model is briefly fine-tuned on your recorded faces mixed 50/50 with FER-2013 training faces,
so it learns your expressions without forgetting everyone else's.
It saves runs/<model>/personal.pt, which live.py and webcam_eval.py use with --personal.
It also re-checks FER-2013 private-test accuracy to show how much general accuracy changed.

Fair testing: record a NEW session on another day or in other light
(python -m moodmate.record --dir webcam_test), then run
python -m moodmate.webcam_eval --dir webcam_test --personal.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from . import models
from .config import DATA_DIR, RUNS_DIR
from .data import load_fer2013
from .face import crop_face
from .infer import predict_probs
from .people import finetune
from .webcam_eval import load_frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["vgg16", "resnet50", "xception"])
    ap.add_argument("--dir", default="webcam", help="folder under data/ with the recorded faces")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    settings_file = RUNS_DIR / "crop_settings.json"
    s = json.loads(settings_file.read_text()) if settings_file.exists() else {}
    crop = dict(margin=s.get("margin", -0.05), align=s.get("align", True),
                lighting=s.get("lighting", "none"), anchor=s.get("anchor", "eyes"))
    grays, faces, y = load_frames(DATA_DIR / args.dir)
    if len(y) == 0:
        raise SystemExit("No recorded faces. Record first: python -m moodmate.record")
    X = torch.from_numpy(np.stack([crop_face(g, f, **crop) for g, f in zip(grays, faces)])).cuda()
    Y = torch.from_numpy(y).cuda()
    print(f"{len(y)} of your faces, crop {crop}")

    fer = load_fer2013()
    FX, FY = (torch.from_numpy(a).cuda() for a in fer["train"])
    tx, ty = fer["privateTest"]
    tx = torch.from_numpy(tx).cuda()

    fer_train = (FX, FY)
    for name in args.models:
        before = float((predict_probs(models.load(name, RUNS_DIR / name / "best.pt"), tx).argmax(1) == ty).mean())
        m = finetune(name, X, Y, fer_train, args.steps, args.lr)
        after = float((predict_probs(m, tx).argmax(1) == ty).mean())
        torch.save({"model": m.state_dict(), "crop": crop, "faces": len(y)}, RUNS_DIR / name / "personal.pt")
        print(f"{name}: saved personal.pt | FER-2013 test accuracy {before*100:.2f}% -> {after*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()

"""Fine-tune on webcam faces of several people, and test how well that works for a NEW person.

Record each person (with their permission) into their own folder:
    python -m moodmate.record --person sara

Then:
    python -m moodmate.people eval     # leave-one-person-out: train on everyone else, test on each person
    python -m moodmate.people train    # fine-tune on everyone -> runs/<model>/people.pt (used by live.py)

Faces are cropped with runs/crop_settings.json. Fine-tuning mixes the webcam faces 50/50 with FER-2013
training faces, so the models keep what they learned there.
The leave-one-person-out score is the honest estimate of accuracy for someone MoodMate has never seen.
Writes reports/people.md.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from . import models
from .config import DATA_DIR, EMOTIONS, REPORTS_DIR, RUNS_DIR
from .data import augment, load_fer2013
from .face import crop_face
from .infer import predict_probs

PEOPLE_DIR = DATA_DIR / "people"
LABEL = {"vgg16": "VGG16", "resnet50": "ResNet50", "xception": "Reg. Xception", "convnext_tiny": "ConvNeXt-T"}


def crop_settings() -> dict:
    f = RUNS_DIR / "crop_settings.json"
    s = json.loads(f.read_text()) if f.exists() else {}
    return dict(margin=s.get("margin", -0.05), align=s.get("align", True),
                lighting=s.get("lighting", "none"), anchor=s.get("anchor", "eyes"))


def load_people(crop: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{person: (48x48 crops uint8 [N,48,48], labels [N])} for every folder in data/people/."""
    from .webcam_eval import load_frames

    out = {}
    for d in sorted(p for p in PEOPLE_DIR.glob("*") if p.is_dir()):
        grays, faces, y = load_frames(d)
        if len(y):
            out[d.name] = (np.stack([crop_face(g, f, **crop) for g, f in zip(grays, faces)]), y)
    return out


def finetune(name: str, X: torch.Tensor, Y: torch.Tensor, fer, steps: int, lr: float, seed: int = 0):
    """Fine-tune the FER-2013 model on webcam faces X/Y mixed 50/50 with FER-2013 training faces."""
    FX, FY = fer
    torch.manual_seed(seed)
    m = models.load(name, RUNS_DIR / name / "best.pt")
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
    for _ in range(steps):
        a = torch.randint(len(X), (32,), device="cuda")
        b = torch.randint(len(FX), (32,), device="cuda")
        xb, yb = augment(torch.cat([X[a], FX[b]])), torch.cat([Y[a], FY[b]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(xb).float(), yb, label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return m.eval()


def balanced(p: np.ndarray, y: np.ndarray) -> tuple[float, list[float]]:
    r = [float((p.argmax(1)[y == k] == k).mean()) if (y == k).any() else float("nan") for k in range(len(EMOTIONS))]
    return float(np.nanmean(r)), r


def to_gpu(arrs):
    return [torch.from_numpy(a).cuda() for a in arrs]


def cmd_eval(people, names, fer, args) -> None:
    if len(people) < 2:
        raise SystemExit("Leave-one-person-out needs at least 2 people in data/people/.")
    rows = []  # (person, variant, model, balanced, recalls)
    for test in people:
        Xt = torch.from_numpy(people[test][0]).cuda()
        yt = people[test][1]
        train = [p for p in people if p != test]
        X, Y = to_gpu([np.concatenate([people[p][i] for p in train]) for i in (0, 1)])
        P = {}
        for name in names:
            P[("general", name)] = predict_probs(models.load(name, RUNS_DIR / name / "best.pt"), Xt)
            P[("fine-tuned", name)] = predict_probs(finetune(name, X, Y, fer, args.steps, args.lr), Xt)
        for variant in ("general", "fine-tuned"):
            P[(variant, "ensemble")] = np.mean([P[(variant, n)] for n in names], 0)
        for (variant, name), p in P.items():
            rows.append((test, variant, name, *balanced(p, yt)))
        print(f"{test}: general {balanced(P[('general', 'ensemble')], yt)[0]*100:.1f}% -> "
              f"fine-tuned on the other {len(train)} {balanced(P[('fine-tuned', 'ensemble')], yt)[0]*100:.1f}%",
              flush=True)

    ens = " + ".join(LABEL[n] for n in names)
    L = ["# MoodMate on new people (leave-one-person-out)", "",
         f"{len(people)} people: " + ", ".join(f"{p} ({len(people[p][1])} faces)" for p in people) + ".",
         "Each person is tested with models fine-tuned on everyone *else*, so the score shows how MoodMate "
         "does for someone it has never seen. Scores are balanced accuracy (average of per-emotion hit rates).", "",
         f"## Per person (ensemble: {ens})", "", "| Person | General models | Fine-tuned on the others |", "|---|---|---|"]
    get = {(r[0], r[1], r[2]): r for r in rows}
    for p in people:
        L.append(f"| {p} | {get[(p, 'general', 'ensemble')][3]*100:.1f}% | {get[(p, 'fine-tuned', 'ensemble')][3]*100:.1f}% |")
    L += ["", "## Average over people", "", "| Model | General | Fine-tuned | " + " | ".join(EMOTIONS) + " (fine-tuned) |",
          "|---|---|---|" + "---|" * len(EMOTIONS)]
    for name in names + ["ensemble"]:
        g = np.mean([get[(p, "general", name)][3] for p in people])
        ft = np.mean([get[(p, "fine-tuned", name)][3] for p in people])
        rec = np.nanmean([get[(p, "fine-tuned", name)][4] for p in people], 0)
        L.append(f"| {LABEL.get(name, name)} | {g*100:.1f}% | **{ft*100:.1f}%** | " + " | ".join(f"{v*100:.0f}%" for v in rec) + " |")
    (REPORTS_DIR / "people.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L))


def cmd_train(people, names, fer, args) -> None:
    X, Y = to_gpu([np.concatenate([people[p][i] for p in people]) for i in (0, 1)])
    tx, ty = load_fer2013()["privateTest"]
    tx = torch.from_numpy(tx).cuda()
    for name in names:
        before = float((predict_probs(models.load(name, RUNS_DIR / name / "best.pt"), tx).argmax(1) == ty).mean())
        m = finetune(name, X, Y, fer, args.steps, args.lr)
        after = float((predict_probs(m, tx).argmax(1) == ty).mean())
        torch.save({"model": m.state_dict(), "crop": crop_settings(), "people": sorted(people)},
                   RUNS_DIR / name / "people.pt")
        print(f"{name}: saved people.pt ({len(people)} people, {len(Y)} faces) | "
              f"FER-2013 test accuracy {before*100:.2f}% -> {after*100:.2f}%", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("eval", "train"))
    ap.add_argument("--models", nargs="+", default=["vgg16", "resnet50", "xception"])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    crop = crop_settings()
    people = load_people(crop)
    if not people:
        raise SystemExit(f"No one recorded yet. Record with: python -m moodmate.record --person NAME")
    print(f"crop {crop}\n" + ", ".join(f"{p}: {len(people[p][1])} faces" for p in people))
    fer = to_gpu(load_fer2013()["train"])
    (cmd_eval if args.command == "eval" else cmd_train)(people, args.models, fer, args)


if __name__ == "__main__":
    main()

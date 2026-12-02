"""Fine-tune one backbone on FER-2013.

    python -m moodmate.train --model resnet50 [--epochs 30]

- train split: training; publicTest: model selection (best epoch, leak-free images only); privateTest: final test only.
- Saves runs/<model>/best.pt, history.csv and preds.npz (test-set probabilities, used by
  moodmate.analyze for single-model and ensemble results).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import models
from .config import RUNS_DIR
from .data import augment, leak_free_masks, load_fer2013
from .infer import predict_probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(models.MODELS))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop each epoch early")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"
    torch.backends.cudnn.benchmark = False  # autotuning was very slow on Windows

    out_dir = RUNS_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_fer2013()
    xtr = torch.from_numpy(data["train"][0]).to(dev)
    ytr = torch.from_numpy(data["train"][1]).to(dev)
    xval = torch.from_numpy(data["publicTest"][0]).to(dev)
    yval = data["publicTest"][1]
    val_clean = leak_free_masks()["publicTest"]  # pick the best epoch on images that are not copies of train
    xtest = torch.from_numpy(data["privateTest"][0]).to(dev)
    ytest = data["privateTest"][1]

    model = models.create(args.model).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = len(xtr) // args.batch
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total = steps_per_epoch * args.epochs
    warmup = steps_per_epoch  # 1 epoch linear warm-up, then cosine decay

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    best_acc, history = -1.0, []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), device=dev)
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for i in range(steps_per_epoch):
            idx = perm[i * args.batch : (i + 1) * args.batch]
            x = augment(xtr[idx]).contiguous(memory_format=torch.channels_last)
            y = ytr[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)

        model.eval()
        val_acc = float((predict_probs(model, xval, tta=False).argmax(1) == yval)[val_clean].mean())
        row = dict(
            epoch=epoch,
            train_loss=round(loss_sum / seen, 4),
            train_acc=round(correct / seen, 4),
            val_acc=round(val_acc, 4),
            lr=round(opt.param_groups[0]["lr"], 7),
            sec=round(time.time() - t0, 1),
        )
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args)}, out_dir / "best.pt")

    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    # Final predictions from the best checkpoint (with and without flip TTA)
    model = models.load(args.model, out_dir / "best.pt", dev)
    preds = {}
    for split, x in (("publicTest", xval), ("privateTest", xtest)):
        preds[f"{split}_probs"] = predict_probs(model, x, tta=False)
        preds[f"{split}_probs_tta"] = predict_probs(model, x, tta=True)
    np.savez(out_dir / "preds.npz", publicTest_y=yval, privateTest_y=ytest, **preds)

    test_acc = float((preds["privateTest_probs"].argmax(1) == ytest).mean())
    test_acc_tta = float((preds["privateTest_probs_tta"].argmax(1) == ytest).mean())
    summary = dict(
        model=args.model,
        best_epoch=int(np.argmax([h["val_acc"] for h in history]) + 1),
        val_acc=best_acc,
        test_acc=test_acc,
        test_acc_tta=test_acc_tta,
        params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        train_minutes=round((time.time() - t_start) / 60, 1),
        args=vars(args),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

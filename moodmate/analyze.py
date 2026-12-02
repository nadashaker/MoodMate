"""Compare single models and every ensemble of them, using the saved test predictions.

    python -m moodmate.analyze [--latency]

Model selection / ensemble weights use publicTest only; every number reported as
"test" is on privateTest, which no choice was tuned on.
FER-2013 has (near-)duplicate images across its splits. Test and validation numbers use only the
leak-free images (data.leak_free_masks); the full-set accuracy is shown once for reference.
Writes reports/results.md, reports/results.json and figures in reports/.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from .config import EMOTIONS, REPORTS_DIR, RUNS_DIR
from .data import leak_free_masks

ORDER = ["vgg16", "resnet50", "xception", "convnext_tiny"]
LABEL = {"vgg16": "VGG16", "resnet50": "ResNet50", "xception": "Reg. Xception", "convnext_tiny": "ConvNeXt-T"}


def load_preds() -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for name in ORDER:
        f = RUNS_DIR / name / "preds.npz"
        if f.exists():
            out[name] = dict(np.load(f))
    return out


def weight_grid(k: int, step: float = 0.05):
    n = int(round(1 / step))
    for combo in itertools.product(range(n + 1), repeat=k - 1):
        if sum(combo) <= n:
            yield np.array([*combo, n - sum(combo)], dtype=float) / n


def ens_name(names) -> str:
    return " + ".join(LABEL[n] for n in names)


def measure_latency(names) -> dict[str, dict[str, float]]:
    import torch

    from . import models
    from .data import to_model_input

    res = {}
    face = torch.randint(0, 255, (1, 48, 48), dtype=torch.uint8)
    for name in names:
        r = {}
        for dev in ("cuda", "cpu"):
            m = models.load(name, RUNS_DIR / name / "best.pt", dev)
            x = to_model_input(face.to(dev))
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                for _ in range(10):
                    m(x)
                if dev == "cuda":
                    torch.cuda.synchronize()
                n = 50 if dev == "cuda" else 15
                t = time.perf_counter()
                for _ in range(n):
                    m(x)
                if dev == "cuda":
                    torch.cuda.synchronize()
            r[f"{dev}_ms"] = round((time.perf_counter() - t) / n * 1000, 2)
            del m
        res[name] = r
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency", action="store_true", help="also time each model (1 face, GPU + CPU)")
    args = ap.parse_args()

    P = load_preds()
    names = list(P)
    assert names, "no runs/*/preds.npz found — train models first"
    masks = leak_free_masks()
    mv, mt = masks["publicTest"], masks["privateTest"]
    yt_full = P[names[0]]["privateTest_y"]
    yv = P[names[0]]["publicTest_y"][mv]
    yt = yt_full[mt]
    pv = {n: P[n]["publicTest_probs_tta"][mv] for n in names}
    pt = {n: P[n]["privateTest_probs_tta"][mt] for n in names}
    summaries = {n: json.loads((RUNS_DIR / n / "summary.json").read_text()) for n in names}

    results: dict = {"single": {}, "pairs": {}, "ensembles": [],
                     "leak_free": {"publicTest": int(mv.sum()), "privateTest": int(mt.sum()), "of": int(len(mt))}}

    # ---------- single models ----------
    for n in names:
        pred = pt[n].argmax(1)
        cm = confusion_matrix(yt, pred, labels=range(len(EMOTIONS)))
        recall = cm.diagonal() / cm.sum(1)
        results["single"][n] = dict(
            val_acc=float((pv[n].argmax(1) == yv).mean()),
            test_acc_no_tta=float((P[n]["privateTest_probs"][mt].argmax(1) == yt).mean()),
            test_acc_full_leaky=float((P[n]["privateTest_probs_tta"].argmax(1) == yt_full).mean()),
            test_acc=float((pred == yt).mean()),
            macro_f1=float(f1_score(yt, pred, average="macro")),
            recall={e: float(r) for e, r in zip(EMOTIONS, recall)},
            params_m=summaries[n]["params_m"],
            best_epoch=summaries[n]["best_epoch"],
            train_minutes=summaries[n]["train_minutes"],
        )

    # ---------- pairwise diversity ----------
    for a, b in itertools.combinations(names, 2):
        ca, cb = pt[a].argmax(1) == yt, pt[b].argmax(1) == yt
        n11, n00 = np.sum(ca & cb), np.sum(~ca & ~cb)
        n10, n01 = np.sum(ca & ~cb), np.sum(~ca & cb)
        q = (n11 * n00 - n01 * n10) / max(1, (n11 * n00 + n01 * n10))
        results["pairs"][f"{a}|{b}"] = dict(
            agreement=float((pt[a].argmax(1) == pt[b].argmax(1)).mean()),
            kappa=float(cohen_kappa_score(pt[a].argmax(1), pt[b].argmax(1))),
            q_statistic=float(q),
            double_fault=float(n00 / len(yt)),
            only_a_right=float(n10 / len(yt)),
            only_b_right=float(n01 / len(yt)),
            oracle=float((ca | cb).mean()),
        )

    # ---------- ensembles (soft voting) ----------
    for k in range(2, len(names) + 1):
        for combo in itertools.combinations(names, k):
            avg_t = np.mean([pt[n] for n in combo], 0)
            best_w, best_v = None, -1
            for w in weight_grid(k):
                v = (sum(wi * pv[n] for wi, n in zip(w, combo)).argmax(1) == yv).mean()
                if v > best_v:
                    best_v, best_w = v, w
            w_t = sum(wi * pt[n] for wi, n in zip(best_w, combo))
            best_single = max(results["single"][n]["test_acc"] for n in combo)
            results["ensembles"].append(
                dict(
                    models=list(combo),
                    test_acc_equal=float((avg_t.argmax(1) == yt).mean()),
                    macro_f1_equal=float(f1_score(yt, avg_t.argmax(1), average="macro")),
                    weights=[round(float(x), 2) for x in best_w],
                    test_acc_weighted=float((w_t.argmax(1) == yt).mean()),
                    gain_over_best_single=float((avg_t.argmax(1) == yt).mean() - best_single),
                )
            )

    if args.latency:
        results["latency"] = measure_latency(names)

    (REPORTS_DIR / "results.json").write_text(json.dumps(results, indent=2))
    plot_confusions(names, pt, yt)
    plot_curves(names)
    write_markdown(results, names)
    print((REPORTS_DIR / "results.md").read_text(encoding="utf-8"))


def plot_confusions(names, pt, yt) -> None:
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.4))
    axes = np.atleast_1d(axes)
    short = [e[:3] for e in EMOTIONS]
    for ax, n in zip(axes, names):
        cm = confusion_matrix(yt, pt[n].argmax(1), labels=range(len(EMOTIONS)), normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(EMOTIONS)):
            for j in range(len(EMOTIONS)):
                ax.text(j, i, f"{cm[i, j]*100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(EMOTIONS)), short, fontsize=8)
        ax.set_yticks(range(len(EMOTIONS)), short, fontsize=8)
        ax.set_title(LABEL[n], fontsize=10)
        ax.set_xlabel("predicted")
    axes[0].set_ylabel("true")
    fig.suptitle("Confusion matrices on FER-2013 private test (row-normalised %)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrices.png", dpi=130)
    plt.close(fig)


def plot_curves(names) -> None:
    import csv

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n in names:
        rows = list(csv.DictReader(open(RUNS_DIR / n / "history.csv")))
        ep = [int(r["epoch"]) for r in rows]
        ax[0].plot(ep, [float(r["train_acc"]) for r in rows], label=LABEL[n])
        ax[1].plot(ep, [float(r["val_acc"]) for r in rows], label=LABEL[n])
    ax[0].set_title("train accuracy (augmented)")
    ax[1].set_title("validation accuracy (publicTest)")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curves.png", dpi=130)
    plt.close(fig)


def pct(x: float) -> str:
    return f"{x*100:.2f}%"


def write_markdown(r: dict, names) -> None:
    lf = r["leak_free"]
    L = ["# MoodMate model comparison (FER-2013)", "",
         f"Test = FER-2013 **private test** without the images that are (near-)copies of training or "
         f"public-test images ({lf['privateTest']:,} of {lf['of']:,} faces kept; validation keeps {lf['publicTest']:,}). "
         "The 'full set' column shows how much the copies inflated the score. "
         "Best epoch and ensemble weights were picked on the public test set. "
         "Test accuracy uses horizontal-flip test-time augmentation unless noted.", "",
         "## Single models", "",
         "| Model | Params (M) | Test acc | Test acc (no flip) | Full set incl. copies | Macro-F1 | Best epoch | Train time |",
         "|---|---|---|---|---|---|---|---|"]
    for n in names:
        s = r["single"][n]
        L.append(f"| {LABEL[n]} | {s['params_m']} | **{pct(s['test_acc'])}** | {pct(s['test_acc_no_tta'])} | {pct(s['test_acc_full_leaky'])} | "
                 f"{s['macro_f1']:.3f} | {s['best_epoch']} | {s['train_minutes']} min |")
    L += ["", "### Recall per emotion (test)", "",
          "| Model | " + " | ".join(EMOTIONS) + " |", "|---" * (len(EMOTIONS) + 1) + "|"]
    for n in names:
        L.append(f"| {LABEL[n]} | " + " | ".join(f"{r['single'][n]['recall'][e]*100:.0f}%" for e in EMOTIONS) + " |")

    L += ["", "## Do the models complement each other?", "",
          "Lower agreement / kappa / Q and a lower double-fault rate mean more *different* mistakes, "
          "which is what an ensemble needs. Oracle = a face counts as right if either model is right "
          "(upper bound for combining the pair).", "",
          "| Pair | Agreement | Kappa | Q-stat | Both wrong | Only 1st right | Only 2nd right | Oracle |",
          "|---|---|---|---|---|---|---|---|"]
    for key, p in r["pairs"].items():
        a, b = key.split("|")
        L.append(f"| {LABEL[a]} vs {LABEL[b]} | {pct(p['agreement'])} | {p['kappa']:.3f} | {p['q_statistic']:.3f} | "
                 f"{pct(p['double_fault'])} | {pct(p['only_a_right'])} | {pct(p['only_b_right'])} | {pct(p['oracle'])} |")

    L += ["", "## Ensembles (soft voting: average of probabilities)", "",
          "| Ensemble | Test acc (equal weights) | Gain vs its best member | Macro-F1 | Tuned weights | Test acc (tuned) |",
          "|---|---|---|---|---|---|"]
    for e in sorted(r["ensembles"], key=lambda e: -e["test_acc_equal"]):
        L.append(f"| {ens_name(e['models'])} | **{pct(e['test_acc_equal'])}** | {e['gain_over_best_single']*100:+.2f} pts | "
                 f"{e['macro_f1_equal']:.3f} | {e['weights']} | {pct(e['test_acc_weighted'])} |")

    if "latency" in r:
        L += ["", "## Speed (one face, batch size 1)", "", "| Model | GPU (RTX 4050) | CPU |", "|---|---|---|"]
        for n in names:
            lt = r["latency"][n]
            L.append(f"| {LABEL[n]} | {lt['cuda_ms']} ms | {lt['cpu_ms']} ms |")

    L += ["", "![confusion](confusion_matrices.png)", "", "![curves](training_curves.png)", ""]
    (REPORTS_DIR / "results.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

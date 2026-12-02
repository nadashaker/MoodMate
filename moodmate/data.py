"""FER-2013 loading and GPU-side augmentation.

The whole dataset (~35k 48x48 grey images) fits in a few hundred MB, so it is decoded
once into a .npz cache and moved to the GPU. Augmentation runs batched on the GPU,
which avoids slow multi-process DataLoaders on Windows.
"""
from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .config import FER_DIR, FER_SIZE, INPUT_SIZE, MEAN, STD

SPLITS = ("train", "publicTest", "privateTest")


def _decode_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(FER_DIR / f"{name}.parquet")
    imgs = np.stack(
        [np.array(Image.open(io.BytesIO(r["bytes"])).convert("L")) for r in df["image"]]
    ).astype(np.uint8)
    labels = df["label"].to_numpy().astype(np.int64)
    assert imgs.shape[1:] == (FER_SIZE, FER_SIZE), imgs.shape
    return imgs, labels


def load_fer2013() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {split: (images uint8 [N,48,48], labels int64 [N])}, cached as .npz."""
    cache = FER_DIR / "fer2013_cache.npz"
    if not cache.exists():
        arrays = {}
        for s in SPLITS:
            x, y = _decode_split(s)
            arrays[f"{s}_x"], arrays[f"{s}_y"] = x, y
        np.savez_compressed(cache, **arrays)
    z = np.load(cache)
    return {s: (z[f"{s}_x"], z[f"{s}_y"]) for s in SPLITS}


def leak_free_masks(threshold: float = 0.95) -> dict[str, np.ndarray]:
    """Boolean masks over publicTest / privateTest: True = the image is NOT a (near-)copy of an earlier split.

    FER-2013 contains duplicates across its official splits (~8% of each test set is an exact copy of a
    training image, more with re-saved/brightened copies). An image counts as a copy when the correlation
    of its 12x12 mean-centred thumbnail with any training image (or, for privateTest, any publicTest image)
    exceeds `threshold`. 0.95 was chosen by inspecting pairs: above it they are the same photo.
    """
    cache = FER_DIR / f"leak_free_{threshold}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    data = load_fer2013()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def feat(x):
        t = F.avg_pool2d(torch.from_numpy(x).float().to(dev).unsqueeze(1), 4).flatten(1)
        return F.normalize(t - t.mean(1, keepdim=True), dim=1)

    def max_corr(q, ref):
        return torch.cat([(q[i : i + 512] @ ref.T).max(1).values for i in range(0, len(q), 512)]).cpu().numpy()

    tr, pv, pt = (feat(data[s][0]) for s in SPLITS)
    masks = {
        "publicTest": max_corr(pv, tr) <= threshold,
        "privateTest": np.maximum(max_corr(pt, tr), max_corr(pt, pv)) <= threshold,
    }
    np.savez(cache, **masks)
    return masks


_MEAN = torch.tensor(MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(STD).view(1, 3, 1, 1)


def to_model_input(gray_u8: torch.Tensor, size: int = INPUT_SIZE) -> torch.Tensor:
    """uint8 [B,H,W] (or [B,1,H,W]) grey faces -> normalised float [B,3,size,size]."""
    x = gray_u8.float().div_(255.0)
    if x.dim() == 3:
        x = x.unsqueeze(1)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    x = x.expand(-1, 3, -1, -1)
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


def augment(gray_u8: torch.Tensor, size: int = INPUT_SIZE) -> torch.Tensor:
    """Batched random augmentation on GPU, returns normalised [B,3,size,size].

    Random affine (rotation +-15 deg, scale 0.85-1.15, shift +-10%, horizontal flip),
    brightness/contrast jitter and random erasing.
    """
    b, dev = gray_u8.shape[0], gray_u8.device
    x = gray_u8.float().div_(255.0).unsqueeze(1)

    ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(15)
    scale = 1.0 / (0.85 + torch.rand(b, device=dev) * 0.30)
    flip = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    tx = (torch.rand(b, device=dev) * 2 - 1) * 0.10
    ty = (torch.rand(b, device=dev) * 2 - 1) * 0.10
    cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
    theta = torch.stack(
        [torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1
    )
    grid = F.affine_grid(theta, (b, 1, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # brightness / contrast jitter
    bright = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.3
    contrast = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * 0.3
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean) * bright
    x = x.clamp_(0, 1)

    # random erasing (p=0.5, 2-20% of the area)
    erase = torch.rand(b, device=dev) < 0.5
    area = (0.02 + torch.rand(b, device=dev) * 0.18) * size * size
    ar = torch.exp((torch.rand(b, device=dev) * 2 - 1) * math.log(3))
    eh = (area * ar).sqrt().clamp(max=size).long()
    ew = (area / ar).sqrt().clamp(max=size).long()
    y0 = (torch.rand(b, device=dev) * (size - eh + 1)).long()
    x0 = (torch.rand(b, device=dev) * (size - ew + 1)).long()
    rows = torch.arange(size, device=dev).view(1, size, 1)
    cols = torch.arange(size, device=dev).view(1, 1, size)
    mask = (
        (rows >= y0.view(-1, 1, 1)) & (rows < (y0 + eh).view(-1, 1, 1))
        & (cols >= x0.view(-1, 1, 1)) & (cols < (x0 + ew).view(-1, 1, 1))
        & erase.view(-1, 1, 1)
    ).unsqueeze(1)
    x = torch.where(mask, torch.rand_like(x), x)

    x = x.expand(-1, 3, -1, -1)
    return (x - _MEAN.to(dev)) / _STD.to(dev)

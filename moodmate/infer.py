"""Batched prediction helpers shared by training, evaluation and the live demo."""
from __future__ import annotations

import numpy as np
import torch

from .data import to_model_input


@torch.no_grad()
def predict_probs(model, gray_u8: torch.Tensor, batch: int = 256, tta: bool = True) -> np.ndarray:
    """Softmax probabilities [N,7] for uint8 grey faces [N,48,48] already on the model's device.

    tta=True averages the prediction with the horizontally flipped face.
    """
    out = []
    for i in range(0, len(gray_u8), batch):
        x = to_model_input(gray_u8[i : i + batch])
        n = len(x)
        if tta:  # original + mirrored face in one forward pass
            x = torch.cat([x, torch.flip(x, dims=[3])])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            p = model(x).float().softmax(1)
        if tta:
            p = (p[:n] + p[n:]) / 2
        out.append(p.cpu())
    return torch.cat(out).numpy()

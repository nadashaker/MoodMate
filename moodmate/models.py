"""Model zoo. Every model is an ImageNet-pretrained timm backbone with a new 7-class head."""
from __future__ import annotations

import timm
import torch

from . import config  # noqa: F401  (sets cache env vars before timm downloads)
from .config import NUM_CLASSES

# name -> (timm model id, dropout before the classifier)
# "Regularised Xception" = Xception + heavy dropout; all models also share label smoothing,
# weight decay and strong augmentation (see train.py).
MODELS: dict[str, tuple[str, float]] = {
    "vgg16": ("vgg16_bn.tv_in1k", 0.5),
    "resnet50": ("resnet50.a1_in1k", 0.3),
    "xception": ("legacy_xception.tf_in1k", 0.5),
    # candidate "better model": a modern CNN of similar cost to ResNet50
    "convnext_tiny": ("convnext_tiny.fb_in22k_ft_in1k", 0.3),
}


def create(name: str, pretrained: bool = True) -> torch.nn.Module:
    timm_id, drop = MODELS[name]
    kwargs = dict(pretrained=pretrained, num_classes=NUM_CLASSES, drop_rate=drop)
    if name == "convnext_tiny":
        kwargs["drop_path_rate"] = 0.1
    return timm.create_model(timm_id, **kwargs)


def load(name: str, ckpt_path, device="cuda") -> torch.nn.Module:
    model = create(name, pretrained=False)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.to(device).eval()

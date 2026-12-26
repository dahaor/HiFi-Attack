"""Target classifiers and input normalization used in the paper."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torchvision.models import ResNet50_Weights, resnet50

from .resnet import ResNet


# Statistics used by the original SSAH/HiFi-Attack experimental code.
NORMALIZATION: Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]] = {
    "cifar10": ((0.491, 0.482, 0.446), (0.202, 0.199, 0.201)),
    "cifar100": ((0.491, 0.482, 0.446), (0.202, 0.199, 0.201)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


class Normalizer(nn.Module):
    """Per-channel normalization for tensors in ``[0, 1]``."""

    def __init__(self, mean: Tuple[float, ...], std: Tuple[float, ...]) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean.to(device=x.device, dtype=x.dtype)) / self.std.to(
            device=x.device, dtype=x.dtype
        )


def load_model(
    dataset: str,
    checkpoint: Optional[str] = None,
    weights: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Normalizer]:
    """Build the paper's target classifier for a dataset.

    CIFAR models are ResNet-20 and require a state dict with keys
    ``state_dict`` or ``model`` (or a plain state dict).  ImageNet uses
    torchvision's ResNet-50 and its standard pretrained weights.
    """
    if dataset not in NORMALIZATION:
        raise ValueError(f"Unknown dataset '{dataset}'")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dataset in ("cifar10", "cifar100"):
        if checkpoint is None:
            raise FileNotFoundError(
                f"Provide a pretrained ResNet-20 checkpoint for {dataset} with --checkpoint."
            )
        num_classes = 10 if dataset == "cifar10" else 100
        model = ResNet(20, num_classes)
        try:
            checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch < 1.13 has no weights_only argument.
            checkpoint_data = torch.load(checkpoint, map_location="cpu")
        state = checkpoint_data
        if isinstance(checkpoint_data, dict):
            for key in ("state_dict", "model"):
                if key in checkpoint_data:
                    state = checkpoint_data[key]
                    break
        if not isinstance(state, dict):
            raise ValueError(f"Unsupported checkpoint format in {checkpoint}")
        clean = OrderedDict(
            (name[7:] if name.startswith("module.") else name, value)
            for name, value in state.items()
        )
        model.load_state_dict(clean, strict=True)
    else:
        weights_name = (weights or "DEFAULT").upper()
        if weights_name == "NONE":
            model = resnet50(weights=None)
        else:
            try:
                enum_weights = getattr(ResNet50_Weights, weights_name)
            except AttributeError as exc:
                choices = [name for name in dir(ResNet50_Weights) if name.isupper()] + ["NONE"]
                raise ValueError(f"Unknown weights '{weights}'. Choose from {choices}") from exc
            model = resnet50(weights=enum_weights)

    model = model.to(device).eval()
    mean, std = NORMALIZATION[dataset]
    return model, Normalizer(mean, std).to(device)

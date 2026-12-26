"""Perceptual distance metrics used in the manuscript's tables.

The aggregation follows the original experimental implementation so that
numbers are comparable with the reported tables:

* L2: mean over samples of ||x_adv - x||_2^2 (squared L2 norm in [0, 1] units).
* Linf: mean over samples of max |x_adv - x|.
* LF: mean over samples of ||P_low(x_adv) - P_low(x)||_2^2.
* SSIM: mean over samples of the Gaussian-window SSIM at a 0..255 range.
* CIEDE2000: mean over samples of sqrt(sum_pixels DeltaE00^2).

The first two and the colour aggregate are therefore not the unsquared /
mean-per-pixel definitions used by some other papers; the names above make
the convention explicit.
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor

from .color import rgb_ciede2000
from .ssim import SSIM
from .wavelet import HaarDWT2d


class PerceptualMetrics:
    """Accumulate image-quality metrics over the attacked, successful samples."""

    _KEYS = ("L2", "Linf", "LF", "SSIM", "CIEDE2000")

    def __init__(self) -> None:
        self.dwt = HaarDWT2d()
        self.ssim = SSIM()
        self.sums = {key: 0.0 for key in self._KEYS}
        self.count = 0

    @torch.no_grad()
    def update(self, references: Tensor, perturbed: Tensor) -> None:
        if references.shape != perturbed.shape or references.ndim != 4:
            raise ValueError("references and perturbed must have identical (B, C, H, W) shapes")
        if references.shape[0] == 0:
            return
        n = references.shape[0]
        noise = perturbed - references
        flat = noise.flatten(start_dim=1)
        l2 = flat.norm(p=2, dim=-1).pow(2)
        linf = flat.abs().max(dim=-1).values

        low_reference = self.dwt.low_frequency_component(references)
        low_perturbed = self.dwt.low_frequency_component(perturbed)
        low_frequency = (low_perturbed - low_reference).flatten(start_dim=1).norm(p=2, dim=-1).pow(2)

        ssim_values = []
        for index in range(n):
            ssim_values.append(
                self.ssim(
                    references[index : index + 1].float() * 255.0,
                    perturbed[index : index + 1].float() * 255.0,
                )
            )
        ssim = torch.stack(ssim_values).to(device=l2.device, dtype=l2.dtype)

        color_map = rgb_ciede2000(references, perturbed).flatten(start_dim=1)
        ciede = color_map.norm(p=2, dim=-1)

        values = {
            "L2": l2,
            "Linf": linf,
            "LF": low_frequency,
            "SSIM": ssim,
            "CIEDE2000": ciede,
        }
        for key, tensor in values.items():
            self.sums[key] += float(tensor.sum().item())
        self.count += n

    def summary(self) -> Dict[str, float]:
        if self.count == 0:
            return {key: float("nan") for key in self._KEYS}
        return {key: self.sums[key] / self.count for key in self._KEYS}

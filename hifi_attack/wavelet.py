"""Differentiable orthonormal 2D Haar transform used by HiFi-Attack.

The transform is defined directly with PyTorch tensor operations.  For an
even-sized spatial input it is lossless and energy preserving.  The
high-frequency projection keeps LH, HL and HH and explicitly sets LL to zero.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn


class HaarDWT2d(nn.Module):
    """Single-level 2D Haar DWT and its inverse for ``(B, C, H, W)`` tensors."""

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Expected a 4D (B, C, H, W) tensor, got shape {tuple(x.shape)}")
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            raise ValueError(f"HaarDWT2d requires even spatial dimensions, got {(h, w)}")

        # A 2 x 2 block is [[a, b], [c, d]].
        a = x[:, :, 0::2, 0::2]
        b = x[:, :, 0::2, 1::2]
        c = x[:, :, 1::2, 0::2]
        d = x[:, :, 1::2, 1::2]
        ll = (a + b + c + d) * 0.5
        lh = (a - b + c - d) * 0.5
        hl = (a + b - c - d) * 0.5
        hh = (a - b - c + d) * 0.5
        return ll, lh, hl, hh

    def inverse(self, ll: Tensor, lh: Tensor, hl: Tensor, hh: Tensor) -> Tensor:
        """Reconstruct an image tensor from the four sub-bands."""
        if not (ll.shape == lh.shape == hl.shape == hh.shape):
            raise ValueError("All four sub-bands must have the same shape")
        if ll.ndim != 4:
            raise ValueError(f"Expected 4D sub-band tensors, got shape {tuple(ll.shape)}")

        a = (ll + lh + hl + hh) * 0.5
        b = (ll - lh + hl - hh) * 0.5
        c = (ll + lh - hl - hh) * 0.5
        d = (ll - lh - hl + hh) * 0.5

        # Interleave columns, then rows, to obtain the original spatial layout.
        top = torch.stack((a, b), dim=-1).flatten(-2, -1)
        bottom = torch.stack((c, d), dim=-1).flatten(-2, -1)
        stacked = torch.stack((top, bottom), dim=3)
        return stacked.reshape(ll.shape[0], ll.shape[1], ll.shape[2] * 2, ll.shape[3] * 2)

    def high_frequency_project(self, x: Tensor) -> Tensor:
        """Return ``IDWT(0, LH, HL, HH)``, the projection onto high frequencies."""
        ll, lh, hl, hh = self.forward(x)
        return self.inverse(torch.zeros_like(ll), lh, hl, hh)

    def low_frequency_component(self, x: Tensor) -> Tensor:
        """Return ``IDWT(LL, 0, 0, 0)``, the approximation sub-band image."""
        ll, lh, hl, hh = self.forward(x)
        zeros = torch.zeros_like(ll)
        return self.inverse(ll, zeros, zeros, zeros)

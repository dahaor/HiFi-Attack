"""Differentiable RGB -> CIELAB conversion and CIEDE2000 colour difference.

Adapted from the colour-distance implementation released with
Zhengyu Zhao, Zhuoran Liu and Martha Larson, "Towards Large yet Imperceptible
Adversarial Image Perturbations with Perceptual Color Distance" (CVPR 2020),
https://github.com/ZhengyuZhao/PerC-Adversarial.  See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def rgb_to_lab(rgb: Tensor) -> Tensor:
    """Convert an RGB tensor in ``[0, 1]`` to CIELAB (D65, Y normalized to 100)."""
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"Expected RGB tensor (B, 3, H, W), got {tuple(rgb.shape)}")
    device = rgb.device
    mt = torch.tensor(
        [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9504]],
        dtype=rgb.dtype,
        device=device,
    )
    mask1 = (rgb > 0.0405).to(rgb.dtype)
    linear = mask1 * (((rgb + 0.055) / 1.055) ** 2.4)
    linear = linear + (1.0 - mask1) * (rgb / 12.92)
    linear = 100.0 * linear
    xyz = torch.matmul(
        mt, linear.permute(1, 0, 2, 3).reshape(3, -1)
    ).reshape(3, rgb.shape[0], rgb.shape[2], rgb.shape[3]).permute(1, 0, 2, 3)

    xn, yn, zn = 95.0489, 100.0, 108.8840

    def f(t: Tensor) -> Tensor:
        delta = 6.0 / 29.0
        return torch.where(t > delta**3, t.clamp_min(delta**3).pow(1.0 / 3.0), t / (3.0 * delta**2) + 4.0 / 29.0)

    fx = f(xyz[:, 0] / xn)
    fy = f(xyz[:, 1] / yn)
    fz = f(xyz[:, 2] / zn)
    return torch.stack((116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)), dim=1)


def ciede2000(lab1: Tensor, lab2: Tensor) -> Tensor:
    """Element-wise CIEDE2000 difference between two ``(B, 3, H, W)`` Lab tensors.

    The result has shape ``(B, H, W)``.  Parametric weights kL, kC and kH are 1.
    The implementation follows the differentiable formulation used in PerC-AL.
    """
    if lab1.shape != lab2.shape or lab1.ndim != 4 or lab1.shape[1] != 3:
        raise ValueError("lab1 and lab2 must both have shape (B, 3, H, W)")

    l1, a1, b1 = lab1[:, 0], lab1[:, 1], lab1[:, 2]
    l2, a2, b2 = lab2[:, 0], lab2[:, 1], lab2[:, 2]

    zero_a = (a1 == 0) & (b1 == 0)
    zero_b = (a2 == 0) & (b2 == 0)
    a1 = a1 + 0.0 * b1
    # A tiny offset avoids a zero denominator in the hue-angle computation.
    b1p = b1 + 0.0001 * zero_a.to(b1.dtype)
    b2p = b2 + 0.0001 * zero_b.to(b2.dtype)

    c1 = torch.sqrt(a1**2 + b1p**2)
    c2 = torch.sqrt(a2**2 + b2p**2)
    c_bar = (c1 + c2) / 2.0
    c_bar7 = c_bar**7
    g = 0.5 * (1.0 - torch.sqrt(c_bar7 / (c_bar7 + 25.0**7 + 1e-30)))
    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = torch.sqrt(a1p**2 + b1p**2)
    c2p = torch.sqrt(a2p**2 + b2p**2)

    def hue(b: Tensor, a: Tensor) -> Tensor:
        h = torch.rad2deg(torch.atan2(b, a))
        return torch.where(h < 0, h + 360.0, h)

    h1p = torch.where(zero_a, torch.zeros_like(c1p), hue(b1p, a1p))
    h2p = torch.where(zero_b, torch.zeros_like(c2p), hue(b2p, a2p))

    d_lp = l2 - l1
    d_cp = c2p - c1p
    h_diff = h2p - h1p
    chroma_valid = (~(zero_a | zero_b)).to(c1p.dtype)
    dh = torch.where(
        (c1 * c2 == 0) | zero_a | zero_b,
        torch.zeros_like(h_diff),
        torch.where(
            torch.abs(h_diff) <= 180.0,
            h_diff,
            torch.where(h_diff > 180.0, h_diff - 360.0, h_diff + 360.0),
        ),
    )
    d_hp = 2.0 * torch.sqrt((c1p * c2p).clamp_min(0.0)) * torch.sin(torch.deg2rad(dh / 2.0))

    l_bar = (l1 + l2) / 2.0
    c_bar_p = (c1p + c2p) / 2.0
    hue_sum = h1p + h2p
    h_bar = torch.where(
        c1 * c2 == 0,
        torch.zeros_like(hue_sum),
        torch.where(
            torch.abs(h1p - h2p) <= 180.0,
            hue_sum / 2.0,
            torch.where(hue_sum < 360.0, (hue_sum + 360.0) / 2.0, (hue_sum - 360.0) / 2.0),
        ),
    )

    t = (
        1.0
        - 0.17 * torch.cos(torch.deg2rad(h_bar - 30.0))
        + 0.24 * torch.cos(torch.deg2rad(2.0 * h_bar))
        + 0.32 * torch.cos(torch.deg2rad(3.0 * h_bar + 6.0))
        - 0.20 * torch.cos(torch.deg2rad(4.0 * h_bar - 63.0))
    )
    d_theta = 30.0 * torch.exp(-(((h_bar - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * torch.sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7 + 1e-30))
    l50_sq = (l_bar - 50.0) ** 2
    s_l = 1.0 + (0.015 * l50_sq) / torch.sqrt(20.0 + l50_sq)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -torch.sin(torch.deg2rad(2.0 * d_theta)) * r_c

    dl = d_lp / s_l
    dc = d_cp / s_c
    dh_term = d_hp / s_h
    sq = dl**2 + chroma_valid * (dc**2 + dh_term**2 + r_t * dc * dh_term)
    return torch.sqrt(sq.clamp_min(0.0) + 1e-12) - 1e-6


def rgb_ciede2000(rgb1: Tensor, rgb2: Tensor) -> Tensor:
    """CIEDE2000 map ``(B, H, W)`` between two RGB tensors in ``[0, 1]``."""
    return ciede2000(rgb_to_lab(rgb1), rgb_to_lab(rgb2))

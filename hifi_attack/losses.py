"""Classification objective used by HiFi-Attack."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def tsallis_softmax_boundary_loss(
    logits: Tensor,
    targets: Tensor,
    q: float = 1.3,
) -> Tensor:
    """Per-sample Tsallis-Softmax boundary loss (paper Eq. 2).

    For every sample the loss is

        S = sum_{j != y} exp_q(z_j - z_y)
        L = (S ** (1 - q) - 1) / (q - 1)

    where ``exp_q(d) = max(1 + (1 - q) * d, 0) ** (1 / (1 - q))``.
    With ``q > 1`` the loss decreases as the non-target logits overtake the
    target logit, so it is minimized by the attacker.  The returned tensor
    has one non-negative-or-negative finite value per input sample.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape (B, K), got {tuple(logits.shape)}")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError("targets must have shape (B,) matching logits")
    if not q > 0 or abs(q - 1.0) < 1e-8:
        raise ValueError("q must be positive and different from 1")

    targets = targets.to(device=logits.device, dtype=torch.long)
    one_hot = F.one_hot(targets, num_classes=logits.shape[1]).to(dtype=logits.dtype)
    true_logits = (logits * one_hot).sum(dim=1, keepdim=True)
    gaps = logits - true_logits

    # Clamping keeps the negative power finite in the saturated tail.  The
    # target column is excluded because the sum in Eq. 2 is over j != y.
    base = torch.clamp(1.0 + (1.0 - q) * gaps, min=1e-7)
    exp_q = base.pow(1.0 / (1.0 - q))
    exp_q = exp_q.masked_fill(one_hot.bool(), 0.0)
    s = exp_q.sum(dim=1)
    loss = (s.pow(1.0 - q) - 1.0) / (q - 1.0)
    return torch.where(s > 0, loss, torch.zeros_like(loss))

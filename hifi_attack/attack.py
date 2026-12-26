"""Reference implementation of HiFi-Attack (Algorithm 1 of the manuscript)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Adam

from .color import rgb_ciede2000
from .losses import tsallis_softmax_boundary_loss
from .wavelet import HaarDWT2d


@dataclass
class AttackConfig:
    """Optimization settings for HiFi-Attack.

    Defaults follow the prototype used for the manuscript: Adam with learning
    rate 0.001, 1000 iterations, c=150, lambda_color=1 and q=1.3.
    """

    iterations: int = 1000
    learning_rate: float = 0.001
    c: float = 150.0
    lambda_color: float = 1.0
    q: float = 1.3
    project_high_frequency: bool = True

    def __post_init__(self) -> None:
        if self.iterations < 1:
            raise ValueError("iterations must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.c <= 0:
            raise ValueError("c must be > 0")
        if self.lambda_color < 0:
            raise ValueError("lambda_color must be >= 0")
        if self.q <= 0 or abs(self.q - 1.0) < 1e-8:
            raise ValueError("q must be positive and different from 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HiFiAttack(nn.Module):
    """High-frequency projection + CIEDE2000 colour-fidelity attack.

    The model is only used to obtain gradients with respect to the input; its
    parameters are frozen in evaluation mode.  Images are expected in [0, 1].
    ``normalizer`` applies the preprocessing expected by the classifier.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[AttackConfig] = None,
        normalizer: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.config = config or AttackConfig()
        self.model = model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.normalizer = normalizer if normalizer is not None else nn.Identity()
        self.dwt = HaarDWT2d()

    def _colour_loss(self, adversarial: Tensor, original: Tensor) -> Tensor:
        # Mean CIEDE2000 over all pixels, separately for every sample.
        return rgb_ciede2000(adversarial, original).flatten(1).mean(dim=1)

    def forward(
        self,
        images: Tensor,
        labels: Tensor,
        return_info: bool = False,
    ) -> Any:
        """Generate non-targeted adversarial examples.

        Returns the adversarial tensor, or ``(adversarial, info)`` when
        ``return_info`` is true.  If no successful candidate is found for a
        sample, its output is the unmodified input (paper Algorithm 1).
        """
        cfg = self.config
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected RGB images (B, 3, H, W), got {tuple(images.shape)}")
        if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
            raise ValueError("labels must have shape (B,) matching images")

        original = images.detach()
        labels = labels.to(device=original.device, dtype=torch.long)
        batch = original.shape[0]

        # Algorithm 1, line 1: zero-initialized perturbation; best_adv <- x.
        perturbation = torch.zeros_like(original, requires_grad=True)
        optimizer = Adam([perturbation], lr=cfg.learning_rate)
        best_adv = original.clone()
        best_loss = torch.full((batch,), float("inf"), device=original.device)
        best_step = torch.full((batch,), -1, dtype=torch.long, device=original.device)
        succeeded = torch.zeros(batch, dtype=torch.bool, device=original.device)

        for step in range(1, cfg.iterations + 1):
            optimizer.zero_grad(set_to_none=True)

            # Lines 3-10: clipped candidate, boundary loss, colour loss, Adam.
            candidate = torch.clamp(original + perturbation, 0.0, 1.0)
            logits = self.model(self.normalizer(candidate))
            classification_loss = tsallis_softmax_boundary_loss(logits, labels, q=cfg.q)
            total = cfg.c * classification_loss
            if cfg.lambda_color > 0:
                total = total + cfg.lambda_color * self._colour_loss(candidate, original)
            total.sum().backward()
            optimizer.step()

            # Lines 11-14: project the updated perturbation onto the Haar
            # high-frequency subspace by explicitly zeroing LL.
            if cfg.project_high_frequency:
                with torch.no_grad():
                    perturbation.data = self.dwt.high_frequency_project(perturbation.data)

            # Lines 15-19: evaluate the actual post-projection candidate.
            with torch.no_grad():
                evaluated = torch.clamp(original + perturbation, 0.0, 1.0)
                evaluated_logits = self.model(self.normalizer(evaluated))
                fooled = evaluated_logits.argmax(dim=1) != labels
                evaluated_total = cfg.c * tsallis_softmax_boundary_loss(
                    evaluated_logits, labels, q=cfg.q
                )
                if cfg.lambda_color > 0:
                    evaluated_total = evaluated_total + cfg.lambda_color * self._colour_loss(
                        evaluated, original
                    )
                better = fooled & (evaluated_total < best_loss)
                if better.any():
                    best_loss[better] = evaluated_total[better]
                    best_adv[better] = evaluated[better].clone()
                    best_step[better] = step
                    succeeded[better] = True

        result = best_adv.detach()
        if not return_info:
            return result
        info = {
            "success": succeeded.cpu().tolist(),
            "best_iteration": best_step.cpu().tolist(),
            "best_objective": [
                float(v) if ok else None
                for v, ok in zip(best_loss.cpu().tolist(), succeeded.cpu().tolist())
            ],
        }
        return result, info

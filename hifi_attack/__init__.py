"""HiFi-Attack: high-frequency and colour-fidelity adversarial perturbations."""

from .attack import AttackConfig, HiFiAttack
from .color import ciede2000, rgb_ciede2000, rgb_to_lab
from .losses import tsallis_softmax_boundary_loss
from .metrics import PerceptualMetrics
from .wavelet import HaarDWT2d

__version__ = "1.0.0"

__all__ = [
    "AttackConfig",
    "HaarDWT2d",
    "HiFiAttack",
    "PerceptualMetrics",
    "ciede2000",
    "rgb_ciede2000",
    "rgb_to_lab",
    "tsallis_softmax_boundary_loss",
]

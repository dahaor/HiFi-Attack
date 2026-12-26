# HiFi-Attack

Reference implementation of **“HiFi-Attack: A High-Frequency and Color-Fidelity Adversarial Attack for Perceptual Stealth.”**

HiFi-Attack is a white-box, non-targeted adversarial attack that jointly optimizes an image classifier's decision margin and a perceptual colour constraint. Each update is followed by an explicit projection of the perturbation onto the high-frequency Haar wavelet subspace.

## Method

The implementation follows Algorithm 1 of the manuscript:

1. A zero-initialized perturbation `r` is added to the original image and clipped to `[0, 1]`.
2. The classifier is evaluated on the normalized candidate and a **Tsallis-Softmax boundary loss** (Eq. 2) is minimized.
3. A differentiable **CIEDE2000** colour difference between the adversarial candidate and the original image in CIELAB is used as a regularizer.
4. The perturbation is updated with Adam on `c * L_cls + lambda_color * L_color`.
5. After every update, a single-level 2-D Haar DWT is applied to `r`; the low-frequency sub-band `LL` is set to zero and the perturbation is reconstructed with the inverse DWT: `r <- IDWT(0, LH, HL, HH)`.
6. Among successful candidates, the one with the lowest total objective is retained per sample. Unsuccessful samples are returned unchanged.

The implementation is self-contained PyTorch and does not require `pywt`, `kornia`, or an external attack repository.

## Repository layout

```text
hifi_attack/
  attack.py      HiFiAttack optimizer loop and AttackConfig
  wavelet.py     differentiable orthonormal Haar DWT / IDWT and LL=0 projection
  losses.py      Tsallis-Softmax boundary loss
  color.py       RGB -> CIELAB conversion and differentiable CIEDE2000
  metrics.py     L2, Linf, LF, SSIM and CIEDE2000 evaluation
  models.py      ResNet-20 / ResNet-50 loading and input normalization
  data.py        CIFAR-10, CIFAR-100 and ImageNet validation loaders
  resnet.py      CIFAR ResNet definition (inherited component, see notices)
  ssim.py        SSIM implementation (inherited component, see notices)
  __main__.py    batch evaluation CLI
```

## Installation

Python 3.9 or newer and a working PyTorch installation are recommended.

```bash
python -m pip install -r requirements.txt
# optional editable install exposing the `hifi-attack` command
python -m pip install -e .
```

All commands below can also be run from the repository root without installation.

## Data and target models

Original datasets, pretrained CIFAR checkpoints and generated results are **not redistributed**. Prepare them from their official sources.

* **CIFAR-10 / CIFAR-100:** use a standard torchvision root directory (the extracted `cifar-10-batches-py` or `cifar-100-python` is directly under `--data-dir`). The target is the CIFAR ResNet-20 and requires `--checkpoint` pointing to a compatible state dict. Checkpoints saved as `{"state_dict": ...}`, `{"model": ...}`, or a plain state dict are accepted; an optional `module.` prefix is removed.
* **ImageNet-1K validation:** pass the ILSVRC2012 root as `--data-dir`; images are read from `<data-dir>/val/<class directories>/`. The target is torchvision ResNet-50 with `Resize(256)` + `CenterCrop(224)` and ImageNet normalization. `--weights` accepts a `torchvision.models.ResNet50_Weights` member name such as `DEFAULT`, `IMAGENET1K_V1`, `IMAGENET1K_V2`, or `NONE`.

The normalization constants used by the original experiments are recorded in `hifi_attack/models.py`.

## Usage

Paper-default optimization settings are `Adam`, learning rate `0.001`, `1000` iterations, `c=150`, `lambda_color=1.0`, `q=1.3`, and Haar high-frequency projection. All are exposed as CLI options.

```bash
# CIFAR-10 + ResNet-20
python -m hifi_attack \
  --dataset cifar10 --data-dir /path/to/cifar \
  --checkpoint /path/to/cifar10-resnet20.pth.tar \
  --output-dir runs/hifi_cifar10

# CIFAR-100 + ResNet-20
python -m hifi_attack \
  --dataset cifar100 --data-dir /path/to/cifar \
  --checkpoint /path/to/cifar100-resnet20.pth.tar \
  --output-dir runs/hifi_cifar100

# ImageNet-1K validation + torchvision ResNet-50
python -m hifi_attack \
  --dataset imagenet --data-dir /path/to/ILSVRC2012 \
  --weights DEFAULT --batch-size 16 \
  --output-dir runs/hifi_imagenet
```

Useful options:

```text
--max-samples N       evaluate only the first N correctly classified samples
--batch-size B        evaluation batch size (default 64; 16 is typical for ImageNet)
--save-images         save PNG pairs of successful original/adversarial examples
--seed S              random seed (default 8)
--device auto|cuda|cpu
```

The CLI writes `summary.json` to the output directory with attacked/successful counts, ASR, attack configuration, and perceptual metrics on successful adversarial examples. When `--save-images` is used, pairs are stored under `images/original` and `images/adversarial`.

### Ablation switches

```bash
# Full-frequency ablation ("No LFR"): no per-step Haar projection
python -m hifi_attack ... --no-hf-projection

# Colour-regularization ablation: lambda_color = 0
python -m hifi_attack ... --lambda-color 0
```

Both main components can be enabled independently; all other settings remain shared. `AttackConfig` is also directly usable from Python:

```python
from hifi_attack import AttackConfig, HiFiAttack

attack = HiFiAttack(model, AttackConfig(iterations=100, lambda_color=1.0), normalizer)
adversarial, info = attack(images, labels, return_info=True)
```

## Metric conventions

To stay comparable with the original experimental tables, `PerceptualMetrics` uses the prototype's aggregation:

| Key | Definition (mean over successful samples) |
|---|---|
| `L2` | squared L2 norm of the `[0,1]`-scale perturbation |
| `Linf` | maximum absolute perturbation |
| `LF` | squared L2 norm of the low-frequency (`LL`-only reconstruction) perturbation component |
| `SSIM` | Gaussian-window SSIM evaluated at a 0..255 range |
| `CIEDE2000` | root-sum-square of pixel-wise CIEDE2000 differences |

These are not interchangeable with unsquared L2 or mean-per-pixel colour difference. FID is not computed by this CLI because the score depends on the Inception implementation, weights, resizing and sample set. `--save-images` exports paired PNGs for scoring with a documented external FID implementation.

## Reproducibility status

This repository is a cleaned, paper-aligned reference release assembled from the manuscript and the research prototype. It is not a dump of the exploratory workspace.

* The zero-initialized perturbation and per-step projection follow Algorithm 1. The earlier prototype entry point labelled some runs “HiFi” while its projection block was commented out; that code path is intentionally not used here.
* Only the two components ablated in the manuscript (wavelet high-frequency projection and CIEDE2000 regularization) are exposed. Exploratory classification-loss variants with unequal iteration budgets and baseline-only clipping were excluded because they do not provide a fair comparison.
* Training/evaluation code and configuration are released here, but the full paper experiments were **not rerun as part of this packaging**. No numerical results, FID scores, figures, dataset files or model weights are asserted or bundled. The final manuscript settings and reported values must be checked against actual runs with the official data and target checkpoints.
* FID and the external baseline attacks (BIM, PGD, MIM, APGD, DeepFool, C&W, SSAH, Auto-CG) are not implemented in this release.

## Acknowledgements and licence

HiFi-Attack builds on the SSAH codebase and the differentiable colour-difference implementation released with PerC-AL. See `THIRD_PARTY_NOTICES.md` and `licenses/`. The repository's own licence is Apache-2.0 (`LICENSE`); inherited components retain their original notices.

If you use this code, please cite the HiFi-Attack manuscript (citation details will be updated upon publication).

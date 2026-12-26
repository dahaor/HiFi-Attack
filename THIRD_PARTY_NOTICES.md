# Third-party notices

HiFi-Attack is a new method and implementation, but its codebase reuses or adapts components from the following open research software. Original attribution headers are retained where applicable.

## SSAH

* **Work:** C. Luo, Q. Lin, W. Xie, B. Wu, J. Xie and L. Shen, “Frequency-Driven Imperceptible Adversarial Attack on Semantic Similarity,” CVPR 2022.
* **Repository:** https://github.com/LinQinLiang/SSAH-adversarial-attack
* **Components used:** the CIFAR ResNet definition in `hifi_attack/resnet.py`, the SSIM implementation in `hifi_attack/ssim.py`, and evaluation conventions in `hifi_attack/metrics.py` and `hifi_attack/models.py`.
* **Licence:** MIT, Copyright (c) 2022 Qinliang Lin. The full notice is reproduced at `licenses/SSAH-MIT.txt`.

## PerC-AL colour distance

* **Work:** Z. Zhao, Z. Liu and M. Larson, “Towards Large yet Imperceptible Adversarial Image Perturbations with Perceptual Color Distance,” CVPR 2020.
* **Repository:** https://github.com/ZhengyuZhao/PerC-Adversarial
* **Components used:** the differentiable RGB-to-CIELAB conversion and CIEDE2000 formulation in `hifi_attack/color.py`, adapted to modern PyTorch with clearer zero-chroma handling.

## Frameworks

PyTorch and torchvision are separate projects distributed under their own BSD-style licences and are not vendored in this repository.

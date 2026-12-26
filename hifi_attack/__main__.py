"""Command-line evaluation: python -m hifi_attack --help."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from .attack import AttackConfig, HiFiAttack
from .data import SUPPORTED_DATASETS, build_loader
from .metrics import PerceptualMetrics
from .models import NORMALIZATION, load_model


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    defaults = AttackConfig()
    parser = argparse.ArgumentParser(
        prog="python -m hifi_attack",
        description="Run the HiFi-Attack evaluation on a test/validation split.",
    )
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--data-dir", required=True, help="Dataset root (see README for layout).")
    parser.add_argument("--checkpoint", default=None, help="ResNet-20 checkpoint for CIFAR.")
    parser.add_argument(
        "--weights",
        default="DEFAULT",
        help="torchvision ResNet-50 weights enum for ImageNet, e.g. DEFAULT, IMAGENET1K_V2, NONE.",
    )
    parser.add_argument("--output-dir", default=None, help="Directory for summary.json and optional images.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--download", action="store_true", help="Allow torchvision CIFAR download.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit correctly classified samples attacked.")
    parser.add_argument("--save-images", action="store_true", help="Save successful original/adversarial PNG pairs.")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:1 or cpu.")

    parser.add_argument("--iterations", type=int, default=defaults.iterations)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--c", type=float, default=defaults.c, help="Classification-loss weight.")
    parser.add_argument("--lambda-color", type=float, default=defaults.lambda_color)
    parser.add_argument("--q", type=float, default=defaults.q, help="Tsallis entropic index.")
    parser.add_argument(
        "--no-hf-projection",
        action="store_true",
        help="Disable the per-step Haar LL=0 projection (full-frequency ablation).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.max_samples is not None and args.max_samples < 1:
        raise SystemExit("--max-samples must be >= 1")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    output_dir = Path(args.output_dir or f"runs/hifi_{args.dataset}")
    output_dir.mkdir(parents=True, exist_ok=True)
    original_dir = output_dir / "images" / "original"
    adversarial_dir = output_dir / "images" / "adversarial"
    if args.save_images:
        original_dir.mkdir(parents=True, exist_ok=True)
        adversarial_dir.mkdir(parents=True, exist_ok=True)

    model, normalizer = load_model(
        args.dataset, checkpoint=args.checkpoint, weights=args.weights, device=device
    )
    loader: DataLoader = build_loader(
        args.dataset,
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
    )
    config = AttackConfig(
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        c=args.c,
        lambda_color=args.lambda_color,
        q=args.q,
        project_high_frequency=not args.no_hf_projection,
    )
    attacker = HiFiAttack(model, config=config, normalizer=normalizer).to(device)
    metrics = PerceptualMetrics()
    mean, std = NORMALIZATION[args.dataset]

    attacked = 0
    successful = 0
    saved = 0
    for batch_index, (images, labels) in enumerate(loader):
        if args.max_samples is not None and attacked >= args.max_samples:
            break
        images = images.to(device)
        labels = labels.to(device)
        with torch.no_grad():
            correct = model(normalizer(images)).argmax(dim=1) == labels
        if not correct.any():
            continue
        images = images[correct]
        labels = labels[correct]
        if args.max_samples is not None:
            remaining = args.max_samples - attacked
            images = images[:remaining]
            labels = labels[:remaining]
        if images.shape[0] == 0:
            break
        attacked += images.shape[0]

        adversarial, _ = attacker(images, labels, return_info=True)
        with torch.no_grad():
            fooled = model(normalizer(adversarial)).argmax(dim=1) != labels
        successful += int(fooled.sum().item())
        metrics.update(images[fooled], adversarial[fooled])

        if args.save_images:
            for index in torch.nonzero(fooled, as_tuple=False).flatten().tolist():
                name = f"{saved:06d}.png"
                save_image(images[index].detach().cpu(), original_dir / name)
                save_image(adversarial[index].detach().cpu(), adversarial_dir / name)
                saved += 1

        asr = 100.0 * successful / attacked
        print(
            f"[batch {batch_index:04d}] attacked={attacked} successful={successful} "
            f"ASR={asr:.2f}%",
            file=sys.stderr,
            flush=True,
        )

    if attacked == 0:
        raise RuntimeError("No correctly classified samples were found; check the dataset and checkpoint.")

    summary = {
        "method": "HiFi-Attack",
        "dataset": args.dataset,
        "device": str(device),
        "seed": args.seed,
        "normalization": {"mean": list(mean), "std": list(std)},
        "attack_config": config.to_dict(),
        "attacked_correct_samples": attacked,
        "successful_attacks": successful,
        "asr_percent": 100.0 * successful / attacked,
        "metrics_on_successful_samples": metrics.summary(),
        "metric_conventions": {
            "L2": "mean squared L2 norm of the [0,1]-scale perturbation",
            "Linf": "mean maximum absolute perturbation",
            "LF": "mean squared norm of the Haar LL-only component of the perturbation",
            "SSIM": "mean Gaussian-window SSIM evaluated at 0..255 range",
            "CIEDE2000": "mean root-sum-square of pixel-wise CIEDE2000 color differences",
        },
        "images_saved": saved if args.save_images else None,
        "fid": None,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

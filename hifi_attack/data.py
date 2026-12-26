"""Dataset loaders matching the evaluation protocol in the manuscript."""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


SUPPORTED_DATASETS = ("cifar10", "cifar100", "imagenet")


def build_dataset(dataset: str, data_dir: str, download: bool = False) -> Dataset:
    """Create the test/validation split.

    CIFAR-10/100 use torchvision's standard root layout, e.g.
    ``<data_dir>/cifar-10-batches-py``.  ImageNet expects
    ``<data_dir>/val/<class_dirs>/<images>`` and uses Resize(256) + CenterCrop(224).
    """
    root = Path(data_dir).expanduser()
    to_tensor = transforms.ToTensor()
    if dataset == "cifar10":
        return datasets.CIFAR10(root=str(root), train=False, transform=to_tensor, download=download)
    if dataset == "cifar100":
        return datasets.CIFAR100(root=str(root), train=False, transform=to_tensor, download=download)
    if dataset == "imagenet":
        val = root / "val"
        if not val.is_dir():
            raise FileNotFoundError(f"ImageNet validation directory not found: {val}")
        transform = transforms.Compose(
            [transforms.Resize(256), transforms.CenterCrop(224), to_tensor]
        )
        return datasets.ImageFolder(root=str(val), transform=transform)
    raise ValueError(f"Unknown dataset '{dataset}'. Choose from {SUPPORTED_DATASETS}")


def build_loader(
    dataset: str,
    data_dir: str,
    batch_size: int = 64,
    num_workers: int = 0,
    download: bool = False,
) -> DataLoader:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    test_set = build_dataset(dataset, data_dir, download=download)
    return DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

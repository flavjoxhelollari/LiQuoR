"""
Dataset loaders for MNIST, CIFAR-10, and STL-10 (transfer target, Table 8).

Reproducibility guarantees (answering xHCx's rebuttal follow-up: "where do the
subset indices come from?"):
  * 10k train / 3k test subsets are selected with a FIXED RNG seeded only by the
    dataset name, NOT by the model seed. Every variant and every model seed
    therefore sees the *same* images and the *same* indices. The model seed only
    affects weight init and minibatch order.
  * Few-shot fractions are nested (a 10% subset is a subset of the 50% subset),
    so Fig. 5 curves are monotone-comparable.
"""

from __future__ import annotations

import os
import warnings

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms


# A dataset-only seed (independent of the experiment seed) so the 10k/3k split
# is identical across all runs.
_SUBSET_SEED = {"MNIST": 1000, "CIFAR10": 2000, "STL10": 3000,
                "SYNTHETIC": 4000}

# Allow forcing the offline synthetic generator (e.g. CI / no-download
# environments) without editing configs.
_FORCE_SYNTHETIC = os.environ.get("LIQUOR_SYNTHETIC", "0") == "1"


class _SyntheticImages(TensorDataset):
    """Deterministic procedural images for offline pipeline verification.

    NOT a substitute for the real datasets in the paper -- it exists so the full
    train/eval/theory pipeline can be exercised end-to-end without network
    access. Each class is a distinct low-frequency pattern so a VAE+diffusion
    model has real (if simple) structure to learn.
    """

    def __init__(self, n, channels, img_size, seed, n_classes=10):
        g = torch.Generator().manual_seed(seed)
        ys = torch.randint(0, n_classes, (n,), generator=g)
        xs = torch.empty(n, channels, img_size, img_size)
        lin = torch.linspace(-1, 1, img_size)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        for i in range(n):
            c = int(ys[i])
            freq = 1.0 + c * 0.5
            phase = c * 0.6
            base = torch.sin(freq * 3.1416 * xx + phase) * \
                torch.cos(freq * 3.1416 * yy - phase)
            for ch in range(channels):
                jitter = 0.15 * torch.randn(img_size, img_size, generator=g)
                img = base * (0.6 + 0.1 * ch) + jitter
                xs[i, ch] = img.clamp(-1, 1)
        super().__init__(xs, ys)


def get_transforms(name, img_size, train=False):
    if name == "MNIST":
        mean, std = (0.5,), (0.5,)
    else:
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    ops = [transforms.Resize((img_size, img_size)), transforms.ToTensor(),
           transforms.Normalize(mean, std)]
    return transforms.Compose(ops)


def _synthetic(name, img_size):
    ch = 1 if name == "MNIST" else 3
    seed = _SUBSET_SEED.get(name, 4000)
    tr = _SyntheticImages(12000, ch, img_size, seed)
    te = _SyntheticImages(4000, ch, img_size, seed + 7)
    return tr, te


def _load_full(name, img_size, root="./data"):
    if _FORCE_SYNTHETIC or name == "SYNTHETIC":
        real_name = "MNIST" if name == "SYNTHETIC" else name
        return _synthetic(real_name, img_size)
    tf = get_transforms(name, img_size)
    try:
        if name == "MNIST":
            tr = datasets.MNIST(root, train=True, download=True, transform=tf)
            te = datasets.MNIST(root, train=False, download=True, transform=tf)
        elif name == "CIFAR10":
            tr = datasets.CIFAR10(root, train=True, download=True, transform=tf)
            te = datasets.CIFAR10(root, train=False, download=True, transform=tf)
        elif name == "STL10":
            tr = datasets.STL10(root, split="train", download=True, transform=tf)
            te = datasets.STL10(root, split="test", download=True, transform=tf)
        else:
            raise ValueError(f"Unknown dataset {name}")
    except (RuntimeError, OSError) as e:
        warnings.warn(
            f"[liquor.data] could not download {name} ({type(e).__name__}); "
            f"falling back to SYNTHETIC data for offline pipeline verification. "
            f"Results are NOT paper-comparable. Set up the real dataset to "
            f"reproduce reported numbers.")
        return _synthetic(name, img_size)
    return tr, te


def _fixed_indices(n_total, n_keep, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(n_total, generator=g)[:n_keep]


def get_dataloaders(config):
    name = config["dataset"]
    tr, te = _load_full(name, config["img_size"])
    seed = _SUBSET_SEED.get(name, 1234)

    n_train = config.get("subset_size", 10000)
    n_test = config.get("test_subset", 3000)
    if n_train and n_train < len(tr):
        tr = Subset(tr, _fixed_indices(len(tr), n_train, seed).tolist())
    if n_test and n_test < len(te):
        te = Subset(te, _fixed_indices(len(te), n_test, seed + 1).tolist())

    train_loader = DataLoader(tr, batch_size=config["ae_batch_size"], shuffle=True,
                              num_workers=config.get("num_workers", 2),
                              pin_memory=True, drop_last=False)
    test_loader = DataLoader(te, batch_size=config.get("eval_batch_size", 256),
                             shuffle=False, num_workers=config.get("num_workers", 2),
                             pin_memory=True)
    return train_loader, test_loader


def get_fewshot_loader(config, fraction):
    """Nested few-shot subset of the training set (Fig. 5a)."""
    name = config["dataset"]
    tr, _ = _load_full(name, config["img_size"])
    seed = _SUBSET_SEED.get(name, 1234)
    base = _fixed_indices(len(tr), config.get("subset_size", 10000), seed)
    keep = max(1, int(len(base) * fraction))
    sub = Subset(tr, base[:keep].tolist())
    return DataLoader(sub, batch_size=config["ae_batch_size"], shuffle=True,
                      num_workers=config.get("num_workers", 2), pin_memory=True)


def get_transfer_loader(config, n_samples):
    """STL-10 test images for CIFAR->STL transfer FID (Table 8)."""
    _, te = _load_full("STL10", config["img_size"])
    seed = _SUBSET_SEED["STL10"]
    idx = _fixed_indices(len(te), min(n_samples, len(te)), seed)
    sub = Subset(te, idx.tolist())
    return DataLoader(sub, batch_size=config.get("eval_batch_size", 256),
                      shuffle=False, num_workers=config.get("num_workers", 2))

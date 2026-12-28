"""MNIST acquisition, integrity checks, splitting and paired perturbations."""

import gzip
import hashlib
import math
import os
import struct
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

MEAN, STD = 0.1307, 0.3081
MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
# Digests are for decompressed IDX files, not a particular gzip encoding.
DIGESTS = {
    "train-images-idx3-ubyte": "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    "train-labels-idx1-ubyte": "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
    "t10k-images-idx3-ubyte": "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    "t10k-labels-idx1-ubyte": "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
}
CONDITIONS = ("clean", "noise", "rotation", "contrast", "occlusion")


def _check(data: bytes, name: str) -> bytes:
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Incorrect SHA-256 for {name}. Select a clean data directory.")
    return data


def _gunzip(stream, name: str) -> bytes:
    # Bound decompressed data to one expected file plus one sentinel byte.
    count = 60_000 if name.startswith("train") else 10_000
    size = 16 + count * 784 if "images" in name else 8 + count
    with gzip.GzipFile(fileobj=stream) as decoded:
        return _check(decoded.read(size + 1), name)


def _read(root: Path, name: str, download: bool = False) -> bytes:
    path = root / "MNIST" / "raw" / name
    if path.exists():
        return _check(path.read_bytes(), name)
    zipped = path.with_name(name + ".gz")
    if zipped.exists():
        with zipped.open("rb") as source:
            return _gunzip(source, name)
    if not download:
        raise FileNotFoundError(f"Missing {path}. Run 'python -m qml_mnist prepare' first.")
    path.parent.mkdir(parents=True, exist_ok=True)
    for base in MIRRORS:
        try:
            with urllib.request.urlopen(base + zipped.name, timeout=45) as source:
                data = _gunzip(source, name)
            break
        except (OSError, EOFError, ValueError) as error:
            last_error = error
    else:
        raise OSError(f"Could not obtain verified MNIST file {name}") from last_error
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    os.replace(temp.name, path)
    return data


def prepare(root: Path) -> dict[str, int]:
    """Download missing files, verify all digests and check exact pixel duplicates."""
    counts = {}
    seen = {}
    for part in ("train", "t10k"):
        images = _read(root, f"{part}-images-idx3-ubyte", download=True)
        _read(root, f"{part}-labels-idx1-ubyte", download=True)
        view = memoryview(images)[16:]
        fingerprints = {
            hashlib.sha256(view[i : i + 784]).digest() for i in range(0, len(view), 784)
        }
        seen[part] = fingerprints
        counts[part + "_unique_pixels"] = len(fingerprints)
    counts["cross_split_exact_matches"] = len(seen["train"] & seen["t10k"])
    return counts


def normalize(images: Tensor) -> Tensor:
    """Convert raw [0, 1] grayscale intensities to the benchmark scale."""
    return (images - MEAN) / STD


@dataclass(frozen=True)
class Samples:
    """Images in [0, 1] and integer labels, stored in original IDX order."""

    images: Tensor
    labels: Tensor

    def __len__(self) -> int:
        return len(self.labels)

    def take(self, ids: Tensor) -> "Samples":
        return Samples(self.images[ids], self.labels[ids])

    def to(self, device: torch.device) -> "Samples":
        return Samples(self.images.to(device), self.labels.to(device))


def load(root: Path, *, train: bool) -> Samples:
    """Load only the requested official partition. This function never downloads."""
    part, n = ("train", 60_000) if train else ("t10k", 10_000)
    x = _read(root, f"{part}-images-idx3-ubyte")
    y = _read(root, f"{part}-labels-idx1-ubyte")
    if struct.unpack(">4I", x[:16]) != (2051, n, 28, 28) or struct.unpack(">2I", y[:8]) != (
        2049,
        n,
    ):
        raise ValueError("Invalid MNIST IDX header")
    images = torch.from_numpy(np.frombuffer(x, dtype=np.uint8, offset=16).copy())
    labels = torch.from_numpy(np.frombuffer(y, dtype=np.uint8, offset=8).copy())
    return Samples(images.view(n, 1, 28, 28).float().div_(255.0), labels.long())


def split_ids(size: int, train_size: int, val_size: int, seed: int) -> tuple[Tensor, Tensor]:
    if min(train_size, val_size) < 1 or train_size + val_size > size:
        raise ValueError("Training and validation must be nonempty and fit the training partition")
    ids = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
    return ids[:train_size], ids[train_size : train_size + val_size]


def order(size: int, seed: int, epoch: int) -> Tensor:
    """Generate shuffles independently of model construction and evaluation."""
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed + 10_000 + epoch))


def fingerprint(tensor: Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def corrupt(images: Tensor, condition: str, seed: int) -> Tensor:
    """Return one normalized condition for the whole CPU test set.

    Use a separate random stream per condition. Call once outside the model loop.
    Randomness is generated before batching, so evaluation batch size is immaterial.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}")
    if images.device.type != "cpu":
        raise ValueError("Generate paired conditions on the CPU")
    gen = torch.Generator().manual_seed(seed + CONDITIONS.index(condition))
    n = len(images)
    if condition == "noise":
        return normalize(images) + 0.3 * torch.randn(images.shape, generator=gen)
    if condition == "rotation":
        theta = (torch.rand(n, generator=gen) * 2 - 1) * math.pi / 6
        c, s, zeros = theta.cos(), theta.sin(), torch.zeros_like(theta)
        transform = torch.stack((c, -s, zeros, s, c, zeros), dim=1).view(n, 2, 3)
        grid = F.affine_grid(transform, images.size(), align_corners=False)
        images = F.grid_sample(
            images, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
    if condition == "contrast":
        factor = 3 * torch.rand((n, 1, 1, 1), generator=gen)
        center = images.mean(dim=(-2, -1), keepdim=True)
        images = (center + (images - center) * factor).clamp(0, 1)
    if condition == "occlusion":
        top, left = torch.randint(0, 21, (2, n, 1, 1), generator=gen)
        y, x = torch.arange(28).reshape(1, 28, 1), torch.arange(28).reshape(1, 1, 28)
        area = (top <= y) & (y < top + 8) & (left <= x) & (x < left + 8)
        images = images.masked_fill(area[:, None], 0.0)
    return normalize(images)

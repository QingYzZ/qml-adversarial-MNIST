"""Architectures for paired comparisons. No model uses batch statistics."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .circuit import WIRES, QuantumMap

ORIGINAL_MODELS = ("cnn", "mlp", "frozen", "hybrid")
COMPACT_MODELS = ("cnn", "mlp57", "frozen57", "hybrid57")
MODELS = ORIGINAL_MODELS + COMPACT_MODELS[1:]
TRAINABLE_MAPS = ("mlp", "hybrid", "mlp57", "hybrid57")


class ResidualMLP(nn.Module):
    """A 57-parameter nonlinear control with a learned scalar residual."""

    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(WIRES, 7, bias=False)
        self.last = nn.Linear(7, WIRES, bias=False)
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, angles: Tensor) -> Tensor:
        hidden = torch.tanh(self.first(angles))
        return torch.tanh(self.last(hidden) + self.gain * angles)


class DigitCNN(nn.Module):
    """The original 34,622-parameter CNN with an optional channel gate."""

    def __init__(self, kind: str) -> None:
        super().__init__()
        if kind not in MODELS:
            raise ValueError(f"Unknown model {kind!r}. Choose from {MODELS}.")
        self.kind = kind
        # Allocate shared parameters before any variant-specific parameters.
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 10)
        if kind == "cnn":
            return
        self.encoder = nn.Linear(6, WIRES)
        self.readout = nn.Linear(WIRES, 6)
        if kind == "mlp":
            # 4*8 + 8 + 8*4 = 72, exactly as in the trainable circuit.
            self.transform = nn.Sequential(
                nn.Linear(WIRES, 8), nn.Tanh(), nn.Linear(8, WIRES, bias=False), nn.Tanh()
            )
        elif kind == "mlp57":
            self.transform = ResidualMLP()
        else:
            self.transform = QuantumMap(compact=kind in COMPACT_MODELS)
            if kind in ("frozen", "frozen57"):
                self.transform.requires_grad_(False)

    def scales(self, features: Tensor) -> Tensor:
        """Return one positive multiplier per image and feature channel."""
        if self.kind == "cnn":
            return features.new_ones((features.shape[0], 6))
        pooled = features.mean(dim=(-2, -1))
        angles = math.pi * torch.tanh(self.encoder(pooled))
        summary = self.transform(angles)
        return 1.0 + 0.5 * torch.tanh(self.readout(summary))

    def feature_maps(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1:] != (1, 28, 28):
            raise ValueError("Expected normalized MNIST images shaped [batch, 1, 28, 28]")
        return F.max_pool2d(F.relu(self.conv1(x)), 2)

    def classify(self, x: Tensor) -> Tensor:
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))

    def forward(self, x: Tensor) -> Tensor:
        x = self.feature_maps(x)
        if self.kind != "cnn":
            x = x * self.scales(x)[:, :, None, None]
        return self.classify(x)


def build_model(kind: str, seed: int) -> DigitCNN:
    """Isolate initialization from training order and other model constructors."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return DigitCNN(kind)


def parameter_counts(model: nn.Module) -> dict[str, int]:
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }

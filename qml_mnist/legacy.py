"""Inference-only, dependency-light replay of the archived 2025 checkpoints."""

import hashlib
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .circuit import DEPTH, WIRES, bits, simulate
from .data import fingerprint, load, normalize
from .engine import configure, score
from .models import DigitCNN

HASHES = {
    "classical_cnn": "2245e70d9eada728450af2a72168c2cbc3c2d741625e5275386aaeddd27b24ae",
    "hybrid_qnn": "341d5aa6784f30c1ff06380ca6942a5a5da854a9ceda4ad4beddc02f63be6087",
}


def load_historical(root: Path, name: str) -> dict[str, Tensor]:
    path = root / (name + ".pth")
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected historical checkpoint contents for {name}")
    return torch.load(path, map_location="cpu", weights_only=True)


def reconstruct_scale(state: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Reproduce the centered input and scalar output of the old affine stack."""
    weights = torch.stack(
        [
            state[f"QuantumNN.{family}_layers.{layer}.ops_all.{wire}.params"].reshape(3)
            for layer in range(DEPTH)
            for family in ("u3", "cu3")
            for wire in range(WIRES)
        ]
    ).reshape(DEPTH, 2, WIRES, 3)
    probs = simulate(torch.zeros(1, WIRES), weights)[0].abs().square()
    x = (0.8 * torch.tanh(0.8 * probs)).pow(0.3)
    centered = x - x.mean()
    features = torch.cat((bits().float(), centered[:, None]), dim=-1)[:, None, :]
    for layer in ("input_layer", "hidden_layers.0", "hidden_layers.1", "output_layer"):
        prefix = f"MappingNetwork.{layer}"
        features = F.linear(features, state[prefix + ".weight"], state[prefix + ".bias"])
    return features.mean(), centered


class ArchivedCNN(DigitCNN):
    """The old scale was applied before pooling. Its negative sign matters."""

    def __init__(self, state: dict[str, Tensor], scale: Tensor):
        super().__init__("cnn")
        self.load_state_dict({name: state[name] for name in self.state_dict()}, strict=True)
        self.register_buffer("scale", scale)

    def forward(self, x: Tensor) -> Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)) * self.scale, 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


@torch.inference_mode()
def replay(data: Path, archive: Path) -> dict:
    configure("cpu", 2)
    test = load(data, train=False)
    inputs = normalize(test.images)
    records = {}
    for name, sha in HASHES.items():
        state = load_historical(archive, name)
        scale = reconstruct_scale(state)[0] if name == "hybrid_qnn" else torch.tensor(1.0)
        model = ArchivedCNN(state, scale)
        metrics, pred = score(model, inputs, test.labels, 4)
        records[name] = {
            **metrics,
            "sha256": sha,
            "scale": float(scale),
            "prediction_sha256_uint8": fingerprint(pred.byte()),
        }
    return records

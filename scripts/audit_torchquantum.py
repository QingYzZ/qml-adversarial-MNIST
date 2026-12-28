"""Independent CPU audit using the unmodified 2025 classes.

Optional archival environment only. The portable 'legacy' CLI needs no
TorchQuantum or torchvision. See docs/history.md for the exact source revision.
"""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "archive" / "2025"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ARCHIVE))

from MNIST.ClassicalCNN import ClassicalCNN  # noqa: E402
from MNIST.LewHybridNN import LewHybridNN, generate_qubit_states_torch  # noqa: E402

from qml_mnist.legacy import HASHES, load_historical  # noqa: E402


def probe(model, train):
    """Run one Adam step on training examples after the test pass has finished."""
    model.train()
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    x, y = next(iter(DataLoader(train, batch_size=4, shuffle=False)))
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(model(x), y).backward()
    opt.step()
    grouped = {"QuantumNN": [], "MappingNetwork": [], "CNN": []}
    for name, p in model.named_parameters():
        key = name.partition(".")[0]
        grouped[key if key in grouped else "CNN"].append((name, p))
    stats = {}
    for key, tensors in grouped.items():
        stats[key] = {
            "parameter_tensors": len(tensors),
            "scalars": sum(p.numel() for _, p in tensors),
            "with_grad": sum(p.grad is not None for _, p in tensors),
            "changed_tensors": sum(not torch.equal(initial[name], p) for name, p in tensors),
        }

    def modulator(centered):
        features = torch.cat([generate_qubit_states_torch(4), centered[:, None]], dim=1)
        return model.MappingNetwork(features.reshape(16, 1, 5)).mean()

    q = model.QuantumNN()
    scale = modulator(q)
    gradients = torch.autograd.grad(scale, tuple(model.QuantumNN.parameters()))
    return {
        "one_step_probe": stats,
        "scale": scale.item(),
        "scale_zero_centered_input": modulator(torch.zeros_like(q)).item(),
        "without_item_max_abs_circuit_gradient": max(float(g.abs().max()) for g in gradients),
        "centered_state": q.detach().tolist(),
    }


@torch.no_grad()
def measure(model, test):
    correct, loss, predictions = 0, 0.0, []
    model.eval()
    for x, y in DataLoader(test, batch_size=4, shuffle=False):
        logits = model(x)
        pred = logits.argmax(1)
        correct += int((pred == y).sum())
        predictions.extend(pred.tolist())
        loss += F.cross_entropy(logits.double(), y, reduction="sum").item()
    return {
        "correct": correct,
        "accuracy": correct / len(test),
        "mean_ce": loss / len(test),
        "prediction_sha256_uint8": hashlib.sha256(bytes(predictions)).hexdigest(),
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    test = datasets.MNIST(args.data, train=False, download=False, transform=transform)
    train = datasets.MNIST(args.data, train=True, download=False, transform=transform)
    if (len(train), len(test)) != (60_000, 10_000):
        raise ValueError("Expected the original MNIST partitions")
    results = {}
    for name, model in [("classical_cnn", ClassicalCNN()), ("hybrid_qnn", LewHybridNN())]:
        model.load_state_dict(load_historical(ARCHIVE, name))
        record = {"sha256": HASHES[name], **measure(model, test)}
        if name == "hybrid_qnn":
            record.update(probe(model, train))
        results[name] = record
        print(name, record["correct"], "/", len(test))
    report = {
        "torch": str(torch.__version__),
        "torchvision": torchvision.__version__,
        "python": platform.python_version(),
        "device": "cpu",
        "batch_size": 4,
        "torchquantum": "57f19172981b8e1d360038a62bec53e157f3a57d",
        "source": "86160f0033fb00ab0eed84e4bfc23bc7fc342e54",
        "test_count": len(test),
        "models": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

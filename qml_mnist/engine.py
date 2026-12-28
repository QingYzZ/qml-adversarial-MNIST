"""Training and scoring primitives. Model selection never reads the test split."""

import hashlib
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Protocol
from .data import Samples, fingerprint, normalize, order
from .models import TRAINABLE_MAPS, DigitCNN, build_model, parameter_counts


def configure(device: str, threads: int) -> torch.device:
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or install a compatible wheel.")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if device == "cuda":
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    return torch.device(device)


def state_digest(model: nn.Module, *, backbone: bool = False) -> str:
    """Digest tensor contents independently of checkpoint serialization metadata."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if backbone and not name.startswith(("conv1.", "conv2.", "fc1.", "fc2.")):
            continue
        digest.update(name.encode())
        digest.update(fingerprint(tensor).encode())
    return digest.hexdigest()


@dataclass
class Metrics:
    """Sample-weighted totals, including the last partial batch."""

    count: int = 0
    correct: int = 0
    loss_sum: float = 0.0

    def add(self, logits: Tensor, labels: Tensor, mean_loss: Tensor) -> None:
        self.count += len(labels)
        self.correct += int((logits.detach().argmax(dim=1) == labels).sum())
        self.loss_sum += float(mean_loss.detach()) * len(labels)

    def result(self) -> dict:
        if not self.count:
            raise ValueError("Cannot score an empty dataset")
        if not math.isfinite(self.loss_sum):
            raise FloatingPointError("Nonfinite loss")
        return {
            "n": self.count,
            "correct": self.correct,
            "accuracy": self.correct / self.count,
            "loss": self.loss_sum / self.count,
        }


@torch.inference_mode()
def score(model: nn.Module, inputs: Tensor, labels: Tensor, batch_size: int) -> tuple[dict, Tensor]:
    """Score pre-normalized tensors. Return summary and ordered CPU predictions."""
    if len(inputs) != len(labels) or len(labels) == 0:
        raise ValueError("Expected equal nonempty image and label batches")
    model.eval()
    totals = Metrics()
    predictions = []
    for images, targets in zip(inputs.split(batch_size), labels.split(batch_size), strict=True):
        logits = model(images)
        totals.add(logits, targets, F.cross_entropy(logits.double(), targets))
        predictions.append(logits.argmax(dim=1))
    return totals.result(), torch.cat(predictions).cpu()


def _transform_values(model: DigitCNN, *, grad: bool = False) -> Tensor:
    if model.kind == "cnn":
        return torch.empty(0)
    values = []
    for p in model.transform.parameters():
        if grad and p.grad is None:
            if p.requires_grad:
                raise RuntimeError("A trainable transform tensor has no gradient")
            continue
        values.append((p.grad if grad else p).detach().flatten().cpu())
    return torch.cat(values) if values else torch.empty(0)


def fit(
    kind: str,
    seed: int,
    cfg: Protocol,
    train: Samples,
    validation: Samples,
    device: torch.device,
) -> tuple[DigitCNN, list[dict], dict]:
    """Train for exactly the configured number of epochs, keeping the final state."""
    if len(train) != cfg.train_size or len(validation) != cfg.val_size:
        raise ValueError("Dataset size does not match the protocol")
    model = build_model(kind, seed).to(device)
    common_hash = state_digest(model, backbone=True)
    original = _transform_values(model)
    opt = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.learning_rate,
        foreach=False,
    )
    train_x, val_x = normalize(train.images), normalize(validation.images)
    rows = []
    first_gradient = None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        totals = Metrics()
        indices = order(len(train), seed, epoch)
        started = time.perf_counter()
        for batch_idx, ids in enumerate(indices.to(device).split(cfg.batch_size)):
            opt.zero_grad(set_to_none=True)
            targets = train.labels[ids]
            logits = model(train_x[ids])
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            if epoch == 1 and batch_idx == 0 and kind in TRAINABLE_MAPS:
                first_gradient = float(_transform_values(model, grad=True).norm())
                if not math.isfinite(first_gradient) or first_gradient == 0:
                    raise RuntimeError(f"{kind} transform is not receiving a usable gradient")
            opt.step()
            totals.add(logits, targets, loss)
        elapsed = time.perf_counter() - started
        tr = totals.result()
        val, _ = score(model, val_x, validation.labels, cfg.eval_batch_size)
        rows.append(
            {
                "model": kind,
                "seed": seed,
                "epoch": epoch,
                "train_loss": tr["loss"],
                "train_accuracy": tr["accuracy"],
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
                "train_seconds": elapsed,
                "order_sha256": fingerprint(indices),
            }
        )
    delta = float((_transform_values(model) - original).norm()) if kind != "cnn" else None
    if kind in TRAINABLE_MAPS and (not math.isfinite(delta) or delta == 0):
        raise RuntimeError("Trainable transform did not update correctly")
    if kind in ("frozen", "frozen57") and delta != 0:
        raise RuntimeError("Frozen circuit weights changed")
    diagnostics = {
        "model": kind,
        "seed": seed,
        **parameter_counts(model),
        "steps": math.ceil(len(train) / cfg.batch_size) * cfg.epochs,
        "transform_grad_l2_first_batch": first_gradient,
        "transform_delta_l2": delta,
        "initial_backbone_sha256": common_hash,
        "final_state_sha256": state_digest(model),
    }
    return model, rows, diagnostics


def save_checkpoint(path: Path, model: DigitCNN, seed: int, cfg: Protocol) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": 1,
            "model": model.kind,
            "seed": seed,
            "protocol": cfg.as_dict(),
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "state_sha256": state_digest(model),
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[DigitCNN, int, Protocol]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != 1:
        raise ValueError("Use a new-format checkpoint. For 2025 weights run the legacy command.")
    protocol = Protocol.from_dict(payload["protocol"])
    seed, kind = payload["seed"], payload["model"]
    if seed not in protocol.seeds or kind not in protocol.models:
        raise ValueError("Model and seed must match the saved protocol")
    model = build_model(kind, seed)
    model.load_state_dict(payload["state"], strict=True)
    if state_digest(model) != payload["state_sha256"]:
        raise ValueError("Checkpoint tensor digest mismatch")
    return model.to(device).eval(), seed, protocol

"""Coordinate paired runs, persist audit trails and summarize held-out metrics."""

import csv
import json
import platform
import statistics
from pathlib import Path

import numpy as np
import torch

from .config import Protocol
from .data import CONDITIONS, DIGESTS, Samples, corrupt, fingerprint, load, split_ids
from .engine import configure, fit, load_checkpoint, save_checkpoint, score
from .models import DigitCNN
from .recovery import PreviousRun


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Empty results table")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def start_run(out: Path, cfg: Protocol, device: torch.device) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory {out} is not empty. Choose a new --out.")
    out.mkdir(exist_ok=True, parents=True)
    write_json(out / "protocol.json", cfg.as_dict())
    write_json(
        out / "environment.json",
        {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "os": platform.system(),
            "arch": platform.machine(),
            "device": str(device),
            "threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_cuda": torch.version.cuda,
            "deterministic_algorithms": True,
            "input_sha256": DIGESTS,
            "selection": "final epoch",
        },
    )


def train_runs(
    cfg: Protocol, data: Path, out: Path, device: torch.device, previous: PreviousRun | None = None
) -> list[Path]:
    """Only read the 60,000 training examples. Keep validation separate."""
    population = load(data, train=True)
    checkpoints, splits, history, diagnostics = [], [], [], []
    reused = []
    for seed in cfg.seeds:
        train_ids, val_ids = split_ids(len(population), cfg.train_size, cfg.val_size, seed)
        train, val = population.take(train_ids).to(device), population.take(val_ids).to(device)
        splits.append(
            {
                "seed": seed,
                "train_sha256": fingerprint(train_ids),
                "validation_sha256": fingerprint(val_ids),
            }
        )
        shared = None
        for kind in cfg.models:
            restored = previous.restore(kind, seed, splits[-1], device) if previous else None
            if restored is None:
                model, rows, info = fit(kind, seed, cfg, train, val, device)
            else:
                model, rows, info = restored
                reused.append({"model": kind, "seed": seed, "state": info["final_state_sha256"]})
                write_json(out / "reused.json", {"completed_models": reused})
            if shared is not None and shared != info["initial_backbone_sha256"]:
                raise RuntimeError("Mismatched backbone initialization")
            shared = info["initial_backbone_sha256"]
            checkpoint = out / "checkpoints" / f"{kind}-{seed}.pt"
            save_checkpoint(checkpoint, model, seed, cfg)
            checkpoints.append(checkpoint)
            history.extend(rows)
            diagnostics.append(info)
            write_csv(out / "history.csv", history)
            write_csv(out / "diagnostics.csv", diagnostics)
            write_csv(out / "splits.csv", splits)
            acc = float(rows[-1]["val_accuracy"])
            note = " (restored)" if restored else ""
            print(f"seed {seed:>3}  {kind:<7}  validation {acc:.2%}{note}", flush=True)
    return checkpoints


def summarize(rows: list[dict]) -> list[dict]:
    """Report sample SD over seeds and paired accuracy differences in points."""
    index = {(r["seed"], r["condition"], r["model"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate result for a seed, condition and model")
    seeds = sorted({r["seed"] for r in rows})
    models = list(dict.fromkeys(r["model"] for r in rows))
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    summary = []
    for condition in conditions:
        for kind in models:
            group = [index[seed, condition, kind] for seed in seeds]
            for seed, record in zip(seeds, group, strict=True):
                if record["input_sha256"] != index[seed, condition, models[0]]["input_sha256"]:
                    raise ValueError("Unpaired test tensors")
            acc = [100 * v["accuracy"] for v in group]
            row = {
                "condition": condition,
                "model": kind,
                "seeds": len(seeds),
                "mean_pct": statistics.mean(acc),
                "sd_pp": statistics.stdev(acc) if len(acc) > 1 else None,
                "mean_loss": statistics.mean(r["loss"] for r in group),
            }
            if "cnn" in models:
                diffs = [
                    100 * (r["accuracy"] - index[r["seed"], condition, "cnn"]["accuracy"])
                    for r in group
                ]
                row.update(
                    vs_cnn_pp=statistics.mean(diffs),
                    paired_sd_pp=statistics.stdev(diffs) if len(diffs) > 1 else None,
                )
            summary.append(row)
    return summary


def evaluate_models(
    models: list[tuple[DigitCNN, int]],
    cfg: Protocol,
    test: Samples,
    device: torch.device,
    conditions: tuple[str, ...] = CONDITIONS,
) -> tuple[list[dict], dict]:
    """Materialize each test condition once for every architecture and training seed."""
    if len(test) < cfg.test_size:
        raise ValueError("Test partition is smaller than the requested evaluation")
    labels = test.labels[: cfg.test_size].to(device)
    rows, matrices = [], {}
    for condition in conditions:
        inputs = corrupt(test.images[: cfg.test_size], condition, cfg.corruption_seed)
        digest = fingerprint(inputs)
        inputs = inputs.to(device)
        for model, seed in models:
            metrics, predictions = score(model, inputs, labels, cfg.eval_batch_size)
            rows.append(
                {
                    "model": model.kind,
                    "seed": seed,
                    "condition": condition,
                    **metrics,
                    "input_sha256": digest,
                    "prediction_sha256": fingerprint(predictions.byte()),
                }
            )
            if condition == "clean":
                pairs = labels.cpu() * 10 + predictions
                matrices[f"{model.kind}-{seed}"] = (
                    torch.bincount(pairs, minlength=100).reshape(10, 10).tolist()
                )
    return rows, matrices


def run(
    cfg: Protocol,
    data: Path,
    out: Path,
    device_name: str,
    *,
    train_only: bool = False,
    resume_from: Path | None = None,
) -> None:
    device = configure(device_name, cfg.threads)
    start_run(out, cfg, device)
    previous = PreviousRun(resume_from, out, cfg) if resume_from is not None else None
    paths = train_runs(cfg, data, out, device, previous)
    if train_only:
        return
    # Reload the saved states before consulting the test partition.
    models = [load_checkpoint(p, device)[:2] for p in paths]
    rows, matrices = evaluate_models(models, cfg, load(data, train=False), device)
    summary = summarize(rows)
    write_csv(out / "test.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_json(out / "confusion.json", matrices)
    for row in summary:
        if row["condition"] == "clean":
            print(f"{row['model']:<7}  clean test {row['mean_pct']:.3f}%  ({row['seeds']} seeds)")

"""Offline consistency checks for the small, versioned run records."""

import csv
import json
import math
import re
from itertools import product
from pathlib import Path

import torch

from .config import Protocol
from .data import CONDITIONS, DIGESTS, fingerprint, order, split_ids
from .engine import load_checkpoint, state_digest
from .experiment import summarize
from .models import TRAINABLE_MAPS, build_model, parameter_counts

TABLES = ("splits", "history", "diagnostics", "test", "summary")


def read_table(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def finite(x: str, upper: float = float("inf")) -> bool:
    return math.isfinite(float(x)) and 0 <= float(x) <= upper


@torch.no_grad()
def _reference_backbone_digest(seed: int) -> str:
    """Reconstruct the Linux reference's single-rounding uniform initialization."""
    model = build_model("cnn", seed)
    rng = torch.Generator().manual_seed(seed)
    for layer in model.children():
        bound = 1 / math.sqrt(layer.weight[0].numel())
        for param in layer.parameters():
            # Center the uniform draw before scaling. Rounding 2*bound*u first
            # can change the low bits when a build uses separate multiply/add.
            param.uniform_(0, 1, generator=rng).mul_(2).sub_(1).mul_(bound)
    return state_digest(model, backbone=True)


def _check_run(root: Path) -> tuple[dict, dict]:
    protocol = Protocol.read(root / "protocol.json")
    env = json.loads((root / "environment.json").read_text(encoding="utf-8"))
    require(env["input_sha256"] == DIGESTS, "Unexpected dataset digests")
    require(env["selection"] == "final epoch", "Unexpected checkpoint policy")
    tables = {k: read_table(root / (k + ".csv")) for k in TABLES}
    seeds, models = protocol.seeds, protocol.models
    expected = set(product(seeds, models))
    history, diagnostics = tables["history"], tables["diagnostics"]
    require(len(tables["splits"]) == len(seeds), "Missing or extra splits")
    require({int(r["seed"]) for r in tables["splits"]} == set(seeds), "Wrong split seeds")
    for row in tables["splits"]:
        ids = split_ids(60_000, protocol.train_size, protocol.val_size, int(row["seed"]))
        require(row["train_sha256"] == fingerprint(ids[0]), "Unexpected training indices")
        require(row["validation_sha256"] == fingerprint(ids[1]), "Unexpected validation indices")

    runs = {(int(r["seed"]), r["model"]) for r in diagnostics}
    require(runs == expected and len(runs) == len(diagnostics), "Incomplete or duplicate models")
    hashes = {s: state_digest(build_model("cnn", s), backbone=True) for s in seeds}
    if env["os"] == "Linux" and any(
        hashes[int(r["seed"])] != r["initial_backbone_sha256"] for r in diagnostics
    ):
        # Require one exact initialization convention across all models and seeds.
        hashes = {s: _reference_backbone_digest(s) for s in seeds}
    counts = {k: parameter_counts(build_model(k, 0)) for k in models}
    for row in diagnostics:
        kind = row["model"]
        seed = int(row["seed"])
        require(hashes[seed] == row["initial_backbone_sha256"], "Unexpected initial backbone")
        for key in ("initial_backbone_sha256", "final_state_sha256"):
            require(bool(re.fullmatch("[0-9a-f]{64}", row[key])), f"Malformed {key}")
        for field, value in counts[kind].items():
            require(int(row[field]) == value, "Parameter count differs from source")
        steps = math.ceil(protocol.train_size / protocol.batch_size) * protocol.epochs
        require(int(row["steps"]) == steps, "Optimizer step count is inconsistent")
        if kind in TRAINABLE_MAPS:
            for key in ("transform_grad_l2_first_batch", "transform_delta_l2"):
                require(finite(row[key]) and float(row[key]) > 0, f"Invalid {kind} {key}")
        if kind in ("frozen", "frozen57"):
            require(float(row["transform_delta_l2"]) == 0, "Frozen circuit changed")
    epochs = range(1, protocol.epochs + 1)
    target_epochs = set(product(seeds, models, epochs))
    recorded = {(int(r["seed"]), r["model"], int(r["epoch"])) for r in history}
    require(recorded == target_epochs and len(history) == len(recorded), "Bad epoch coverage")
    orders = {
        (s, e): fingerprint(order(protocol.train_size, s, e)) for s, e in product(seeds, epochs)
    }
    for row in history:
        key = int(row["seed"]), int(row["epoch"])
        require(row["order_sha256"] == orders[key], "Unexpected minibatch order")
        for split, n in (("train", protocol.train_size), ("val", protocol.val_size)):
            require(finite(row[split + "_loss"]), "Invalid loss")
            require(finite(row[split + "_accuracy"], 1), "Invalid accuracy")
            correct = float(row[split + "_accuracy"]) * n
            require(abs(correct - round(correct)) < 1e-8, "Inconsistent accuracy denominator")
        require(finite(row.pop("train_seconds")), "Invalid epoch duration")

    matrices = json.loads((root / "confusion.json").read_text(encoding="utf-8"))
    require(set(matrices) == {f"{m}-{s}" for s, m in runs}, "Incorrect confusion matrix keys")
    results = tables["test"]
    tested = {(int(r["seed"]), r["model"], r["condition"]) for r in results}
    require(
        tested == set(product(seeds, models, CONDITIONS)) and len(tested) == len(results),
        "Incomplete or duplicate evaluations",
    )
    inputs = {}
    label_counts = None
    converted = []
    for row in results:
        n, correct = int(row["n"]), int(row["correct"])
        require(n == protocol.test_size and 0 <= correct <= n, "Incorrect test denominator")
        require(correct / n == float(row["accuracy"]) and finite(row["loss"]), "Bad test metrics")
        inputs.setdefault(row["condition"], row["input_sha256"])
        require(inputs[row["condition"]] == row["input_sha256"], "Unpaired input tensors")
        for field in ("input_sha256", "prediction_sha256"):
            require(bool(re.fullmatch("[0-9a-f]{64}", row[field])), "Malformed test digest")
        if row["condition"] == "clean":
            matrix = matrices[f"{row['model']}-{row['seed']}"]
            require(
                len(matrix) == 10 and all(len(line) == 10 for line in matrix), "Bad matrix shape"
            )
            require(
                all(type(x) is int and x >= 0 for line in matrix for x in line), "Invalid count"
            )
            require(sum(map(sum, matrix)) == n, "Incorrect confusion matrix total")
            require(sum(matrix[i][i] for i in range(10)) == correct, "Incorrect matrix diagonal")
            counts_for_model = list(map(sum, matrix))
            if label_counts is None:
                label_counts = counts_for_model
            require(counts_for_model == label_counts, "Test label counts differ by model")
        converted.append(
            {
                **row,
                "seed": int(row["seed"]),
                "accuracy": float(row["accuracy"]),
                "loss": float(row["loss"]),
            }
        )
    computed = summarize(converted)
    require(len(tables["summary"]) == len(computed), "Summary coverage mismatch")
    for actual, target in zip(tables["summary"], computed, strict=True):
        require(actual.keys() == target.keys(), "Summary fields differ")
        for field, value in target.items():
            if isinstance(value, float):
                require(
                    math.isclose(float(actual[field]), value, rel_tol=1e-12, abs_tol=1e-12),
                    f"Invalid {field}",
                )
            else:
                require(actual[field] == ("" if value is None else str(value)), f"Invalid {field}")
    metadata = {
        "models_trained": len(diagnostics),
        "epochs_logged": len(history),
        "evaluations": len(results),
        "examples_per_condition": protocol.test_size,
    }
    return metadata, {"protocol": protocol.as_dict(), **tables, "confusion": matrices}


def check_states(root: Path, measurements: dict, seed: int | None) -> int:
    """Match trusted local checkpoints to their independent diagnostics records."""
    cfg = Protocol.from_dict(measurements["protocol"])
    require(seed is None or seed in cfg.seeds, "Seed absent from run")
    checked = 0
    for row in measurements["diagnostics"]:
        kind, recorded_seed = row["model"], int(row["seed"])
        if seed is not None and recorded_seed != seed:
            continue
        path = root / "checkpoints" / f"{kind}-{recorded_seed}.pt"
        model, saved_seed, stored = load_checkpoint(path, torch.device("cpu"))
        require(
            cfg == stored
            and model.kind == kind
            and recorded_seed == saved_seed
            and state_digest(model) == row["final_state_sha256"],
            f"Checkpoint does not match {kind} seed {recorded_seed}",
        )
        checked += 1
    return checked


def verify(
    root: Path, against: Path | None = None, *, checkpoints: bool = False, seed: int | None = None
) -> dict:
    """Verify one run, optionally comparing all numerics except elapsed times."""
    info, measurements = _check_run(root)
    if checkpoints or seed is not None:
        info["checkpoints_verified"] = check_states(root, measurements, seed)
    if against is not None:
        _, other = _check_run(against)
        for name, data in measurements.items():
            require(data == other[name], f"Rerun differs in {name}")
        info["exact_rerun_excluding_timing_and_environment"] = True
    return {"verified": True, **info}

"""Reuse complete model records from a trusted local run, without editing it."""

import csv
import json
from pathlib import Path

import torch

from .config import Protocol
from .data import fingerprint, order
from .engine import load_checkpoint, state_digest


def _table(directory: Path, name: str) -> list[dict]:
    with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class PreviousRun:
    """Recover complete model/seed pairs only. Incomplete training restarts at epoch one."""

    def __init__(self, source: Path, target: Path, cfg: Protocol):
        self.source = source
        self.cfg = cfg
        if Protocol.read(source / "protocol.json") != cfg:
            raise ValueError("Previous run has a different protocol")

        def environment(root):
            return json.loads((root / "environment.json").read_text(encoding="utf-8"))

        if environment(source) != environment(target):
            raise ValueError("Previous run has a different environment or device")
        self.history = _table(source, "history")
        self.splits = _table(source, "splits")
        diagnostics = _table(source, "diagnostics")
        self.records = {(r["model"], int(r["seed"])): r for r in diagnostics}
        if len(diagnostics) != len(self.records):
            raise ValueError("Duplicate previous model records")

    def restore(self, kind: str, seed: int, split: dict, device: torch.device):
        info = self.records.get((kind, seed))
        if info is None:
            return None
        if [r for r in self.splits if int(r["seed"]) == seed] != [{**split, "seed": str(seed)}]:
            raise ValueError("Previous run has different split indices")
        rows = [r for r in self.history if r["model"] == kind and int(r["seed"]) == seed]
        if [int(r["epoch"]) for r in rows] != list(range(1, self.cfg.epochs + 1)):
            raise ValueError("Previous model record has incomplete history")
        for epoch, row in enumerate(rows, 1):
            if row["order_sha256"] != fingerprint(order(self.cfg.train_size, seed, epoch)):
                raise ValueError("Previous run has a different minibatch order")
        path = self.source / "checkpoints" / f"{kind}-{seed}.pt"
        model, saved_seed, protocol = load_checkpoint(path, device)
        if (
            protocol != self.cfg
            or saved_seed != seed
            or model.kind != kind
            or state_digest(model) != info["final_state_sha256"]
        ):
            raise ValueError("Previous checkpoint does not match its training record")
        return model, rows, info

"""An explicit, versioned protocol for training and evaluation."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .models import MODELS


@dataclass(frozen=True)
class Protocol:
    seeds: tuple[int, ...]
    models: tuple[str, ...]
    train_size: int
    val_size: int
    test_size: int
    epochs: int
    batch_size: int
    learning_rate: float
    corruption_seed: int
    eval_batch_size: int = 256
    threads: int = 2

    def __post_init__(self) -> None:
        for field in (
            "train_size",
            "val_size",
            "test_size",
            "epochs",
            "batch_size",
            "eval_batch_size",
            "threads",
        ):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if self.train_size + self.val_size > 60_000 or self.test_size > 10_000:
            raise ValueError("Requested samples exceed the official partitions")
        if (
            not self.models
            or not set(self.models).issubset(MODELS)
            or len(set(self.models)) != len(self.models)
        ):
            raise ValueError(f"Set models to distinct members of {MODELS}")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Supply unique training seeds")
        if any(
            type(s) is not int or not 0 <= s < 2**31 for s in (*self.seeds, self.corruption_seed)
        ):
            raise ValueError("Seeds must be nonnegative 31-bit integers")
        if (
            type(self.learning_rate) not in (int, float)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be positive and finite")

    @classmethod
    def from_dict(cls, config: dict) -> "Protocol":
        return cls(**{**config, "models": tuple(config["models"]), "seeds": tuple(config["seeds"])})

    @classmethod
    def read(cls, path: Path) -> "Protocol":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def as_dict(self) -> dict:
        return asdict(self)

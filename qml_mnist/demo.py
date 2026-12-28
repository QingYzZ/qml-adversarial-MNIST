"""Export a single local HTML document with four verified PyTorch state dicts."""

import base64
import json
from pathlib import Path

import torch

from .config import Protocol
from .data import MEAN, STD
from .engine import load_checkpoint, state_digest
from .models import COMPACT_MODELS, ORIGINAL_MODELS
from .verify import read_table, verify

WEB = Path(__file__).with_name("web")


def make_payload(run: Path, seed: int | None) -> dict:
    verify(run)
    cfg = Protocol.read(run / "protocol.json")
    seed = cfg.seeds[0] if seed is None else seed
    family = COMPACT_MODELS if "hybrid57" in cfg.models else ORIGINAL_MODELS
    if not set(family).issubset(cfg.models) or seed not in cfg.seeds:
        raise ValueError("The demo needs all four models and a seed included in the run")
    expected = {
        r["model"]: r["final_state_sha256"]
        for r in read_table(run / "diagnostics.csv")
        if int(r["seed"]) == seed
    }
    weights = {}
    for kind in family:
        ck = run / "checkpoints" / f"{kind}-{seed}.pt"
        model, used_seed, protocol = load_checkpoint(ck, torch.device("cpu"))
        if (
            model.kind != kind
            or seed != used_seed
            or cfg != protocol
            or state_digest(model) != expected[kind]
        ):
            raise ValueError(f"State does not match the recorded run for {kind}")
        tensors = model.state_dict()
        if kind in ("hybrid57", "frozen57"):
            tensors["transform.weights"] = model.transform.expanded_weights()
        weights[kind] = {
            name: base64.b64encode(p.detach().numpy().astype("<f4").tobytes()).decode("ascii")
            for name, p in tensors.items()
        }
    return {
        "weights": weights,
        "seed": seed,
        "mean": MEAN,
        "std": STD,
        "protocol": cfg.as_dict(),
        "clean": {
            row["model"]: float(row["mean_pct"])
            for row in read_table(run / "summary.csv")
            if row["condition"] == "clean"
        },
    }


def export_html(run: Path, destination: Path, seed: int | None = None) -> None:
    """Embed only weights and numeric metadata. No example images or user paths."""
    if destination.suffix.lower() != ".html" or destination.exists():
        raise ValueError("Choose a new .html file for --out")
    data = json.dumps(make_payload(run, seed), separators=(",", ":"), allow_nan=False)
    template = (WEB / "index.html").read_text(encoding="utf-8")
    for name in ("inference", "ui"):
        script = (WEB / (name + ".js")).read_text(encoding="utf-8")
        template = template.replace(f"/* {name} */", script)
    template = template.replace("/* payload */", data.replace("<", "\\u003c"))
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(template, encoding="utf-8")

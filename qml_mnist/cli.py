"""Command line interface. Downloads are opt-in and limited to prepare."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .config import Protocol
from .data import CONDITIONS, load, normalize, prepare
from .engine import configure, load_checkpoint
from .experiment import evaluate_models, run
from .legacy import replay
from .models import MODELS


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="qml-mnist", description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--data", type=Path, default=Path("data"), help="Parent of MNIST/raw")
    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    sub.add_parser("prepare", parents=[data], help="Verify MNIST or download missing files")
    for cmd, help_text in [
        ("run", "Train a paired comparison and evaluate final checkpoints"),
        ("train", "Train a single model without opening the test partition"),
    ]:
        p = sub.add_parser(cmd, parents=[data, device], help=help_text)
        p.add_argument("--config", type=Path, default=Path("configs/benchmark.json"))
        p.add_argument("--out", type=Path, required=True, help="A new or empty directory")
        if cmd == "train":
            p.add_argument(
                "--model", choices=MODELS, help="Default to the configured hybrid or first model"
            )
            p.add_argument("--seed", type=int, help="Override the first configured seed")
        else:
            p.add_argument(
                "--resume-from",
                type=Path,
                help="Reuse complete model records from a trusted run in the same environment",
            )
    saved = argparse.ArgumentParser(add_help=False)
    saved.add_argument("--checkpoint", type=Path, required=True)
    check = sub.add_parser("evaluate", parents=[data, device, saved], help="Score a saved model")
    check.add_argument("--condition", choices=(*CONDITIONS, "all"), default="clean")
    infer = sub.add_parser("predict", parents=[data, device, saved], help="Predict a single digit")
    src = infer.add_mutually_exclusive_group(required=True)
    src.add_argument("--index", type=int, help="Index in the official test partition")
    src.add_argument("--image", type=Path, help="Centered light digit on a dark background")
    infer.add_argument("--invert", action="store_true", help="Invert a dark-on-light image")
    legacy = sub.add_parser("legacy", parents=[data], help="Re-score the historical weights on CPU")
    legacy.add_argument("--archive", type=Path, default=Path("archive/2025"))
    plots = sub.add_parser("plot", help="Plot metrics from a completed run")
    plots.add_argument("--run", type=Path, required=True)
    plots.add_argument("--out", type=Path)
    diagrams = sub.add_parser("diagrams", help="Draw architecture and circuit diagrams")
    diagrams.add_argument("--out", type=Path, default=Path("docs/figures"))
    demo = sub.add_parser("demo", help="Export an offline handwriting demo from four checkpoints")
    demo.add_argument("--run", type=Path, required=True)
    demo.add_argument("--out", type=Path, required=True)
    demo.add_argument("--seed", type=int, help="Default to the first seed in the protocol")
    audit = sub.add_parser("verify", help="Check recorded results or compare a rerun")
    audit.add_argument("--run", type=Path, required=True)
    audit.add_argument("--against", type=Path)
    audit.add_argument("--checkpoints", action="store_true", help="Also verify all weight files")
    audit.add_argument("--seed", type=int, help="Also verify weight files for just this seed")
    math_check = sub.add_parser(
        "audit", parents=[data], help="Check circuit rank and validation interventions"
    )
    math_check.add_argument(
        "--run", type=Path, required=True, help="A complete run with checkpoints"
    )
    math_check.add_argument("--out", type=Path, required=True, help="A new JSON file")
    math_check.add_argument("--seed", type=int, help="Audit just one saved seed")
    return root


def read_image(path: Path, invert: bool) -> torch.Tensor:
    """Resize to the MNIST canvas. The caller is responsible for centering the digit."""
    with Image.open(path) as im:
        gray = ImageOps.exif_transpose(im).convert("L")
        if invert:
            gray = ImageOps.invert(gray)
        canvas = ImageOps.pad(gray, (28, 28), method=Image.Resampling.LANCZOS, color=0)
        return torch.from_numpy(np.array(canvas, copy=True)).view(1, 1, 28, 28).float() / 255.0


@torch.inference_mode()
def infer(args: argparse.Namespace) -> dict | list:
    device = configure(args.device, 2)
    model, seed, cfg = load_checkpoint(args.checkpoint, device)
    torch.set_num_threads(cfg.threads)
    if args.command == "evaluate":
        conditions = CONDITIONS if args.condition == "all" else (args.condition,)
        rows, _ = evaluate_models(
            [(model, seed)], cfg, load(args.data, train=False), device, conditions
        )
        return rows
    info = {"model": model.kind, "seed": seed}
    if args.index is not None:
        if args.invert:
            raise ValueError("--invert requires --image")
        if not 0 <= args.index < 10_000:
            raise ValueError("--index must be between 0 and 9999")
        test = load(args.data, train=False)
        inputs = test.images[args.index : args.index + 1]
        info.update(test_index=args.index, label=int(test.labels[args.index]))
    else:
        inputs = read_image(args.image, args.invert)
    probs = model(normalize(inputs).to(device)).softmax(dim=1)[0]
    values, indices = probs.topk(3)
    info["top3"] = [
        {"digit": int(i), "probability": float(p)} for i, p in zip(indices, values, strict=True)
    ]
    return info


def main(argv: list[str] | None = None) -> None:
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args.data)
        elif args.command in ("train", "run"):
            cfg = Protocol.read(args.config)
            if args.command == "train":
                seed = cfg.seeds[0] if args.seed is None else args.seed
                default = next((m for m in cfg.models if m.startswith("hybrid")), cfg.models[0])
                cfg = replace(cfg, models=(args.model or default,), seeds=(seed,))
            run(
                cfg,
                args.data,
                args.out,
                args.device,
                train_only=args.command == "train",
                resume_from=getattr(args, "resume_from", None),
            )
            return
        elif args.command in ("evaluate", "predict"):
            result = infer(args)
        elif args.command == "legacy":
            result = replay(args.data, args.archive)
        elif args.command == "plot":
            from .plots import plot_run

            plot_run(args.run, args.out or args.run / "figures")
            return
        elif args.command == "audit":
            from .mathematics import audit

            audit(args.run, args.data, args.out, args.seed)
            return
        elif args.command == "demo":
            from .demo import export_html

            export_html(args.run, args.out, args.seed)
            return
        elif args.command == "diagrams":
            from .diagrams import draw

            draw(args.out)
            return
        else:
            from .verify import verify

            result = verify(args.run, args.against, checkpoints=args.checkpoints, seed=args.seed)
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, FloatingPointError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))

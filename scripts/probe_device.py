"""Trace a single Adam update before and after a device transfer in the old model.

Run only in the optional archival environment. This reads four training samples,
modifies only in-memory models and never scores the test set.
"""

import argparse
import json
from pathlib import Path

import torch
from audit_torchquantum import ARCHIVE, ClassicalCNN, LewHybridNN, load_historical
from torch.nn import functional as F

from qml_mnist.data import load, normalize


def probe(name, factory, inputs, targets, move_first):
    model = factory()
    model.load_state_dict(load_historical(ARCHIVE, name))
    if move_first:
        model.to(inputs.device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    if not move_first:
        model.to(inputs.device)
    tracked = {id(p) for group in opt.param_groups for p in group["params"]}
    live = list(model.named_parameters())
    before = {k: p.detach().clone() for k, p in live}
    model.train()
    opt.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    opt.step()
    stats = {}
    for key, p in live:
        group = key.split(".")[0] if key.startswith(("QuantumNN.", "MappingNetwork.")) else "CNN"
        row = stats.setdefault(group, dict(tensors=0, tracked=0, with_grad=0, updated=0))
        row["tensors"] += 1
        row["tracked"] += int(id(p) in tracked)
        row["with_grad"] += int(p.grad is not None)
        row["updated"] += int(not torch.equal(p, before[key]))
    return {"loss_before_step": float(loss.detach()), "groups": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    torch.set_num_threads(1)
    torch.manual_seed(7)
    train = load(args.data, train=True)
    x = normalize(train.images[:4]).to(args.device)
    y = train.labels[:4].to(args.device)
    report = {
        "torch": str(torch.__version__),
        "device": args.device,
        "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "data": "official MNIST training indices 0 through 3",
        "models": {},
    }
    for name, factory in [("classical_cnn", ClassicalCNN), ("hybrid_qnn", LewHybridNN)]:
        report["models"][name] = {
            "optimizer_first": probe(name, factory, x, y, False),
            "move_first": probe(name, factory, x, y, True),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

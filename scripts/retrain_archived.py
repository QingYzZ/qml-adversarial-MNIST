"""Run the archived training.py byte-for-byte in a new directory, on CPU only."""

import argparse
import json
import os
import random
import runpy
import sys
from pathlib import Path


def main():
    # Configure the archived script before importing it or initializing CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MPLBACKEND"] = "Agg"
    sys.dont_write_bytecode = True

    import numpy as np
    import torch
    from audit_torchquantum import ARCHIVE, measure
    from torchvision import datasets

    from qml_mnist.data import DIGESTS, _read, fingerprint
    from qml_mnist.engine import state_digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    out = args.out.resolve()
    # The original script writes fixed filenames. Reserve a brand-new directory.
    out.mkdir(parents=True, exist_ok=False)
    raw = out / "data" / "MNIST" / "raw"
    raw.mkdir(parents=True)
    for name in DIGESTS:
        (raw / name).write_bytes(_read(args.data, name))

    torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    original_cwd = Path.cwd()
    try:
        os.chdir(out)
        state = runpy.run_path(str(ARCHIVE / "training.py"), run_name="__main__")
    finally:
        os.chdir(original_cwd)
    test = datasets.MNIST(out / "data", train=False, transform=state["transform"], download=False)
    info = {
        "seed": args.seed,
        "device": "cpu",
        "torch": str(torch.__version__),
        "train_size": state["num_train"],
        "batch_size": state["batch_size"],
        "learning_rate": state["learning_rate"],
        "epochs": state["num_epochs"],
        "train_split_sha256": fingerprint(torch.tensor(state["train_dataset"].indices)),
        "models": {},
    }
    for name, suffix in (("hybrid_qnn", "q"), ("classical_cnn", "c")):
        model = state[f"model_{suffix}"]
        model.eval()
        record = {
            "online_training_loss": state[f"loss_{suffix}"],
            "online_training_accuracy": state[f"acc_{suffix}"],
            "final_state_sha256": state_digest(model),
            "clean_test": measure(model, test),
        }
        info["models"][name] = record
        print(name, record["clean_test"]["correct"], "/", len(test))
    (out / "retraining.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

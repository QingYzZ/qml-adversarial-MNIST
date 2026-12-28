"""Re-score both archived checkpoints on identical modern corruption tensors."""

import argparse
import platform
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qml_mnist.data import CONDITIONS, corrupt, fingerprint, load  # noqa: E402
from qml_mnist.engine import configure, score  # noqa: E402
from qml_mnist.experiment import write_json  # noqa: E402
from qml_mnist.legacy import HASHES, ArchivedCNN, load_historical, reconstruct_scale  # noqa: E402


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    configure("cpu", 2)
    sample = load(args.data, train=False)
    models = {}
    for name in HASHES:
        state = load_historical(ROOT / "archive" / "2025", name)
        scale = reconstruct_scale(state)[0] if name == "hybrid_qnn" else torch.tensor(1.0)
        models[name] = ArchivedCNN(state, scale).eval()
    result = {
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "device": "cpu",
        "batch_size": 256,
        "base_seed": 2025,
        "checkpoint_sha256": HASHES,
        "conditions": {},
    }
    for condition in CONDITIONS:
        inputs = corrupt(sample.images, condition, result["base_seed"])
        row = {"input_sha256": fingerprint(inputs)}
        correct = {}
        for name, model in models.items():
            metrics, pred = score(model, inputs, sample.labels, result["batch_size"])
            row[name] = {**metrics, "prediction_sha256_uint8": fingerprint(pred.byte())}
            correct[name] = pred == sample.labels
        c, h = correct["classical_cnn"], correct["hybrid_qnn"]
        row["both_correct"] = int((c & h).sum())
        row["classical_only_correct"] = int((c & ~h).sum())
        row["hybrid_only_correct"] = int((~c & h).sum())
        row["both_incorrect"] = int((~c & ~h).sum())
        result["conditions"][condition] = row
        print(condition, "CNN", int(c.sum()), "hybrid", int(h.sum()))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_json(args.out, result)


if __name__ == "__main__":
    main()

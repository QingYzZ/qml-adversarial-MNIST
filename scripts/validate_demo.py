"""Compare the exported JavaScript forward pass with a CPU PyTorch replay."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qml_mnist.data import load, normalize  # noqa: E402
from qml_mnist.demo import export_html  # noqa: E402
from qml_mnist.engine import configure, load_checkpoint  # noqa: E402
from qml_mnist.experiment import write_json  # noqa: E402
from qml_mnist.verify import read_table  # noqa: E402


@torch.inference_mode()
def compare(run: Path, data: Path, seed: int | None, node: str) -> dict:
    device = configure("cpu", 1)
    sample = load(data, train=False)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        html = folder / "demo.html"
        export_html(run, html, seed)
        rendered = html.read_text(encoding="utf-8")
        marker = '<script id="payload" type="application/json">'
        payload = json.loads(rendered.split(marker)[1].split("</script>")[0])
        n = payload["protocol"]["test_size"]
        seed = int(payload["seed"])
        images = sample.images[:n]
        (folder / "pixels.u8").write_bytes(images.mul(255).round().byte().numpy().tobytes())
        (folder / "labels.u8").write_bytes(sample.labels[:n].byte().numpy().tobytes())
        inputs = normalize(images)
        logits = {}
        for kind in payload["weights"]:
            model, _, cfg = load_checkpoint(run / "checkpoints" / f"{kind}-{seed}.pt", device)
            output = torch.cat([model(x) for x in inputs.split(cfg.eval_batch_size)])
            logits[kind] = output.tolist()
        write_json(folder / "logits.json", logits)
        result = subprocess.run(
            [node, str(ROOT / "scripts" / "validate_demo.cjs"), str(folder)],
            text=True,
            check=True,
            stdout=subprocess.PIPE,
        )
        report = json.loads(result.stdout)
    expected = {
        row["model"]: row["prediction_sha256"]
        for row in read_table(run / "test.csv")
        if row["condition"] == "clean" and int(row["seed"]) == seed
    }
    for name, stats in report["models"].items():
        stats["matches_recorded_predictions"] = expected[name] == stats["prediction_sha256_uint8"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    node = shutil.which("node")
    if node is None:
        parser.error("Node.js is required for this optional cross-check")
    if args.out.exists():
        parser.error("Choose a new output file")
    result = compare(args.run, args.data, args.seed, node)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_json(args.out, result)
    print(json.dumps(result, indent=2))
    if any(r["max_abs_logit_error"] > 1e-4 for r in result["models"].values()):
        raise SystemExit("JavaScript vs PyTorch logit tolerance exceeded")


if __name__ == "__main__":
    main()

"""Validate checked-in experiment records and the offline demo without network access."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from qml_mnist import cli
from qml_mnist.config import Protocol
from qml_mnist.demo import WEB, export_html, make_payload
from qml_mnist.engine import load_checkpoint
from qml_mnist.verify import read_table, verify

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "run", ["benchmark", "original-budget", "full", "compact", "gpu-full", "gpu-compact"]
)
def test_published_tables_and_configuration(run):
    folder = ROOT / "results" / run
    cfg = Protocol.read(folder / "protocol.json")
    assert cfg == Protocol.read(ROOT / "configs" / f"{run.removeprefix('gpu-')}.json")
    available = run in {"full", "compact"}
    report = verify(folder, seed=7 if available else None)
    assert report["models_trained"] == len(cfg.seeds) * len(cfg.models)
    if available:
        assert report["checkpoints_verified"] == len(cfg.models)


@pytest.mark.parametrize(("run", "kind"), [("full", "hybrid"), ("compact", "hybrid57")])
def test_single_model_default_tracks_config(run, kind, tmp_path, monkeypatch):
    requested = []

    def collect(cfg, data, out, device, *, train_only, resume_from):
        assert resume_from is None
        requested.append((cfg.models, cfg.seeds, train_only))

    monkeypatch.setattr(cli, "run", collect)
    cfg = ROOT / "configs" / f"{run}.json"
    cli.main(["train", "--config", str(cfg), "--out", str(tmp_path)])
    assert requested == [((kind,), (7,), True)]


@pytest.mark.parametrize("run", ["full", "compact"])
def test_standalone_demo(run, tmp_path):
    folder = ROOT / "results" / run
    target = tmp_path / "digits.html"
    export_html(folder, target)
    page = target.read_text(encoding="utf-8")
    if run == "full":
        assert page == (ROOT / "demo" / "MNIST-Lab.html").read_text(encoding="utf-8")
    assert "connect-src 'none'" in page and "<script src=" not in page
    assert "/* payload */" not in page and str(folder) not in page
    assert (WEB / "inference.js").read_text(encoding="utf-8") in page
    marker = '<script id="payload" type="application/json">'
    data = json.loads(page.split(marker)[1].split("</script>")[0])
    assert list(data["weights"]) == data["protocol"]["models"] and data["seed"] == 7
    with pytest.raises(ValueError):
        export_html(folder, target)
    with pytest.raises(ValueError):
        make_payload(folder, 1234)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js 18+ enables the JS parity check")
@pytest.mark.parametrize("run", ["full", "compact"])
def test_javascript_logits_match_pytorch(run):
    folder = ROOT / "results" / run
    payload = make_payload(folder, 7)
    images = torch.randn(4, 1, 28, 28, generator=torch.Generator().manual_seed(101))
    code = """
    const {inferDigit,unpackWeights} = require('./inference.js');
    const {images,weights} = JSON.parse(require('node:fs').readFileSync(0,'utf8'));
    const result = {};
    for(const [name,v] of Object.entries(weights)){
      const model=unpackWeights(v);
      result[name]=images.map(x=>Array.from(inferDigit(x, model, name).logits));
    }
    process.stdout.write(JSON.stringify(result));
    """
    result = subprocess.run(
        ["node", "-e", code],
        cwd=WEB,
        input=json.dumps({"images": images.flatten(1).tolist(), "weights": payload["weights"]}),
        check=True,
        capture_output=True,
        text=True,
    )
    actual = json.loads(result.stdout)
    for name in payload["weights"]:
        model, _, _ = load_checkpoint(folder / "checkpoints" / f"{name}-7.pt", torch.device("cpu"))
        torch.testing.assert_close(torch.tensor(actual[name]), model(images), atol=1e-5, rtol=1e-5)


def test_reference_pairing_across_parameterizations():
    a, b = (ROOT / "results" / k for k in ["full", "compact"])
    assert read_table(a / "splits.csv") == read_table(b / "splits.csv")
    for file in ("diagnostics", "test"):
        rows = [[r for r in read_table(p / f"{file}.csv") if r["model"] == "cnn"] for p in (a, b)]
        assert rows[0] == rows[1]


@pytest.mark.parametrize("name", ["full", "compact"])
def test_cpu_and_gpu_used_the_same_inputs(name):
    a, b = (ROOT / "results" / p for p in [name, f"gpu-{name}"])
    assert read_table(a / "splits.csv") == read_table(b / "splits.csv")
    for file, field in [
        ("history", "order_sha256"),
        ("diagnostics", "initial_backbone_sha256"),
        ("test", "input_sha256"),
    ]:
        for x, y in zip(read_table(a / f"{file}.csv"), read_table(b / f"{file}.csv"), strict=True):
            assert (x["model"], x["seed"], x[field]) == (y["model"], y["seed"], y[field])


def test_experiment_tables_match_raw_observations():
    text = (ROOT / "docs" / "experiments.md").read_text(encoding="utf-8")
    for name in ("original-budget", "benchmark", "full", "compact", "gpu-full", "gpu-compact"):
        root = ROOT / "results" / name
        summary = [r for r in read_table(root / "summary.csv") if r["condition"] == "clean"]
        cells = " | ".join(f"{float(r['mean_pct']):.3f}" for r in summary)
        line = next(s for s in text.splitlines() if f"/{name}/summary.csv" in s)
        assert cells in line
        if name in ("original-budget", "benchmark"):
            continue
        clean = [r for r in read_table(root / "test.csv") if r["condition"] == "clean"]
        base = {r["seed"]: int(r["correct"]) for r in clean if r["model"] == "cnn"}
        diff = [
            int(r["correct"]) - base[r["seed"]] for r in clean if r["model"].startswith("hybrid")
        ]
        row = " | ".join(f"{v:+d}" if v else "0" for v in diff)
        label = "CUDA" if name.startswith("gpu-") else "CPU"
        size = "57" if name.endswith("compact") else "72"
        assert f"| {label}, {size} | {row} |".replace("-", "−") in text


def test_legacy_pairs_share_the_modern_test_inputs():
    ref = ROOT / "results" / "legacy"
    pairs = json.loads((ref / "paired-archive.json").read_text())["conditions"]
    old = json.loads((ref / "torchquantum.json").read_text())["models"]
    for model, record in old.items():
        assert pairs["clean"][model]["prediction_sha256_uint8"] == record["prediction_sha256_uint8"]
    for row in read_table(ROOT / "results" / "full" / "test.csv"):
        p = pairs[row["condition"]]
        assert p["input_sha256"] == row["input_sha256"]
        assert p["classical_cnn"]["correct"] == p["both_correct"] + p["classical_only_correct"]
        assert p["hybrid_qnn"]["correct"] == p["both_correct"] + p["hybrid_only_correct"]
        assert (
            sum(
                p[k]
                for k in (
                    "both_correct",
                    "classical_only_correct",
                    "hybrid_only_correct",
                    "both_incorrect",
                )
            )
            == 10000
        )

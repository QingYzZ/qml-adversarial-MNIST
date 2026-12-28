"""Validate checked-in experiment records and the offline demo without network access."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from qml_mnist import cli
from qml_mnist.config import Protocol
from qml_mnist.data import CONDITIONS
from qml_mnist.demo import WEB, export_html, make_payload
from qml_mnist.engine import load_checkpoint
from qml_mnist.verify import _reference_backbone_digest, read_table, verify

ROOT = Path(__file__).resolve().parents[1]


def test_reference_initialization_matches_all_seeds():
    rows = read_table(ROOT / "results" / "full" / "diagnostics.csv")
    expected = {int(r["seed"]): r["initial_backbone_sha256"] for r in rows}
    assert {s: _reference_backbone_digest(s) for s in expected} == expected


def test_reject_altered_backbone_digest(tmp_path):
    source = ROOT / "results" / "full"
    for path in source.iterdir():
        if path.suffix in {".csv", ".json"}:
            shutil.copyfile(path, tmp_path / path.name)
    path = tmp_path / "diagnostics.csv"
    digest = read_table(path)[0]["initial_backbone_sha256"]
    path.write_text(path.read_text().replace(digest, "0" * 64, 1))
    with pytest.raises(ValueError, match="Unexpected initial backbone"):
        verify(tmp_path)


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


def test_all_protocols_share_the_same_test_inputs():
    digests = {condition: set() for condition in CONDITIONS}
    for name in ("original-budget", "benchmark", "full", "compact", "gpu-full", "gpu-compact"):
        rows = read_table(ROOT / "results" / name / "test.csv")
        assert {row["condition"] for row in rows} == set(CONDITIONS)
        for row in rows:
            digests[row["condition"]].add(row["input_sha256"])
    assert all(len(values) == 1 for values in digests.values())

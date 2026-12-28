import csv
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from qml_mnist import experiment
from qml_mnist.cli import main, read_image
from qml_mnist.config import Protocol
from qml_mnist.data import Samples, load
from qml_mnist.engine import fit, load_checkpoint, save_checkpoint, score, state_digest
from qml_mnist.models import ORIGINAL_MODELS
from qml_mnist.verify import read_table, verify

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


def tiny():
    return Protocol((11,), ORIGINAL_MODELS, 13, 6, 11, 2, 5, 0.001, 33, 4, 2)


def dataset(n=30):
    rng = torch.Generator().manual_seed(23)
    return Samples(torch.rand(n, 1, 28, 28, generator=rng), torch.arange(n) % 10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seeds": (1, 1)},
        {"models": ("fake",)},
        {"train_size": 60000},
        {"test_size": 10001},
        {"learning_rate": float("nan")},
        {"epochs": 0},
        {"batch_size": 1.5},
        {"corruption_seed": -1},
    ],
)
def test_invalid_protocol(kwargs):
    with pytest.raises(ValueError):
        replace(tiny(), **kwargs)


def test_saved_configs():
    for name in ("smoke", "benchmark", "original-budget", "full", "compact"):
        cfg = Protocol.read(ROOT / "configs" / (name + ".json"))
        assert Protocol.from_dict(cfg.as_dict()) == cfg


def test_final_partial_batch_and_metrics():
    class Identity(torch.nn.Module):
        def forward(self, x):
            return x

    scores = torch.tensor([[10.0, 0.0], [0.0, 10.0], [7.0, 0.0]])
    labels = torch.tensor([0, 1, 1])
    result, pred = score(Identity(), scores, labels, 2)
    assert result["loss"] == pytest.approx(float(F.cross_entropy(scores.double(), labels)))
    assert result["accuracy"] == 2 / 3 and pred.tolist() == [0, 1, 0]


def test_repeat_fit_checkpoint_and_tamper(tmp_path):
    cfg = tiny()
    samples = dataset()
    train, val = samples.take(torch.arange(13)), samples.take(torch.arange(13, 19))
    model, history, info = fit("hybrid", 11, cfg, train, val, CPU)
    assert len(history) == cfg.epochs and info["steps"] == 6
    again, _, _ = fit("hybrid", 11, cfg, train, val, CPU)
    assert state_digest(again) == state_digest(model)
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, 11, cfg)
    copy, seed, saved = load_checkpoint(path, CPU)
    assert (seed, saved) == (11, cfg)
    assert torch.equal(copy(val.images), model(val.images))
    payload = torch.load(path, weights_only=True)
    payload["state"]["conv1.bias"] += 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="digest"):
        load_checkpoint(path, CPU)


def test_train_command_never_reads_test(tmp_path, monkeypatch):
    seen = []

    def loader(root, *, train):
        seen.append(train)
        assert train
        return dataset()

    monkeypatch.setattr(experiment, "load", loader)
    cfg = tmp_path / "protocol.json"
    cfg.write_text(json.dumps(tiny().as_dict()))
    out = tmp_path / "run"
    main(["train", "--config", str(cfg), "--model", "cnn", "--out", str(out)])
    assert seen == [True] and not (out / "test.csv").exists()
    assert (out / "checkpoints" / "cnn-11.pt").exists()
    with pytest.raises(FileExistsError, match="not empty"):
        experiment.run(tiny(), tmp_path, out, "cpu")


def test_end_to_end_pairing_and_corrupt_record(tmp_path, monkeypatch):
    seen = []

    def loader(root, *, train):
        seen.append(train)
        if train:
            # Broadcast a small tensor so the offline fixture has official index bounds.
            return Samples(dataset(1).images.expand(60000, -1, -1, -1), torch.arange(60000) % 10)
        return dataset()

    monkeypatch.setattr(experiment, "load", loader)
    first, second = tmp_path / "a", tmp_path / "b"
    for out in (first, second):
        experiment.run(tiny(), tmp_path, out, "cpu")
    assert seen == [True, False, True, False]
    assert verify(first, second)["evaluations"] == 20
    rows = list(csv.DictReader((first / "test.csv").read_text().splitlines()))
    for name in {r["condition"] for r in rows}:
        assert len({r["input_sha256"] for r in rows if r["condition"] == name}) == 1
    rows[0]["input_sha256"] = "0" * 64
    experiment.write_csv(first / "test.csv", rows)
    with pytest.raises(ValueError, match="Unpaired"):
        verify(first)


def test_predict_image(tmp_path, capsys):
    cfg = tiny()
    m = experiment.fit("cnn", 11, cfg, dataset(13), dataset(6), CPU)[0]
    ck = tmp_path / "cnn.pt"
    save_checkpoint(ck, m, 11, cfg)
    path = tmp_path / "digit.png"
    Image.new("RGB", (28, 28), color="white").save(path)
    assert not read_image(path, True).any()
    main(["predict", "--image", str(path), "--invert", "--checkpoint", str(ck)])
    result = json.loads(capsys.readouterr().out)
    assert len(result["top3"]) == 3 and result["model"] == "cnn"


def test_resume_uses_complete_checkpoints_only_and_rescores(tmp_path, monkeypatch):
    def loader(root, *, train):
        if train:
            return Samples(dataset(1).images.expand(60000, -1, -1, -1), torch.arange(60000) % 10)
        return dataset()

    monkeypatch.setattr(experiment, "load", loader)
    cfg = tiny()
    full, partial, resumed = (tmp_path / name for name in ("full", "partial", "resumed"))
    experiment.run(cfg, tmp_path, full, "cpu")
    experiment.run(cfg, tmp_path, partial, "cpu", train_only=True)
    path = partial / "diagnostics.csv"
    complete = list(csv.DictReader(path.read_text().splitlines()))
    experiment.write_csv(path, complete[:2])
    unchanged = path.read_bytes()
    trained = []
    original = experiment.fit

    def track(kind, *args):
        trained.append(kind)
        return original(kind, *args)

    monkeypatch.setattr(experiment, "fit", track)
    experiment.run(cfg, tmp_path, resumed, "cpu", resume_from=partial)
    assert trained == ["frozen", "hybrid"]
    assert path.read_bytes() == unchanged
    assert len(json.loads((resumed / "reused.json").read_text())["completed_models"]) == 2
    assert verify(resumed, full, checkpoints=True)["checkpoints_verified"] == 4
    with pytest.raises(ValueError, match="different protocol"):
        experiment.run(
            replace(cfg, epochs=4), tmp_path, tmp_path / "bad", "cpu", resume_from=partial
        )
    complete[0]["final_state_sha256"] = "f" * 64
    experiment.write_csv(path, complete[:1])
    with pytest.raises(ValueError, match="does not match"):
        experiment.run(cfg, tmp_path, tmp_path / "bad-hash", "cpu", resume_from=partial)


def test_reject_checkpoint_without_format(tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({"weight": torch.ones(2)}, path)
    with pytest.raises(ValueError, match="format-1 checkpoint"):
        load_checkpoint(path, CPU)


@pytest.mark.skipif("MNIST_DATA" not in os.environ, reason="Set MNIST_DATA to score real images")
@pytest.mark.parametrize("run", ["full", "compact"])
def test_published_clean_predictions(run):
    folder = ROOT / "results" / run
    cfg = Protocol.read(folder / "protocol.json")
    seed = cfg.seeds[0]
    models = [
        load_checkpoint(folder / "checkpoints" / f"{kind}-{seed}.pt", CPU)[:2]
        for kind in cfg.models
    ]
    test = load(Path(os.environ["MNIST_DATA"]), train=False)
    rows, _ = experiment.evaluate_models(models, cfg, test, CPU, conditions=("clean",))
    expected = {
        r["model"]: r
        for r in read_table(folder / "test.csv")
        if r["condition"] == "clean" and int(r["seed"]) == seed
    }
    assert {row["model"] for row in rows} == set(expected) == set(cfg.models)
    for row in rows:
        ref = expected[row["model"]]
        assert row["correct"] == int(ref["correct"])
        assert row["prediction_sha256"] == ref["prediction_sha256"]

import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from qml_mnist.engine import state_digest
from qml_mnist.legacy import ArchivedCNN, load_historical, reconstruct_scale
from qml_mnist.models import MODELS, build_model, parameter_counts

ARCHIVE = Path(__file__).resolve().parents[1] / "archive" / "2025"


def test_paired_initialization_and_parameter_budget():
    models = {k: build_model(k, 17) for k in MODELS}
    assert len({state_digest(m, backbone=True) for m in models.values()}) == 1
    assert state_digest(models["hybrid"]) == state_digest(models["frozen"])
    for attr in ("encoder", "readout"):
        assert (
            len({state_digest(getattr(models[k], attr)) for k in ("frozen", "mlp", "hybrid")}) == 1
        )
    assert parameter_counts(models["cnn"]) == {"parameters": 34622, "trainable": 34622}
    assert (
        parameter_counts(models["mlp"])
        == parameter_counts(models["hybrid"])
        == {"parameters": 34752, "trainable": 34752}
    )
    assert parameter_counts(models["frozen"])["trainable"] == 34680


@pytest.mark.parametrize("kind", MODELS)
def test_batch_independence_and_gradients(kind):
    m = build_model(kind, 27)
    x = torch.randn(5, 1, 28, 28)
    y = torch.arange(5)
    logits = m(x)
    assert logits.shape == (5, 10)
    torch.testing.assert_close(
        logits, torch.cat([m(item[None]) for item in x]), atol=1e-6, rtol=1e-5
    )
    if kind != "cnn":
        gates = m.scales(F.max_pool2d(F.relu(m.conv1(x)), 2))
        assert torch.all((gates >= 0.5) & (gates <= 1.5))
        assert gates.std(dim=0).max() > 1e-6
    initial = {k: p.detach().clone() for k, p in m.named_parameters()}
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    F.cross_entropy(logits, y).backward()
    opt.step()
    for name, param in m.named_parameters():
        if kind in ("frozen", "frozen57") and name.startswith("transform."):
            assert param.grad is None and torch.equal(param, initial[name])
        else:
            assert param.grad is not None and torch.isfinite(param.grad).all()
            assert param.grad.norm() > 0 and not torch.equal(param, initial[name])


def test_angle_changes_reach_logits():
    model = build_model("hybrid", 7)
    x = torch.randn(4, 1, 28, 28)
    before = model(x)
    with torch.no_grad():
        model.transform.weights[0, 0, 0, 0] += 0.5
    assert (before - model(x)).abs().max() > 1e-6


def test_archived_affine_cancellation_and_pooling_order():
    state = load_historical(ARCHIVE, "hybrid_qnn")
    scale, centered = reconstruct_scale(state)
    # Predictions alone cannot validate the circuit because the mean loses its signal.
    record = ARCHIVE.parents[1] / "results" / "legacy" / "torchquantum.json"
    probe = json.loads(record.read_text(encoding="utf-8"))["models"]["hybrid_qnn"]
    torch.testing.assert_close(centered, torch.tensor(probe["centered_state"]), atol=5e-7, rtol=0)
    assert abs(float(centered.mean())) < 1e-6
    assert abs(float(scale) - probe["scale"]) < 1e-6
    altered = {
        k: torch.zeros_like(t) if k.startswith("QuantumNN.") else t for k, t in state.items()
    }
    other_scale, other_centered = reconstruct_scale(altered)
    assert not torch.allclose(other_centered, centered)
    torch.testing.assert_close(scale, other_scale, atol=1e-6, rtol=0)
    m = ArchivedCNN(state, scale)
    x = torch.randn(2, 1, 28, 28)
    features = F.relu(m.conv1(x))
    first = F.max_pool2d(features * scale, 2)
    assert not torch.allclose(first, F.max_pool2d(features, 2) * scale)
    second = F.max_pool2d(F.relu(m.conv2(first)), 2)
    torch.testing.assert_close(m(x), m.fc2(F.relu(m.fc1(second.flatten(1)))))


def test_legacy_hash_guard(tmp_path):
    (tmp_path / "hybrid_qnn.pth").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Unexpected"):
        load_historical(tmp_path, "hybrid_qnn")


def test_invalid_model_and_input():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("other", 7)
    with pytest.raises(ValueError, match="normalized"):
        build_model("cnn", 7)(torch.zeros(3, 256))

import gzip
import hashlib
import io
import random

import numpy as np
import pytest
import torch

from qml_mnist import data
from qml_mnist.data import CONDITIONS, MEAN, STD, corrupt, normalize, order, split_ids


def test_preprocessing_and_disjoint_ranges():
    x = torch.tensor([0.0, 1.0, MEAN])
    torch.testing.assert_close(normalize(x), torch.tensor([-MEAN / STD, (1 - MEAN) / STD, 0.0]))
    train, val = split_ids(60000, 8000, 2000, 7)
    assert len(set(train.tolist()) & set(val.tolist())) == 0
    assert len(train.unique()) == 8000 and len(val.unique()) == 2000
    assert train.min() >= 0 and train.max() < 60000
    torch.rand(57)
    assert torch.equal(train, split_ids(60000, 8000, 2000, 7)[0])
    assert not torch.equal(train, split_ids(60000, 8000, 2000, 8)[0])
    assert sorted(order(12, 7, 2).tolist()) == list(range(12))
    assert not torch.equal(order(12, 7, 1), order(12, 7, 2))
    with pytest.raises(ValueError, match="fit"):
        split_ids(10, 8, 3, 7)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_reproducible_perturbations(condition):
    images = torch.rand((14, 1, 28, 28))
    saved = images.clone()
    a = corrupt(images, condition, 2025)
    random.random()
    np.random.random()
    torch.rand(50)
    b = corrupt(images, condition, 2025)
    assert torch.equal(a, b) and torch.equal(images, saved)
    assert a.shape == images.shape and a.isfinite().all()
    if condition == "clean":
        torch.testing.assert_close(a, normalize(images))
    else:
        assert not torch.equal(a, corrupt(images, condition, 2026))
    if condition == "occlusion":
        assert ((a != normalize(images)).flatten(1).sum(1) == 64).all()


def test_verified_input_and_offline_mode(tmp_path, monkeypatch):
    name = "t10k-labels-idx1-ubyte"
    raw = b"test file"
    monkeypatch.setitem(data.DIGESTS, name, hashlib.sha256(raw).hexdigest())
    calls = []

    def fake_open(url, timeout):
        calls.append(url)
        return io.BytesIO(gzip.compress(raw))

    monkeypatch.setattr(data.urllib.request, "urlopen", fake_open)
    with pytest.raises(FileNotFoundError, match="prepare"):
        data._read(tmp_path, name)
    assert not calls
    assert data._read(tmp_path, name, download=True) == raw
    assert data._read(tmp_path, name) == raw
    assert len(calls) == 1 and calls[0].startswith("https://")
    path = tmp_path / "MNIST" / "raw" / name
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        data._read(tmp_path, name, download=True)
    assert len(calls) == 1


def test_invalid_conditions():
    with pytest.raises(ValueError, match="condition"):
        corrupt(torch.rand(4, 1, 28, 28), "unlisted", 7)

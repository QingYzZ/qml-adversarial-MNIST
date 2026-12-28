"""Independent circuit checks without hardware, a service token or a dataset."""

import numpy as np
import pytest
import torch

from qml_mnist.circuit import DEPTH, DIM, WIRES, QuantumMap, bits, encode, simulate, u3


def dense_reference(angles, weights):
    """Use explicit column-vector matrices and binary indices as an independent oracle."""
    vector = np.array([1.0 + 0j])
    for a in angles:
        vector = np.kron(vector, [np.cos(a / 2), np.sin(a / 2)])
    for block in weights:
        for family in (0, 1):
            for q in range(4):
                theta, phi, lam = block[family, q]
                c, s = np.cos(theta / 2), np.sin(theta / 2)
                local = np.array(
                    [
                        [c, -np.exp(1j * lam) * s],
                        [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
                    ]
                )
                mat = np.eye(16, dtype=complex)
                target = q if family == 0 else (q + 1) % 4
                for j in range(16):
                    if family == 1 and not j & (8 >> q):
                        continue
                    mask = 8 >> target
                    if not j & mask:
                        idx = [j, j | mask]
                        mat[np.ix_(idx, idx)] = local
                vector = mat @ vector
    return vector


def test_basis_and_angles():
    assert bits()[1].tolist() == [0, 0, 0, 1]
    assert bits()[8].tolist() == [1, 0, 0, 0]
    angles = torch.eye(WIRES, dtype=torch.float64) * torch.pi
    state = encode(angles)
    assert state.abs().argmax(1).tolist() == [8, 4, 2, 1]
    assert torch.allclose(state.abs().square().sum(1), torch.ones(4, dtype=torch.float64))


def test_u3_unitary_and_zero_parameters():
    angles = torch.randn(20, 3, dtype=torch.float64)
    gates = u3(angles)
    np.testing.assert_allclose(
        (gates.mH @ gates).numpy(), np.tile(np.eye(2), (20, 1, 1)), atol=1e-14
    )
    p = torch.zeros(DEPTH, 2, WIRES, 3)
    inputs = torch.randn(9, 4)
    torch.testing.assert_close(simulate(inputs, p), encode(inputs))


def test_ring_wrap_controls_wire_zero():
    weights = torch.zeros(DEPTH, 2, WIRES, 3)
    weights[0, 1, 3, 0] = torch.pi
    x = torch.tensor([[0.0, 0.0, 0.0, torch.pi], [0.0, 0.0, 0.0, 0.0]])
    assert simulate(x, weights).abs().argmax(1).tolist() == [9, 0]


def test_state_vector_matches_dense_reference():
    rng = np.random.default_rng(62)
    q = QuantumMap().double()
    x = rng.normal(size=(4, 4))
    w = rng.normal(size=(3, 2, 4, 3))
    with torch.no_grad():
        q.weights.copy_(torch.tensor(w))
    expected = np.stack([dense_reference(sample, w) for sample in x])
    actual = simulate(torch.tensor(x), q.weights)
    np.testing.assert_allclose(actual.detach().numpy(), expected, atol=2e-14, rtol=1e-13)
    np.testing.assert_allclose(np.sum(np.abs(expected) ** 2, axis=1), 1.0, atol=1e-14)
    z = np.array([[1 if not i & (8 >> q) else -1 for q in range(4)] for i in range(16)])
    np.testing.assert_allclose(
        q(torch.tensor(x)).detach().numpy(), np.abs(expected) ** 2 @ z, atol=2e-14
    )
    assert actual.shape == (4, DIM)


def test_autograd_agrees_with_central_differences():
    gen = torch.Generator().manual_seed(94)
    x = torch.randn((1, WIRES), dtype=torch.double, generator=gen, requires_grad=True)
    w = torch.randn((DEPTH, 2, WIRES, 3), dtype=torch.double, generator=gen, requires_grad=True)
    signs = (1 - 2 * bits()).double()

    def observable(x, w):
        return simulate(x, w).abs().square() @ signs

    assert torch.autograd.gradcheck(observable, (x, w), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_shape_errors():
    with pytest.raises(ValueError, match="angles"):
        encode(torch.ones(2, 3))
    with pytest.raises(ValueError, match="weights"):
        simulate(torch.ones(2, 4), torch.zeros(3, 4, 3))

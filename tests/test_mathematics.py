import pytest
import torch

from qml_mnist.circuit import active_coordinates, canonical_weights, simulate
from qml_mnist.mathematics import interpolation_weights, product_grid, rank_probe
from qml_mnist.models import build_model, parameter_counts


def test_phase_elimination_preserves_probabilities():
    rng = torch.Generator().manual_seed(101)
    inputs = 5 * torch.randn(128, 4, generator=rng, dtype=torch.float64)
    for _ in range(4):
        w = 2 * torch.randn(3, 2, 4, 3, generator=rng, dtype=torch.float64)
        canonical = canonical_weights(w)
        assert len(active_coordinates()) == 57
        assert torch.equal(canonical_weights(canonical), canonical)
        a = simulate(inputs, w).abs().square()
        b = simulate(inputs, canonical).abs().square()
        torch.testing.assert_close(a, b, atol=2e-14, rtol=1e-13)


def test_local_rank_and_blind_phases():
    report = rank_probe(build_model("hybrid", 17).transform.weights)
    assert report["zero_column_indices"] == [64, 67, 70]
    assert report["rank"] == report["compact_rank"] == 57
    assert report["max_abs_z_difference_after_reduction"] < 1e-12
    assert report["max_abs_z_interpolation_error"] < 1e-12


@pytest.mark.parametrize("kind", ["hybrid", "hybrid57"])
def test_real_basis_expansion_matches_values_and_both_derivatives(kind):
    model = build_model(kind, 37).transform.double()
    rng = torch.Generator().manual_seed(17)
    x = torch.randn(47, 4, generator=rng, dtype=torch.double, requires_grad=True)
    coefficients = interpolation_weights(x)
    torch.testing.assert_close(coefficients.sum(1), torch.ones_like(x[:, 0]))
    direct = model(x)
    expanded = coefficients @ model(product_grid())
    torch.testing.assert_close(expanded, direct, atol=2e-14, rtol=1e-13)
    upstream = torch.randn(47, 4, dtype=torch.double, generator=rng)
    a = torch.autograd.grad(direct, (x, model.weights), upstream)
    b = torch.autograd.grad(expanded, (x, model.weights), upstream)
    for first, second in zip(a, b, strict=True):
        torch.testing.assert_close(first, second, atol=1e-12, rtol=1e-12)


def test_a_special_setting_can_have_lower_rank():
    assert rank_probe(torch.zeros(3, 2, 4, 3))["rank"] < 57


@pytest.mark.parametrize("seed", [7, 17, 37])
def test_same_initial_function_and_compact_gradient(seed):
    m = build_model("hybrid", seed)
    c = build_model("hybrid57", seed)
    x = torch.randn(23, 1, 28, 28)
    torch.testing.assert_close(m(x), c(x), atol=2e-6, rtol=1e-5)
    assert (
        parameter_counts(c)
        == parameter_counts(build_model("mlp57", seed))
        == {"parameters": 34737, "trainable": 34737}
    )
    assert c.transform.weights.shape == (57,)
    c(x).square().sum().backward()
    assert torch.all(c.transform.weights.grad.abs() > 0)
    frozen = build_model("frozen57", seed)
    torch.testing.assert_close(c(x), frozen(x))
    assert not frozen.transform.weights.requires_grad


def test_canonicalization_rejects_other_architectures():
    with pytest.raises(ValueError):
        canonical_weights(torch.zeros(3, 2, 6, 3))

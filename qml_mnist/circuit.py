"""Four-qubit statevector simulation with differentiable PyTorch operations.

Wire 0 is the most significant bit. Amplitudes are row vectors. Every U3 acts
on a pair of amplitudes by right multiplication with the transposed matrix.
No cloud provider or finite-shot approximation enters this model.
"""

import math

import torch
from torch import Tensor, nn

WIRES = 4
DEPTH = 3
RING = tuple((wire, (wire + 1) % WIRES) for wire in range(WIRES))
DIM = 2**WIRES


def bits() -> Tensor:
    """Return the bit strings 0000 through 1111, in statevector order."""
    return (torch.arange(DIM)[:, None] >> torch.arange(WIRES - 1, -1, -1)) & 1


def u3(angles: Tensor) -> Tensor:
    """Return complex U3(theta, phi, lambda) matrices, preserving batch axes."""
    theta, phi, lam = angles.unbind(-1)
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    row0 = torch.stack((c, -s * torch.exp(1j * lam)), dim=-1)
    row1 = torch.stack((s * torch.exp(1j * phi), c * torch.exp(1j * (phi + lam))), dim=-1)
    return torch.stack((row0, row1), dim=-2)


def encode(angles: Tensor) -> Tensor:
    """Apply RY on each zero-state qubit and take the tensor product per image."""
    if angles.ndim != 2 or angles.shape[1] != WIRES:
        raise ValueError(f"Expected angles shaped [batch, {WIRES}]")
    amplitudes = torch.stack((torch.cos(angles / 2), torch.sin(angles / 2)), dim=-1)
    state = amplitudes[:, 0]
    for q in range(1, WIRES):
        state = (state.unsqueeze(-1) * amplitudes[:, q, None, :]).flatten(1)
    return torch.complex(state, torch.zeros_like(state))


def controlled(state: Tensor, matrix: Tensor, control: int, target: int) -> Tensor:
    """Apply diag(I, U3) in the ordered (control, target) subspace."""
    axes = (control + 1, target + 1)
    pairs = state.reshape(-1, *([2] * WIRES)).movedim(axes, (-2, -1))
    active = pairs[..., 1, :] @ matrix.transpose(-1, -2)
    result = torch.stack((pairs[..., 0, :], active), dim=-2)
    return result.movedim((-2, -1), axes).reshape(-1, DIM)


def simulate(angles: Tensor, weights: Tensor) -> Tensor:
    """Evolve a batch. Weights are indexed by block, gate family, wire, angle."""
    if weights.shape != (DEPTH, 2, WIRES, 3):
        raise ValueError(f"Expected weights shaped [{DEPTH}, 2, {WIRES}, 3]")
    state = encode(angles)
    gates = u3(weights)
    for block in range(DEPTH):
        # Tensor products group the four mutually commuting single-wire gates.
        single = gates[block, 0]
        layer = torch.kron(torch.kron(single[0], single[1]), torch.kron(single[2], single[3]))
        state = state @ layer.T
        for control, target in RING:
            state = controlled(state, gates[block, 1, control], control, target)
    return state


def active_coordinates() -> Tensor:
    """Positions left after fixing the phase gauge for this specific ring and Z readout."""
    mask = torch.ones(DEPTH, 2, WIRES, 3, dtype=torch.bool)
    mask[:, 0, :, 1] = False
    mask[-1, 1, 1:, 1] = False
    return torch.where(mask.flatten())[0]


def canonical_weights(weights: Tensor) -> Tensor:
    """Re-express 72 angles with 57 coordinates, preserving basis probabilities.

    Each single-wire output phase moves through its controlled target and
    becomes an input phase of the next block. In the final block, three
    controlled output phases are diagonal after the last mixing of both wires.
    This map need not preserve complex amplitudes. See docs/mathematics.md.
    """
    if weights.shape != (DEPTH, 2, WIRES, 3):
        raise ValueError("Canonicalization requires a complete four-wire, three-block ring")
    result = weights.clone()
    phase = weights[:, 0, :, 1]
    target_phase = phase.roll(-1, dims=1)
    result[:, 0, :, 1] = 0
    result[:, 1, :, 1] -= target_phase
    result[:, 1, :, 2] += target_phase
    result[1:, 0, :, 2] += phase[:-1]
    result[-1, 1, 1:, 1] = 0
    return result


class QuantumMap(nn.Module):
    """Map four image angles to four exact Pauli-Z expectation values."""

    def __init__(self, *, compact: bool = False) -> None:
        super().__init__()
        initial = torch.empty(DEPTH, 2, WIRES, 3)
        nn.init.uniform_(initial, -math.pi / 3, math.pi / 3)
        self.register_buffer("indices", active_coordinates(), persistent=False)
        if compact:
            initial = canonical_weights(initial).flatten()[self.indices]
        self.weights = nn.Parameter(initial)
        self.register_buffer("z_signs", (1 - 2 * bits()).float(), persistent=False)

    def expanded_weights(self) -> Tensor:
        if self.weights.ndim == 4:
            return self.weights
        zeros = self.weights.new_zeros(DEPTH * 2 * WIRES * 3)
        return zeros.scatter(0, self.indices, self.weights).view(DEPTH, 2, WIRES, 3)

    def forward(self, angles: Tensor) -> Tensor:
        state = simulate(angles, self.expanded_weights())
        probabilities = state.real.square() + state.imag.square()
        return probabilities @ self.z_signs

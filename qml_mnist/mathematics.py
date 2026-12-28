"""Check local identifiability and the effect of image-dependent channel scales."""

import math
from itertools import product
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .circuit import WIRES, active_coordinates, bits, canonical_weights, simulate
from .config import Protocol
from .data import Samples, load, normalize, split_ids
from .engine import configure, load_checkpoint, state_digest
from .experiment import write_json
from .models import DigitCNN, build_model
from .verify import read_table, verify


def product_grid() -> Tensor:
    """Order matches the Kronecker product in interpolation_weights."""
    return torch.tensor(
        list(product((0.0, math.pi / 2, math.pi), repeat=WIRES)), dtype=torch.double
    )


def interpolation_weights(angles: Tensor) -> Tensor:
    """Coordinates in the product density basis at {0, pi/2, pi}.

    This is a linear expansion, so some coefficients may be negative.
    It applies only when all data enter once as a product of RY rotations.
    """
    if angles.ndim != 2 or angles.shape[1] != WIRES:
        raise ValueError(f"Expected angles shaped [batch, {WIRES}]")
    s, c = angles.sin(), angles.cos()
    factors = torch.stack(((1 - s + c) / 2, s, (1 - s - c) / 2), dim=-1)
    rows = factors[:, 0]
    for q in range(1, WIRES):
        rows = (rows[:, :, None] * factors[:, q, None, :]).flatten(1)
    return rows


def rank_probe(weights: Tensor) -> dict:
    """Test a spanning set of product RY inputs in double precision.

    The one-wire density operators at 0, pi/2 and pi span I, X, Z.
    Their products span all densities in this angle-embedding family.
    We report numerical rank at a particular point, not global identifiability.
    """
    x = product_grid()
    signs = (1 - 2 * bits()).double()
    w = weights.detach().cpu().double()
    reduced = canonical_weights(w)

    def outputs(params, inputs=x):
        psi = simulate(inputs, params)
        return (psi.real.square() + psi.imag.square()) @ signs

    def jacobian(params):
        return torch.func.jacrev(outputs)(params).reshape(len(x) * WIRES, -1)

    j = jacobian(w)
    k = jacobian(reduced)[:, active_coordinates()]
    sv = torch.linalg.svdvals(j)
    sv_reduced = torch.linalg.svdvals(k)
    tol = 1e-9
    extra = torch.rand(256, WIRES, generator=torch.Generator().manual_seed(421), dtype=w.dtype)
    extra = (extra * 2 - 1) * math.pi
    predicted = interpolation_weights(extra) @ outputs(w)
    return {
        "probe_count": len(x),
        "absolute_tolerance": tol,
        "raw_columns": j.shape[1],
        "rank": int((sv > tol).sum()),
        "zero_column_indices": torch.where(j.norm(dim=0) < tol)[0].tolist(),
        "singular_value_57": float(sv[56]),
        "singular_value_58": float(sv[57]),
        "compact_columns": k.shape[1],
        "compact_rank": int((sv_reduced > tol).sum()),
        "max_abs_z_difference_after_reduction": float((outputs(w) - outputs(reduced)).abs().max()),
        "interpolation_probes": len(extra),
        "max_abs_z_interpolation_error": float((outputs(w, extra) - predicted).abs().max()),
    }


@torch.inference_mode()
def intervene(model: DigitCNN, seed: int, samples: Samples, batch_size: int) -> dict:
    """Use validation inputs only. Change the gate while holding the trained CNN fixed."""
    maps = torch.cat([model.feature_maps(normalize(x)) for x in samples.images.split(batch_size)])
    scales = torch.cat([model.scales(x) for x in maps.split(batch_size)])
    # A cyclic offset changes pairings but keeps the empirical distribution of scales.
    shifted = scales.roll(1, 0)
    initial = build_model(model.kind, seed).eval()
    initial.encoder.load_state_dict(model.encoder.state_dict())
    initial.readout.load_state_dict(model.readout.state_dict())
    reset = torch.cat([initial.scales(x) for x in maps.split(batch_size)])
    records = {}
    reference = None
    for condition, values in (
        ("trained", scales),
        ("rolled_one", shifted),
        ("reset_circuit_only", reset),
        ("bypass", torch.ones_like(scales)),
    ):
        gated = maps * values[:, :, None, None]
        logits = torch.cat([model.classify(x) for x in gated.split(batch_size)])
        if reference is None:
            reference = logits
        pred = logits.argmax(1)
        records[condition] = {
            "correct": int((pred == samples.labels).sum()),
            "changed_predictions": int((pred != reference.argmax(1)).sum()),
            "mean_abs_logit_change": float((logits - reference).abs().mean()),
            "mean_loss": float(F.cross_entropy(logits.double(), samples.labels)),
        }
    return {
        "n_validation": len(samples),
        "scale_std_per_channel": scales.double().std(dim=0).tolist(),
        "conditions": records,
    }


def audit(run: Path, data: Path, out: Path, selected_seed: int | None = None) -> None:
    if out.exists() or out.suffix.lower() != ".json":
        raise ValueError("Choose a new .json output file")
    cfg = Protocol.read(run / "protocol.json")
    if selected_seed is not None and selected_seed not in cfg.seeds:
        raise ValueError("Choose a seed listed in the saved protocol")
    device = configure("cpu", cfg.threads)
    verify(run)
    population = load(data, train=True)
    results = []
    for row in read_table(run / "diagnostics.csv"):
        kind, seed = row["model"], int(row["seed"])
        if selected_seed is not None and selected_seed != seed:
            continue
        if kind not in ("hybrid", "hybrid57"):
            continue
        _, ids = split_ids(len(population), cfg.train_size, cfg.val_size, seed)
        path = run / "checkpoints" / f"{kind}-{seed}.pt"
        if not path.is_file():
            raise ValueError(f"Missing {path}. Run training first or select one saved --seed.")
        trained, ck_seed, stored = load_checkpoint(path, device)
        if (
            ck_seed != seed
            or stored != cfg
            or trained.kind != kind
            or state_digest(trained) != row["final_state_sha256"]
        ):
            raise ValueError("Checkpoint does not match diagnostics")
        initial = build_model("hybrid", seed)
        results.append(
            {
                "model": kind,
                "seed": seed,
                "initial_raw": rank_probe(initial.transform.expanded_weights()),
                "trained_in_raw_coordinates": rank_probe(trained.transform.expanded_weights()),
                "validation_interventions": intervene(
                    trained, seed, population.take(ids), cfg.eval_batch_size
                ),
            }
        )
        print(f"Audited {kind} seed {seed}", flush=True)
    if not results:
        raise ValueError("No trained quantum branch in this run")
    out.parent.mkdir(exist_ok=True, parents=True)
    write_json(out, {"protocol": cfg.as_dict(), "audit": results})

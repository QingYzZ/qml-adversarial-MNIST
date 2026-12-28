# Experiments and evidence

All figures in the [main README](../README.md) use the CPU **full** run. The 57-coordinate follow-up and the CUDA runs are reported separately. For checkpoint provenance and scores from the old study, see [history](history.md).

## Clean accuracy across protocols

Each cell is a mean percentage over the indicated seeds. Every checkpoint was scored on the same 10,000 official test images. Follow the run name for losses and sample standard deviations, or the last column for the individual measurements.

| Run | Transform size | Seeds | CNN | MLP gate | Frozen circuit | Hybrid | Per seed |
|---|---:|---:|---:|---:|---:|---:|---|
| [CPU · original budget](../results/original-budget/summary.csv) | 72 | 3 | 96.793 | 96.737 | 97.100 | 96.293 | [CSV](../results/original-budget/test.csv) |
| [CPU · benchmark](../results/benchmark/summary.csv) | 72 | 5 | 95.960 | 96.084 | 95.976 | 95.974 | [CSV](../results/benchmark/test.csv) |
| [CPU · full](../results/full/summary.csv) | 72 | 5 | 98.738 | 98.770 | 98.756 | 98.732 | [CSV](../results/full/test.csv) |
| [CPU · compact](../results/compact/summary.csv) | 57 | 5 | 98.738 | 98.800 | 98.694 | 98.744 | [CSV](../results/compact/test.csv) |
| [CUDA · full](../results/gpu-full/summary.csv) | 72 | 5 | 98.762 | 98.764 | 98.730 | 98.770 | [CSV](../results/gpu-full/test.csv) |
| [CUDA · compact](../results/gpu-compact/summary.csv) | 57 | 5 | 98.762 | 98.780 | 98.724 | 98.744 | [CSV](../results/gpu-compact/test.csv) |

Original budget and benchmark both use 8,000 training examples for three epochs. Their batch sizes differ (4 and 64), so their update counts differ. The original-budget experiment has fewer seeds. The two larger protocols use 55,000 training examples for six epochs. A difference between budgets cannot be attributed to the circuit alone. See the [full specification](protocol.md).

## Paired comparisons

The entries below count **additional correct predictions by the hybrid** on a 10,000-example test set relative to the CNN trained with the same seed. One additional correct prediction corresponds to 0.01 percentage points (pp).

| Device and circuit | 7 | 17 | 27 | 37 | 47 | Mean Δ (pp) | Paired SD (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU, 72 | −1 | −16 | +11 | +7 | −4 | −0.006 | 0.105 |
| CPU, 57 | −5 | −19 | +15 | +12 | 0 | +0.006 | 0.137 |
| CUDA, 72 | +11 | −22 | +3 | +18 | −6 | +0.008 | 0.156 |
| CUDA, 57 | +2 | −17 | 0 | +17 | −11 | −0.018 | 0.131 |

The raw CPU hybrid made three fewer correct decisions than the CNN across five runs. The compact CPU hybrid made three more. The same test images recur, so neither difference should be interpreted as five independent samples of the population. The relative ordering also changes with device. These results support only a small, variable effect.

### What is matched?

| Component | Plain CNN | MLP gate | Frozen circuit | Hybrid |
|---|---|---|---|---|
| CNN backbone | 34,622 | 34,622 | 34,622 | 34,622 |
| Encoder + readout | — | 28 + 30 | 28 + 30 | 28 + 30 |
| 72-coordinate transform | — | 4 → 8 → 4 | Fixed, 72 | Trained, 72 |
| 57-coordinate transform | — | 4 → 7 → 4 + scalar residual | Fixed, 57 | Trained, 57 |
| Trainable total, raw / compact | 34,622 | 34,752 / 34,737 | 34,680 | 34,752 / 34,737 |

The 72-parameter MLP has biases in its first linear layer only, with tanh after both layers. The 57-parameter MLP has two bias-free linear layers with tanh and a learned scalar times the input added before the last tanh. Both compare against the circuit *inside* the same encoder and readout. Equal counts do not imply equal effective dimension, compute or inductive bias.

The [raw diagnostics](../results/full/diagnostics.csv) show circuit gradient norms of 0.000794 to 0.006109 on the first batch and final L2 displacements of 0.715 to 1.121. In the [compact version](../results/compact/diagnostics.csv), those ranges were 0.000731 to 0.005753 and 0.673 to 0.983. Frozen circuit displacement was zero. The [interventions](mathematics.md#5-how-much-does-the-circuit-affect-classification) measure how these changes affect predictions.

## Corruption analysis

The CPU full hybrid differed from its same-seed CNN as follows. Variation over seeds is larger than the mean change for every condition.

| Condition | Hybrid accuracy | Paired Δ (pp) | Paired SD (pp) |
|---|---:|---:|---:|
| Clean | 98.732% | −0.006 | 0.105 |
| Gaussian noise | 98.592% | +0.062 | 0.143 |
| Rotation | 94.308% | +0.122 | 0.236 |
| Contrast | 96.474% | −0.186 | 0.577 |
| Occlusion | 88.872% | +0.130 | 0.848 |

The frozen circuit reached 94.304% on rotated inputs, close to the trainable model's 94.308%. The small difference from the plain CNN does not isolate an effect of learning circuit angles. The compact and GPU conditions are retained even where their ranking differs.

![Pooled off-diagonal counts from the clean test confusion matrices](figures/confusion.png)

For the CPU full hybrid, 9 → 4 was the most frequent off-diagonal entry, with 30 occurrences across the five evaluations. A single difficult image may contribute to multiple occurrences. [Full counts](../results/full/confusion.json)

## CPU versus CUDA

The CPU reference used PyTorch 2.9.0+cpu. The GPU runs used PyTorch 2.9.0+cu128 and an NVIDIA GeForce RTX 5070 Ti. Both used float32 model parameters. Within each full protocol the splits, minibatch permutations, initial backbone hashes and all paired test-input hashes match across devices. Final state digests differ. Even the identical rounded compact hybrid mean hides different per-seed predictions.

| CUDA run | Total wall time | Peak allocated | Peak reserved |
|---|---:|---:|---:|
| Full | 464.3 s | 574.3 MiB | 688 MiB |
| Compact | 321.2 s | 574.3 MiB | 690 MiB |

These are observed end-to-end run times including scoring, measured after PyTorch initialization, with PyTorch allocator peaks. A CPU affinity and priority cap was applied during the first run and inherited by the second. Workstation load varied. These timings do not isolate the effect of removing parameters, and the compact circuit still executes the same gate sequence.

## Does the browser compute the same predictions?

The handwriting demo uses the first seed in the protocol. Its JavaScript forward pass implements the convolutions, pooling, dense layers, circuit and readout directly. It decodes the actual stored float32 tensors and performs arithmetic in JavaScript numbers. The browser never receives MNIST images from an external service.

The [cross-check](../scripts/validate_demo.py) exports the page into a temporary directory, reads the embedded weights, and sends the official clean test inputs through the same JavaScript kernels under Node.js 22.23.5. It compares **all ten logits** and the top prediction for each image with a PyTorch CPU replay. This checks numerical inference. It does not establish generalization to arbitrary freehand drawings entered with a pointer.

| Model set | Seed | Model–image comparisons | Top-1 disagreements | Maximum absolute logit error |
|---|---:|---:|---:|---:|
| [72 parameters](../results/full/javascript.json) | 7 | 40,000 | 0 | 0.00000743 or less |
| [57 parameters](../results/compact/javascript.json) | 7 | 40,000 | 0 | 0.00000820 or less |

Both comparisons include the same CNN. The total is 80,000 evaluations on 10,000 distinct images. Drawing preprocessing centers the ink, limits its extent and downsamples to a 28 × 28 grayscale canvas. Example strokes are illustrations. Softmax confidence can be high even on incorrect or out-of-distribution inputs.

```bash
python -m qml_mnist demo --run results/compact --out runs/compact.html
python scripts/validate_demo.py --run results/full --out runs/full-js.json
python scripts/validate_demo.py --run results/compact --out runs/compact-js.json
```

The two validation commands additionally require Node.js and locally prepared MNIST data. No JavaScript dependency installation is needed.

## Recheck the records

Each experiment has a machine-readable protocol, environment, splits, diagnostics, history, clean confusion matrices and test tables. Use the CLI to check a run without downloading data, or replay it with fresh output paths as described in the [protocol](protocol.md).

```bash
python -m qml_mnist verify --run results/benchmark
python -m qml_mnist verify --run results/original-budget
python -m qml_mnist verify --run results/full --seed 7
python -m qml_mnist verify --run results/compact --seed 7
python -m qml_mnist verify --run results/gpu-full
python -m qml_mnist verify --run results/gpu-compact
```

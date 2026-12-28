# Reproducibility protocol

The experiment compares ways to transform four learned features. The primary comparison uses one training schedule for a CNN, an MLP gate, a frozen simulated circuit and a trainable simulated circuit. The compact study repeats the design with 57-coordinate transforms. All recorded scores are local simulations.

## Partitioning and random streams

1. `prepare` checks the four decompressed IDX digests in [data.py](../qml_mnist/data.py). It first looks for local raw or gzip files under `data/MNIST/raw`. Only missing files trigger a download, from the listed public mirrors. An existing file with a bad digest raises an error.
2. The verified 60,000 training and 10,000 test images had 60,000 and 10,000 distinct pixel byte strings, with zero exact matches across the split. This cannot rule out close visual duplicates or correlations between writers.
3. A local CPU PyTorch generator with seed $s$ draws one permutation of all 60,000 training indices. Take the first `train_size`, then the next `val_size`. Discard the rest. This is an unstratified split. Each seed changes the split, the initialization and the shuffle. Each architecture for a given seed sees the same indices.
4. Build a fresh model within an isolated CPU RNG context seeded with $s$. Allocate the four backbone layers in the same order. Every gated model allocates the encoder and readout before its transform. Both frozen and trainable circuits of a given family start with identical tensors. The raw circuit angles start uniform on $[-\pi/3,\pi/3]$. Compact initialization uses their [equivalent coordinates](mathematics.md).
5. Epoch $e$ starts at 1. Its permutation of training positions uses a separate generator seeded with $s+10{,}000+e$. It does not depend on model construction, the order in which models are trained or validation calls. Keep the final partial minibatch. Run no training augmentations.
6. `train` never opens the test partition. `run` completes **all** models, saves and reloads final checkpoints, then reads the test set. All reported protocols use the entire test partition. Only `smoke` uses a 256-image prefix for a quick pipeline check. Reuse of MNIST across studies makes comparisons exploratory.

Normalization uses float32 raw intensity $u=p/255$ followed by $(u-0.1307)/0.3081$. These constants are fixed across runs. No test-set statistics are fitted. Validation uses clean inputs. No validation or test result selects a checkpoint.

## Training

| Protocol | Train | Validation | Test | Epochs | Batch | Updates per model | Seeds | Transform |
|---|---:|---:|---:|---:|---:|---:|---|---|
| [Smoke](../configs/smoke.json) | 512 | 128 | 256 | 1 | 64 | 8 | 7 | 72 |
| [Benchmark](../configs/benchmark.json) | 8,000 | 2,000 | 10,000 | 3 | 64 | 375 | 7, 17, 27, 37, 47 | 72 |
| [Original budget](../configs/original-budget.json) | 8,000 | 2,000 | 10,000 | 3 | 4 | 6,000 | 7, 17, 27 | 72 |
| [Full](../configs/full.json) | 55,000 | 5,000 | 10,000 | 6 | 128 | 2,580 | 7, 17, 27, 37, 47 | 72 |
| [Compact](../configs/compact.json) | 55,000 | 5,000 | 10,000 | 6 | 128 | 2,580 | 7, 17, 27, 37, 47 | 57 |

**Original budget** runs the same four models as the full comparison with 8,000 training examples and a batch size of four. It matches the training budget of the 2025 team project.

[Training code](../qml_mnist/engine.py) uses Adam at 0.001 with standard betas (0.9, 0.999), epsilon $10^{-8}$, no weight decay, no schedule, `foreach=False` and no gradient clipping. The device transfer precedes optimizer creation. There is no dropout, batch normalization, mixed precision or early stopping. Forward values use float32 and complex64. Differentiation is reverse-mode automatic differentiation through the statevector.

Training loss and accuracy use pre-update predictions, weighted by the number of images in each minibatch. Validation and test metrics use eval mode and no gradients. Evaluation computes cross-entropy on float64 copies of logits, accumulating sample-weighted loss. Accuracy is the count of argmax predictions equal to the digit label divided by the number of examples. Evaluation batch size is 256 in every stored protocol.

## Paired test conditions

The transformation is sampled once for each example, outside the model loop, from CPU generators. Each condition's entire normalized tensor is hashed and shared by **every model and seed**. No test-time averaging is applied. There is only one corruption draw per image per condition.

| Condition | Transformation | RNG seed |
|---|---|---:|
| Clean | Normalize the original image | Unused |
| Noise | Add independent Gaussian noise, standard deviation 0.3, after normalization. No clipping. Equivalent raw intensity SD 0.09243. | 2026 |
| Rotation | Uniform angle from −30° to +30°. Bilinear sampling around the image center, zero padding in the raw range, `align_corners=False`. | 2027 |
| Contrast | Uniform factor $c$ in $[0,3)$. Apply $\mu+c(u-\mu)$ using each image's own raw mean and clip to $[0,1]$. | 2028 |
| Occlusion | Choose row and column independently and uniformly from integers 0 through 20. Set one 8 × 8 patch to black before normalization. | 2029 |

These seeds are the configured base of 2025 plus each condition's position. This is a common-corruption evaluation. It contains no optimized adversarial examples.

## Recovering an interrupted comparison

The run directory records each completed model and seed. If the process stops after one or more models have finished, choose a **new** destination and supply the earlier run as a read-only source. Use the same configuration, software environment and device.

```bash
python -m qml_mnist run --config configs/compact.json --resume-from runs/interrupted --out runs/continued
python -m qml_mnist verify --run runs/continued --checkpoints
```

Only use locally trusted artifacts. The command checks the earlier protocol, environment, saved split and minibatch hashes, epoch coverage and tensor digests. An unrecorded partial model is retrained from its seed. It cannot resume the middle of an optimizer step. The new directory records reused states in `reused.json`, preserves the source and recomputes all test scores from the final states. A damaged diagnostics table or checkpoint is rejected. Start a fresh run if the first complete record was never written.

## Reading the files

| File | Interpretation |
|---|---|
| `protocol.json`, `environment.json` | Exact configuration, device, package versions, input checksums and checkpoint policy |
| `splits.csv` | Ordered training and validation index hashes, per seed |
| `history.csv` | Online training and post-epoch validation metrics, elapsed training time, permutation hashes |
| `diagnostics.csv` | Parameter counts, optimizer steps, first transform gradient norm, final parameter displacement, initial backbone and final state hashes |
| `test.csv` | Counts, cross-entropy, accuracy and ordered input and prediction hashes for each test condition |
| `summary.csv` | Means, sample standard deviations and differences paired with the same-seed CNN |
| `confusion.json` | Clean integer counts. Rows are true digits, columns are predicted digits. |
| `checkpoints/` | All final states in a fresh run. The repository includes the first seed for both CPU variants. |
| `audit.json` | Separate rank checks and interventions on validation images, for the two full CPU experiments |

For a model, let $a_s$ be 100 times accuracy and let $b_s$ be the corresponding CNN percentage for the same seed. The reported paired difference is the mean of $a_s-b_s$ in percentage points. The paired SD is the sample standard deviation of these differences with denominator $n-1$. Summary loss is the arithmetic mean of each seed's mean cross-entropy. A single-seed SD is left blank. Differences in the last decimal should be read alongside seed variability. No independence across repeated test images is assumed.

## Verification and portability

```bash
python -m qml_mnist verify --run results/full --seed 7
python -m qml_mnist verify --run results/compact --seed 7
python -m qml_mnist run --config configs/full.json --out runs/full
python -m qml_mnist verify --run runs/full --checkpoints --against results/full
python -m qml_mnist audit --run runs/full --out runs/full/audit.json
```

`verify` checks record coverage, counts, permutation hashes, backbone initialization, diagnostic fields, paired test hashes, confusion matrices and recomputed summaries. `--seed 7` also reloads four weight files and matches their tensors to recorded state hashes. `--checkpoints` checks every model in a fresh run. `--against` compares the two protocols, the five CSV tables excluding elapsed time and the confusion matrices exactly. It excludes environment descriptions, figures, external demo checks and the separate math audit. Internal consistency checks cannot prove that a new training run took place.

The initial weights of each convolution and linear layer are sampled uniformly on $[-b,b]$, where $b$ is the inverse square root of the number of inputs per output. Some PyTorch builds round the product before subtracting the offset. If native initialization does not match a Linux run, the verifier reconstructs the reference weights from the same uniform samples $u$ using $(2u-1)b$. Every recorded backbone digest across all seeds and models must match the same convention exactly. This check does not change training or the saved weights.

The reference CPU runs used two PyTorch threads. A CUDA run uses deterministic algorithms, disables cuDNN benchmarking, requests IEEE float32 precision and sets a default cuBLAS workspace configuration before device initialization. Thread counts, libraries and device kernels can affect numerical results. Compare CUDA output to CUDA records separately. See [PyTorch's reproducibility notes](https://docs.pytorch.org/docs/2.9/notes/randomness.html) and [CUDA precision settings](https://docs.pytorch.org/docs/2.9/notes/cuda.html).

Recorded training time covers the epoch loop before validation. It excludes input loading, model construction, validation, test evaluation and serialization. Timings include startup costs and contention. A low-priority, single-logical-CPU restriction was applied partway through the first GPU run and inherited by the next run. Treat durations as run metadata. They cannot support a claim about speedup.

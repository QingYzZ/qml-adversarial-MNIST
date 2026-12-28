# Does a four-qubit circuit help a CNN classify MNIST?

A PyTorch experiment comparing a plain CNN with three ways to adjust its feature channels. Draw a digit in the [offline demo](demo/MNIST-Lab.html) to see how the models classify it and how the simulated circuit responds to your handwriting.

**Main result.** Across five paired training seeds, the hybrid averaged **98.732%** accuracy on 10,000 clean test images. The plain CNN averaged **98.738%**. The circuit learned to adjust channel weights, but the experiment found no consistent advantage over the classical baselines.

**Research background.** This study grew out of a 2025 QML@UMD team project based on [QuantumTrain](https://github.com/Hon-Hai-Quantum-Computing/QuantumTrain) and the paper [*Training Classical Neural Networks by Quantum Machine Learning*](https://arxiv.org/abs/2402.16465) by Liu et al. QuantumTrain uses a circuit to generate neural network parameters. Here the circuit takes features from each image and returns signals that scale six CNN channels. The results below measure this adaptation.

[Try the models](#try-the-models) · [Results](#experimental-results) · [Experiment records](docs/experiments.md) · [Circuit analysis](docs/mathematics.md) · [Reproduction protocol](docs/protocol.md)

![Final test accuracy for each seed and model, with means and sample standard deviations](docs/figures/comparison.png)

## Try the models

Download [MNIST-Lab.html](demo/MNIST-Lab.html) with the **Download raw file** button and open it locally in a browser. It works offline without Python, a GPU or a quantum computer. Your drawings stay in the browser.

Draw a digit or select an example. Switch between the four classifiers to compare their scores. In the hybrid view, inspect the four input angles, four Pauli-Z expectations and six channel scales. The demo uses seed 7. The benchmark reports averages over five seeds.

The [JavaScript inference check](docs/experiments.md#does-the-browser-compute-the-same-predictions) compared all four models with PyTorch on the 10,000 clean test images. The top prediction agreed in all 40,000 comparisons for the default model set.

## Model Architecture

![A CNN with a branch that maps pooled feature means to six per-image channel scales](docs/figures/architecture.png)

The CNN produces six 12 × 12 feature maps. A learned encoder turns their spatial averages into four angles. The simulated circuit produces four Pauli-Z expectations, and a learned readout returns six positive scales between 0.5 and 1.5. A second convolution and two linear layers produce ten logits. The diagram shows the 72-angle version. See [`models.py`](qml_mnist/models.py) for all variants.

## Quantum Circuit Design

![Four RY input rotations, three blocks of U3 rotations and an ordered controlled-U3 ring, followed by four Z expectations](docs/figures/circuit.png)

Each block applies four independent U3 gates, then controlled U3 gates in the order 0 → 1, 1 → 2, 2 → 3 and 3 → 0. The [simulator](qml_mnist/circuit.py) evolves 16 complex amplitudes per example. It computes expectations exactly without shot sampling.

The gate schedule has 72 angles. Moving diagonal phases through the circuit eliminates 15 redundant coordinates while preserving computational-basis probabilities. The [57-coordinate follow-up](docs/mathematics.md#fifteen-redundant-angle-directions) tests that reduction analytically and numerically, then retrains it against a 57-parameter MLP.

## Dataset and Preprocessing

MNIST provides 60,000 training images and 10,000 test images. Each full run samples 55,000 training and 5,000 validation images from the training partition. The model receives 28 × 28 grayscale inputs normalized as `(pixel / 255 − 0.1307) / 0.3081`. The dataset check found zero exact pixel duplicates across the official partitions.

All models see identical test inputs under five conditions. Alongside the clean images, the [protocol](docs/protocol.md) tests Gaussian noise, random rotation within ±30°, contrast changes and an 8 × 8 black patch at a random location. These are common corruptions. The study does not evaluate adversarial attacks.

## Installation

Run commands from the repository root in a fresh Python 3.10 environment. The reference CPU setup used Python 3.10.19 on Linux x86-64, including Ubuntu on WSL.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip==25.2
python -m pip install -r requirements-cpu.lock
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
python -m pip check
```

For a compatible NVIDIA installation, use a separate environment. Install `torch==2.9.0` from `https://download.pytorch.org/whl/cu128` and then run `python -m pip install -r requirements-dev.txt`. With a compatible PyTorch wheel already installed, the direct dependencies in `requirements.txt` are sufficient for the CLI.

<details>
<summary>Miniconda and CUDA 12.8 example for WSL</summary>

```bash
conda create -n mnist-gates python=3.10 pip
conda activate mnist-gates
python -m pip install --upgrade pip==25.2
python -m pip install -r requirements-cpu.lock
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0
python -m pip check
python -c "import torch; print(torch.cuda.is_available())"
```

The lock file pins common Python dependencies. The PyTorch index selects the CPU or CUDA build. This example requires a working NVIDIA driver in WSL. Training defaults to CPU unless you pass `--device cuda`.

</details>

### Rebuild the demo

The repository includes the four seed-7 checkpoints for each full CPU experiment. To verify the primary models and export an offline page without training or downloading MNIST, run the following commands.

```bash
python -m qml_mnist verify --run results/full --seed 7
python -m qml_mnist demo --run results/full --out runs/digits.html
```

Open `runs/digits.html` in a browser. Use `results/compact` in both commands to try the 57-coordinate circuit.

## Training and Evaluation

```bash
python -m qml_mnist prepare
MNIST_DATA="$PWD/data" python -m pytest -q
python -m qml_mnist run --config configs/smoke.json --out runs/smoke
python -m qml_mnist predict --checkpoint results/full/checkpoints/hybrid-7.pt --index 0
python -m qml_mnist evaluate --checkpoint results/full/checkpoints/hybrid-7.pt --condition all
```

`prepare` verifies local IDX files or downloads missing files. Later commands read local data. Setting `MNIST_DATA` enables checks of the seed-7 predictions for both CPU model sets against all 10,000 clean test images. Node.js 18 or newer enables the two JavaScript inference tests. To run the rest of the suite without downloading data, use `python -m pytest -q` with `MNIST_DATA` unset. For a centered digit image use `--image digit.png` instead of `--index 0`. Add `--invert` for dark ink on a light background.

Reproduce the main experiment with a fresh output directory.

```bash
python -m qml_mnist run --config configs/full.json --out runs/full
python -m qml_mnist verify --run runs/full --checkpoints --against results/full
python -m qml_mnist plot --run runs/full --out runs/full/figures
python -m qml_mnist audit --run runs/full --out runs/full/audit.json
```

For a low-priority CUDA run on Linux or WSL with one logical CPU available to the process, use the following example. Choose an allowed CPU index on your machine. Omit `nice` and `taskset` on other platforms.

```bash
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 nice -n 19 taskset -c 0 python -m qml_mnist run --config configs/compact.json --device cuda --out runs/gpu-compact
```

Use `python -m qml_mnist train --model hybrid57 --config configs/compact.json --out runs/single` to train one model without opening test data. [Protocol details](docs/protocol.md) cover other budgets, environment differences, verification and [recovery after an interruption](docs/protocol.md#recovering-an-interrupted-comparison).

## Experimental Results

The CPU reference used seeds 7, 17, 27, 37 and 47, Adam at 0.001, six epochs, batch size 128 and the final checkpoint. Every seed uses all 10,000 clean test images. SD is the sample standard deviation over seeds in percentage points (pp).

| Model | Trainable parameters | Accuracy | SD (pp) | Mean cross-entropy | Paired Δ vs CNN (pp) |
|---|---:|---:|---:|---:|---:|
| CNN | 34,622 | 98.738% | 0.051 | 0.03946 | — |
| MLP gate | 34,752 | 98.770% | 0.054 | 0.03842 | +0.032 |
| Frozen circuit | 34,680 | 98.756% | 0.127 | 0.03855 | +0.018 |
| Hybrid | 34,752 | 98.732% | 0.124 | 0.03945 | −0.006 |

[Per-seed measurements](results/full/test.csv) · [Training history](results/full/history.csv) · [Summary and paired SD](results/full/summary.csv) · [CPU and GPU runs](docs/experiments.md)

![Training and validation cross-entropy and accuracy over six epochs](docs/figures/learning.png)

## Classical Baseline Comparison

The MLP and hybrid share the same encoder, readout, backbone initialization and minibatch order. Their middle transforms each have 72 trainable scalars. The frozen control trains the surrounding layers while fixing the circuit angles. The plain CNN omits the gate.

The primary hybrid–CNN difference was −0.006 pp with a paired SD of 0.105 pp. The [compact run](results/compact/summary.csv) averaged 98.744% for the hybrid and 98.800% for its classical control. In the [original-budget study](results/original-budget/summary.csv), the hybrid trailed the CNN by 0.500 pp. The ordering depends on the protocol.

![Paired comparison on clean images and four corruption conditions](docs/figures/robustness.png)

Occlusion produced the largest drop for all four models. Hybrid accuracy fell from 98.732% to **88.872%**. For every [corruption](docs/experiments.md#corruption-analysis), the variation in paired differences across seeds exceeded the mean gap between the hybrid and the CNN. [Error matrices](docs/figures/confusion.png) show which digits were confused.

## Limitations

- Five training seeds and a single fixed corruption draw per image give limited evidence about generalization. Test images recur across seeds and follow-up experiments.
- The backbone contains most of the model's parameters. Parameter matching does not match compute or function classes. Resetting the trained circuit [changed 32 of 25,000 validation predictions](docs/mathematics.md#how-much-does-the-circuit-affect-classification) across five seeds.
- Exact four-qubit simulation excludes hardware noise and finite-shot uncertainty. This single-encoding circuit also admits an [exact real-valued reconstruction](docs/mathematics.md#a-real-valued-reconstruction-and-a-rank-check).

## Future Work

Predefine a primary metric and new split before further comparison. Test multiple independent corruption draws, compare against a classical trigonometric gate and measure performance under a controlled compute budget. Investigate whether an image-conditioned gate has a larger effect on a more difficult task.

## Contributions

The 2025 QML@UMD team project used [TorchQuantum](https://github.com/mit-han-lab/torchquantum). Jilin Feng contributed to model adaptation, training loops, debugging and circuit visualization.

The follow-up uses a differentiable statevector simulator implemented in PyTorch. The simulator, mathematical analysis, controlled experiments, tests and offline demo were developed with assistance from OpenAI Codex. The reported measurements belong to this follow-up.

## References

- [MNIST dataset and partition conventions](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)
- [Liu et al., *Training Classical Neural Networks by Quantum Machine Learning*](https://arxiv.org/abs/2402.16465) and [QuantumTrain](https://github.com/Hon-Hai-Quantum-Computing/QuantumTrain)
- [TorchQuantum revision used in the 2025 project](https://github.com/mit-han-lab/torchquantum/tree/57f19172981b8e1d360038a62bec53e157f3a57d)
- [Schuld, Sweke and Meyer, *The effect of data encoding on the expressive power of variational quantum machine learning models*](https://arxiv.org/abs/2008.08605)
- [PyTorch reproducibility](https://docs.pytorch.org/docs/2.9/notes/randomness.html) and [IBM's U gate convention](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.UGate)

The existing [Apache 2.0 license](LICENSE) is retained. Upstream projects and datasets keep their respective terms.

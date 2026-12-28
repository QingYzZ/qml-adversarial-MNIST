# Historical evidence and replay

**The 2025 checkpoint called `hybrid_qnn.pth` predicts 9,715 of 10,000 clean test labels correctly. The companion CNN predicts 9,744.** Neither number establishes that a quantum circuit learned from images. The [gradient audit](mathematics.md) shows why.

## Which numbers can be cited?

| Evidence | Archived hybrid | CNN | Interpretation |
|---|---:|---:|---|
| [Comparison plot](../archive/2025/comparison_plot.png), epoch 3 | ≈97.05% | ≈97.4% | Approximate read-off from a raster training plot. The original per-epoch text log is unavailable. |
| [Corruption chart](../archive/2025/corruption_comparison_bar_chart.png), clean condition | 97.2% | 97.4% | Rounded labels in a saved figure. The file has no checkpoint identifier. |
| [Original classes, saved weights](../results/legacy/torchquantum.json) | **97.15%** | **97.44%** | New clean-test measurement of the archived states. |
| [Portable replay, same weights](../results/legacy/pytorch.json) | **97.15%** | **97.44%** | Same ordered predictions and mean cross-entropy as the original implementation. |
| [Fresh run of the archived training script](../results/legacy/retraining-seed7.json), seed 7 | 96.28% | 97.59% | A new three-epoch CPU training run. |

The old [training script](../archive/2025/training.py) records online training accuracy. Each minibatch contributes predictions made **before** its optimizer update. The plotted third point does not evaluate the final model on the official test partition. Another [saved training figure](../archive/2025/training%20results%20comparison.png) also exists. The archive lacks the seeds and experiment identifiers required to bind either plot to the saved weights. **Do not pair 97.05% with 97.44% as two test scores.**

The replay uses all 10,000 examples, no shuffled test order, batch size 4 and mean cross-entropy calculated from double-precision copies of logits. The saved hybrid scores 0.09459239 and the CNN 0.07882470. The two implementations agree on the SHA-256 of each ordered vector of 10,000 uint8 predictions. [Checkpoint hashes and the portable forward pass](../qml_mnist/legacy.py) are checked in.

Agreement on predictions alone would miss an incorrect circuit because averaging removes its signal. The [regression test](../tests/test_models.py) also compares the 16 centered features before the affine mapping with the values recorded by TorchQuantum. On the archived checkpoint their largest absolute difference was below $10^{-7}$ in float32. This check covers one parameter setting. The [simulator tests](../tests/test_circuit.py) additionally use independent matrix constructions and finite differences.

## What was preserved

The [archive](../archive/2025) preserves the source, original README and ignore file, two weight files and four PNGs from [revision 86160f0](https://github.com/QingYzZ/qml-adversarial-MNIST/tree/86160f0033fb00ab0eed84e4bfc23bc7fc342e54). The original repository license stays at the root. Downloadable dataset copies, bytecode and a gitlink without a working submodule mapping are excluded from the current source layout. Git history is unchanged.

The gitlink pointed to [TorchQuantum 57f1917](https://github.com/mit-han-lab/torchquantum/tree/57f19172981b8e1d360038a62bec53e157f3a57d). The original reference audit used a local source snapshot at that exact commit. No edits were made to the archived model. Its companion [circuit drawing script](../archive/2025/visualize_qgates.py) uses fixed illustrative angles. It does not extract a trained circuit from a checkpoint.

## Methods and limitations of the old experiment

- `training.py` samples 8,000 examples from the official 60,000-image training split. It uses the same subset for both models. It uses 28 × 28 images, tensor scaling to [0, 1], and normalization by 0.1307 and 0.3081. There is no evidence in this path of training on the official test images.
- The unused [alternative loader](../archive/2025/MNIST/dataloader.py) resizes to 16 × 16 and flattens to 256 features scaled by π. That tensor cannot be passed directly to this 2D convolutional network. It does not describe the training pipeline.
- Training uses Adam with learning rate 0.001, batch size 4 and three epochs. The archived script fixes no RNG seed, holds out no validation data and trains the models in sequence. Initial CNN weights and per-epoch orders are not paired. Every batch is full here, so averaging the batch losses happens to give the sample mean.
- [Corruption evaluation](../archive/2025/evaluate_modified_data.py) traverses a stochastic loader separately for each model. They share example order but can receive different perturbations. Setting a normalized pixel to zero fills the patch with the dataset mean on the raw scale. The new protocol uses black pixels before normalization, explicitly specifies rotation interpolation and pairs inputs across models. Historical and new corruption numbers are not interchangeable.
- The original code constructs Adam before transferring the module to its device. The new trainer moves the module first. This avoids depending on parameter identity across device conversions, as discussed in the [PyTorch module documentation](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Module.html#torch.nn.Module.cuda). The [device probe](../scripts/probe_device.py) checks the actual parameter references and updates with either ordering.
- The [seeded re-run](../scripts/retrain_archived.py) supplies the missing seed and redirects every output to a fresh directory. It retains the original script's initialization and minibatch order behavior. Its epoch-three online accuracies were 96.7875% and 97.35%. They differ from its clean test scores in the table.

## What changes when the corruptions are paired?

Using both saved checkpoints, [this script](../scripts/paired_archive.py) applied the [modern perturbations](protocol.md#paired-test-conditions) to exactly the same 10,000 inputs for the two models. The listed counts are decisions where just one classifier was correct. This new evaluation uses one fixed draw per image. It cannot recover the random draws behind the 2025 chart.

| Condition | CNN | Archived hybrid | Only CNN correct | Only hybrid correct |
|---|---:|---:|---:|---:|
| Clean | 97.44% | 97.15% | 168 | 139 |
| Noise | 97.22% | 97.02% | 170 | 150 |
| Rotation | 92.08% | 90.34% | 468 | 294 |
| Contrast | 95.18% | 93.95% | 314 | 191 |
| Occlusion | 89.18% | 86.78% | 591 | 351 |

The CNN had higher accuracy in all five rows for **this checkpoint pair**. The same 9,576 clean images were correct for both and 117 were incorrect for both. This analysis used evaluation batches of 256. The ordered clean predictions matched the original-library replay at batch size four. Per-condition inputs, prediction hashes and full paired counts are in [the record](../results/legacy/paired-archive.json).

The optimizer ordering check also distinguishes a possible portability problem from the observed bug. With the archived PyTorch build, moving the model before or after Adam construction retained every parameter reference on both [CPU](../results/legacy/cpu-step.json) and [CUDA](../results/legacy/cuda-step.json). The eight CNN parameter tensors changed on each step. All 32 circuit and mapping tensors lacked gradients in both orderings. Device transfer did not explain the missing gradients in these tests.

## Run the portable replay

Run these commands from the current repository root after [installation](../README.md#installation). The first command can fetch MNIST. The second uses only local files.

```bash
python -m qml_mnist prepare
python -m qml_mnist legacy
python -B scripts/paired_archive.py --out runs/paired-archive.json
```

Use the supplied files only. `legacy` checks the SHA-256 of each historical file before loading weights with `weights_only=True` and maps storage to CPU. It reconstructs the affine stack and keeps the multiplier before the first pool. Normal development and inference require neither TorchQuantum nor Qiskit.

## Optional original-library audit

This is a historical reference environment. A fresh install of the pinned modern benchmark does not contain these dependencies. The audit used Linux, Python 3.10.18, PyTorch 2.9.0.dev20250629+cu128, torchvision 0.23.0.dev20250629+cu128, NumPy 2.1.2, Matplotlib 3.10.3, Qiskit 1.4.3, Qiskit Aer 0.17.1, torchpack 0.3.1, packaging 25.0 and the TorchQuantum source revision above. Historical nightly wheels may no longer be distributed. An independent replay with the maintained code is provided for that reason.

If the original environment is available, expose the exact TorchQuantum checkout on `PYTHONPATH` with its dependencies installed. Prepare the raw IDX files using the main CLI first. From the project root, use new output paths each time.

```bash
python -B scripts/audit_torchquantum.py --data data --out runs/old-probe.json
python -B scripts/probe_device.py --device cpu --data data --out runs/old-device.json
python -B scripts/retrain_archived.py --seed 7 --data data --out runs/old-seed7
```

`probe_device.py` also accepts `--device cuda` for a single optimizer step on a local GPU. The reference scoring and historical re-training use the CPU. Do not start `training.py` in the archive directory because it writes fixed output names. The wrapper copies verified IDX inputs into a new working directory first.

## Attribution

The original work formed part of a QML@UMD collaboration on hybrid models and robustness. Jilin Feng's recorded contributions included adapting the hybrid model, working on the training loops, debugging and drawing the circuit. The original README credits [QuantumTrain](https://github.com/Hon-Hai-Quantum-Computing/QuantumTrain). The current gate design and comparisons are a separate follow-up. The results here establish no replication of the upstream paper or endorsement by the team.

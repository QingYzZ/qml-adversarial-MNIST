# What reaches the loss?

The archived hybrid multiplies every image by the same scalar. Two separate mechanisms prevent a useful gradient reaching the circuit. The replacement produces six coefficients **per image**. Its measured outputs require only 57 of the original 72 angle coordinates.

[Archived network](../archive/2025/MNIST/LewHybridNN.py) · [Current model](../qml_mnist/models.py) · [Simulator](../qml_mnist/circuit.py) · [Numerical checks](../qml_mnist/mathematics.py)

## 1. The archived scalar cancels the quantum signal

For each of the 16 computational basis states $i$, the archived [quantum layer](../archive/2025/MNIST/LewHybridNN.py#L26-L37) computes

$$
p_i = |\psi_i|^2,\qquad
r_i = \left(0.8\tanh(0.8p_i)\right)^{0.3},\qquad
x_i = r_i - \frac{1}{16}\sum_j r_j .
$$

The circuit starts from $|0000\rangle$ with batch size one. Its inputs consist solely of trainable angles. Image pixels and image features never enter this state preparation. A data-independent circuit can still generate useful shared parameters in principle. This particular reduction loses its output.

The [mapping stack](../archive/2025/MNIST/LewHybridNN.py#L39-L52) has widths $5\to4\to20\to4\to1$. Every operation is affine, so the entire network acts on the bit string $b_i\in\{0,1\}^4$ and centered feature $x_i$ as

$$
f(b_i,x_i)=w^\top b_i+a x_i+d .
$$

Each bit is one in exactly eight rows. The centered column has zero mean. Therefore, for every choice of circuit parameters,

$$
m=\frac1{16}\sum_i f(b_i,x_i)=\frac12\sum_{q=0}^3 w_q+d .
$$

The derivative of this scalar with respect to any circuit angle is zero wherever the intermediate functions are differentiable. Floating-point arithmetic can leave a tiny residual. The power $p^{0.3}$ also has an unbounded derivative at zero, another reason to avoid relying on this chain.

There is a second break at [`.mean().item()`](../archive/2025/MNIST/LewHybridNN.py#L73). Converting the mean to a Python number disconnects the **mapping network as well as the circuit** from the classification loss. Removing only `.item()` leaves the cancellation above. Adding a nonlinearity alone leaves the disconnection. Calling `.item()` on a metric after the loss has been computed is harmless for that loss. See [PyTorch's differentiability note](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.item.html).

### Checks on the actual checkpoint

One Adam step on the first four training examples using the archived classes gave the following results. A missing gradient is different from a gradient tensor filled with zeros.

| Component | Scalars | Tensors with a gradient | Tensors changed |
|---|---:|---:|---:|
| Quantum circuit | 72 | 0 / 24 | 0 / 24 |
| Affine mapping | 213 | 0 / 8 | 0 / 8 |
| CNN | 34,622 | 8 / 8 | 8 / 8 |

- The scalar was **−0.4670486450**. Replacing all 16 centered inputs with zeros left the scalar unchanged to the recorded precision.
- Keeping the mean as a tensor yielded a maximum absolute derivative of about $1.59\times10^{-10}$ for the **scalar** with respect to the circuit weights. This probes the mapping before the loss. The algebra explains the near-zero value.
- The archived code applies $m$ after ReLU and **before** max pooling. For a window of nonnegative activations $h_i$ and $m<0$, $\max_i(mh_i)=m\min_i h_i$. Moving the multiplier after pooling would change the model. A trained classifier can still achieve high accuracy with this fixed operation.

The [source probe](../scripts/audit_torchquantum.py), [recorded numbers](../results/legacy/torchquantum.json) and [pooling regression test](../tests/test_models.py) preserve these distinctions. The archive cannot establish how every earlier development version behaved.

## 2. A differentiable image-conditioned alternative

Let $F\in\mathbb{R}^{6\times12\times12}$ be the output of the first convolution, ReLU and max pool. All operations below apply independently to each example. With trainable affine layers $E$ and $R$,

$$
a = \pi\tanh(E(\mathrm{GAP}(F))),\quad
z = Q_\theta(a),\quad
s = 1 + \tfrac12\tanh(R(z)),\quad
F'_{cij}=s_c F_{cij}.
$$

The first pool is shared by all four models. The scale lies between 0.5 and 1.5 and cannot reverse the order of activations. The CNN then predicts ten logits. Cross-entropy receives those logits directly. Softmax is only used for displaying class scores. Global average pooling compresses each feature channel, so the circuit sees four learned angles, never 784 independent pixel rotations.

### Exact simulation

Input angles are in radians. Each $R_y(a_q)|0\rangle$ contributes amplitudes $(\cos(a_q/2),\sin(a_q/2))$. The tensor product uses $q_0$ as the most significant bit. The simulator stores amplitudes in rows, so a column-vector unitary $U$ is applied as right multiplication by $U^\top$, without conjugation.

$$
U_3(\theta,\phi,\lambda)=
\begin{pmatrix}
\cos(\theta/2) & -e^{i\lambda}\sin(\theta/2) \\
e^{i\phi}\sin(\theta/2) & e^{i(\phi+\lambda)}\cos(\theta/2)
\end{pmatrix}.
$$

Each block first applies one independent $U_3$ to each wire. Then four controlled gates apply $\mathrm{diag}(I,U_3)$ in the ordered control–target basis, in order $0\to1$, $1\to2$, $2\to3$, $3\to0$. The order matters. Three blocks give $3\times(4+4)\times3=72$ scalar angles. The exact readout is

$$
z_q=\langle Z_q\rangle=\sum_{i=0}^{15}(-1)^{b_{iq}}|\psi_i|^2 .
$$

The probability sum is one. A raw sum of **all** probabilities would be constant. The bit-dependent signs extract four different marginal expectations. PyTorch differentiates the real classification loss through complex state evolution. There is no sampling, hard class choice or Python scalar conversion on this gradient path. `frozen` disables gradients for the gate angles only. Gradients with respect to the encoded inputs still reach the encoder.

[Independent dense-matrix and finite-difference checks](../tests/test_circuit.py) test the gate order, bit convention, unitarity, state normalization and gradients with respect to all 72 coordinates and four inputs. [Network tests](../tests/test_models.py) also verify a real optimizer step, batch independence and logit sensitivity.

## 3. Fifteen redundant angle directions

This reduction is specific to this ordered ring and computational-basis probabilities. It does not claim equality of the final complex state vectors.

Write $P(\delta)=\mathrm{diag}(1,e^{i\delta})$. Then $U_3=P(\phi)R_y(\theta)P(\lambda)$, consistent with the [IBM gate convention](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.UGate). A phase on the control commutes with a controlled gate. On the target $t$, the following identity holds on both control subspaces.

$$
CU_3(\theta,\phi,\lambda)P_t(\delta)
=P_t(\delta)CU_3(\theta,\phi-\delta,\lambda+\delta).
$$

1. In each block move the four single-wire output phases through the ring. Each wire is the target exactly once. For target $t$, subtract its phase from the controlled output phase and add it to the controlled input phase. Add the moved phase to the next block's single-wire input phase on $t$. In the last block discard the remaining diagonal output phases. This fixes **12** single-wire output phases to zero.
2. A controlled output phase is diagonal on **both** participating wires. In the final ring, the phases after $1\to2$, $2\to3$ and $3\to0$ commute with everything left and cannot affect the readout. Drop these **3** coordinates. The output phase after $0\to1$ must stay because the final gate mixes wire 0.
3. The resulting parameterization has $72-12-3=57$ free coordinates. [`canonical_weights`](../qml_mnist/circuit.py) implements the linear reparameterization. `hybrid57` optimizes exactly 57 entries and expands them into the same gate schedule. The original 72-coordinate model has only three individually invisible columns at generic tested settings. The other twelve redundant directions are **combinations** of angle changes.

Corresponding raw and compact initializations implement the same probability map up to rounding. Adam updates depend on the choice of coordinates. Independent training runs need not end at the same model. Even the frozen controls can diverge during training through finite-precision effects. The compact model is an additional experiment using the same training and evaluation protocol.

## 4. A real-valued reconstruction and a rank check

For a single encoded qubit,

$$
\rho(a)=\tfrac12(I+\sin(a)X+\cos(a)Z).
$$

The states at $0,\pi/2,\pi$ span this family. Their coefficients, in that order, are

$$
v(a)=\left(\tfrac{1-\sin a+\cos a}{2},\ \sin a,\ \tfrac{1-\sin a-\cos a}{2}\right).
$$

They sum to one and can be negative. For fixed weights, stack the four expectations on the $3^4=81$ product probes as an $81\times4$ real matrix $B_\theta$. Because unitary evolution and measurement are linear in the density operator,

$$
Q_\theta(a)=\left(v(a_0)\otimes v(a_1)\otimes v(a_2)\otimes v(a_3)\right)B_\theta .
$$

After computing this table, the four measured outputs on **any new input** follow from real arithmetic. This provides another way to check the simulated values and their derivatives. The table entries are constrained by the circuit. This construction uses a single input encoding and grows exponentially with the number of wires. It gives no evidence of computational speedup. For general context see [Schuld, Sweke and Meyer](https://arxiv.org/abs/2008.08605).

Differentiate the 324 entries of $B_\theta$ with respect to the 72 angles in float64. The 81 probes span the whole encoded density family, so these derivatives test the entire angle-to-expectation function at a given setting of the weights. They do not establish the rank on any particular image distribution or for the downstream classifier.

| Numerical check | Observed across the two five-seed CPU runs |
|---|---:|
| Raw Jacobian size | 324 × 72 |
| Compact Jacobian size | 324 × 57 |
| Absolute singular-value threshold | $10^{-9}$ |
| Observed rank of each at initialization and after training | 57 |
| Smallest observed 57th singular value of the raw Jacobian | $1.27\times10^{-3}$ |
| Largest observed 58th | $2.96\times10^{-15}$ |
| Individually invisible columns, zero-based flattened order | 64, 67, 70 |
| Maximum absolute change in $Z$ after reduction on the grid | $1.45\times10^{-15}$ or less |
| Maximum absolute reconstruction error on 256 additional angles per setting | $4.56\times10^{-15}$ or less |

This is evidence for local rank at the sampled weights. It is neither a global uniqueness proof nor a guarantee at special settings. For example, the [tests](../tests/test_mathematics.py) include an all-zero circuit where rank drops. The same tests compare probabilities on random inputs and independently differentiate the real expansion with respect to inputs and weights.

[Five-seed raw audit](../results/full/audit.json) · [Five-seed compact audit](../results/compact/audit.json)

## 5. How much does the circuit affect classification?

A nonzero gradient establishes that a path exists. To measure its effect, each intervention below keeps a trained CNN fixed and uses only its own validation split. Reset replaces circuit weights with their initialization while retaining the trained encoder and readout. Rolling moves each image's six scales to the next example, preserving their distribution. Bypass replaces all scales with ones.

| Intervention | Raw changed predictions | Raw net correct | Compact changed predictions | Compact net correct |
|---|---:|---:|---:|---:|
| Reset circuit only | 32 | −8 | 32 | −11 |
| Roll the scale vectors by one | 39 | −8 | 43 | −6 |
| Bypass the entire gate | 72 | −18 | 74 | −11 |

Values are relative to the unmodified trained model, pooled over $5\times5{,}000$ validation decisions. Different seeds can share images. These are repeated evaluations, not independent observations. Each intervention is a diagnostic on a fixed network, not a replacement for the separately trained baselines. The effect is small.

## Reproduce the checks

From the repository root, with dependencies and MNIST prepared, use the included seed-7 weights.

```bash
python -m pytest -q tests/test_circuit.py tests/test_mathematics.py tests/test_models.py
python -m qml_mnist audit --run results/full --seed 7 --out runs/raw-audit.json
python -m qml_mnist audit --run results/compact --seed 7 --out runs/compact-audit.json
```

For all seeds, run the matching training protocol and point `audit --run` to its output folder without `--seed`. The command reads the training partition to reconstruct validation images. It never opens the test images.

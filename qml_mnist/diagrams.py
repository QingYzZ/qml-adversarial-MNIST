"""Draw the implemented architecture and the ordered gate schedule."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from .circuit import DEPTH, RING, WIRES
from .models import build_model, parameter_counts

INK, MUTED, EDGE = "#122e45", "#476279", "#8ca4b6"
TEAL, BLUE = "#006c61", "#2858aa"
LIGHT_TEAL, LIGHT_BLUE, SOFT = "#e3f5f0", "#eaf1ff", "#f3f6f9"


def canvas(width: int, height: int):
    fig, ax = plt.subplots(figsize=(width / 100, height / 100))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, s, size=13, color=INK, *, align="center", bold=False):
    return ax.text(
        x,
        y,
        s,
        color=color,
        ha=align,
        va="center",
        fontsize=size,
        fontweight="bold" if bold else "normal",
        zorder=5,
    )


def box(ax, x, y, w, h, fill, stroke, radius=10):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            linewidth=1.3,
            edgecolor=stroke,
            facecolor=fill,
            zorder=3,
        )
    )


def arrow(ax, x1, y1, x2, y2, color=INK):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            shrinkA=0,
            shrinkB=0,
            arrowstyle="-|>",
            linewidth=1.8,
            mutation_scale=15,
            color=color,
            zorder=2,
        )
    )


def block(ax, x, y, w, title, details, *, fg=INK, bg=SOFT):
    box(ax, x, y, w, 96, bg, fg if fg != INK else EDGE)
    label(ax, x + w / 2, y + 30, title, 13.8, fg, bold=True)
    label(ax, x + w / 2, y + 65, details, 13, fg)


def architecture(out: Path):
    model = build_model("hybrid", 7).eval()
    dims = []
    handles = []

    def capture(module, inputs, output):
        dims.append(tuple(output.shape[1:]))

    for layer in (model.conv1, model.conv2, model.fc1, model.fc2):
        handles.append(layer.register_forward_hook(capture))
    with torch.inference_mode():
        model(torch.zeros(1, 1, 28, 28))
    for handle in handles:
        handle.remove()
    (c1, h1, _), (c2, h2, _), (hidden,), (classes,) = dims
    channels = model.readout.out_features
    fig, ax = canvas(1540, 490)
    label(ax, 34, 43, "Image-conditioned channel gating", 23, align="left", bold=True)
    label(
        ax,
        1505,
        43,
        f"{parameter_counts(model)['trainable']:,} trainable parameters",
        14,
        MUTED,
        align="right",
    )
    ax.plot([34, 1505], [81, 81], color="#dbe4eb", lw=1)
    block(ax, 34, 121, 130, "Image", "1 × 28 × 28")
    arrow(ax, 165, 169, 202, 169)
    block(ax, 204, 121, 230, "Conv 1  ·  ReLU", f"Pool  →  {c1} × {h1 // 2} × {h1 // 2}")
    arrow(ax, 435, 169, 1010, 169)
    label(ax, 720, 142, "Six feature maps", 15, INK, bold=True)
    label(ax, 720, 197, "One scale per channel and per image", 13, MUTED)
    ax.add_patch(Circle((1046, 169), 33, facecolor=TEAL, edgecolor=TEAL, zorder=3))
    label(ax, 1046, 169, "×", 24, "white", bold=True)
    arrow(ax, 1080, 169, 1112, 169)
    block(ax, 1114, 121, 187, "Conv 2  ·  ReLU", f"Pool  →  {c2} × {h2 // 2} × {h2 // 2}")
    arrow(ax, 1302, 169, 1332, 169)
    block(ax, 1334, 121, 171, "Classifier", f"{model.fc1.in_features} → {hidden} → {classes}")
    arrow(ax, 309, 218, 309, 283, TEAL)
    block(ax, 204, 285, 210, "Spatial mean", f"{c1} values", fg=BLUE, bg=LIGHT_BLUE)
    arrow(ax, 415, 333, 450, 333, TEAL)
    block(
        ax, 452, 285, 195, "Angle encoder", f"{c1} → {WIRES}   ·   π tanh", fg=BLUE, bg=LIGHT_BLUE
    )
    arrow(ax, 648, 333, 683, 333, TEAL)
    block(
        ax,
        685,
        285,
        212,
        "Quantum circuit",
        f"{WIRES} wires   ·   {DEPTH} blocks",
        fg=TEAL,
        bg=LIGHT_TEAL,
    )
    arrow(ax, 898, 333, 933, 333, TEAL)
    block(
        ax,
        935,
        285,
        222,
        "Channel readout",
        f"{WIRES} ⟨Z⟩  →  {channels} scales",
        fg=BLUE,
        bg=LIGHT_BLUE,
    )
    arrow(ax, 1046, 284, 1046, 205, TEAL)
    label(ax, 1197, 317, "Scale range", 14, TEAL, align="left", bold=True)
    label(ax, 1197, 350, "0.5 to 1.5", 14, INK, align="left")
    label(
        ax,
        34,
        444,
        "Each convolution uses a 5 × 5 kernel and 2 × 2 max pooling. The classifier applies ReLU after its first linear layer.",
        13.5,
        MUTED,
        align="left",
    )
    fig.savefig(out / "architecture.png", dpi=150, facecolor="white")
    plt.close(fig)


def circuit(out: Path):
    """Build the diagram from the same wire order and ring used in simulation."""
    fig, ax = canvas(1540, 592)
    layer = build_model("hybrid", 7).transform
    count = layer.weights.numel()
    label(ax, 34, 43, "Four-qubit variational circuit", 23, align="left", bold=True)
    label(
        ax, 1505, 43, f"{count} trainable angles   ·   exact statevector", 14, MUTED, align="right"
    )
    ax.plot([34, 1505], [81, 81], color="#dbe4eb", lw=1)
    y = [179 + 90 * q for q in range(WIRES)]
    label(ax, 140, 112, "Encode", 13.5, BLUE, bold=True)
    label(ax, 1440, 112, "Read out", 13.5, TEAL, bold=True)
    for k in range(DEPTH):
        start = 226 + k * 375
        box(ax, start - 10, 137, 362, 353, "#f3f7fa" if k % 2 == 0 else "#ebf3f4", "#dce6ed")
        label(ax, start + 170, 112, f"Block {k + 1}", 14, INK, bold=True)
    for q, cy in enumerate(y):
        label(ax, 52, cy, rf"$q_{q}\ |0\rangle$", 15, INK)
        ax.plot([90, 1440], [cy, cy], color=EDGE, lw=1.55, zorder=3.1)
        box(ax, 98, cy - 23, 86, 46, LIGHT_BLUE, BLUE, 6)
        ax.patches[-1].set_zorder(4)
        label(ax, 141, cy, rf"$R_y(\alpha_{q})$", 14, BLUE)
        box(ax, 1394, cy - 23, 92, 46, LIGHT_TEAL, TEAL, 6)
        ax.patches[-1].set_zorder(4)
        label(ax, 1440, cy, rf"$\langle Z_{q}\rangle$", 15, TEAL)
    for k in range(DEPTH):
        x = 258 + k * 375
        for cy in y:
            box(ax, x - 25, cy - 22, 50, 44, "white", BLUE, 5)
            ax.patches[-1].set_zorder(4)
            label(ax, x, cy, r"$U_3$", 15, BLUE)
        for j, (ctrl, target) in enumerate(RING):
            cx = x + (j + 1) * 70
            ax.plot([cx, cx], [y[ctrl], y[target]], color=TEAL, lw=2, zorder=3.2)
            ax.add_patch(Circle((cx, y[ctrl]), 7, color=TEAL, zorder=4))
            box(ax, cx - 25, y[target] - 22, 50, 44, LIGHT_TEAL, TEAL, 5)
            ax.patches[-1].set_zorder(4)
            label(ax, cx, y[target], r"$U_3$", 15, TEAL)
    label(
        ax,
        34,
        531,
        "A dot marks the control. The last gate in every block uses q₃ to control q₀.",
        13.5,
        INK,
        align="left",
        bold=True,
    )
    label(
        ax,
        34,
        565,
        "Each U₃ has its own (θ, φ, λ). The four input angles come from the image. Readout returns four Pauli-Z expectations.",
        13.5,
        MUTED,
        align="left",
    )
    fig.savefig(out / "circuit.png", dpi=150, facecolor="white")
    plt.close(fig)


def draw(out: Path) -> None:
    out.mkdir(exist_ok=True, parents=True)
    architecture(out)
    circuit(out)

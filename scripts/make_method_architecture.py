#!/usr/bin/env python3
"""Draw the method architecture figure from the actual model code.

Source of truth:
  third_party/FUSE/model/FUSE_gated.py   (FUSEGatedVisionTransformer, READ_OUT)
  third_party/FUSE/model/fuse/spatial_gate.py (SpatialGate, SpatialGatedFreDFuse)
  third_party/FUSE/model/fuse/decouple.py (FreDFuse, GaussianLaplacianDecoupling)
  third_party/FUSE/model/depth_anything_v2/dpt_metric.py (DPTHead)

Outputs:
  results/final/method_architecture.pdf
  results/final/method_architecture.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
import argparse

if __name__ == "__main__":
    argparse.ArgumentParser(description="Draw method architecture figure").parse_args()

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "final"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.0,
})

# Palette (CVPR two-column friendly, colour-blind safe-ish)
C_FROZEN_FC, C_FROZEN_EC = "#DCE8F5", "#2F5F8F"
C_TRAIN_FC, C_TRAIN_EC = "#FCE4C8", "#B85C12"
C_NEUTRAL_FC, C_NEUTRAL_EC = "#F3F3F3", "#555555"
C_TEXT = "#111111"
C_ARROW = "#333333"

W, H = 100.0, 64.0
fig = plt.figure(figsize=(7.0, 4.48), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=6.0, lw=0.9, bold=False,
        ls="-", tc=C_TEXT, rounding=0.9, zorder=3, ha="center", va="center",
        alpha=1.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls,
        zorder=zorder, alpha=alpha,
    )
    ax.add_patch(patch)
    tx = x + w / 2 if ha == "center" else x + 0.8
    ty = y + h / 2 if va == "center" else y + h - 0.9
    ax.text(tx, ty, text, ha=ha, va=va, fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", zorder=zorder + 1,
            linespacing=1.25)
    return patch


def arrow(p1, p2, color=C_ARROW, lw=0.85, ls="-", rad=0.0, ms=6.5, zorder=2,
          shrinkA=0, shrinkB=0):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
        shrinkA=shrinkA, shrinkB=shrinkB,
    ))


def line(p1, p2, color=C_ARROW, lw=0.85, ls="-", zorder=2):
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw, ls=ls,
            zorder=zorder, solid_capstyle="round")


def dot(p, color=C_ARROW, r=0.45, zorder=4):
    ax.add_patch(plt.Circle(p, r, color=color, zorder=zorder))


# ============================================================================
# Panel (a): overall Gated FUSE pipeline
# ============================================================================
ax.text(1.0, 62.4, "(a) Gated FUSE overview (ViT-L backbone)",
        fontsize=7.6, fontweight="bold", color=C_TEXT, ha="left", va="center")

# Legend (top right)
legend_items = [
    (Patch(facecolor=C_FROZEN_FC, edgecolor=C_FROZEN_EC, lw=0.8), "Frozen"),
    (Patch(facecolor=C_TRAIN_FC, edgecolor=C_TRAIN_EC, lw=0.8), "Trainable"),
    (Patch(facecolor=C_NEUTRAL_FC, edgecolor=C_NEUTRAL_EC, lw=0.8), "Fixed op."),
]
handles = [it[0] for it in legend_items]
labels = [it[1] for it in legend_items]
leg = ax.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.995, 0.995),
                ncol=3, fontsize=5.4, frameon=False, handlelength=1.1,
                columnspacing=1.1, handletextpad=0.4, borderaxespad=0.0)
leg.set_zorder(10)

# Inputs
box(1.2, 49.5, 10.8, 6.2, "RGB frame $I$\n$3{\\times}H{\\times}W$",
    C_NEUTRAL_FC, C_NEUTRAL_EC, fs=5.8)
box(1.2, 39.0, 10.8, 6.2, "Event voxel $E$\n$3{\\times}H{\\times}W$ (50 ms)",
    C_NEUTRAL_FC, C_NEUTRAL_EC, fs=5.6)

# Encoders
box(15.2, 47.2, 17.8, 10.4,
    "Image Encoder\nDINOv2 ViT-L\n24 blocks · 1024-d\nfrozen",
    C_FROZEN_FC, C_FROZEN_EC, fs=5.9)
box(15.2, 37.0, 17.8, 10.4,
    "Event Encoder\nDINOv2-LoRA ViT-L\n24 blocks · 1024-d\nfrozen",
    C_FROZEN_FC, C_FROZEN_EC, fs=5.9)

arrow((12.0, 52.6), (15.2, 52.6))
arrow((12.0, 42.1), (15.2, 42.1))

# Fusion stack (layers 4 / 11 / 17 / 23)
stack_x, stack_y, stack_w, stack_h = 37.0, 35.8, 29.2, 22.6
box(stack_x, stack_y, stack_w, stack_h, "", "#FFFFFF", "#888888",
    lw=0.85, ls=(0, (3, 2)), rounding=1.2, zorder=1)
ax.text(stack_x + stack_w / 2, stack_y + stack_h - 1.55,
        "FreDFuse + SpatialGate at 4 tapped layers",
        ha="center", va="center", fontsize=5.9, fontweight="bold", color=C_TEXT,
        zorder=4)
ax.text(stack_x + stack_w / 2, stack_y + stack_h - 3.35,
        "inserted at ViT-L block indices 4 / 11 / 17 / 23",
        ha="center", va="center", fontsize=5.3, color="#333333", zorder=4)

rows = [4, 11, 17, 23]
row_h, row_gap, row_w = 3.35, 0.55, 26.0
row_x = stack_x + 1.6
row_y0 = stack_y + 1.4
for k, layer in enumerate(rows):
    ry = row_y0 + (3 - k) * (row_h + row_gap)
    # FreDFuse (frozen) part
    box(row_x, ry, row_w * 0.68, row_h, f"Layer {layer} · FreDFuse (frozen)",
        C_FROZEN_FC, C_FROZEN_EC, fs=5.3, rounding=0.55)
    # SpatialGate (trainable) tag
    box(row_x + row_w * 0.68 + 0.25, ry, row_w * 0.32 - 0.25, row_h,
        "SpatialGate", C_TRAIN_FC, C_TRAIN_EC, fs=5.1, rounding=0.55)

# arrows from encoders into the stack
arrow((33.0, 52.4), (37.0, 51.0))
arrow((33.0, 42.2), (37.0, 43.6))

# 4-scale features
box(69.8, 43.2, 11.0, 10.6,
    "4-scale\nfused tokens\n$\\{$4,11,17,23$\\}$\n$C{=}1024$",
    C_NEUTRAL_FC, C_NEUTRAL_EC, fs=5.5)
arrow((66.2, 48.5), (69.8, 48.5))
ax.text(67.65, 50.0, "$\\times 4$", ha="center", va="bottom", fontsize=5.2)

# Depth head
box(83.2, 43.2, 15.3, 10.6,
    "Depth Head (DPT)\n4-scale fusion\ntrainable (30.95 M)",
    C_TRAIN_FC, C_TRAIN_EC, fs=5.7)
arrow((80.8, 48.5), (83.2, 48.5))

# Depth output
box(83.2, 36.4, 15.3, 4.4, "Metric depth map $D$", C_NEUTRAL_FC,
    C_NEUTRAL_EC, fs=5.6)
arrow((90.85, 43.2), (90.85, 40.8))

# CLS token passthrough from image encoder to depth head
line((24.1, 57.6), (24.1, 59.4))
line((24.1, 59.4), (90.85, 59.4))
arrow((90.85, 59.4), (90.85, 53.8), ls=(0, (3, 1.8)))
ax.text(57.5, 60.0, "image CLS token (passed through, image branch)",
        ha="center", va="bottom", fontsize=5.2, color="#333333")

# Shared-depth note under panel a
ax.text(1.0, 36.5,
        "Note: intermediate_layer_idx[vitl] = [4, 11, 17, 23].",
        fontsize=4.9, color="#444444", ha="left", va="center")
ax.text(1.0, 35.5,
        "Gate-Only training additionally freezes the Depth Head.",
        fontsize=4.9, color="#444444", ha="left", va="center")

# Divider
line((0.5, 34.6), (99.5, 34.6), color="#BDBDBD", lw=0.7, ls=(0, (2, 1.6)))

# ============================================================================
# Panel (b): Original FreDFuse vs SpatialGated FreDFuse
# ============================================================================
ax.text(1.0, 32.6,
        "(b) Inside each tapped layer: original FreDFuse vs. SpatialGated FreDFuse",
        fontsize=7.6, fontweight="bold", color=C_TEXT, ha="left", va="center")

# Inputs
box(1.0, 20.0, 10.2, 5.6, "Image tokens\n$x_1\\in\\mathbb{R}^{B\\times N\\times C}$",
    C_NEUTRAL_FC, C_NEUTRAL_EC, fs=5.5)
box(1.0, 3.4, 10.2, 5.6, "Event tokens\n$x_2\\in\\mathbb{R}^{B\\times N\\times C}$",
    C_NEUTRAL_FC, C_NEUTRAL_EC, fs=5.5)

# Gaussian-Laplacian decoupling
box(13.8, 19.2, 14.8, 8.0,
    "Gaussian–Laplacian\ndecoupling (img)\n→ low, high · frozen",
    C_FROZEN_FC, C_FROZEN_EC, fs=5.3)
box(13.8, 3.2, 14.8, 8.0,
    "Gaussian–Laplacian\ndecoupling (event)\n→ low, high · frozen",
    C_FROZEN_FC, C_FROZEN_EC, fs=5.3)

arrow((11.2, 22.8), (13.8, 23.2))
arrow((11.2, 6.2), (13.8, 7.2))

# Cross-attention
box(34.0, 21.0, 15.8, 7.0,
    "low_cross_att (frozen)\n$Q{=}x_1^{low}$, $K,V{=}x_2^{low}$",
    C_FROZEN_FC, C_FROZEN_EC, fs=5.4)
box(34.0, 4.8, 15.8, 7.0,
    "high_cross_att (frozen)\n$Q{=}x_2^{high}$, $K,V{=}x_1^{high}$",
    C_FROZEN_FC, C_FROZEN_EC, fs=5.4)

# Routing decouple -> cross attention (orthogonal lanes, no crossings)
# img low -> low cross (upper)
arrow((28.6, 25.4), (34.0, 25.0))
# img high -> high cross (lower)
line((28.6, 21.0), (30.0, 21.0))
line((30.0, 21.0), (30.0, 10.4))
arrow((30.0, 10.4), (34.0, 10.4))
# event low -> low cross (upper)
line((28.6, 8.6), (32.4, 8.6))
line((32.4, 8.6), (32.4, 22.4))
arrow((32.4, 22.4), (34.0, 22.4))
# event high -> high cross (lower)
arrow((28.6, 5.6), (34.0, 5.8))

# F_low / F_high junction dots
dot((51.2, 24.5))
dot((51.2, 8.3))
arrow((49.8, 24.5), (51.2, 24.5))
arrow((49.8, 8.3), (51.2, 8.3))
ax.text(52.0, 26.4, "$F_{low}$", fontsize=5.0, ha="center", va="bottom")
ax.text(51.2, 7.6, "$F_{high}$", fontsize=5.4, ha="center", va="top")

# ---- Original FreDFuse branch ----
box(56.5, 21.0, 31.5, 8.0,
    "Original FreDFuse (baseline, frozen)\n$F_{fused} = F_{low} + F_{high}$",
    C_FROZEN_FC, C_FROZEN_EC, fs=6.0)
# F_low -> original (up then right); F_high -> original (straight up, then right)
line((51.2, 24.5), (51.2, 26.0))
arrow((51.2, 26.0), (56.5, 26.0))
line((51.2, 8.3), (51.2, 22.8))
arrow((51.2, 22.8), (56.5, 22.8))

# ---- SpatialGated FreDFuse branch ----
box(56.5, 1.2, 31.5, 14.6,
    "SpatialGated FreDFuse (ours)\n"
    "SpatialGate on $[F_{low}, F_{high}]$ ($2C{=}2048$)\n"
    "Conv $1{\\times}1$: $2048{\\to}32$ → GELU\n"
    "DWConv $3{\\times}3$: $32{\\to}32$ → GELU\n"
    "Conv $1{\\times}1$: $32{\\to}1$ → Sigmoid\n"
    "$\\Rightarrow\\; g\\in(0,1)$ per patch (zero-init, $g_0{=}0.5$)\n"
    "$F_{fused} = g \\odot F_{low} + (1-g)\\odot F_{high}$\n"
    "65,921 params/layer $\\times 4 = 263,684$",
    C_TRAIN_FC, C_TRAIN_EC, fs=5.15)
# mark the trainable gate as the key change
# F_low -> gated via orthogonal lane x=52.9; F_high -> gated direct
line((51.2, 24.5), (52.9, 24.5), color=C_TRAIN_EC)
line((52.9, 24.5), (52.9, 14.0), color=C_TRAIN_EC)
arrow((52.9, 14.0), (56.5, 14.0), color=C_TRAIN_EC)
arrow((51.2, 8.3), (56.5, 8.3), color=C_TRAIN_EC)

# ---- Shared output projection ----
box(90.2, 10.4, 8.8, 14.0,
    "LN\n→\nLinear\nout_proj\n→\nLN\nfrozen",
    C_FROZEN_FC, C_FROZEN_EC, fs=4.7, rounding=0.7)
arrow((88.0, 25.0), (90.2, 20.0), rad=-0.12)
arrow((88.0, 8.3), (90.2, 12.5), rad=0.12)
ax.text(94.6, 9.0, "fused tokens\n$[B,N,C]$", ha="center", va="top",
        fontsize=4.9)

fig.savefig(OUT_DIR / "method_architecture.pdf", format="pdf",
            bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT_DIR / "method_architecture.png", format="png", dpi=300,
            bbox_inches="tight", pad_inches=0.02)
print("saved", OUT_DIR / "method_architecture.pdf")
print("saved", OUT_DIR / "method_architecture.png")

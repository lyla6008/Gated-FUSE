#!/usr/bin/env python3
"""Build degradation curve CSV and plot from results/final/eval/curve_*.json.

Tags expected: curve_<variant>_g<gamma>.json where variant in
{dav2_rel, fuse_orig, nogate, gated}, gamma in {1, 1.5, 2.2}.
Note: all points include 15px/30deg motion blur; g=1.0 means blur-only.
Main figure plots three methods: Pure RGB (DA V2 rel), No-Gate FUSE (10ep),
Gated FUSE (10ep); original FUSE is written to CSV as extra reference if available.
"""
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import argparse

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results/final/eval"
OUT_DIR = ROOT / "results/final"

LABELS = {
    "dav2_rel": "Pure RGB (DA V2 Relative, affine-aligned)",
    "nogate": "No-Gate FUSE (10 ep)",
    "gated": "Gated FUSE (10 ep)",
    "fuse_orig": "Original FUSE (0 ep)",
}
PLOT_VARIANTS = ["dav2_rel", "nogate", "gated"]
COLORS = {"dav2_rel": "#d62728", "nogate": "#1f77b4", "gated": "#2ca02c", "fuse_orig": "#7f7f7f"}
MARKERS = {"dav2_rel": "o", "nogate": "s", "gated": "^", "fuse_orig": "D"}


def main():
    ap = argparse.ArgumentParser(description="Plot degradation curve from results/final/eval/curve_*.json")
    ap.parse_args()

    data = {}
    for p in sorted(EVAL_DIR.glob("curve_*.json")):
        d = json.loads(p.read_text())
        m = re.match(r"curve_(.+)_g([0-9.]+)$", d["tag"])
        if not m:
            continue
        variant, gamma = m.group(1), float(m.group(2))
        data[(variant, gamma)] = d
    gammas = sorted({g for (_, g) in data})
    variants = [v for v in ["dav2_rel", "fuse_orig", "nogate", "gated"] if (v, gammas[0]) in data]
    rows = []
    for v in variants:
        for g in gammas:
            if (v, g) not in data:
                continue
            d = data[(v, g)]
            m = d["metrics"]
            rows.append({"variant": v, "method": LABELS[v], "gamma": g,
                         "d1": m["d1"], "abs_rel": m["abs_rel"], "rmse": m["rmse"],
                         "rmse_log": m["rmse_log"], "frames": d["num_frames_evaluated"],
                         "params_M": d["params_M"]})
    csv_path = OUT_DIR / "degradation_curve.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    (OUT_DIR / "degradation_curve.json").write_text(json.dumps(rows, indent=2))

    metrics = [("d1", r"$\delta_1$ ($\uparrow$)"), ("abs_rel", "AbsRel ($\\downarrow$)"), ("rmse", "RMSE (m) ($\\downarrow$)")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    for ax, (key, ylabel) in zip(axes, metrics):
        for v in PLOT_VARIANTS:
            if (v, gammas[0]) not in data:
                continue
            xs = [g for g in gammas if (v, g) in data]
            ys = [data[(v, g)]["metrics"][key] for g in xs]
            ax.plot(xs, ys, marker=MARKERS[v], color=COLORS[v], linewidth=2, label=LABELS[v])
        ax.set_xlabel(r"$\gamma$  (with fixed 15px/30° motion blur; $\gamma=1.0$ = blur only)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(gammas)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Robustness under low-light gamma + motion blur (day1 fixed 500 frames)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"degradation_curve.{ext}", dpi=180, bbox_inches="tight")
    print(f"wrote {csv_path} and degradation_curve.png/pdf")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build 3 qualitative collages: Clean day1, Night night1, Synthetic combination.

Each row: Input RGB | Event voxel | Gated FUSE g heatmap | Pure RGB depth |
          No-Gate FUSE depth | Gated FUSE depth | GT depth
Depth panels share the same colormap (Spectral, 1.97-80 m; invalid GT black).
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "FUSE"))
sys.path.insert(0, str(ROOT / "scripts"))

from dataset.mvsec import MVSEC  # noqa: E402
from model.FUSE_gated import FUSEGated  # noqa: E402
from model.fuse.utils import clean_pretrained_weight  # noqa: E402
from model.depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402
from phase1_eval import align_relative_inverse_depth  # noqa: E402

MV_CONFIG = dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024],
                 use_bn=False, use_clstoken=False)
MIN_D, MAX_D = 1.97041, 80.0


def colorize_depth(d, cmap="Spectral"):
    dn = np.clip((d - MIN_D) / (MAX_D - MIN_D), 0, 1)
    rgb = (matplotlib.colormaps.get_cmap(cmap)(dn)[..., :3] * 255).astype(np.uint8)
    invalid = ~np.isfinite(d) | (d <= 0) | (d > MAX_D)
    rgb[invalid] = 0
    return rgb[..., ::-1]  # BGR


def viz_voxel(vox, shape=(260, 346)):
    total = vox.sum(axis=0)
    pos = np.clip(total, 0, None)
    neg = np.clip(-total, 0, None)
    scale = np.percentile(np.concatenate([pos.ravel(), neg.ravel()]), 99.5) + 1e-6
    pos = np.clip(pos / scale, 0, 1)
    neg = np.clip(neg / scale, 0, 1)
    rgb = np.zeros((*total.shape, 3), np.float32)
    rgb[..., 0] = pos  # red = ON
    rgb[..., 2] = neg  # blue = OFF
    rgb[..., 1] = 0.25 * (pos + neg)
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    if img.shape[:2] != shape:
        img = cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return img[..., ::-1]  # BGR


def viz_gate(g_grid, shape=(260, 346)):
    g = cv2.resize(g_grid, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    rgb = (matplotlib.colormaps.get_cmap("viridis")(np.clip(g, 0, 1))[..., :3] * 255).astype(np.uint8)
    return rgb[..., ::-1]


def add_label(img, text, scale=0.45):
    img = img.copy()
    cv2.putText(img, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 0), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gated-weights", default=str(ROOT / "weights/gated/best.pth"))
    ap.add_argument("--nogate-weights", default=str(ROOT / "weights/nogate/best.pth"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/final"))
    args = ap.parse_args()
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dav2 = DepthAnythingV2(**MV_CONFIG)
    dav2.load_state_dict(torch.load(ROOT / "weights/da2_relative_vitl.pth", map_location="cpu"), strict=False)
    dav2 = dav2.to(device).eval()
    gated = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3, use_gate=True)
    gated.load_state_dict(clean_pretrained_weight(torch.load(args.gated_weights, map_location="cpu")), strict=True)
    gated = gated.to(device).eval()
    nogate = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3, use_gate=False)
    nogate.load_state_dict(clean_pretrained_weight(torch.load(args.nogate_weights, map_location="cpu")), strict=True)
    nogate = nogate.to(device).eval()

    cases = [
        ("clean_day1", str(ROOT / "data/mvsec_processed/outdoor_day1/split.txt"), 1560),
        ("night_night1", str(ROOT / "data/mvsec_processed/outdoor_night1/split.txt"), 350),
        ("synthetic_gamma1.5_blur", str(ROOT / "data/mvsec_processed/outdoor_day1_degraded/split.txt"), 1560),
    ]
    for name, split, idx in cases:
        lines = [l for l in Path(split).read_text().splitlines() if l.strip()]
        idx = min(idx, len(lines) - 1)
        line = lines[idx]
        img_p, depth_p, vox_p = line.split()[:3]
        ds = MVSEC(split, "val", normalized_d=False, size=(266, 266))
        sample = ds[idx]
        gt = np.load(depth_p).astype(np.float32)
        vox = np.load(vox_p)
        img_raw = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
        img_bgr = cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR)
        x = sample["input"].float().unsqueeze(0).to(device)
        target = torch.from_numpy(gt)
        with torch.no_grad():
            # Pure RGB DA2 relative + affine alignment
            p_raw = dav2(x[:, :3])
            p_dav2 = F.interpolate(p_raw[:, None], gt.shape[-2:], mode="bilinear", align_corners=True)[0, 0]
            p_dav2 = align_relative_inverse_depth(p_dav2, target.to(device), MIN_D, MAX_D).cpu().numpy()
            # No-Gate FUSE
            p_ng = nogate(x)
            p_ng = F.interpolate(p_ng[:, None], gt.shape[-2:], mode="bilinear", align_corners=True)[0, 0].cpu().numpy()
            # Gated FUSE
            p_g = gated(x)
            p_g = F.interpolate(p_g[:, None], gt.shape[-2:], mode="bilinear", align_corners=True)[0, 0].cpu().numpy()
            gmaps = [v.float().cpu().numpy()[0, 0] for v in gated.last_gate_maps.values()]
            g_mean = np.mean(np.stack(gmaps, 0), 0)
        panels = [
            (img_bgr, "Input RGB"),
            (viz_voxel(vox), "Event voxel (B=3)"),
            (viz_gate(g_mean), f"Gated g mean={g_mean.mean():.2f}"),
            (colorize_depth(p_dav2), "Pure RGB (DA V2 rel)"),
            (colorize_depth(p_ng), "No-Gate FUSE"),
            (colorize_depth(p_g), "Gated FUSE"),
            (colorize_depth(gt), "GT depth (m)"),
        ]
        sep = np.full((260, 8, 3), 255, np.uint8)
        row = []
        for i, (p, lab) in enumerate(panels):
            row.append(add_label(p, lab))
            if i < len(panels) - 1:
                row.append(sep)
        collage = cv2.hconcat(row)
        out_p = out_dir / f"collage_{name}.png"
        cv2.imwrite(str(out_p), collage)
        print(f"saved {out_p} frame_idx={idx} image={img_p} gate_mean={g_mean.mean():.4f}")


if __name__ == "__main__":
    main()

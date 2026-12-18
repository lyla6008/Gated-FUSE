#!/usr/bin/env python3
"""Phase 1 evaluation: FUSE vs Pure-RGB Depth Anything V2 on MVSEC.

Conditions (splits):
  clean   : data/mvsec_processed/outdoor_day1/split.txt
  night   : data/mvsec_processed/outdoor_night1/split.txt
  degrade : data/mvsec_processed/outdoor_day1_degraded/split.txt

Models:
  fuse       : FUSE ViT-L fine-tuned on MVSEC (pihaisun/FUSE checkpoints/mvsec_vitl/latest.pth)
  dav2_rel   : Depth Anything V2 ViT-L relative model (official weights), affine-aligned to GT
               in inverse-depth space per frame (standard relative-depth protocol)
  dav2_metric: Depth Anything V2 Metric VKITTI ViT-L (official weights), metric zero-shot

Metrics follow FUSE util.metric.eval_depth(dataset='mvsec'): GT mask
[exp(-3.70378)*80, 80] m, pred clipped to same range, per-frame average over frames.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
FUSE_ROOT = ROOT / "third_party" / "FUSE"
sys.path.insert(0, str(FUSE_ROOT))

from dataset.mvsec import MVSEC  # noqa: E402
from model.FUSE import FUSE  # noqa: E402
from model.fuse.utils import clean_pretrained_weight  # noqa: E402
from model.depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402
from model.depth_anything_v2.dinov2 import DINOv2  # noqa: E402
from model.depth_anything_v2.dpt_metric import DPTHead as MetricDPTHead  # noqa: E402
from util.metric import eval_depth, dataset2params  # noqa: E402

SPLITS = {
    "clean": ROOT / "data/mvsec_processed/outdoor_day1/split.txt",
    "night": ROOT / "data/mvsec_processed/outdoor_night1/split.txt",
    "degrade": ROOT / "data/mvsec_processed/outdoor_day1_degraded/split.txt",
}
WEIGHTS = {
    "fuse": ROOT / "weights/mvsec_vitl.pth",
    "dav2_rel": ROOT / "weights/da2_relative_vitl.pth",
    "dav2_metric": ROOT / "weights/da2_metric_vkitti_vitl.pth",
}

MV_CONFIG = dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024],
                 use_bn=False, use_clstoken=False)


class MetricDepthAnythingV2(nn.Module):
    """Official Depth-Anything-V2 Metric architecture (Sigmoid head * max_depth)."""
    def __init__(self, encoder="vitl", features=256, out_channels=(256, 512, 1024, 1024),
                 max_depth=80.0):
        super().__init__()
        self.encoder = encoder
        self.max_depth = max_depth
        self.intermediate_layer_idx = {"vits": [2, 5, 8, 11], "vitb": [2, 5, 8, 11],
                                       "vitl": [4, 11, 17, 23], "vitg": [9, 19, 29, 39]}
        self.pretrained = DINOv2(model_name=encoder)
        self.depth_head = MetricDPTHead(self.pretrained.embed_dim, features, use_bn=False,
                                        out_channels=list(out_channels), use_clstoken=False)

    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14
        features = self.pretrained.get_intermediate_layers(
            x, self.intermediate_layer_idx[self.encoder], return_class_token=True)
        return self.depth_head(features, patch_h, patch_w).squeeze(1) * self.max_depth


def load_model(name, weights_path, device):
    if name == "fuse":
        model = FUSE(model_name="vitl", max_depth=80.0, event_voxel_chans=3)
        ckpt = torch.load(weights_path, map_location="cpu")
        ckpt = clean_pretrained_weight(ckpt)
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        if missing or unexpected:
            print(f"WARN FUSE load: missing={missing[:5]} unexpected={unexpected[:5]}")
        print(f"[fuse] loaded {weights_path} (missing={len(missing)}, unexpected={len(unexpected)})")
    elif name == "dav2_rel":
        model = DepthAnythingV2(**MV_CONFIG)
        ckpt = torch.load(weights_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        print(f"[dav2_rel] loaded {weights_path} (missing={len(missing)}, unexpected={len(unexpected)})")
        if missing:
            print("  missing:", missing[:5])
    elif name == "dav2_metric":
        model = MetricDepthAnythingV2(max_depth=80.0)
        ckpt = torch.load(weights_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        print(f"[dav2_metric] loaded {weights_path} (missing={len(missing)}, unexpected={len(unexpected)})")
        if missing:
            print("  missing:", missing[:5])
    else:
        raise ValueError(name)
    model = model.to(device).eval()
    return model


def align_relative_inverse_depth(rel_inv_depth, target, min_depth, max_depth):
    """Fit a*rel_inv_depth + b ~= 1/target on valid GT pixels (per-frame least squares)."""
    target = target.to(rel_inv_depth.device)
    valid = torch.isfinite(target) & (target >= min_depth) & (target <= max_depth)
    d = rel_inv_depth[valid].float()
    inv_gt = (1.0 / target[valid]).float()
    if d.numel() < 10 or torch.std(d) < 1e-8:
        return torch.full_like(rel_inv_depth, min_depth)
    A = torch.stack([d, torch.ones_like(d)], dim=1)
    sol = torch.linalg.lstsq(A, inv_gt[:, None]).solution[:, 0]
    a, b = sol[0], sol[1]
    inv_pred = a * rel_inv_depth + b
    inv_lo, inv_hi = 1.0 / max_depth, 1.0 / min_depth
    inv_pred = torch.clamp(inv_pred, inv_lo, inv_hi)
    return 1.0 / inv_pred


def measure_latency(model, in_chans, img_h, img_w, device, iters=100, warmup=10):
    dummy = torch.randn(1, in_chans, img_h, img_w, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
    torch.cuda.synchronize(device)
    times = []
    with torch.no_grad():
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = model(dummy)
            e.record()
            torch.cuda.synchronize(device)
            times.append(s.elapsed_time(e))
    times = np.array(times)
    return float(times.mean()), float(np.median(times)), float(1000.0 / times.mean())


def colorize_depth(depth, min_depth=1.97, max_depth=80.0, cmap="Spectral"):
    d = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0) & (d <= max_depth)
    dn = np.clip((d - min_depth) / (max_depth - min_depth), 0, 1)
    cm = matplotlib.colormaps.get_cmap(cmap)
    rgb = (cm(dn)[..., :3] * 255).astype(np.uint8)
    rgb[~valid] = 0
    return rgb[..., ::-1]  # BGR for cv2


def save_preview(out_png, image_bgr, gt, pred, title):
    h, w = gt.shape
    img_bgr = cv2.resize(image_bgr, (w, h)) if image_bgr.shape[:2] != (h, w) else image_bgr
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    gt_vis = colorize_depth(gt)
    pred_vis = colorize_depth(pred)
    # alignment diagnostic: predicted depth edges overlaid on image
    pred_n = np.clip((np.nan_to_num(pred, nan=0.0) - 2.0) / 78.0, 0, 1)
    pred_u8 = (pred_n * 255).astype(np.uint8)
    edges = cv2.Canny(pred_u8, 20, 60)
    overlay = img_bgr.copy()
    overlay[edges > 0] = (0, 0, 255)
    panels = [img_bgr, gt_vis, pred_vis, overlay]
    labels = ["input RGB (as fed)", "GT depth (m)", f"{title} pred", "pred edges on RGB"]
    sep = np.full((h, 8, 3), 255, np.uint8)
    row = []
    for i, (p, lab) in enumerate(zip(panels, labels)):
        p = p.copy()
        cv2.putText(p, lab, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        row.append(p)
        if i < len(panels) - 1:
            row.append(sep)
    cv2.imwrite(str(out_png), cv2.hconcat(row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(WEIGHTS.keys()))
    ap.add_argument("--condition", required=True, choices=list(SPLITS.keys()))
    ap.add_argument("--split", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out-dir", default="results/phase1")
    ap.add_argument("--img-size", type=int, default=266)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-previews", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    split = Path(args.split) if args.split else SPLITS[args.condition]
    weights = Path(args.weights) if args.weights else WEIGHTS[args.model]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device} model={args.model} condition={args.condition} split={split}")

    model = load_model(args.model, weights, device)
    n_params = sum(p.numel() for p in model.parameters())
    in_chans = 6 if args.model == "fuse" else 3
    # input tensor geometry after MVSEC transform at size 266: 266 x 350
    lat_mean, lat_med, fps = measure_latency(model, in_chans, args.img_size, args.img_size + 84, device)
    print(f"params={n_params/1e6:.3f}M latency_mean={lat_mean:.2f}ms median={lat_med:.2f}ms fps={fps:.1f}")

    ds = MVSEC(str(split), "val", normalized_d=False, size=(args.img_size, args.img_size))
    if args.limit:
        ds.filelist = ds.filelist[: args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=True, drop_last=False)

    params = dataset2params["mvsec"]
    min_depth = float(np.exp(-params["reg_factor"]) * params["clip_distance"])
    max_depth = float(params["clip_distance"])
    metric_keys = ["d1", "d2", "d3", "abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog"]
    sums = {k: 0.0 for k in metric_keys}
    n_frames = 0
    n_skipped = 0
    per_frame_rows = []
    preview_indices = set()

    t0 = time.time()
    frame_idx = 0
    for bi, batch in enumerate(loader):
        inputs = batch["input"].float().to(device, non_blocking=True)
        targets = batch["depth"].float()
        img_paths = batch["image_path"]
        bs = inputs.shape[0]
        with torch.no_grad():
            if args.model == "fuse":
                preds = model(inputs)
            else:
                x = inputs[:, :3]
                if args.model == "dav2_rel":
                    preds_raw = model(x)
                    # interpolate inverse-depth map to GT resolution before alignment
                    preds_list = []
                    for j in range(bs):
                        p = F.interpolate(preds_raw[j][None, None], targets[j].shape[-2:],
                                          mode="bilinear", align_corners=True)[0, 0]
                        preds_list.append(p)
                    preds = torch.stack(preds_list, dim=0)
                else:
                    preds_raw = model(x)
                    preds = F.interpolate(preds_raw[:, None], targets.shape[-2:],
                                          mode="bilinear", align_corners=True)[:, 0]
            if args.model == "fuse":
                preds = F.interpolate(preds[:, None], targets.shape[-2:],
                                      mode="bilinear", align_corners=True)[:, 0]

        for j in range(bs):
            target = targets[j]
            pred = preds[j]
            if args.model == "dav2_rel":
                pred = align_relative_inverse_depth(pred, target, min_depth, max_depth)
            valid = torch.isfinite(target) & (target >= min_depth) & (target <= max_depth)
            if valid.sum().item() < 10:
                n_skipped += 1
                frame_idx += 1
                continue
            cur = eval_depth(pred.cpu(), target.cpu(), dataset="mvsec")
            for k in metric_keys:
                sums[k] += cur[k]
            n_frames += 1
            per_frame_rows.append({"frame_index": frame_idx, "image_path": img_paths[j],
                                   **{k: cur[k] for k in metric_keys}})

            # save previews for first, middle, last frames (based on dataset length)
            if not args.no_previews:
                n_total = len(ds)
                wanted = {0, n_total // 3, (2 * n_total) // 3, n_total - 1}
                if frame_idx in wanted:
                    img = cv2.imread(img_paths[j], cv2.IMREAD_GRAYSCALE)
                    fn = f"{args.condition}_{args.model}_frame{frame_idx:05d}.png"
                    save_preview(preview_dir / fn, img, target.cpu().numpy(), pred.cpu().numpy(),
                                 f"{args.condition}/{args.model}")
            frame_idx += 1
        if (bi + 1) % 20 == 0:
            print(f"  batch {bi+1}/{len(loader)} frames={n_frames} elapsed={time.time()-t0:.1f}s")

    means = {k: (sums[k] / n_frames if n_frames else float("nan")) for k in metric_keys}
    result = {
        "model": args.model, "condition": args.condition, "split": str(split),
        "weights": str(weights), "num_frames_evaluated": n_frames,
        "num_frames_skipped": n_skipped, "eval_seconds": round(time.time() - t0, 1),
        "params": int(n_params), "params_M": round(n_params / 1e6, 3),
        "latency_ms_mean": round(lat_mean, 3), "latency_ms_median": round(lat_med, 3),
        "fps": round(fps, 2), "input_geometry_for_latency": [1, in_chans, args.img_size, args.img_size + 84],
        "metrics": {k: round(means[k], 6) for k in metric_keys},
        "metric_protocol": {
            "dataset": "mvsec", "clip_distance": max_depth, "min_depth": min_depth,
            "dav2_rel_alignment": "per-frame least-squares affine alignment in inverse-depth space"
                                  if args.model == "dav2_rel" else None,
        },
    }
    res_path = out_dir / f"{args.condition}_{args.model}.json"
    res_path.write_text(json.dumps(result, indent=2))
    csv_path = out_dir / f"{args.condition}_{args.model}_per_frame.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(per_frame_rows[0].keys()) if per_frame_rows else ["frame_index"])
        wr.writeheader()
        wr.writerows(per_frame_rows)
    print(json.dumps(result["metrics"], indent=2))
    print(f"saved -> {res_path} ({n_frames} frames, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()

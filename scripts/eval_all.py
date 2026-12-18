#!/usr/bin/env python3
"""Unified final evaluation for all methods and splits.

Variants:
  dav2_rel   : Depth Anything V2 Relative ViT-L + per-frame affine alignment in inverse depth
  dav2_metric: Depth Anything V2 Metric VKITTI ViT-L (zero-shot metric)
  fuse_orig  : Original FUSE ViT-L (official MVSEC checkpoint)
  gated      : Final Gated FUSE (10 ep) from results/final/train_gated/best.pth
  nogate     : No-Gate FUSE (10 ep control) from results/final/train_nogate/best.pth
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
FUSE_ROOT = ROOT / "third_party" / "FUSE"
sys.path.insert(0, str(FUSE_ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dataset.mvsec import MVSEC  # noqa: E402
from model.FUSE import FUSE  # noqa: E402
from model.FUSE_gated import FUSEGated  # noqa: E402
from model.fuse.utils import clean_pretrained_weight  # noqa: E402
from model.depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402
from util.metric import eval_depth  # noqa: E402
from phase1_eval import MetricDepthAnythingV2, align_relative_inverse_depth  # noqa: E402

MV_CONFIG = dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024],
                 use_bn=False, use_clstoken=False)


def load_model(variant, weights, device):
    if variant == "dav2_rel":
        model = DepthAnythingV2(**MV_CONFIG)
        ck = torch.load(weights, map_location="cpu")
        m, u = model.load_state_dict(ck, strict=False)
        print(f"[dav2_rel] missing={len(m)} unexpected={len(u)}")
        return model.to(device).eval()
    if variant == "dav2_metric":
        model = MetricDepthAnythingV2(max_depth=80.0)
        ck = torch.load(weights, map_location="cpu")
        m, u = model.load_state_dict(ck, strict=False)
        print(f"[dav2_metric] missing={len(m)} unexpected={len(u)}")
        return model.to(device).eval()
    if variant == "fuse_orig":
        model = FUSE(model_name="vitl", max_depth=80.0, event_voxel_chans=3)
        ck = clean_pretrained_weight(torch.load(weights, map_location="cpu"))
        m, u = model.load_state_dict(ck, strict=False)
        print(f"[fuse_orig] missing={len(m)} unexpected={len(u)}")
        return model.to(device).eval()
    if variant in ("gated", "nogate"):
        model = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3,
                          use_gate=(variant == "gated"), gate_mid=32)
        ck = clean_pretrained_weight(torch.load(weights, map_location="cpu"))
        m, u = model.load_state_dict(ck, strict=False)
        print(f"[{variant}] loaded {weights} missing={len(m)} unexpected={len(u)}")
        assert len(m) == 0 and len(u) == 0, (m[:3], u[:3])
        model.freeze_encoders = True
        return model.to(device).eval()
    raise ValueError(variant)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True,
                    choices=["dav2_rel", "dav2_metric", "fuse_orig", "gated", "nogate"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default="results/final/eval")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = load_model(args.variant, args.weights, device)
    n_params = sum(p.numel() for p in model.parameters())

    ds = MVSEC(args.split, "val", normalized_d=False, size=(266, 266))
    if args.limit:
        ds.filelist = ds.filelist[:args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True, drop_last=False)
    min_depth, max_depth = 1.97041, 80.0
    keys = ["d1", "d2", "d3", "abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog"]
    sums = {k: 0.0 for k in keys}
    n_frames, n_skipped = 0, 0
    rows = []
    g_sum, g_sq, g_n = 0.0, 0.0, 0
    t0 = time.time()
    for bi, batch in enumerate(loader):
        x = batch["input"].float().to(device, non_blocking=True)
        targets = batch["depth"].float()
        paths = batch["image_path"]
        if args.variant in ("dav2_rel", "dav2_metric"):
            preds_raw = model(x[:, :3])
            preds = F.interpolate(preds_raw[:, None], targets.shape[-2:],
                                  mode="bilinear", align_corners=True)[:, 0]
        else:
            preds = model(x)
            if args.variant in ("fuse_orig", "gated", "nogate"):
                preds = F.interpolate(preds[:, None], targets.shape[-2:],
                                      mode="bilinear", align_corners=True)[:, 0]
            if args.variant == "gated" and getattr(model, "last_gate_maps", None):
                for gm in model.last_gate_maps.values():
                    gg = gm.float()
                    g_sum += float(gg.sum().item())
                    g_sq += float((gg * gg).sum().item())
                    g_n += gg.numel()
        for j in range(x.shape[0]):
            target_cpu = targets[j]
            if args.variant == "dav2_rel":
                pred = align_relative_inverse_depth(preds[j], target_cpu, min_depth, max_depth).cpu()
            else:
                pred = preds[j].cpu()
            valid = torch.isfinite(target_cpu) & (target_cpu >= min_depth) & (target_cpu <= max_depth)
            if valid.sum().item() < 10:
                n_skipped += 1
                continue
            cur = eval_depth(pred, target_cpu, dataset="mvsec")
            for k in keys:
                sums[k] += cur[k]
            n_frames += 1
            rows.append({"image_path": paths[j], **{k: cur[k] for k in keys}})
        if (bi + 1) % 100 == 0:
            print(f"  {args.tag}: batch {bi+1}/{len(loader)} frames={n_frames} elapsed={time.time()-t0:.1f}s", flush=True)
    means = {k: round(sums[k] / max(1, n_frames), 6) for k in keys}
    res = {
        "variant": args.variant, "weights": str(args.weights), "tag": args.tag,
        "split": str(args.split), "num_frames_evaluated": n_frames,
        "num_frames_skipped": n_skipped, "params": int(n_params),
        "params_M": round(n_params / 1e6, 3), "metrics": means,
        "gate_mean": round(g_sum / g_n, 5) if g_n else None,
        "gate_std": round(float(max(0.0, g_sq / g_n - (g_sum / g_n) ** 2) ** 0.5), 5) if g_n else None,
        "eval_seconds": round(time.time() - t0, 1),
    }
    (out_dir / f"{args.tag}.json").write_text(json.dumps(res, indent=2))
    if rows:
        with open(out_dir / f"{args.tag}_per_frame.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    print(json.dumps(res, indent=2))
    print(f"saved {out_dir/f'{args.tag}.json'} frames={n_frames} {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Final unified latency benchmark: all methods, same 3090, batch_size=1, 266x350."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "FUSE"))
sys.path.insert(0, str(ROOT / "scripts"))

from model.FUSE import FUSE  # noqa: E402
from model.FUSE_gated import FUSEGated  # noqa: E402
from model.fuse.utils import clean_pretrained_weight  # noqa: E402
from model.depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402
from phase1_eval import MetricDepthAnythingV2  # noqa: E402
import argparse

MV_CONFIG = dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024],
                 use_bn=False, use_clstoken=False)


def measure(model, in_ch, device, iters=100, warmup=10):
    model.eval()
    x = torch.randn(1, in_ch, 266, 350, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
    torch.cuda.synchronize(device)
    ts = []
    with torch.no_grad():
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            model(x)
            e.record()
            torch.cuda.synchronize(device)
            ts.append(s.elapsed_time(e))
    ts = np.array(ts)
    return float(ts.mean()), float(np.median(ts)), float(1000.0 / ts.mean())


def main():
    ap = argparse.ArgumentParser(description="Measure batch=1 latency/params for final models")
    ap.parse_args()

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    specs = [
        ("Pure RGB (DA V2 Relative ViT-L)", "dav2_rel", 3,
         ROOT / "weights/da2_relative_vitl.pth"),
        ("Pure RGB (DA V2 Metric VKITTI ViT-L)", "dav2_metric", 3,
         ROOT / "weights/da2_metric_vkitti_vitl.pth"),
        ("Original FUSE (ViT-L)", "fuse_orig", 6,
         ROOT / "weights/mvsec_vitl.pth"),
        ("Gated FUSE (10ep)", "gated", 6,
         ROOT / "weights/gated/best.pth"),
        ("No-Gate FUSE (10ep)", "nogate", 6,
         ROOT / "weights/nogate/best.pth"),
    ]
    out = {}
    for name, key, in_ch, wp in specs:
        if key == "dav2_rel":
            model = DepthAnythingV2(**MV_CONFIG)
            model.load_state_dict(torch.load(wp, map_location="cpu"), strict=False)
        elif key == "dav2_metric":
            model = MetricDepthAnythingV2(max_depth=80.0)
            model.load_state_dict(torch.load(wp, map_location="cpu"), strict=False)
        elif key == "fuse_orig":
            model = FUSE(model_name="vitl", max_depth=80.0, event_voxel_chans=3)
            model.load_state_dict(clean_pretrained_weight(torch.load(wp, map_location="cpu")), strict=False)
        elif key == "gated":
            model = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3, use_gate=True)
            model.load_state_dict(clean_pretrained_weight(torch.load(wp, map_location="cpu")), strict=True)
        elif key == "nogate":
            model = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3, use_gate=False)
            model.load_state_dict(clean_pretrained_weight(torch.load(wp, map_location="cpu")), strict=True)
        model = model.to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        mean_ms, med_ms, fps = measure(model, in_ch, device)
        out[key] = {"name": name, "params": int(n_params),
                    "params_M": round(n_params / 1e6, 3),
                    "latency_ms_mean": round(mean_ms, 3),
                    "latency_ms_median": round(med_ms, 3),
                    "fps": round(fps, 2),
                    "input_shape": [1, in_ch, 266, 350],
                    "batch_size": 1, "gpu": torch.cuda.get_device_name(0)}
        print(key, out[key], flush=True)
        del model
        torch.cuda.empty_cache()
        time.sleep(1)
    p = ROOT / "results/final/latency.json"
    p.write_text(json.dumps(out, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()

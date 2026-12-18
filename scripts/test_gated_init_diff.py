#!/usr/bin/env python3
"""Measure initial output difference between Gated FUSE (g=0.5 at zero-init)
and original FUSE under identical weights and input; also verify no-gate variant."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "FUSE"))

from dataset.mvsec import MVSEC  # noqa: E402
from model.FUSE import FUSE  # noqa: E402
from model.FUSE_gated import FUSEGated  # noqa: E402
from model.fuse.utils import clean_pretrained_weight  # noqa: E402
import argparse


def main():
    ap = argparse.ArgumentParser(description="Measure initial g=0.5 Gated FUSE vs original FUSE difference")
    ap.parse_args()

    device = torch.device("cuda:0")
    ckpt = clean_pretrained_weight(torch.load(ROOT / "weights/mvsec_vitl.pth", map_location="cpu"))
    orig = FUSE(model_name="vitl", max_depth=80.0, event_voxel_chans=3)
    mo, uo = orig.load_state_dict(ckpt, strict=False)
    print(f"[orig] missing={len(mo)} unexpected={len(uo)}")
    gated = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3, use_gate=True)
    mg, ug = gated.load_state_dict(ckpt, strict=False)
    print(f"[gated] missing={len(mg)} unexpected={len(ug)} missing_sample={mg[:4]}")
    assert all(k.startswith("prompt_fuse.") and ".spatial_gate." in k for k in mg), mg[:5]
    assert len(ug) == 0
    n_gate = sum(p.numel() for n, p in gated.named_parameters() if ".spatial_gate." in n)
    print(f"spatial_gate params total={n_gate} ({n_gate/1e6:.4f} M), depth_head.use_clstoken={gated.depth_head.use_clstoken}")

    nogate = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3, use_gate=False)
    mn, un = nogate.load_state_dict(ckpt, strict=False)
    print(f"[nogate] missing={len(mn)} unexpected={len(un)}")
    assert len(mn) == 0 and len(un) == 0

    orig = orig.to(device).eval()
    gated = gated.to(device).eval()
    nogate = nogate.to(device).eval()

    ds = MVSEC(str(ROOT / "data/mvsec_processed/outdoor_day1/split.txt"), "val",
               normalized_d=False, size=(266, 266))
    sample = ds[0]
    x = sample["input"].float().unsqueeze(0).to(device)
    with torch.no_grad():
        y_orig = orig(x)
        y_gated = gated(x)
        y_nogate = nogate(x)
        gvals = [v.float() for v in gated.last_gate_maps.values()]
        gall = torch.cat([g.flatten() for g in gvals])
        gate_min, gate_max, gate_mean = gall.min().item(), gall.max().item(), gall.mean().item()
        gates_present = list(gated.last_gate_maps.keys())
    diff = (y_gated - y_orig).abs()
    diff_ng = (y_nogate - y_orig).abs()
    res = {
        "input_source": str(ROOT / "data/mvsec_processed/outdoor_day1/split.txt") + " frame0",
        "input_shape": list(x.shape),
        "gate_init_min": gate_min, "gate_init_max": gate_max, "gate_init_mean": gate_mean,
        "gate_stages": gates_present,
        "gated_vs_orig": {
            "max_abs_diff": diff.max().item(), "mean_abs_diff": diff.mean().item(),
            "rel_max": (diff / (y_orig.abs() + 1e-8)).max().item(),
            "rmse_diff": diff.pow(2).mean().sqrt().item(),
            "pred_orig_mean": y_orig.mean().item(), "pred_gated_mean": y_gated.mean().item(),
        },
        "nogate_vs_orig": {
            "max_abs_diff": diff_ng.max().item(), "mean_abs_diff": diff_ng.mean().item(),
            "bit_equal": bool(torch.equal(y_nogate, y_orig)),
        },
        "gated_output_shape": list(y_gated.shape),
        "spatial_gate_params": int(n_gate),
    }
    out = ROOT / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)
    (out / "init_diff.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

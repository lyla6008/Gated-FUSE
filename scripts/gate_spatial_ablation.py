#!/usr/bin/env python3
"""Training-free spatial gate ablation on fixed day2 200-frame validation sets.

Modes:
  learned      : learned per-patch spatial gate g(x,y)
  spatial_mean : per layer & per frame, set g to its spatial mean mean(g)
  fixed_0.5    : all gates fixed to 0.5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "FUSE"))

from dataset.mvsec import MVSEC  # noqa: E402
from model.FUSE_gated import FUSEGated  # noqa: E402
from model.fuse.utils import clean_pretrained_weight  # noqa: E402
from util.metric import eval_depth  # noqa: E402

VAL_DIR = ROOT / "data/mvsec_processed/outdoor_day2_val_degraded"


@torch.no_grad()
def eval_cond(model, cond, device, batch_size=4, workers=4):
    split = VAL_DIR / f"val_{cond}_sub200.txt"
    ds = MVSEC(str(split), "val", normalized_d=False, size=(266, 266))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=True, drop_last=False)
    sums = {"d1": 0.0, "abs_rel": 0.0, "rmse": 0.0, "rmse_log": 0.0}
    n = 0
    g_sum = g_sq = 0.0
    g_n = 0
    for batch in loader:
        x = batch["input"].float().to(device, non_blocking=True)
        depth = batch["depth"].float()
        pred = model(x)
        pred = F.interpolate(pred[:, None], depth.shape[-2:], mode="bilinear",
                             align_corners=True)[:, 0]
        for gm in model.last_gate_maps.values():
            gg = gm.float()
            g_sum += float(gg.sum().item())
            g_sq += float((gg * gg).sum().item())
            g_n += gg.numel()
        for j in range(x.shape[0]):
            t, p = depth[j], pred[j].cpu()
            valid = torch.isfinite(t) & (t >= 1.97041) & (t <= 80.0)
            if valid.sum().item() < 10:
                continue
            cur = eval_depth(p, t, dataset="mvsec")
            for k in sums:
                sums[k] += cur[k]
            n += 1
    res = {k: round(v / max(1, n), 6) for k, v in sums.items()}
    res["frames"] = n
    if g_n:
        m = g_sum / g_n
        res["gate_mean"] = round(float(m), 5)
        res["gate_std"] = round(float(max(0.0, g_sq / g_n - m * m) ** 0.5), 5)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "weights/gated/best.pth"))
    ap.add_argument("--modes", nargs="+", required=True,
                    choices=["learned", "spatial_mean", "fixed_0.5"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default=str(ROOT / "results/final"))
    args = ap.parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    model = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3,
                      use_gate=True, gate_mid=32)
    model.load_state_dict(clean_pretrained_weight(torch.load(args.weights, map_location="cpu")),
                          strict=True)
    model.freeze_encoders = True
    model = model.to(device).eval()
    for mode in args.modes:
        model.set_gate_override_mode(mode)
        res = {"mode": mode, "weights": args.weights, "conditions": {}}
        for cond in ["clean", "lowlight", "blur", "both"]:
            res["conditions"][cond] = eval_cond(model, cond, device)
            print(f"[{mode}] {cond}: {res['conditions'][cond]}", flush=True)
        res["mean_abs_rel"] = round(float(np.mean(
            [res["conditions"][c]["abs_rel"] for c in ["clean", "lowlight", "blur", "both"]])), 6)
        p = out_dir / f"gate_spatial_ablation_{mode}.json"
        p.write_text(json.dumps(res, indent=2))
        print(f"saved {p}")


if __name__ == "__main__":
    main()

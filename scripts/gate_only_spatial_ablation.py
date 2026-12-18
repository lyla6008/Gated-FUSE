#!/usr/bin/env python3
"""Paper-check supplemental: Gate-Only spatial ablation (inference only).

Loads results/exp_gate_only/train/best.pth and evaluates 4 inference modes:
  learned      : learned per-patch spatial gate g(x,y)
  spatial_mean : per layer per frame replace g by its spatial mean mean(g)
  fixed_0.5    : all gates fixed to 0.5
  fixed_0.52   : all gates fixed to 0.52
on Day2 fixed 200-frame validation set (4 conditions) and Night1 (1051 frames).

Also reports TRUE spatial std: for each layer and each frame compute std over
the spatial (patch) dimensions, then average over all layers and frames.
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
FUSE_ROOT = ROOT / "third_party" / "FUSE"
sys.path.insert(0, str(FUSE_ROOT))

from dataset.mvsec import MVSEC
from model.FUSE_gated import FUSEGated
from model.fuse.utils import clean_pretrained_weight
from util.metric import eval_depth

VAL_DIR = ROOT / "data/mvsec_processed/outdoor_day2_val_degraded"
NIGHT_SPLIT = ROOT / "data/mvsec_processed/outdoor_night1/split.txt"


@torch.no_grad()
def eval_split(model, split, device, batch_size=4, workers=4):
    ds = MVSEC(str(split), "val", normalized_d=False, size=(266, 266))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    sums = {"d1": 0.0, "abs_rel": 0.0, "rmse": 0.0, "rmse_log": 0.0}
    n = 0
    g_sum = 0.0
    g_sq = 0.0
    g_n = 0
    sp_std_sum = 0.0
    sp_std_n = 0
    for batch in loader:
        x = batch["input"].float().to(device, non_blocking=True)
        depth = batch["depth"].float()
        pred = model(x)
        pred = F.interpolate(pred[:, None], depth.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
        # gate stats from actual g used in this mode
        for gm in model.last_gate_maps.values():
            gg = gm.float()  # [B,1,ph,pw]
            g_sum += float(gg.sum().item())
            g_sq += float((gg * gg).sum().item())
            g_n += gg.numel()
            # TRUE spatial std: std over spatial dims (ph,pw) per layer per frame, then average
            per_map_std = gg.std(dim=(2, 3), unbiased=False)  # [B,1]
            sp_std_sum += float(per_map_std.sum().item())
            sp_std_n += per_map_std.numel()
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
        res["gate_mean"] = round(float(m), 6)
        res["spatial_std"] = round(float(sp_std_sum / max(1, sp_std_n)), 6)
        # pooled std across layers/frames/pixels (old style, for reference)
        res["pooled_std"] = round(float(max(0.0, g_sq / g_n - m * m) ** 0.5), 6)
    return res


def apply_mode(model, mode):
    if mode == "learned":
        model.set_gate_override_mode("learned")
    elif mode == "spatial_mean":
        model.set_gate_override_mode("spatial_mean")
    elif mode == "fixed_0.5":
        model.set_gate_override_mode("fixed_0.5")
    elif mode == "fixed_0.52":
        model.set_gate_override_mode("fixed", 0.52)
    else:
        raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "weights/gate_only/best.pth"))
    ap.add_argument("--modes", nargs="+", required=True,
                    choices=["learned", "spatial_mean", "fixed_0.5", "fixed_0.52"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default=str(ROOT / "results/paper_check"))
    args = ap.parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3,
                      use_gate=True, gate_mid=32)
    ck = clean_pretrained_weight(torch.load(args.weights, map_location="cpu"))
    miss, unexp = model.load_state_dict(ck, strict=False)
    print(f"loaded {args.weights} missing={len(miss)} unexpected={len(unexp)}")
    assert len(miss) == 0 and len(unexp) == 0, (miss[:3], unexp[:3])
    model.freeze_encoders = True
    model = model.to(device).eval()

    for mode in args.modes:
        apply_mode(model, mode)
        res = {"mode": mode, "weights": args.weights, "conditions": {}}
        for cond in ["clean", "lowlight", "blur", "both"]:
            split = VAL_DIR / f"val_{cond}_sub200.txt"
            res["conditions"][cond] = eval_split(model, split, device)
            print(f"[{mode}] day2_val_{cond}: {res['conditions'][cond]}", flush=True)
        res["conditions"]["night1"] = eval_split(model, NIGHT_SPLIT, device)
        print(f"[{mode}] night1: {res['conditions']['night1']}", flush=True)
        res["day2_mean_abs_rel"] = round(float(np.mean(
            [res["conditions"][c]["abs_rel"] for c in ["clean", "lowlight", "blur", "both"]])), 6)
        p = out_dir / f"gate_only_spatial_{mode}.json"
        p.write_text(json.dumps(res, indent=2))
        print(f"saved {p}", flush=True)


if __name__ == "__main__":
    main()

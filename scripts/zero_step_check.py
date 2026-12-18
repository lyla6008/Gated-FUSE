#!/usr/bin/env python3
"""0-step consistency check: init_gate (g=0.5, zero-init gate) vs No-Gate (step 1176)."""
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
from dataset.mvsec import MVSEC
from model.FUSE_gated import FUSEGated
from util.metric import eval_depth

VAL_DIR = ROOT / "data/mvsec_processed/outdoor_day2_val_degraded"
TEST = {
    "clean": ROOT / "data/mvsec_processed/outdoor_day1/split.txt",
    "night": ROOT / "data/mvsec_processed/outdoor_night1/split.txt",
    "degrade": ROOT / "data/mvsec_processed/outdoor_day1_degraded/split.txt",
}


@torch.no_grad()
def eval_split(model, split, device, batch_size=4, workers=4):
    ds = MVSEC(str(split), "val", normalized_d=False, size=(266, 266))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    sums = {"d1": 0.0, "abs_rel": 0.0, "rmse": 0.0, "rmse_log": 0.0}
    n = 0
    g_sum = g_sq = g_n = 0.0
    for batch in loader:
        x = batch["input"].float().to(device, non_blocking=True)
        depth = batch["depth"].float()
        pred = model(x)
        pred = F.interpolate(pred[:, None], depth.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
        for gm in model.last_gate_maps.values():
            gg = gm.float(); g_sum += float(gg.sum()); g_sq += float((gg*gg).sum()); g_n += gg.numel()
        for j in range(x.shape[0]):
            t, p = depth[j], pred[j].cpu()
            valid = torch.isfinite(t) & (t >= 1.97041) & (t <= 80.0)
            if valid.sum() < 10:
                continue
            c = eval_depth(p, t, dataset="mvsec")
            for k in sums:
                sums[k] += c[k]
            n += 1
    r = {k: round(v / max(1, n), 6) for k, v in sums.items()}
    r["frames"] = n
    if g_n:
        m = g_sum / g_n
        r["gate_mean"] = round(float(m), 6)
        r["gate_std"] = round(float(max(0.0, g_sq/g_n - m*m) ** 0.5), 6)
    return r


def main():
    ap = argparse.ArgumentParser(description="0-step consistency check: init_gate (g=0.5) vs No-Gate")
    ap.add_argument("--weights", default=str(ROOT / "weights/init_gate.pth"))
    ap.add_argument("--out", default=str(ROOT / "results/exp_gate_only/zero_step_check.json"))
    args = ap.parse_args()
    device = torch.device("cuda:0")
    model = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3, use_gate=True, gate_mid=32)
    from model.fuse.utils import clean_pretrained_weight
    ck = clean_pretrained_weight(torch.load(args.weights, map_location="cpu"))
    model.load_state_dict(ck, strict=True)
    model.freeze_encoders = True
    model = model.to(device).eval()

    out = {"init_gate_val": {}, "init_gate_test": {}, "no_gate_reference": {}}
    # val sub200 4 conditions
    for cond in ["clean", "lowlight", "blur", "both"]:
        split = VAL_DIR / f"val_{cond}_sub200.txt"
        out["init_gate_val"][cond] = eval_split(model, split, device)
        print(f"init_gate val {cond}: {out['init_gate_val'][cond]}", flush=True)
    # test 3 conditions
    for cond, split in TEST.items():
        out["init_gate_test"][cond] = eval_split(model, split, device)
        print(f"init_gate test {cond}: {out['init_gate_test'][cond]}", flush=True)

    # No-Gate references
    ng_sel = json.loads((ROOT/"results/final/train_nogate/selection.json").read_text())
    out["no_gate_reference"]["val"] = {
        c: {"d1": ng_sel["selected_val"][c]["d1"], "abs_rel": ng_sel["selected_val"][c]["abs_rel"],
            "rmse": ng_sel["selected_val"][c]["rmse"], "rmse_log": ng_sel["selected_val"][c]["rmse_log"]}
        for c in ["clean", "lowlight", "blur", "both"]}
    out["no_gate_reference"]["test"] = {}
    for cond, fname in [("clean", "main_nogate_clean"), ("night", "main_nogate_night"), ("degrade", "main_nogate_degrade")]:
        d = json.loads((ROOT/f"results/final/eval/{fname}.json").read_text())["metrics"]
        out["no_gate_reference"]["test"][cond] = {k: d[k] for k in ["d1", "abs_rel", "rmse", "rmse_log"]}

    # diff
    print("\n=== 0-step (g=0.5) vs No-Gate (step1176) consistency ===")
    diffs = {}
    for cond in ["clean", "lowlight", "blur", "both"]:
        a = out["init_gate_val"][cond]; b = out["no_gate_reference"]["val"][cond]
        d = {k: round(a[k] - b[k], 6) for k in ["d1", "abs_rel", "rmse", "rmse_log"]}
        diffs[f"val_{cond}"] = d
        print(f"val {cond}: Δd1={d['d1']:+.6f} Δabsrel={d['abs_rel']:+.6f} Δrmse={d['rmse']:+.6f} Δrmselog={d['rmse_log']:+.6f}")
    for cond in ["clean", "night", "degrade"]:
        a = out["init_gate_test"][cond]; b = out["no_gate_reference"]["test"][cond]
        d = {k: round(a[k] - b[k], 6) for k in ["d1", "abs_rel", "rmse", "rmse_log"]}
        diffs[f"test_{cond}"] = d
        print(f"test {cond}: Δd1={d['d1']:+.6f} Δabsrel={d['abs_rel']:+.6f} Δrmse={d['rmse']:+.6f} Δrmselog={d['rmse_log']:+.6f}")
    out["diffs"] = diffs
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("saved results/exp_gate_only/zero_step_check.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Verify actual model input/output tensor shapes for FUSE and DA V2."""
import argparse
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"third_party/FUSE"))
sys.path.insert(0, str(ROOT/"scripts"))
from dataset.mvsec import MVSEC
from model.FUSE import FUSE
from model.depth_anything_v2.dpt import DepthAnythingV2
from model.fuse.utils import clean_pretrained_weight
from torch.utils.data import DataLoader

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verify actual model input/output tensor shapes")
    ap.add_argument("--split", default=str(ROOT / "data/mvsec_processed/outdoor_day1/split.txt"))
    ap.add_argument("--fuse-weights", default=str(ROOT / "weights/mvsec_vitl.pth"))
    ap.add_argument("--dav2-weights", default=str(ROOT / "weights/da2_relative_vitl.pth"))
    ap.add_argument("--out", default=str(ROOT / "results/paper_check/model_io_shape_check.json"))
    args = ap.parse_args()

device = torch.device("cuda:0")
split = Path(args.split)
ds = MVSEC(str(split), "val", normalized_d=False, size=(266, 266))
batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)))
x6 = batch["input"].float().to(device)
x3 = x6[:, :3]
out = {"batch_6ch_shape": list(x6.shape), "batch_3ch_image_shape": list(x3.shape)}

fuse = FUSE(model_name="vitl", max_depth=80.0, event_voxel_chans=3)
fuse.load_state_dict(clean_pretrained_weight(torch.load(Path(args.fuse_weights), map_location="cpu")), strict=False)
fuse = fuse.to(device).eval()
with torch.no_grad():
    y_f = fuse(x6)
out["fuse"] = {"input_shape": list(x6.shape), "output_shape": list(y_f.shape),
               "note": "Vit patch 14 -> token grid 19x25; DPT head returns 266x350; eval interpolates bilinear to GT 260x346"}

dav2 = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256,512,1024,1024], use_bn=False, use_clstoken=False)
dav2.load_state_dict(torch.load(Path(args.dav2_weights), map_location="cpu"), strict=False)
dav2 = dav2.to(device).eval()
with torch.no_grad():
    y_d = dav2(x3)
out["dav2_rel"] = {"input_shape": list(x3.shape), "output_shape": list(y_d.shape),
                   "note": "same MVSEC val transform (RGB channels); relative inverse depth; eval interpolates bilinear to 260x346 then affine-aligns"}
out["single_frame_latency_input"] = {"fuse": [1,6,266,350], "dav2": [1,3,266,350]}
print(json.dumps(out, indent=2))
Path(args.out).write_text(json.dumps(out, indent=2))

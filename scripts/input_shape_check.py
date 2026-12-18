#!/usr/bin/env python3
"""Verify actual input tensor shapes/dtypes through the preprocessing pipeline."""
import argparse
import sys, json
from pathlib import Path
import numpy as np, torch, cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"third_party/FUSE"))
sys.path.insert(0, str(ROOT/"scripts"))
from dataset.mvsec import MVSEC
from dataset.mvsec_degraded import MVSECDegraded
from dataset.transform import Resize
from torch.utils.data import DataLoader

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verify actual preprocessing input tensor shapes")
    ap.add_argument("--split", default=str(ROOT / "data/mvsec_processed/outdoor_day1/split.txt"))
    ap.add_argument("--out", default=str(ROOT / "results/paper_check/input_shape_check.json"))
    args = ap.parse_args()

out = {}
# raw files
split = Path(args.split)
line = [l for l in split.read_text().splitlines() if l.strip()][0]
img_p, dep_p, vox_p = line.split()
raw_img = cv2.imread(img_p)
raw_depth = np.load(dep_p)
vox = np.load(vox_p)
out["raw"] = {"image_path": img_p, "cv2_image_shape": list(raw_img.shape),
              "depth_npy_shape": list(raw_depth.shape), "voxel_npy_shape": list(vox.shape)}

# Resize geometry calculation
rz = Resize(width=266, height=266, resize_target=False, keep_aspect_ratio=True,
            ensure_multiple_of=14, resize_method="lower_bound",
            image_interpolation_method=cv2.INTER_CUBIC)
out["resize_geometry"] = {"input_wh": [346, 260], "requested_min_side": 266,
                          "computed_wh": [int(v) for v in rz.get_size(346, 260)],
                          "crop_in_mvsec": "only mode=='trains' triggers Crop; train/val no crop"}

# val dataset
ds_val = MVSEC(str(split), "val", normalized_d=False, size=(266, 266))
s_val = ds_val[0]
out["val_dataset"] = {"input_shape": list(s_val["input"].shape),
                      "image_part_shape": list(s_val["input"][:3].shape),
                      "event_part_shape": list(s_val["input"][3:].shape),
                      "depth_shape": list(s_val["depth"].shape),
                      "input_dtype": str(s_val["input"].dtype),
                      "depth_dtype": str(s_val["depth"].dtype)}
b_val = next(iter(DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=0)))
out["val_batch"] = {"batch_input_shape": list(b_val["input"].shape),
                    "batch_image_part_shape": list(b_val["input"][:, :3].shape),
                    "batch_event_part_shape": list(b_val["input"][:, 3:].shape),
                    "batch_depth_shape": list(b_val["depth"].shape)}

# train dataset (MVSECDegraded)
ds_tr = MVSECDegraded(str(ROOT/"data/mvsec_processed/outdoor_day2/outdoor_day2_train.txt"),
                      "train", normalized_d=False, size=(266, 266), seed=1234)
s_tr = ds_tr[0]
out["train_dataset"] = {"input_shape": list(s_tr["input"].shape),
                        "depth_shape": list(s_tr["depth"].shape),
                        "valid_mask_shape": list(s_tr["valid_mask"].shape),
                        "input_dtype": str(s_tr["input"].dtype)}
b_tr = next(iter(DataLoader(ds_tr, batch_size=4, shuffle=False, num_workers=0)))
out["train_batch"] = {"batch_input_shape": list(b_tr["input"].shape),
                      "batch_depth_shape": list(b_tr["depth"].shape)}
print(json.dumps(out, indent=2))
Path(args.out).write_text(json.dumps(out, indent=2))

#!/usr/bin/env python3
"""Build Phase 2 day2 temporal train/val splits and fixed degraded validation sets.

Split rule (temporal, contiguous day2 cached frames):
  N = 10679 frames (ordered by time / depth index)
  val   = last ceil(10% N) = 1068 frames
  buffer= 200 frames dropped between train and val to avoid temporal leakage
  train = frames [0, N - val - buffer) = 9411 frames
Fixed validation degradation protocol (same across all Phase 2 checkpoints):
  lowlight : gamma=1.5
  blur     : linear motion blur length=15 px (at raw frame resolution), angle=30 deg
  both     : gamma=1.5 + blur 15 px / 30 deg
Also writes 200-frame evenly-spaced sub-splits for per-epoch validation during training.
"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from degrade_utils import degrade_image_u8  # noqa: E402
import argparse

VAL_GAMMA = 1.5
VAL_BLUR_LEN = 15
VAL_BLUR_ANGLE = 30.0
BUFFER = 200
VAL_SUB_N = 200


def main():
    ap = argparse.ArgumentParser(description="Build Day2 train/val splits and fixed degraded validation sets")
    ap.parse_args()

    src_split = ROOT / "data/mvsec_processed/outdoor_day2/split.txt"
    lines = [l for l in src_split.read_text().splitlines() if l.strip()]
    N = len(lines)
    val_n = int(np.ceil(0.10 * N))
    val_start = N - val_n
    train_end = val_start - BUFFER
    train_lines = lines[:train_end]
    val_lines = lines[val_start:]
    buf_lines = lines[train_end:val_start]
    print(f"N={N} train={len(train_lines)} buffer={len(buf_lines)} val={len(val_lines)}")

    base = ROOT / "data/mvsec_processed/outdoor_day2"
    (base / "outdoor_day2_train.txt").write_text("\n".join(train_lines) + "\n")
    (base / "outdoor_day2_val.txt").write_text("\n".join(val_lines) + "\n")

    # degenerate val sets: reference original or degraded images, same depth/voxel
    val_root = ROOT / "data/mvsec_processed/outdoor_day2_val_degraded"
    val_root.mkdir(parents=True, exist_ok=True)
    conds = {
        "clean": dict(gamma=1.0, blur_len=0, blur_angle=0.0),
        "lowlight": dict(gamma=VAL_GAMMA, blur_len=0, blur_angle=0.0),
        "blur": dict(gamma=1.0, blur_len=VAL_BLUR_LEN, blur_angle=VAL_BLUR_ANGLE),
        "both": dict(gamma=VAL_GAMMA, blur_len=VAL_BLUR_LEN, blur_angle=VAL_BLUR_ANGLE),
    }
    sub_idx = np.linspace(0, len(val_lines) - 1, VAL_SUB_N).astype(int)
    sub_idx = np.unique(sub_idx)
    split_out = {}
    for cname, p in conds.items():
        if cname == "clean":
            lines_c = val_lines
        else:
            img_dir = val_root / cname / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            lines_c = []
            for j, line in enumerate(val_lines):
                img_p, depth_p, vox_p = line.split(" ")
                img = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
                assert img is not None, img_p
                d = degrade_image_u8(img, gamma=p["gamma"], blur_len=p["blur_len"],
                                     blur_angle=p["blur_angle"])
                out_img = img_dir / Path(img_p).name
                cv2.imwrite(str(out_img), d)
                lines_c.append(f"{out_img} {depth_p} {vox_p}")
            print(f"generated fixed degraded val [{cname}] -> {len(lines_c)} frames ({img_dir})")
        (val_root / f"val_{cname}.txt").write_text("\n".join(lines_c) + "\n")
        sub_lines = [lines_c[i] for i in sub_idx]
        (val_root / f"val_{cname}_sub{VAL_SUB_N}.txt").write_text("\n".join(sub_lines) + "\n")
        split_out[cname] = str(val_root / f"val_{cname}.txt")

    # copy to FUSE splits dir for convenience
    fuse_splits = ROOT / "third_party/FUSE/dataset/splits/mvsec"
    fuse_splits.mkdir(parents=True, exist_ok=True)
    for name, path in [
        ("outdoor_day2_train.txt", base / "outdoor_day2_train.txt"),
        ("outdoor_day2_val.txt", val_root / "val_clean.txt"),
        ("outdoor_day2_val_lowlight.txt", val_root / "val_lowlight.txt"),
        ("outdoor_day2_val_blur.txt", val_root / "val_blur.txt"),
        ("outdoor_day2_val_both.txt", val_root / "val_both.txt"),
    ]:
        (fuse_splits / name).write_text(Path(path).read_text())

    # time gap from depth timestamps (seconds)
    meta = {
        "N": N, "train_count": len(train_lines), "val_count": len(val_lines),
        "buffer_count": len(buf_lines),
        "train_last_depth_index": int(Path(train_lines[-1].split()[1]).stem),
        "buffer_first_depth_index": int(Path(buf_lines[0].split()[1]).stem),
        "val_first_depth_index": int(Path(val_lines[0].split()[1]).stem),
        "val_last_depth_index": int(Path(val_lines[-1].split()[1]).stem),
        "fixed_val_params": {"gamma": VAL_GAMMA, "blur_len": VAL_BLUR_LEN,
                             "blur_angle_deg": VAL_BLUR_ANGLE,
                             "blur_len_definition": "pixels at raw 346x260 resolution before resize"},
        "val_sub_frame_count": int(len(sub_idx)),
        "val_sub_indices": sub_idx.tolist(),
    }
    try:
        import h5py, hdf5plugin  # noqa: F401
        gt_path = ROOT / "data/mvsec_hf/gt/outdoor_day2.depth.h5"
        with h5py.File(gt_path, "r") as f:
            ts = f["left_rectified/timestamps"][:].astype(np.int64)
        def t_of_depth_index(di):
            return int(ts[di])
        meta["train_last_ts_us"] = t_of_depth_index(meta["train_last_depth_index"])
        meta["buffer_first_ts_us"] = t_of_depth_index(meta["buffer_first_depth_index"])
        meta["val_first_ts_us"] = t_of_depth_index(meta["val_first_depth_index"])
        meta["gap_train_to_val_seconds"] = round((meta["val_first_ts_us"] - meta["train_last_ts_us"]) / 1e6, 3)
        meta["val_duration_seconds"] = round((t_of_depth_index(meta["val_last_depth_index"]) - meta["val_first_ts_us"]) / 1e6, 3)
    except Exception as e:
        meta["time_gap_error"] = repr(e)
    (base / "phase2_split_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2)[:1200])


if __name__ == "__main__":
    main()

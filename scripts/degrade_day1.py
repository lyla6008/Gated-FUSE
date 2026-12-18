#!/usr/bin/env python3
"""Build a reproducible synthetic degraded day1 test set: low-light gamma + motion blur.

For every sample in data/mvsec_processed/outdoor_day1/split.txt:
  I_deg = 255 * ( (G_sigma * I_clean) / 255 ) ** gamma
where G_sigma is a linear motion-blur PSF of length `--blur-len` at angle `--blur-angle`
(degrees), applied with reflect padding via cv2.filter2D, and gamma=2.2 darkens the image.
Events (voxels) and depth ground truth are left untouched (the degradation is an RGB-only
degradation, matching the intended low-light / motion-blur RGB failure mode while event
stream stays physically consistent with the scene).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def make_motion_blur_kernel(length=15, angle_deg=30.0):
    assert length % 2 == 1, "kernel length must be odd"
    k = np.zeros((length, length), np.float32)
    c = length // 2
    rad = np.deg2rad(angle_deg)
    dx = int(round(np.cos(rad) * c))
    dy = int(round(np.sin(rad) * c))
    cv2.line(k, (c - dx, c - dy), (c + dx, c + dy), 1.0, 1, cv2.LINE_AA)
    k /= k.sum()
    return k


def degrade_image(img, kernel, gamma):
    img_f = img.astype(np.float32)
    blurred = cv2.filter2D(img_f, -1, kernel, borderType=cv2.BORDER_REFLECT)
    blurred = np.clip(blurred, 0, 255) / 255.0
    darkened = np.power(blurred, gamma) * 255.0
    return np.clip(np.round(darkened), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-split", default="data/mvsec_processed/outdoor_day1/split.txt")
    ap.add_argument("--out-dir", default="data/mvsec_processed/outdoor_day1_degraded")
    ap.add_argument("--gamma", type=float, default=1.5)
    ap.add_argument("--blur-len", type=int, default=15)
    ap.add_argument("--blur-angle", type=float, default=30.0)
    args = ap.parse_args()

    src = Path(args.src_split)
    out = Path(args.out_dir)
    img_dir = out / "images"
    lines = [l for l in src.read_text().splitlines() if l.strip()]
    if not lines or src.resolve() == (out / "split.txt").resolve():
        raise ValueError("Provide a non-empty source split and a separate output directory.")
    if img_dir.is_symlink() or (img_dir.exists() and any(img_dir.iterdir())):
        raise FileExistsError(f"Choose a fresh --out-dir. Existing images preserved: {img_dir}")
    img_dir.mkdir(parents=True, exist_ok=True)
    kernel = make_motion_blur_kernel(args.blur_len, args.blur_angle)
    kernel_path = out / "motion_kernel.npy"
    np.save(kernel_path, kernel)

    out_lines = []
    for n, line in enumerate(lines):
        img_p, depth_p, vox_p = line.split(" ")
        img = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
        assert img is not None, img_p
        deg = degrade_image(img, kernel, args.gamma)
        # keep same stem as clean frame for easy pairing
        stem = Path(img_p).name
        out_img = img_dir / stem
        if not cv2.imwrite(str(out_img), deg):
            raise OSError(f"Could not write {out_img}")
        out_lines.append(f"{out_img} {depth_p} {vox_p}")
        if (n + 1) % 500 == 0:
            print(f"degraded {n+1}/{len(lines)}")
    split_out = out / "split.txt"
    split_out.write_text("\n".join(out_lines) + "\n")
    meta = (f"# degradation: gamma={args.gamma}, motion_blur_len={args.blur_len}, "
            f"angle_deg={args.blur_angle}, kernel={kernel_path}\n"
            f"# order: filter2D motion blur (reflect border) -> gamma darkening; events/depth unchanged\n"
            f"# frames: {len(out_lines)}\n")
    (out / "README.txt").write_text(meta)
    print(f"Wrote {len(out_lines)} degraded frames -> {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Convert mavlab-tudelft/mvsec_podcast HDF5 files to FUSE-ready cached files.

Outputs per scene:
  <out>/<scene>/images/%05d.png   (grayscale, 346x260)
  <out>/<scene>/depths/%05d.npy   (float32 metric depth in metres, 260x346, left_rectified)
  <out>/<scene>/voxels/%05d.npy   (float32 event voxel grid, 3x260x346, 50 ms window before depth ts)
  <out>/<scene>/split.txt         (lines: image depth voxel, absolute paths)
  <out>/<scene>/meta.json         (counts / protocol info)

Protocol mirrors FUSE's scripts/process_mvsec_hdf5.py:
  * depth map i is kept iff nearest DAVIS-left image is within 10 ms and at least one
    event exists in the 50 ms preceding the depth timestamp;
  * events are [t-50ms, t] sorted by timestamp, converted to a B=3 bilinear voxel grid;
  * images are saved as grayscale PNG (cv2.imread yields identical 3 channels);
  * depths are saved as raw metric metres (FUSE normalizes in the Dataset).

PODCAST decoding (mavlab-tudelft/mvsec_podcast README, format_version 2):
  * pixel index inside window k = cumsum(dcoord) (uint32, reset per window, pixel sorted)
    => x = idx % W, y = idx // W
  * pts: low 7 bits = timestamp code in [0,127], bit 7 = polarity (1 -> +1, 0 -> -1)
  * decoded event time (us, event-file clock) =
        window_edges_us[k] + (code + 0.5) * (edges[k+1]-edges[k]) / 128
  * Unix us = event-file us + t_offset
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import h5py  # noqa: F401  (hdf5plugin must be imported before opening compressed files)
import hdf5plugin  # noqa: F401
import numpy as np

W, H = 346, 260


def load_events(ev_path):
    """Decode PODCAST event file fully into arrays (window-time ordered)."""
    t0 = time.time()
    with h5py.File(ev_path, "r") as f:
        idx = f["idx"][:].astype(np.int64)
        edges = f["window_edges_us"][:].astype(np.int64)
        gt_window = f["gt_window"][:].astype(np.int64)
        pts = f["pts"][:]
        dcoord = f["dcoord"][:]
        t_offset = int(f.attrs["t_offset"])
        total = int(f.attrs["total_events"])
        t_start = int(f.attrs["t_start_us"])
        t_end = int(f.attrs["t_end_us"])
    assert dcoord.shape[0] == pts.shape[0] == total
    counts = np.diff(idx)
    assert counts.sum() == total
    K = len(edges) - 1
    assert len(counts) == K

    # Pixel index: cumsum(dcoord) reset at each window start.
    # prev cumulative value before window k = cs[idx[k]] - dcoord[idx[k]] (0 for k=0 / idx=0).
    cs = np.cumsum(dcoord, dtype=np.int64)
    prev = np.zeros(K, dtype=np.int64)
    nz = idx[:-1] > 0
    prev[nz] = cs[idx[:-1][nz] - 1]
    # dcoord can be zero? guard: prev of window k is cs at index idx[k]-1
    pidx = cs - np.repeat(prev, counts)
    del cs
    assert pidx.min() >= 0 and pidx.max() < H * W, (pidx.min(), pidx.max())
    x = (pidx % W).astype(np.int16)
    y = (pidx // W).astype(np.int16)
    del pidx

    # Timestamps
    dur = (edges[1:] - edges[:-1]).astype(np.float64)
    code = (pts & 0x7F).astype(np.float32)
    pol = np.where((pts >> 7) & 1, 1, -1).astype(np.int8)
    t_win = np.repeat(edges[:-1], counts).astype(np.float32)
    t_dur = np.repeat(dur, counts).astype(np.float32)
    t = t_win + (code + 0.5) * t_dur / 128.0  # event-file time, us
    del t_win, t_dur, code
    t_int = np.rint(t).astype(np.int64)
    del t
    print(
        f"[{os.path.basename(ev_path)}] decoded {total} events in {time.time()-t0:.1f}s; "
        f"t range {t_int.min()}..{t_int.max()} (attrs start/end {t_start}/{t_end}), "
        f"offset {t_offset}, windows {K}, depth maps {len(gt_window)-1}"
    )
    return dict(x=x, y=y, t=t_int, p=pol, idx=idx, edges=edges,
                gt_window=gt_window, t_offset=t_offset, t_start=t_start, t_end=t_end)


def events_to_voxel_grid(events_txyp, num_bins, width, height):
    """Same as FUSE scripts/process_mvsec_hdf5.py events_to_voxel_grid.

    events_txyp: [N,4] float (timestamp, x, y, polarity), sorted by timestamp.
    """
    assert events_txyp.shape[1] == 4 and num_bins > 0
    voxel_grid = np.zeros((num_bins, height, width), np.float32).ravel()
    last_stamp = events_txyp[-1, 0]
    first_stamp = events_txyp[0, 0]
    deltaT = last_stamp - first_stamp
    if deltaT == 0:
        deltaT = 1.0
    ts = (num_bins - 1) * (events_txyp[:, 0] - first_stamp) / deltaT
    xs = events_txyp[:, 1].astype(int)
    ys = events_txyp[:, 2].astype(int)
    pols = events_txyp[:, 3].astype(np.float32).copy()
    pols[pols == 0] = -1
    tis = ts.astype(int)
    dts = ts - tis
    vals_left = pols * (1.0 - dts)
    vals_right = pols * dts
    valid = tis < num_bins
    np.add.at(voxel_grid, xs[valid] + ys[valid] * width + tis[valid] * width * height,
              vals_left[valid])
    valid = (tis + 1) < num_bins
    np.add.at(voxel_grid, xs[valid] + ys[valid] * width + (tis[valid] + 1) * width * height,
              vals_right[valid])
    return voxel_grid.reshape(num_bins, height, width)


def convert_scene(scene, data_dir, out_dir, num_bins=3, max_frames=None):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir) / scene
    for sub in ("images", "depths", "voxels"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    split_path = out_dir / "split.txt"
    if split_path.exists():
        old = split_path.read_text().strip().splitlines()
        if old:
            print(f"[{scene}] split.txt exists with {len(old)} lines; skipping conversion.")
            return out_dir

    ev_path = data_dir / "events" / f"{scene}.lcam.podcast.h5"
    img_path = data_dir / "images" / f"{scene}.images.h5"
    gt_path = data_dir / "gt" / f"{scene}.depth.h5"
    for p in (ev_path, img_path, gt_path):
        assert p.exists(), f"missing {p}"

    t0 = time.time()
    ev = load_events(ev_path)
    x_e, y_e, t_e, p_e = ev["x"], ev["y"], ev["t"], ev["p"]
    idx, edges, gt_window = ev["idx"], ev["edges"], ev["gt_window"]
    t_offset = ev["t_offset"]
    # edge per event window for event-file-time slicing
    win_start_idx = idx[:-1]
    win_end_idx = idx[1:]

    with h5py.File(img_path, "r") as fi, h5py.File(gt_path, "r") as fg:
        img_ts = fi["davis_left/timestamps"][:].astype(np.int64)
        img_ds = fi["davis_left/images"]
        depth_ts = fg["left_rectified/timestamps"][:].astype(np.int64)
        depth_ds = fg["left_rectified/depth"]
        print(f"[{scene}] images {img_ds.shape} ts {img_ts[0]}..{img_ts[-1]}; "
              f"depths {depth_ds.shape} ts {depth_ts[0]}..{depth_ts[-1]}")

        # nearest image for each depth timestamp (vectorized)
        pos = np.searchsorted(img_ts, depth_ts)
        pos_l = np.clip(pos - 1, 0, len(img_ts) - 1)
        pos_r = np.clip(pos, 0, len(img_ts) - 1)
        choose_l = np.abs(img_ts[pos_l] - depth_ts) <= np.abs(img_ts[pos_r] - depth_ts)
        nearest = np.where(choose_l, pos_l, pos_r)
        diff = np.abs(img_ts[nearest] - depth_ts)

        lines = []
        selected = []
        n_skip_img = n_skip_ev = 0
        t_conv = time.time()
        for i in range(len(depth_ts)):
            if diff[i] * 1e-6 > 0.010:  # > 10 ms
                n_skip_img += 1
                continue
            t_rel = depth_ts[i] - t_offset
            # edge index gt_window[i] should correspond to t_rel
            k_end = int(gt_window[i])
            assert abs(edges[k_end] - t_rel) <= 1, (i, edges[k_end], t_rel)
            # include the window that may straddle the cutoff; event-level filter below is exact
            k_start = int(np.searchsorted(edges, t_rel - 50000, side="right")) - 1
            k_start = max(k_start, 0)
            # events in window range [k_start, k_end)
            if k_end <= k_start:
                n_skip_ev += 1
                continue
            a = int(win_start_idx[k_start])
            b = int(win_start_idx[k_end])
            if b <= a:
                n_skip_ev += 1
                continue
            tt = t_e[a:b]
            mask = (tt >= t_rel - 50000) & (tt <= t_rel)
            if not np.any(mask):
                n_skip_ev += 1
                continue
            xs, ys, ts, ps = x_e[a:b][mask], y_e[a:b][mask], tt[mask], p_e[a:b][mask]
            order = np.argsort(ts, kind="stable")
            ev_txyp = np.stack([ts[order], xs[order], ys[order], ps[order]], axis=1).astype(np.float32)
            voxel = events_to_voxel_grid(ev_txyp, num_bins, W, H)  # (B,H,W) float32

            # image & depth
            img = img_ds[int(nearest[i])]  # (H,W,1) uint8
            if img.ndim == 3:
                img = img[..., 0]
            depth = depth_ds[i].astype(np.float32)  # metres, NaN invalid

            stem = f"{i:05d}"
            cv2.imwrite(str(out_dir / "images" / f"{stem}.png"), img)
            np.save(out_dir / "depths" / f"{stem}.npy", depth)
            np.save(out_dir / "voxels" / f"{stem}.npy", voxel)
            lines.append(f"{out_dir/'images'/f'{stem}.png'} "
                         f"{out_dir/'depths'/f'{stem}.npy'} "
                         f"{out_dir/'voxels'/f'{stem}.npy'}")
            selected.append(i)
            if max_frames and len(selected) >= max_frames:
                break
            if len(selected) % 200 == 0:
                print(f"[{scene}] {len(selected)} frames cached ({time.time()-t_conv:.1f}s)")

    with open(split_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    meta = dict(scene=scene, num_depths=int(len(depth_ts)), num_images=int(len(img_ts)),
                num_selected=len(selected), skipped_no_image=int(n_skip_img),
                skipped_no_event=int(n_skip_ev), num_bins=num_bins,
                event_window_ms=50, image_tolerance_ms=10,
                first_depth_index=int(selected[0]) if selected else None,
                last_depth_index=int(selected[-1]) if selected else None,
                conversion_seconds=round(time.time() - t_conv, 1))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{scene}] DONE selected {len(selected)}/{len(depth_ts)} frames "
          f"(skip img {n_skip_img}, ev {n_skip_ev}) in {time.time()-t_conv:.1f}s -> {out_dir}")
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True,
                    choices=["outdoor_day1", "outdoor_day2", "outdoor_night1"])
    ap.add_argument("--data-dir", default="data/mvsec_hf")
    ap.add_argument("--out-dir", default="data/mvsec_processed")
    ap.add_argument("--num-bins", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    convert_scene(args.scene, args.data_dir, args.out_dir, args.num_bins, args.max_frames)


if __name__ == "__main__":
    main()

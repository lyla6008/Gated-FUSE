# Gated FUSE: Frequency-Decoupled RGB-Event Fusion with a Spatial Gate

**When does spatial gating help?** Joint training changes the results only slightly. When the decoder is frozen, Gate-Only improves Night1 AbsRel from 0.2643 to 0.2623 over the fine-tuned No-Gate control. Replacing each learned map with its spatial mean raises that error to 0.2646. Original FUSE still has the best Night1 δ1 and RMSE.

[Main results](#12-experimental-results) · [Spatial ablations](#11-spatial-gate-ablation) · [Installation](#6-installation) · [Training](#9-training)

Check the reported tables without downloading data or weights (Python 3.10+):

```bash
python scripts/verify_results.py
```

## 1. Project Overview

This repository is the public code release for a course research project on **RGB-Event fusion monocular depth estimation** in low-light and motion-blur degraded scenes. It is built on top of **FUSE** (IROS 2025, ViT-L) and the MVSEC dataset, and investigates whether adding a lightweight spatial gate to FUSE's frequency-decoupled fusion can improve robustness under low-light gamma darkening and motion blur.

The release contains:

- Reproducible training/evaluation/ablation code for four settings:
  - **Original FUSE** (official FUSE MVSEC ViT-L checkpoint, no extra training);
  - **No-Gate FUSE (10 ep)** (FUSE fine-tuned on Day2 with degradation augmentation, no gate);
  - **Gated FUSE (10 ep)** (FUSE with `SpatialGate`, jointly fine-tuned depth head + gate);
  - **Gate-Only FUSE (ep1)** (depth head + all FUSE parameters frozen; only the zero-initialized `SpatialGate` is trained from No-Gate FUSE step 1176);
- Data preparation, synthetic degradation, fixed validation/test split construction, spatial gate ablations, latency/parameter benchmarks, visualization and input checks;
- Lightweight JSON/CSV/PNG results from the experiments (no datasets, no model weights, no per-frame CSV dumps).

**No model weights or datasets are included in this repository** (see `.gitignore`). They must be downloaded/prepared separately as described below.

## 2. Research Motivation

Event cameras report per-pixel brightness changes with high temporal resolution and are robust to low light and fast motion, while RGB frames provide dense spatial/global context. Existing RGB-Event monocular depth networks such as FUSE fuse low-frequency (Gaussian pyramid) and high-frequency (Laplacian pyramid) features via cross-attention, then combine both branches with a fixed sum:

```
fused = F_low + F_high
```

Under low-light gamma darkening and motion blur, RGB high-frequency detail becomes unreliable. A natural hypothesis is to replace the fixed sum with a learned per-patch gate:

```
fused = g(x, y) * F_low + (1 - g(x, y)) * F_high,    g in (0, 1)
```

Both branches contain cross-modal features. The low-frequency branch uses image queries and the high-frequency branch uses event queries. The gate weights these branches and cannot directly measure the reliability of either sensor.

## 3. Method

### 3.1 Gated FUSE architecture

Only the final low/high-frequency fusion in each of the four FreDFuse layers (layers 4, 11, 17, 23) is modified. A tiny `SpatialGate` module takes the concatenated features `[F_low, F_high]` and predicts a per-patch gate map:

```
Conv1x1(2C -> 32) -> GELU -> Conv3x3 depthwise(32) -> GELU -> Conv1x1(32 -> 1) -> Sigmoid
```

The final convolution is zero-initialized, so at initialization `logits = 0` and `g = 0.5` everywhere. Parameters added: **263,684 (0.264 M)**; total model parameters: **677.181 M** (vs. 676.917 M for original FUSE). The gate has no CLS-token branch (`depth_head.use_clstoken = False`).

Relevant code:

- `third_party/FUSE/model/fuse/spatial_gate.py` — `SpatialGate`, `SpatialGatedFreDFuse`
- `third_party/FUSE/model/FUSE_gated.py` — `FUSEGatedVisionTransformer` (`use_gate=False` is identical to original FUSE)
- `third_party/FUSE/model/fuse/decouple.py` — original FreDFuse and frequency decoupling
- `third_party/FUSE/model/FUSE.py` — original FUSE

### 3.2 Four experimental settings

| Setting | Initial weights | Trainable parameters | Description |
|---|---|---|---|
| **Original FUSE** | Official FUSE MVSEC ViT-L checkpoint | none | Untrained reference from upstream FUSE |
| **No-Gate FUSE (10 ep)** | Official FUSE MVSEC checkpoint | `depth_head` only | Fine-tuned on Day2 with 25% online degradation, no gate |
| **Gated FUSE (10 ep)** | Official FUSE MVSEC checkpoint | `depth_head` + 4× `SpatialGate` | Jointly fine-tuned; selected checkpoint epoch 0/step 1176 under Clean constraint |
| **Gate-Only FUSE (ep1)** | No-Gate FUSE step 1176 + zero-init gate (g=0.5) | `SpatialGate` only (263,684 params) | Pure attribution: everything else frozen; selected epoch 1/step 2352 (5-epoch run) |

Initialization check (`scripts/test_gated_init_diff.py`, `results/final/init_diff.json`): at `g=0.5`, Gated FUSE differs from original FUSE only slightly (max abs diff **0.0121 m**, mean abs diff **0.00072 m**, RMSE diff **0.00141 m**, max relative diff **0.039%**; LayerNorm largely cancels the 0.5 scaling). With `use_gate=False`, Gated FUSE is bit-wise identical to original FUSE (`bit_equal=True`).

## 4. Main Contributions

1. A lightweight zero-initialized **per-patch spatial gate** (`SpatialGate`, 0.264 M params, +0.31 ms latency) inserted into FreDFuse's final low/high-frequency blend.
2. A clean evaluation protocol for MVSEC with:
   - Day2 temporal split **9411 train / 200 buffer / 1068 val**;
   - fixed Day2 200-frame validation subset across four conditions (Clean, low-light γ=1.5, motion blur 15 px/30°, combined);
   - a **synthetic degradation benchmark** on day1 with 15 px/30° linear motion blur and gamma darkening (γ=1.0 blur-only, γ=1.5 main, γ=2.2 extreme);
   - fixed 500-frame degradation curve subset.
3. A systematic comparison of Original FUSE, No-Gate FUSE (10 ep), Gated FUSE (10 ep), and Gate-Only FUSE (ep1), including gate distribution analysis and true spatial standard deviation.
4. Training-free spatial gate ablations (Learned Gate vs. Spatial Mean Gate vs. Fixed Gate 0.5 / 0.52).
5. Joint training and gate-only adaptation yield different results. On Night1, the learned Gate-Only maps improve δ1 and AbsRel over spatial averaging, while RMSE increases by 0.0087 m.

## 5. Repository Structure

```
Gated-FUSE/
├── README.md
├── requirements.txt
├── .gitignore
├── THIRD_PARTY_NOTICES.md
├── configs/
│   └── splits/                 # split specifications/metadata (no data files)
├── scripts/                    # training, evaluation and visualization
├── third_party/
│   └── FUSE/                   # upstream FUSE source + our model/dataset extensions
└── results/                    # archived metrics and figures
```

The [scripts](scripts) directory contains preprocessing, training, evaluation and plotting tools. Start with the commands below. The [vendored FUSE subset](third_party/FUSE) contains the modules used in this study. Its upstream README is retained for attribution. Follow this project's installation instructions.

All relative data/weight paths below are relative to the repository root; the repository uses no machine-specific absolute paths.

## 6. Installation

Tested with Python 3.10 and NVIDIA RTX 3090 (24 GiB) GPUs.

```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For CUDA 12.1 wheels, install PyTorch from the appropriate index if needed:

```bash
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Notes:
- Training used two RTX 3090 GPUs with Gloo DDP and AMP. The evaluation examples use a single GPU.
- Archived JSON files preserve the original experiment paths. Use the paths in Section 8 for new runs. Some reporting scripts overwrite their corresponding files under `results/`. Run them in a working copy.

## 7. Dataset Preparation

This release uses **MVSEC** only and only three sequences: `outdoor_day1` (day test), `outdoor_night1` (night test), `outdoor_day2` (training/validation). No EventScape, DENSE or DSEC data are used or downloaded.

The MVSEC converted HDF5 files are read from the Hugging Face dataset `mavlab-tudelft/mvsec_podcast` (CC BY-SA 4.0) placed under `data/mvsec_hf/`:
- `events/<scene>.lcam.podcast.h5`
- `images/<scene>.images.h5`
- `gt/<scene>.depth.h5`

Expected processed layout (`data/` is gitignored):
```
data/mvsec_hf/{events,images,gt}/...
data/mvsec_processed/<scene>/{images,depths,voxels}/ and split.txt
data/mvsec_processed/outdoor_day1_blur_only/split.txt        # gamma=1.0 + blur 15px/30deg
data/mvsec_processed/outdoor_day1_degraded/split.txt          # gamma=1.5 + blur 15px/30deg
data/mvsec_processed/outdoor_day1_degraded_gamma2.2/split.txt # gamma=2.2 + blur 15px/30deg
data/mvsec_processed/outdoor_day2/outdoor_day2_train.txt
data/mvsec_processed/outdoor_day2_val_degraded/val_{clean,lowlight,blur,both}[_sub200].txt
```

Run from the repository root:

```bash
# 1) Convert PODCAST HDF5 sequences to cached FUSE inputs (B=3 event voxels, 50 ms window)
python scripts/convert_mvsec_podcast.py --scene outdoor_day1
python scripts/convert_mvsec_podcast.py --scene outdoor_night1
python scripts/convert_mvsec_podcast.py --scene outdoor_day2

# Use a fresh output directory for each condition. Skip completed conversions.
# 2) Synthetic RGB degradation: linear motion blur (15 px at raw 346x260 resolution, 30 deg)
#    followed by gamma darkening; events and depth are unchanged.
python scripts/degrade_day1.py --gamma 1.0 --blur-len 15 --blur-angle 30 \
  --out-dir data/mvsec_processed/outdoor_day1_blur_only
python scripts/degrade_day1.py --gamma 1.5 --blur-len 15 --blur-angle 30 \
  --out-dir data/mvsec_processed/outdoor_day1_degraded
python scripts/degrade_day1.py --gamma 2.2 --blur-len 15 --blur-angle 30 \
  --out-dir data/mvsec_processed/outdoor_day1_degraded_gamma2.2

# 3) Build temporal Day2 splits and fixed degraded validation sets
#    (Day2: 9411 train / 200 buffer / 1068 val; fixed val subset: 200 frames x 4 conditions)
python scripts/build_phase2_splits.py

# 4) Build the fixed 500-frame same-frame subset for the degradation curve
python scripts/build_final_eval_splits.py
```

Split metadata/indices are also recorded in `configs/splits/`:
- `phase2_split_meta.json`: Day2 split counts, boundary indices, fixed val 200 subset indices, time gap;
- `curve_splits_meta.json`: 500 fixed frame indices/stems for γ=1.0/1.5/2.2;
- `split_spec.json`: human-readable split specification summary.

If your data lives outside the repository root, pass split/weight paths explicitly via `--split` / `--weights` (or create a local relative `data/` directory/symlink; both are gitignored).

## 8. Pretrained Weights

Model weights are **not included**. Create a `weights/` directory (gitignored) with the following files:

| Local path | Source |
|---|---|
| `weights/mvsec_vitl.pth` | Official FUSE MVSEC ViT-L checkpoint (`checkpoints/mvsec_vitl/latest.pth` from Hugging Face `pihaisun/FUSE`) |
| `weights/da2_relative_vitl.pth` | Depth Anything V2 Relative ViT-L (`depth_anything_v2_vitl.pth` from `depth-anything/Depth-Anything-V2-Large`) |
| `weights/da2_metric_vkitti_vitl.pth` | Depth Anything V2 Metric VKITTI ViT-L (`depth_anything_v2_metric_vkitti_vitl.pth` from `depth-anything/Depth-Anything-V2-Metric-VKITTI-Large`) |
| `weights/nogate/best.pth` | No-Gate FUSE (10 ep) trained by `scripts/train_final.py --variant nogate` |
| `weights/gated/best.pth` | Gated FUSE (10 ep) trained by `scripts/train_final.py --variant gated` |
| `weights/init_gate.pth` | Created by `scripts/make_init_gate.py` from `weights/nogate/best.pth` (zero-init gate, g=0.5) |
| `weights/gate_only/best.pth` | Gate-Only FUSE (ep1) trained by `scripts/train_gate_only.py` |

Sources: [FUSE](https://huggingface.co/pihaisun/FUSE), [DA V2 Relative](https://huggingface.co/depth-anything/Depth-Anything-V2-Large), [DA V2 Metric](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Large). Inspect missing and unexpected keys when loading checkpoints. The reference loaders allow partial loading.

## 9. Training

All training was performed on 2×RTX 3090 with Gloo DDP + AMP fp16 (`CUDA_VISIBLE_DEVICES=0,1 DDP_BACKEND=gloo`), seed 1234, Day2 split 9411 train / 200 buffer / 1068 val, `p_degraded=0.25`. Model selection rule: among validation checkpoints with `Clean AbsRel <= 0.161742 + tol` (tol tried `0.008`, then `0.012`), choose the lowest 4-condition mean AbsRel; use `best.pth` for evaluation. The joint and No-Gate runs also save `latest.pth`. Epoch indices are zero-based.

### 9.1 Gated FUSE (10 ep)

```bash
CUDA_VISIBLE_DEVICES=0,1 DDP_BACKEND=gloo \
torchrun --standalone --nproc_per_node=2 scripts/train_final.py \
  --variant gated --weights weights/mvsec_vitl.pth \
  --train-split data/mvsec_processed/outdoor_day2/outdoor_day2_train.txt \
  --val-dir data/mvsec_processed/outdoor_day2_val_degraded \
  --save-dir weights/gated --epochs 10 --batch-size 4 --workers 4 \
  --lr-depth 1e-5 --lr-gate 1e-3 --p-degraded 0.25 --seed 1234 \
  --clean-ref-absrel 0.161742 --clean-tols 0.008 0.012
```

### 9.2 No-Gate FUSE control (10 ep; same recipe)

```bash
CUDA_VISIBLE_DEVICES=0,1 DDP_BACKEND=gloo \
torchrun --standalone --nproc_per_node=2 scripts/train_final.py \
  --variant nogate --weights weights/mvsec_vitl.pth \
  --train-split data/mvsec_processed/outdoor_day2/outdoor_day2_train.txt \
  --val-dir data/mvsec_processed/outdoor_day2_val_degraded \
  --save-dir weights/nogate --epochs 10 --batch-size 4 --workers 4 \
  --lr-depth 1e-5 --p-degraded 0.25 --seed 1234 \
  --clean-ref-absrel 0.161742 --clean-tols 0.008 0.012
```

Training script notes:
- `train_final.py` freezes both encoders and all original FreDFuse parameters; trainable parameters are `depth_head` (+ `SpatialGate` for `--variant gated`). A short smoke test can be launched with `--smoke`.
- The selected `best.pth` for both 10-epoch runs landed at epoch 0 end (step 1176) under the Clean constraint; later epochs exceeded the tolerance and were not selected.

### 9.3 Gate-Only FUSE (5 ep, gate only)

```bash
# 1) Attach a zero-initialized SpatialGate to No-Gate step 1176 -> weights/init_gate.pth
python scripts/make_init_gate.py \
  --weights weights/nogate/best.pth --out weights/init_gate.pth

# 2) Freeze everything except SpatialGate; depth loss only (no manual gate prior)
CUDA_VISIBLE_DEVICES=0,1 DDP_BACKEND=gloo \
torchrun --standalone --nproc_per_node=2 scripts/train_gate_only.py \
  --weights weights/init_gate.pth \
  --train-split data/mvsec_processed/outdoor_day2/outdoor_day2_train.txt \
  --val-dir data/mvsec_processed/outdoor_day2_val_degraded \
  --save-dir weights/gate_only --epochs 5 --batch-size 4 --workers 4 \
  --lr-gate 1e-3 --p-degraded 0.25 --seed 1234 \
  --clean-ref-absrel 0.161742 --clean-tols 0.008 0.012
```

Gate-Only selected step 2352 at the end of the second adaptation epoch. The original initialization script did not record a seed for the hidden convolutions. Add `--seed 1234` to `make_init_gate.py` for repeatable new initialization. The output convolution starts at zero in either case.

Before training, compare initialization against the archived No-Gate results:

```bash
python scripts/zero_step_check.py --weights weights/init_gate.pth \
  --out results/exp_gate_only/zero_step_check.json
```



## 10. Evaluation

All metrics use FUSE's `util.metric.eval_depth(dataset="mvsec")`: valid depth range `[exp(-3.70378)*80, 80] = [1.9704, 80] m`, predictions/targets clipped to that range, per-frame average over frames. Metrics: δ1 ↑, AbsRel ↓, RMSE ↓, RMSElog ↓.

Run all six methods on all three test conditions after preparing the checkpoints. Outputs go to `runs/main/`. The Gate-Only checkpoint uses the same `--variant gated` architecture as joint training.

```bash
bash scripts/evaluate_table.sh --dry-run
bash scripts/evaluate_table.sh
```

Individual examples:

```bash
# Original FUSE, No-Gate, Gated, and Pure RGB DA V2 variants
python scripts/eval_all.py --variant fuse_orig --weights weights/mvsec_vitl.pth \
  --split data/mvsec_processed/outdoor_day1/split.txt --tag fuse_orig_clean --out-dir results/eval
python scripts/eval_all.py --variant nogate --weights weights/nogate/best.pth \
  --split data/mvsec_processed/outdoor_day1/split.txt --tag nogate_clean --out-dir results/eval
python scripts/eval_all.py --variant gated --weights weights/gated/best.pth \
  --split data/mvsec_processed/outdoor_day1_degraded/split.txt --tag gated_degrade --out-dir results/eval
python scripts/eval_all.py --variant dav2_rel --weights weights/da2_relative_vitl.pth \
  --split data/mvsec_processed/outdoor_day1/split.txt --tag dav2_rel_clean --out-dir results/eval
python scripts/eval_all.py --variant dav2_metric --weights weights/da2_metric_vkitti_vitl.pth \
  --split data/mvsec_processed/outdoor_day1/split.txt --tag dav2_metric_clean --out-dir results/eval
```

Smoke check (2 frames; pass local split file and weights explicitly):

```bash
python scripts/eval_all.py --variant nogate --weights weights/nogate/best.pth \
  --split data/mvsec_processed/outdoor_day1/split.txt --tag smoke --out-dir results/smoke \
  --limit 2 --batch-size 1 --workers 0 --device cuda:0
```

Additional evaluation/verification scripts:

```bash
python scripts/phase1_eval.py --model dav2_rel --condition clean --weights weights/da2_relative_vitl.pth --out-dir results/phase1

# Parameters and batch=1 latency on one GPU (266x350; FUSE 6ch vs DA V2 3ch)
python scripts/bench_latency_final.py

# Input resolution / model IO shape checks
python scripts/input_shape_check.py --split data/mvsec_processed/outdoor_day1/split.txt --out results/paper_check/input_shape_check.json
python scripts/model_io_shape_check.py --split data/mvsec_processed/outdoor_day1/split.txt --fuse-weights weights/mvsec_vitl.pth --dav2-weights weights/da2_relative_vitl.pth --out results/paper_check/model_io_shape_check.json
```

### Input resolution and alignment protocol (paper-check facts)

- Raw MVSEC cache: image `260×346×3` (grayscale PNG read as 3 identical channels), depth `260×346` float32 (metres), event voxel `3×260×346` float32.
- Preprocessing (`third_party/FUSE/dataset/mvsec.py:26-43`, `dataset/transform.py:117-232`): target min side 266; `keep_aspect_ratio=True`, `ensure_multiple_of=14`, `lower_bound`; `346×260` → **`350×266`** (W×H = 350,266; short side ≥266, dimensions rounded to multiples of 14), **no crop and no padding** (`Crop` only for `mode=="trains"`; actual modes are `"train"` / `"val"`). Image/event voxel resized with INTER_CUBIC; training depth target resized INTER_NEAREST to `266×350`.
- **Actual model tensor shapes**:
  - FUSE input: `[B, 6, 266, 350]` (3 RGB + 3 event voxel), single-frame latency input `[1, 6, 266, 350]`; output `[B, 266, 350]`; evaluation GT remains **`[B, 260, 346]`**, prediction interpolated bilinear to GT for metric evaluation.
  - Depth Anything V2 Relative/Metric input: `[B, 3, 266, 350]` (`x[:, :3]` after the same transform), single-frame latency input `[1, 3, 266, 350]`; output `[B, 266, 350]`, interpolated bilinear to `[B, 260, 346]` before alignment/evaluation.
- **DA V2 Relative alignment protocol** (`scripts/phase1_eval.py:109-123`, called at `scripts/eval_all.py:124-125`):
  - Uses **per-frame test depth ground truth** (transductive per-frame alignment) to fit an affine transform in **inverse-depth (disparity) space**: `min_{a,b} || a·d + b − 1/gt ||_2^2`, solved by `torch.linalg.lstsq` with unconstrained scale `a` and shift `b`.
  - Valid mask: `isfinite(target) & (target >= min_depth) & (target <= max_depth)` with `min_depth = exp(-3.70378)×80 ≈ 1.9704 m`, `max_depth = 80 m`; requires at least 10 valid pixels and `std(d) >= 1e-8` (otherwise falls back to constant `min_depth`).
  - Post-alignment: `inv_pred = a·d + b` clamped to `[1/80, 1/1.9704]`, then depth = `1/inv_pred`; final `eval_depth` mask uses the same `[1.9704, 80] m` range.

## 11. Spatial Gate Ablation

### 11.1 Gate-Only four-way spatial ablation (training-free inference)

Using the Gate-Only checkpoint at `weights/gate_only/best.pth`, run with fixed Day2 200-frame × 4 conditions and Night1 (1051 frames):

```bash
python scripts/gate_only_spatial_ablation.py \
  --weights weights/gate_only/best.pth \
  --modes learned spatial_mean fixed_0.5 fixed_0.52 \
  --device cuda:0 --out-dir results/paper_check
```

Each cell is **δ1 / AbsRel / RMSE**:

| Inference mode | Clean (Day2 val) | Low-light γ1.5 | Blur 15px/30° | Low-light + blur | Night1 (1051) |
|---|---|---|---|---|---|
| Learned Gate | 0.8077 / 0.1677 / 4.3491 | 0.7988 / 0.1736 / 4.4457 | 0.7244 / 0.2206 / 5.4549 | 0.7124 / 0.2342 / 5.6388 | 0.6055 / 0.2623 / 6.9253 |
| Spatial Mean Gate | 0.8047 / 0.1706 / 4.3918 | 0.7934 / 0.1762 / 4.5119 | 0.7208 / 0.2229 / 5.4977 | 0.7076 / 0.2359 / 5.7016 | 0.6007 / 0.2646 / 6.9166 |
| Fixed Gate = 0.5 | 0.7990 / 0.1694 / 4.4664 | 0.7869 / 0.1744 / 4.6054 | 0.7183 / 0.2200 / 5.5706 | 0.7058 / 0.2301 / 5.7760 | 0.5929 / 0.2643 / 7.0320 |
| Fixed Gate = 0.52 | 0.8005 / 0.1702 / 4.4304 | 0.7902 / 0.1758 / 4.5531 | 0.7192 / 0.2209 / 5.5356 | 0.7067 / 0.2325 / 5.7274 | 0.5915 / 0.2652 / 7.0557 |

**True spatial standard deviation** (std over the spatial 19×25 patch grid for each layer and each frame separately, then averaged over 4 layers and all frames; `torch.std(..., unbiased=False)`), compared with pooled std (all layers/frames/pixels mixed together):

| Mode | Data/condition | gate mean | true spatial std | pooled std |
|---|---|---:|---:|---:|
| Learned | Clean | 0.522631 | **0.053463** | 0.061867 |
| Learned | Low-light | 0.522530 | **0.052052** | 0.060846 |
| Learned | Blur | 0.520820 | **0.050285** | 0.059047 |
| Learned | Both | 0.520400 | **0.048752** | 0.058241 |
| Learned | Night1 | 0.518452 | **0.050480** | 0.057882 |
| Spatial Mean | all | as learned | **0.000000** | 0.019809–0.024253 |
| Fixed 0.5 / 0.52 | all | 0.5 / 0.52 | **0.000000** | 0.000000 |

Key facts: true spatial std is ~0.049–0.053 for the learned gate (the previously reported 0.058–0.060 was **pooled** std including layer/frame mean differences); spatial-mean and fixed gates have strictly zero within-map spatial std.

### 11.2 Joint-trained Gated FUSE spatial ablation

```bash
python scripts/gate_spatial_ablation.py --weights weights/gated/best.pth \
  --modes learned spatial_mean fixed_0.5 --device cuda:0 --out-dir results/final
```

The learned, spatial-mean and fixed-0.5 modes all yield a four-condition mean AbsRel of 0.1974 at four decimal places. Per-condition results are in `results/final/gate_spatial_ablation_*.json`. The reported standard deviation pools layers, frames and patch locations.

## 12. Experimental Results

### 12.1 Main comparison (Clean day1 4680 / Night1 1051 / Synthetic γ1.5+blur 4680)

Latency measured on the same RTX 3090, batch_size=1, input `266×350`, CUDA events (warmup 10 + 100 iters; `results/final/latency.json`).

| Method | Params (M) | Latency (ms) | Clean day1 δ1 / AbsRel / RMSE | Night night1 δ1 / AbsRel / RMSE | Synthetic γ1.5+blur δ1 / AbsRel / RMSE |
|---|---:|---:|---|---|---|
| Pure RGB — DA V2 Relative ViT-L (affine-aligned) | 335.316 | 36.87 | 0.4697 / 0.2953 / 9.8546 | 0.4177 / 0.3389 / 10.7109 | 0.6241 / 0.2809 / 10.1693 |
| Pure RGB — DA V2 Metric VKITTI ViT-L (zero-shot, scale-mismatched) | 335.316 | 36.87 | 0.0210 / 1.8085 / 20.7125 | 0.0761 / 1.7484 / 18.1848 | 0.1740 / 0.7849 / 12.4743 |
| Original FUSE (0 ep) | 676.917 | 88.40 | 0.7370 / 0.1989 / 6.0413 | 0.6142 / 0.2669 / 6.6856 | 0.6684 / 0.2349 / 7.6033 |
| No-Gate FUSE (10 ep) | 676.917 | 88.53 | 0.7437 / 0.1879 / 6.1197 | 0.5929 / 0.2643 / 7.0320 | 0.7085 / 0.2180 / 6.6264 |
| Gated FUSE (10 ep) | 677.181 | 88.70 | 0.7439 / 0.1871 / 6.1286 | 0.5897 / 0.2650 / 7.0975 | 0.7084 / 0.2162 / 6.6384 |
| Gate-Only FUSE (ep1) | 677.181 | not separately benchmarked (same graph as Gated FUSE) | 0.7410 / 0.1983 / 6.1072 | 0.6055 / 0.2623 / 6.9253 | 0.7084 / 0.2294 / 6.5651 |

**Interpreting the results**:
- **Balanced recommendation: No-Gate FUSE (10 ep, step 1176)** (`weights/nogate/best.pth`): it improves substantially over original FUSE on Clean and Synthetic while keeping Night AbsRel comparable, with no extra gate parameters; it is the most balanced overall.
- **Among the adapted models, Gate-Only FUSE (ep1) leads on Night1** (`weights/gate_only/best.pth`): all three Night1 metrics improve vs. No-Gate (δ1 0.6055 vs 0.5929, AbsRel 0.2623 vs 0.2643, RMSE 6.9253 vs 7.0320), with lower Synthetic RMSE (6.5651 vs 6.6264) but higher Clean/Synthetic AbsRel.
- Gated FUSE (joint training) gives only marginal changes vs. No-Gate and its gate stays near g≈0.5; no consistent advantage was observed.

### 12.2 Degradation curve (day1 fixed 500 frames; 15 px/30° blur + gamma scan)

All points include the fixed 15 px/30° motion blur; **γ=1.0 means blur-only** (no darkening). Data: `results/final/degradation_curve.csv`; figure: `results/final/degradation_curve.png`.

| Method | γ=1.0 (blur only) δ1/AbsRel/RMSE | γ=1.5 δ1/AbsRel/RMSE | γ=2.2 δ1/AbsRel/RMSE |
|---|---|---|---|
| Pure RGB (DA V2 Relative aligned) | 0.6370 / 0.2585 / 9.5112 | 0.6258 / 0.2811 / 10.1687 | 0.5758 / 0.3496 / 11.7926 |
| Original FUSE (CSV reference) | 0.6881 / 0.2207 / 7.5125 | 0.6675 / 0.2361 / 7.6160 | 0.6240 / 0.2517 / 8.2802 |
| No-Gate FUSE (10 ep) | 0.7154 / 0.2163 / 6.5718 | 0.7084 / 0.2192 / 6.6353 | 0.6811 / 0.2304 / 7.0629 |
| Gated FUSE (10 ep) | 0.7150 / 0.2146 / 6.5840 | 0.7083 / 0.2174 / 6.6467 | 0.6812 / 0.2288 / 7.0733 |

### 12.3 Exploratory configurations

The three additional configurations in the exploratory table are archived in [results/auto_improve](results/auto_improve). Each summary includes training arguments and checkpoint selection. The nine evaluation files cover Clean, Night and Synthetic. Round 3 changed both the decoder learning rate and FreDFuse trainability and exceeded the Clean tolerance.

`scripts/train_auto.py` supports soft supervision and the unfrozen variant. The separate nine-channel gate implementation used for Round 2 was absent from the source archive. Its metrics are provided for inspection only.

## 13. Visualization

- Qualitative collages (input | event voxel | Gated FUSE g heatmap | Pure RGB / No-Gate / Gated depth | GT; shared Spectral depth colormap 1.97–80 m):
  - `results/final/collage_clean_day1.png`
  - `results/final/collage_night_night1.png`
  - `results/final/collage_synthetic_gamma1.5_blur.png`
- Method architecture diagram: `results/final/method_architecture.png` (generated by `scripts/make_method_architecture.py`).
- Degradation curve: `results/final/degradation_curve.png` (generated by `scripts/plot_final_curve.py`).
- Regenerate the collages, curve and architecture diagram. The last two commands also export PDF copies.

```bash
python scripts/make_final_collages.py \
  --gated-weights weights/gated/best.pth --nogate-weights weights/nogate/best.pth --out-dir results/final
python scripts/plot_final_curve.py
python scripts/make_method_architecture.py
```

## 14. Limitations

- The spatial gate `g` in Gated FUSE remains close to 0.5 (mean ≈ 0.52 in Gate-Only; ≈0.50 in jointly trained Gated FUSE) and shows only weak dependence on degradation; Gated FUSE does not consistently beat No-Gate FUSE on all metrics.
- Gate-Only FUSE improves Night1 δ1/AbsRel/RMSE over No-Gate but has worse Clean and Synthetic AbsRel; it is a trade-off, not a uniform improvement.
- Synthetic degradation is a simple linear motion-blur kernel (15 px at raw resolution, fixed 30°) + gamma darkening; real-world event noise, exposure/rolling-shutter effects, and sensor noise are not simulated.
- Only three MVSEC sequences are used: Day2 for training/validation and Day1/Night1 for testing; Day2 is a single driving scene, and the training split is small. EventScape, DENSE, DSEC are not used.
- We used the PODCAST conversion of MVSEC. Differences in preprocessing may affect comparisons with upstream results.
- DA V2 Metric VKITTI is zero-shot metric and suffers a large cross-dataset scale bias on MVSEC (median ratio ≈2.8 on frame 0); the main Pure RGB baseline is DA V2 Relative with per-frame GT affine alignment, which is transductive and uses test GT for scale/shift fitting.
- The original FUSE checkpoint is evaluated as provided. The main adaptations freeze both encoders. Scores are single-run estimates. The exploratory rounds also inspected test results, so small differences should be interpreted cautiously.

- Model-selection Clean tolerance is strict (`Clean AbsRel ≤ 0.161742 + 0.008`, relaxable to +0.012); for the 10-epoch runs only epoch 0 end satisfied it and was selected as `best.pth`.

## 15. Acknowledgements

- **FUSE** (IROS 2025) — upstream codebase, model implementation, MVSEC checkpoint and evaluation protocol (`third_party/FUSE/`, Apache-2.0; see `third_party/FUSE/LICENSE` and `third_party/FUSE/readme.md`).
- **Depth Anything V2** — image depth foundation model architecture and weights (official `depth-anything/Depth-Anything-V2-*` repositories).
- **MVSEC** — Multi Vehicle Stereo Event Camera dataset (CC BY-SA 4.0); converted PODCAST files from `mavlab-tudelft/mvsec_podcast` on Hugging Face.
- **PyTorch**, OpenCV, NumPy, Matplotlib, h5py/hdf5plugin/blosc2, loralib and other open-source dependencies listed in `requirements.txt`.
- See `THIRD_PARTY_NOTICES.md` for license/notice details.

## 16. License

- Third-party code in `third_party/FUSE/` retains upstream licensing: **Apache License 2.0** (`third_party/FUSE/LICENSE`); Depth Anything V2 architecture files retain their upstream terms.
- The MVSEC dataset is released under **CC BY-SA 4.0** by its original authors; no raw dataset files are redistributed here.
- The additional course-research scripts/results in this repository are provided as-is for academic and reproducibility purposes, without warranty. If you reuse or redistribute them, please cite the upstream FUSE, Depth Anything V2, and MVSEC works and preserve `THIRD_PARTY_NOTICES.md` and `third_party/FUSE/LICENSE`.

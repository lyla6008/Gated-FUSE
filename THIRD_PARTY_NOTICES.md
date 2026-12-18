# Third-Party Notices

## FUSE (third_party/FUSE)
- Upstream project: FUSE (IROS 2025), https://github.com/sunpihai-up/FUSE
- License: Apache License 2.0; see `third_party/FUSE/LICENSE` and `third_party/FUSE/readme.md`.
- This release includes a subset of upstream FUSE and the project extensions
  `model/FUSE_gated.py`, `model/fuse/spatial_gate.py`, `model/fuse/dag.py` and
  `dataset/mvsec_degraded.py`. The upstream README describes the full upstream repository.

## Depth Anything V2
- Model architecture in `third_party/FUSE/model/depth_anything_v2/` is derived from Depth Anything V2
  (Apache-2.0). Pretrained weights are not included; download them separately from the official
  `depth-anything/Depth-Anything-V2-*` repositories.

## MVSEC dataset
- Original MVSEC: https://daniilidis-group.github.io/mvsec/ (CC BY-SA 4.0).
- This release uses the Hugging Face converted copy `mavlab-tudelft/mvsec_podcast`
  (CC BY-SA 4.0). No raw data is included in this repository.

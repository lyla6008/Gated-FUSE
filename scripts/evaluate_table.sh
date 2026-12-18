#!/usr/bin/env bash
# Evaluate all six rows of the main table. Run with --dry-run to inspect commands.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  --dry-run|"") ;;
  *) echo "Usage: bash scripts/evaluate_table.sh [--dry-run]" >&2; exit 2 ;;
esac
for model in dav2_rel dav2_metric fuse_orig nogate gated gate_only; do
  variant=$model
  case "$model" in
    dav2_rel) weights=weights/da2_relative_vitl.pth ;;
    dav2_metric) weights=weights/da2_metric_vkitti_vitl.pth ;;
    fuse_orig) weights=weights/mvsec_vitl.pth ;;
    gate_only) weights=weights/gate_only/best.pth; variant=gated ;;
    *) weights=weights/$model/best.pth ;;
  esac
  for scene in outdoor_day1 outdoor_night1 outdoor_day1_degraded; do
    cmd=(python scripts/eval_all.py --variant "$variant" --weights "$weights"
         --split "data/mvsec_processed/$scene/split.txt" --tag "${model}_${scene}" --out-dir runs/main)
    if [[ ${1:-} == --dry-run ]]; then
      printf '%q ' "${cmd[@]}"; printf '\n'
    else
      "${cmd[@]}"
    fi
  done
done

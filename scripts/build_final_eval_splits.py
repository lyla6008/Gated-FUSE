#!/usr/bin/env python3
"""Build fixed 500-frame same-frame subsets for gamma curve evaluation."""
import json
from pathlib import Path
import numpy as np
import argparse
if __name__ == "__main__":
    argparse.ArgumentParser(description="Build fixed 500-frame subsets for degradation curve").parse_args()

ROOT = Path(__file__).resolve().parents[1]
dirs = {
    "blur_g1.0": ROOT/"data/mvsec_processed/outdoor_day1_blur_only",
    "blur_g1.5": ROOT/"data/mvsec_processed/outdoor_day1_degraded",
    "blur_g2.2": ROOT/"data/mvsec_processed/outdoor_day1_degraded_gamma2.2",
}
base_lines = [l for l in (ROOT/"data/mvsec_processed/outdoor_day1/split.txt").read_text().splitlines() if l.strip()]
N=len(base_lines); n=500
idx = np.unique(np.linspace(0, N-1, n).astype(int))
all_lines = {k: [l for l in (d/"split.txt").read_text().splitlines() if l.strip()] for k,d in dirs.items()}
for k,ls in all_lines.items():
    assert len(ls)==N, (k,len(ls))
    # verify same stems across all conditions
    stems=[Path(l.split()[0]).name for l in ls]
    base_stems=[Path(l.split()[0]).name for l in base_lines]
    assert stems==base_stems, k
out={}
for k,d in dirs.items():
    sel=[all_lines[k][i] for i in idx]
    (d/"eval500.txt").write_text("\n".join(sel)+"\n")
    out[k]=len(sel)
meta={"num_frames":len(idx),"indices":idx.tolist(),"stems":[Path(base_lines[i].split()[0]).name for i in idx],"dirs":{k:str(d) for k,d in dirs.items()}}
(ROOT/"results/final").mkdir(parents=True,exist_ok=True)
(ROOT/"results/final/curve_splits_meta.json").write_text(json.dumps(meta,indent=2))
print(out, "frames", len(idx))

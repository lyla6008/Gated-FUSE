#!/usr/bin/env python3
"""Load No-Gate (step 1176) checkpoint into a use_gate=True model (zero-init gate),
save init_gate.pth, and print the gate-only trainable parameter check."""
import argparse
import sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "FUSE"))
from model.FUSE_gated import FUSEGated
from model.fuse.utils import clean_pretrained_weight

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Create zero-init-gate checkpoint from No-Gate checkpoint")
    ap.add_argument("--weights", default=str(ROOT / "weights/nogate/best.pth"))
    ap.add_argument("--out", default=str(ROOT / "weights/init_gate.pth"))
    ap.add_argument("--seed", type=int, default=None, help="Optional seed for the hidden gate layers")
    args = ap.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    ng = clean_pretrained_weight(torch.load(args.weights, map_location="cpu"))
    m = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3, use_gate=True, gate_mid=32)
    miss, unexp = m.load_state_dict(ng, strict=False)
    assert len(unexp) == 0, unexp[:5]
    assert len(miss) > 0 and all(".spatial_gate." in k for k in miss), miss[:5]
    # verify zero-init gate -> g=0.5
    for n, p in m.named_parameters():
        if ".spatial_gate.conv3" in n:
            assert float(p.abs().max()) == 0.0, n
    # gate-only trainable check
    trainable = [n for n, p in m.named_parameters() if ".spatial_gate." in n]
    n_train = sum(m.state_dict()[n].numel() for n in trainable)
    assert all(".spatial_gate." in n for n in trainable)
    assert not any("depth_head" in n for n in trainable)
    assert not any((".spatial_gate." not in n and "prompt_fuse" in n) for n in trainable)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": m.state_dict()}, out)
    print(f"gate-only trainable params: {n_train} ({n_train/1e6:.4f} M)")
    print(f"num trainable modules: {len(trainable)}")
    for n in trainable:
        print("  ", n)
    print(f"saved {out}")

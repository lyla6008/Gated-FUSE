#!/usr/bin/env python3
"""Final Phase 3 training: Gated FUSE vs No-Gate FUSE control (10 epochs).

Freeze both encoders and all original FreDFuse parameters.
Trainable:
  - gated  : depth_head (lr=1e-5) + 4x SpatialGate (lr=1e-3)
  - nogate : depth_head (lr=1e-5) only
Recipe: p_degraded=0.25, batch 4/GPU x2 (Gloo DDP) + AMP, 10 epochs,
validate every epoch on fixed day2 200-frame 4-condition val set
(clean / lowlight gamma1.5 / blur 15px30deg / both), select best.pth under
Clean AbsRel <= 0.161742 + tol (tol=0.008 then relax to 0.012).
No gate auxiliary loss (lambda_gate=0).
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
FUSE_ROOT = ROOT / "third_party" / "FUSE"
sys.path.insert(0, str(FUSE_ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dataset.mvsec import MVSEC  # noqa: E402
from dataset.mvsec_degraded import MVSECDegraded  # noqa: E402
from model.FUSE_gated import FUSEGated  # noqa: E402
from model.fuse.utils import clean_pretrained_weight  # noqa: E402
from util.metric import eval_depth  # noqa: E402


class SiLogLoss:
    def __init__(self, lambd=0.5, do_sqrt=True, eps=1e-8):
        self.lambd, self.sqrt, self.eps = lambd, do_sqrt, eps

    def __call__(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach()
        t = target[valid_mask] + self.eps
        p = pred[valid_mask] + self.eps
        diff_log = torch.log(t) - torch.log(p)
        loss = torch.pow(diff_log, 2).mean() - self.lambd * torch.pow(diff_log.mean(), 2)
        if self.sqrt:
            loss = torch.sqrt(loss)
        if not torch.isfinite(loss):
            raise RuntimeError(f"SiLog non-finite: {loss.item()}")
        return loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_dist():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    backend = os.environ.get("DDP_BACKEND", "gloo")
    if world > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend)
    else:
        torch.cuda.set_device(0)
    return local_rank, rank, world, backend


def build_model(variant, weights_path, device):
    use_gate = variant == "gated"
    model = FUSEGated(model_name="vitl", max_depth=80.0, event_voxel_chans=3,
                      use_gate=use_gate, gate_mid=32)
    ckpt = clean_pretrained_weight(torch.load(weights_path, map_location="cpu"))
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    assert len(unexpected) == 0, unexpected[:5]
    if use_gate:
        assert len(missing) > 0 and all(".spatial_gate." in k for k in missing), missing[:5]
    else:
        assert len(missing) == 0, missing[:5]
    # freeze both encoders and ALL original FreDFuse params; train depth_head + spatial_gate
    n_train, n_gate = 0, 0
    for name, p in model.named_parameters():
        is_gate = ".spatial_gate." in name
        p.requires_grad = name.startswith("depth_head.") or is_gate
        if p.requires_grad:
            n_train += p.numel()
        if is_gate:
            n_gate += p.numel()
    model.freeze_encoders = True
    return model.to(device), n_train, n_gate


def lr_mult(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def validate_sub200(model, val_dir, device, batch_size=4, num_workers=4):
    was_training = model.training
    model.eval()
    results = {}
    for cond in ["clean", "lowlight", "blur", "both"]:
        split = Path(val_dir) / f"val_{cond}_sub200.txt"
        ds = MVSEC(str(split), "val", normalized_d=False, size=(266, 266))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True, drop_last=False)
        sums = {"d1": 0.0, "abs_rel": 0.0, "rmse": 0.0, "rmse_log": 0.0}
        n_frames = 0
        g_sum, g_sq, g_n = 0.0, 0.0, 0
        for batch in loader:
            x = batch["input"].float().to(device, non_blocking=True)
            depth = batch["depth"].float()
            pred = model(x)
            pred = F.interpolate(pred[:, None], depth.shape[-2:],
                                 mode="bilinear", align_corners=True)[:, 0]
            if getattr(model, "last_gate_maps", None):
                for gm in model.last_gate_maps.values():
                    gg = gm.float()
                    g_sum += float(gg.sum().item())
                    g_sq += float((gg * gg).sum().item())
                    g_n += gg.numel()
            for j in range(x.shape[0]):
                t, p = depth[j], pred[j].cpu()
                valid = torch.isfinite(t) & (t >= 1.97041) & (t <= 80.0)
                if valid.sum().item() < 10:
                    continue
                cur = eval_depth(p, t, dataset="mvsec")
                for k in sums:
                    sums[k] += cur[k]
                n_frames += 1
        results[cond] = {k: round(v / max(1, n_frames), 6) for k, v in sums.items()}
        results[cond]["frames"] = n_frames
        if g_n:
            m = g_sum / g_n
            results[cond]["gate_mean"] = round(float(m), 5)
            results[cond]["gate_std"] = round(float(max(0.0, g_sq / g_n - m * m) ** 0.5), 5)
    results["mean_abs_rel"] = round(float(np.mean(
        [results[c]["abs_rel"] for c in ["clean", "lowlight", "blur", "both"]])), 6)
    if was_training:
        model.train()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["gated", "nogate"])
    ap.add_argument("--weights", default=str(ROOT / "weights/mvsec_vitl.pth"))
    ap.add_argument("--train-split", default=str(ROOT / "data/mvsec_processed/outdoor_day2/outdoor_day2_train.txt"))
    ap.add_argument("--val-dir", default=str(ROOT / "data/mvsec_processed/outdoor_day2_val_degraded"))
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr-depth", type=float, default=1e-5)
    ap.add_argument("--lr-gate", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-iters", type=int, default=100)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--p-degraded", type=float, default=0.25)
    ap.add_argument("--val-frac", type=float, default=1.0)
    ap.add_argument("--clean-ref-absrel", type=float, default=0.161742)
    ap.add_argument("--clean-tols", type=float, nargs="+", default=[0.008, 0.012])
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    local_rank, rank, world, backend = setup_dist()
    device = torch.device(f"cuda:{local_rank}")
    set_seed(args.seed)
    save_dir = Path(args.save_dir)
    if rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    model, n_train, n_gate = build_model(args.variant, args.weights, device)
    if rank == 0:
        print(f"[{args.variant}] trainable={n_train/1e6:.4f}M (gate={n_gate/1e6:.4f}M) "
              f"world={world} backend={backend} batch/rank={args.batch_size} "
              f"p_degraded={args.p_degraded} epochs={args.epochs} amp={args.amp}", flush=True)

    train_ds = MVSECDegraded(
        args.train_split, "train", normalized_d=False, size=(266, 266),
        seed=args.seed, p_degraded=args.p_degraded,
    )
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True,
                                 seed=args.seed, drop_last=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.workers, pin_memory=True, drop_last=True)

    depth_params = [p for n, p in model.named_parameters()
                    if p.requires_grad and n.startswith("depth_head.")]
    gate_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and ".spatial_gate." in n]
    groups = [{"params": depth_params, "base_lr": args.lr_depth}]
    if gate_params:
        groups.append({"params": gate_params, "base_lr": args.lr_gate})
    optimizer = torch.optim.AdamW(groups, lr=args.lr_depth, betas=(0.9, 0.999),
                                  weight_decay=args.weight_decay)
    ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=True, broadcast_buffers=False) if world > 1 else model
    criterion = SiLogLoss(do_sqrt=True)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    val_every_steps = max(1, int(round(steps_per_epoch * args.val_frac)))

    if args.smoke:
        ddp_model.train()
        smoke_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.workers, pin_memory=True, drop_last=True)
        it = iter(smoke_loader)
        torch.cuda.reset_peak_memory_stats(device)
        times, losses = [], []
        for step in range(8):
            t0 = time.time()
            batch = next(it)
            x = batch["input"].float().to(device, non_blocking=True)
            depth = batch["depth"].float().to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
                pred = ddp_model(x)
                loss = criterion(pred, depth, mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            times.append(time.time() - t0)
            losses.append(float(loss.item()))
        if world > 1:
            t = torch.tensor([losses[-1]], device=device, dtype=torch.float64)
            gathered = [torch.zeros_like(t) for _ in range(world)]
            dist.all_gather(gathered, t)
            if rank == 0:
                print("all_gather last losses:", [g.item() for g in gathered])
        if rank == 0:
            finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters()
                         if p.requires_grad and p.grad is not None)
            steady = sum(times[3:]) / len(times[3:])
            print(f"step_times_ms={[round(x*1000,1) for x in times]}")
            print(f"steady_ms/step={steady*1000:.1f} est_epoch={steps_per_epoch*steady/60:.2f} min "
                  f"peak_mem={torch.cuda.max_memory_allocated(device)/2**30:.2f}GiB "
                  f"finite_grads={finite} losses={[round(x,4) for x in losses]}")
            print("SMOKE OK" if finite else "SMOKE FAILED")
        if world > 1:
            dist.barrier()
            dist.destroy_process_group()
        return

    log_path = save_dir / "val_metrics.jsonl"
    if rank == 0:
        init_val = validate_sub200(model, args.val_dir, device)
        init_val["epoch"] = -1
        init_val["step"] = 0
        (save_dir / "init_val.json").write_text(json.dumps(init_val, indent=2))
        with open(log_path, "a") as f:
            f.write(json.dumps({"stage": "init", **init_val}) + "\n")
        print(f"[init val] mean_absrel={init_val['mean_abs_rel']:.4f} "
              f"clean={init_val['clean']['abs_rel']:.4f}", flush=True)
    if world > 1:
        dist.barrier()

    candidates = []
    global_step = 0
    t_start = time.time()

    def run_validation(step, epoch):
        model_eval = ddp_model.module if world > 1 else ddp_model
        val = validate_sub200(model_eval, args.val_dir, device)
        val["step"] = step
        val["epoch"] = epoch
        snap = save_dir / f"snap_step{step}.pth"
        state = model_eval.state_dict()
        torch.save({"model": state, "step": step, "epoch": epoch, "val": val,
                    "args": vars(args)}, snap)
        candidates.append({"step": step, "epoch": epoch, "snapshot": str(snap), "val": val})
        with open(log_path, "a") as f:
            f.write(json.dumps({"stage": "train", **val, "snapshot": str(snap)}) + "\n")
        gm = val["clean"].get("gate_mean")
        gb = val["both"].get("gate_mean")
        print(f"[val step{step} ep{epoch}] mean_absrel={val['mean_abs_rel']:.4f} "
              f"clean={val['clean']['abs_rel']:.4f} low={val['lowlight']['abs_rel']:.4f} "
              f"blur={val['blur']['abs_rel']:.4f} both={val['both']['abs_rel']:.4f} "
              f"gate_clean={val['clean'].get('gate_mean')}/{val['clean'].get('gate_std')} "
              f"gate_both={val['both'].get('gate_mean')}/{val['both'].get('gate_std')} "
              f"gate_diff={None if gm is None else round(gm-gb,4)}", flush=True)

    for epoch in range(args.epochs):
        train_ds.set_epoch(epoch)
        sampler.set_epoch(epoch)
        ddp_model.train()
        epoch_loss, n_iter = 0.0, 0
        for i, batch in enumerate(train_loader):
            if global_step >= total_steps:
                break
            mult = lr_mult(global_step, total_steps, args.warmup_iters)
            for g in optimizer.param_groups:
                g["lr"] = g["base_lr"] * mult
            x = batch["input"].float().to(device, non_blocking=True)
            depth = batch["depth"].float().to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
                pred = ddp_model(x)
                loss = criterion(pred, depth, mask)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in ddp_model.parameters() if p.requires_grad], args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += float(loss.item())
            n_iter += 1
            global_step += 1
            if rank == 0 and (i % 100 == 0 or i == len(train_loader) - 1):
                gmsg = ""
                if getattr(model, "last_gate_maps", None):
                    gvals = torch.cat([v.float().flatten() for v in model.last_gate_maps.values()])
                    gmsg = f" g={gvals.mean().item():.4f}"
                print(f"ep{epoch} iter {i}/{len(train_loader)} loss={loss.item():.4f} "
                      f"lrD={optimizer.param_groups[0]['lr']:.2e} "
                      f"deg={float(batch['is_degraded'].float().mean().item()):.2f}{gmsg}", flush=True)
            if global_step % val_every_steps == 0 or global_step == total_steps:
                if rank == 0:
                    run_validation(global_step, epoch)
                if world > 1:
                    dist.barrier()
        if world > 1:
            dist.barrier()

    if rank == 0:
        selection = {"clean_ref_absrel": args.clean_ref_absrel, "tols_tried": [],
                     "tier_tol": None, "selected_step": None,
                     "candidates": [{"step": c["step"], "epoch": c["epoch"],
                                     "mean_abs_rel": c["val"]["mean_abs_rel"],
                                     "clean_abs_rel": c["val"]["clean"]["abs_rel"]}
                                    for c in candidates]}
        selected = None
        for tol in args.clean_tols:
            elig = [c for c in candidates
                    if c["val"]["clean"]["abs_rel"] <= args.clean_ref_absrel + tol]
            selection["tols_tried"].append({
                "tol": tol, "clean_threshold": round(args.clean_ref_absrel + tol, 6),
                "num_eligible": len(elig), "eligible_steps": [c["step"] for c in elig]})
            if elig:
                selected = min(elig, key=lambda c: c["val"]["mean_abs_rel"])
                selection["tier_tol"] = tol
                break
        if selected is None:
            selected = min(candidates, key=lambda c: c["val"]["mean_abs_rel"])
            selection["tier_tol"] = None
            selection["note"] = "no candidate satisfied any tolerance; selected min mean_abs_rel"
        selection["selected_step"] = selected["step"]
        selection["selected_epoch"] = selected["epoch"]
        selection["selected_val"] = selected["val"]
        shutil.copyfile(selected["snapshot"], save_dir / "best.pth")
        shutil.copyfile(candidates[-1]["snapshot"], save_dir / "latest.pth")
        (save_dir / "selection.json").write_text(json.dumps(selection, indent=2))
        summary = {"variant": args.variant, "trainable_params": n_train,
                   "gate_params": n_gate, "steps_total": global_step,
                   "final_loss": round(epoch_loss / max(1, n_iter), 6),
                   "train_seconds": round(time.time() - t_start, 1),
                   "selection": selection, "args": vars(args)}
        (save_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        for c in candidates:
            sp = Path(c["snapshot"])
            if sp.exists():
                try:
                    sp.unlink()
                except OSError:
                    pass
        print("TRAINING DONE", json.dumps({
            "variant": args.variant, "selected_step": selection["selected_step"],
            "tier_tol": selection["tier_tol"],
            "selected_clean_absrel": selection["selected_val"]["clean"]["abs_rel"],
            "selected_mean_absrel": selection["selected_val"]["mean_abs_rel"],
            "train_seconds": summary["train_seconds"]}), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

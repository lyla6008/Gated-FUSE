"""Degradation-aware gated fusion utilities for Phase 2 (DAG-FUSE).

Key pieces:
  * GatedCrossAttention: identical to model.fuse.decouple.CrossAttention except an
    optional token gate multiplies the attention increment:
        out = norm1(x1) + gate * attn_out
  * GatedFreDFuse: identical parameter names/structure to FreDFuse, with optional
    per-patch gates on the low/high frequency cross-attention increments.
  * DegradationGate: tiny conv net over hand-crafted degradation cues at patch grid.
  * compute_degradation_cues: 9 patch-level cues (5 RGB + 4 event) computed from the
    normalized 6-channel model input without extra parameters.

With all gates = 1 the computation is numerically identical to the original FUSE.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decouple import CrossAttention, GaussianLaplacianDecoupling


# ImageNet normalization used by FUSE dataset
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class GatedCrossAttention(CrossAttention):
    """CrossAttention with optional gate on the attention residual increment."""

    def forward(self, x1, x2, gate=None):
        B, N, _ = x1.shape
        x1 = self.norm1(x1)
        x2 = self.norm1(x2)

        q = self.W_q(x1)
        k = self.W_k(x2)
        v = self.W_v(x2)

        q = q.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)

        attn_output = attn_output.permute(0, 2, 1, 3).contiguous().view(B, N, -1)
        attn_output = self.out_proj(attn_output)
        if gate is not None:
            if gate.dim() == 2:
                gate = gate.unsqueeze(-1)
            attn_output = attn_output * gate
        return x1 + attn_output


class GatedFreDFuse(nn.Module):
    """Feature-Disentangled Frequency-decoupled Fusion with optional gates.

    Parameter names mirror model.fuse.decouple.FreDFuse so original checkpoints load
    directly (strict=False only when the new gate module is present).
    """

    def __init__(self, embed_dim: int, num_heads: int, reduction=1):
        super().__init__()
        self.img_feature_decouple = GaussianLaplacianDecoupling(channels=embed_dim)
        self.vox_feature_decouple = GaussianLaplacianDecoupling(channels=embed_dim)

        self.low_cross_att = GatedCrossAttention(
            embed_dim=embed_dim, num_heads=num_heads, reduction=reduction
        )
        self.high_cross_att = GatedCrossAttention(
            embed_dim=embed_dim, num_heads=num_heads, reduction=reduction
        )
        self.out_proj = nn.Linear(in_features=embed_dim, out_features=embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x1, x2, patch_grid_size, gate_low=None, gate_high=None):
        x1_low, x1_high = self.img_feature_decouple(x1, patch_grid_size)
        x2_low, x2_high = self.vox_feature_decouple(x2, patch_grid_size)

        # low branch: image query attends to event keys/values
        low_fused = self.low_cross_att(x1_low, x2_low, gate=gate_low)
        # high branch: event query attends to image keys/values;
        # g_high scales the RGB attention increment:
        #   high_out = norm(evt_high) + g_high * attn_rgb
        high_fused = self.high_cross_att(x2_high, x1_high, gate=gate_high)

        fused = low_fused + high_fused
        out_proj = self.out_proj(self.norm1(fused))
        return self.norm2(out_proj)


class DegradationGate(nn.Module):
    """Tiny patch-level gate network operating on 9 degradation cues.

    Outputs sigmoid gates in [0,1]. For the high-frequency branch, gate multiplies the
    RGB cross-attention increment. Bias initialized near +3 so g ~= 0.953 (warm start
    close to the original FUSE).
    """

    def __init__(self, in_ch=9, hidden=16, hidden2=32, use_high=True, use_low=False,
                 init_bias=3.0):
        super().__init__()
        assert use_high or use_low
        self.use_high = use_high
        self.use_low = use_low
        self.trunk = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden2, kernel_size=3, padding=1),
            nn.GroupNorm(4, hidden2),
            nn.GELU(),
        )
        if use_high:
            self.high_head = nn.Conv2d(hidden2, 1, kernel_size=1)
            nn.init.normal_(self.high_head.weight, std=0.01)
            nn.init.constant_(self.high_head.bias, init_bias)
        if use_low:
            self.low_head = nn.Conv2d(hidden2, 1, kernel_size=1)
            nn.init.normal_(self.low_head.weight, std=0.01)
            nn.init.constant_(self.low_head.bias, init_bias)

    def forward(self, cues):
        """Returns (gates, logits); gates are post-sigmoid in [0,1]."""
        feat = self.trunk(cues)
        gates, logits = {}, {}
        if self.use_high:
            logits["high"] = self.high_head(feat)
            gates["high"] = torch.sigmoid(logits["high"])
        if self.use_low:
            logits["low"] = self.low_head(feat)
            gates["low"] = torch.sigmoid(logits["low"])
        return gates, logits


def _sobel_kernels(device, dtype):
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=dtype)
    ky = kx.t()
    return kx.view(1, 1, 3, 3), ky.view(1, 1, 3, 3)


@torch.no_grad()
def compute_degradation_cues(x, patch_h, patch_w):
    """Compute 9 patch-level degradation cues from normalized model input x.

    x: [B, 6, H, W] (3 ImageNet-normalized RGB + 3 normalized event voxel channels)
    Returns cues: [B, 9, patch_h, patch_w], scaled to roughly [0, 1].
    """
    B, _, H, W = x.shape
    patch = 14
    assert H == patch_h * patch and W == patch_w * patch, (H, W, patch_h, patch_w)

    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    rgb01 = torch.clamp(x[:, :3] * std + mean, 0.0, 1.0)
    gray = rgb01.mean(dim=1, keepdim=True)  # [B,1,H,W]

    kx, ky = _sobel_kernels(x.device, x.dtype)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    grad = torch.sqrt(gx * gx + gy * gy + 1e-8)

    pooled_gray = F.avg_pool2d(gray, patch, patch)
    pooled_gray2 = F.avg_pool2d(gray * gray, patch, patch)
    contrast = torch.sqrt(torch.clamp(pooled_gray2 - pooled_gray * pooled_gray, min=0.0) + 1e-8)

    cues_list = [
        pooled_gray,                                          # 1 mean luminance
        contrast,                                             # 2 local contrast (std)
        F.avg_pool2d(grad, patch, patch) * 0.25,              # 3 gradient magnitude
        F.avg_pool2d((gray < 0.05).float(), patch, patch),    # 4 dark pixel ratio
        F.avg_pool2d((gray > 0.95).float(), patch, patch),    # 5 bright/saturated ratio
    ]

    ev = x[:, 3:6]
    abs_ev = ev.abs()
    activity = abs_ev.mean(dim=1, keepdim=True)
    nonzero = (abs_ev > 0).float().mean(dim=1, keepdim=True)
    temporal_var = ev.var(dim=1, unbiased=False).unsqueeze(1)  # across 3 bins
    polarity = abs_ev.sum(dim=1, keepdim=True) + 1e-6
    imbalance = (ev.sum(dim=1, keepdim=True).abs() / polarity)
    cues_list += [
        F.avg_pool2d(activity, patch, patch),                 # 6 event activity
        F.avg_pool2d(nonzero, patch, patch),                  # 7 event nonzero ratio
        F.avg_pool2d(temporal_var, patch, patch) * 0.5,       # 8 temporal spread
        F.avg_pool2d(imbalance, patch, patch),                # 9 polarity imbalance
    ]
    cues = torch.cat(cues_list, dim=1)
    return torch.clamp(cues, 0.0, 2.0)

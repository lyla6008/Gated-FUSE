"""Gated FUSE spatial gate (feature-based, final-deliverable architecture).

The gate g in (0,1) is computed per patch from the fused features [F_low, F_high]
and blends them: fused = g * F_low + (1 - g) * F_high.
Output layer is zero-initialized, so at init logits=0 and g == 0.5 exactly.
"""
import torch
import torch.nn as nn

from .decouple import FreDFuse
from .utils import token2feature


class SpatialGate(nn.Module):
    """Per-patch gate g in (0,1) from concatenated low/high fused features."""

    def __init__(self, in_channels, mid=32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, mid, kernel_size=1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid)
        self.conv3 = nn.Conv2d(mid, 1, kernel_size=1)
        # zero-init output layer -> initial logits 0 -> g = sigmoid(0) = 0.5
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)

    def forward(self, feat_low, feat_high):
        x = torch.cat([feat_low, feat_high], dim=1)
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        logits = self.conv3(x)
        return torch.sigmoid(logits), logits


class SpatialGatedFreDFuse(FreDFuse):
    """FreDFuse with final fusion gated by a feature-based spatial gate:
           fused = g * F_low + (1 - g) * F_high
    All original FreDFuse parameters/state_dict keys are preserved; only
    `spatial_gate.*` is added when use_gate=True.
    """

    def __init__(self, embed_dim: int, num_heads: int, reduction=1,
                 use_gate=True, gate_mid=32):
        super().__init__(embed_dim=embed_dim, num_heads=num_heads, reduction=reduction)
        self.use_gate = bool(use_gate)
        if self.use_gate:
            self.spatial_gate = SpatialGate(in_channels=2 * embed_dim, mid=gate_mid)
        else:
            self.spatial_gate = None
        self.last_gate = None
        self.last_gate_logits = None
        # diagnostics-only overrides (default learned behavior unchanged)
        self.gate_override_mode = "learned"  # learned | spatial_mean | fixed
        self.gate_fixed_value = None
        self.last_gate_raw = None

    def forward(self, x1, x2, patch_grid_size):
        x1_low, x1_high = self.img_feature_decouple(x1, patch_grid_size)
        x2_low, x2_high = self.vox_feature_decouple(x2, patch_grid_size)

        low_fused = self.low_cross_att(x1_low, x2_low)
        high_fused = self.high_cross_att(x2_high, x1_high)

        if self.use_gate:
            f_low = token2feature(low_fused, patch_grid_size)
            f_high = token2feature(high_fused, patch_grid_size)
            g, logits = self.spatial_gate(f_low, f_high)      # [B,1,ph,pw]
            g_raw = g
            if self.gate_override_mode == "spatial_mean":
                g = g.mean(dim=(2, 3), keepdim=True).expand_as(g)
            elif self.gate_override_mode == "fixed":
                g = torch.full_like(g, float(self.gate_fixed_value))
            elif self.gate_override_mode != "learned":
                raise ValueError(f"unknown gate_override_mode={self.gate_override_mode}")
            g_tok = g.flatten(2).transpose(1, 2)              # [B,N,1]
            fused = g_tok * low_fused + (1.0 - g_tok) * high_fused
            self.last_gate = g.detach()
            self.last_gate_raw = g_raw.detach()
            self.last_gate_logits = logits.detach()
        else:
            fused = low_fused + high_fused
            self.last_gate = None
            self.last_gate_logits = None

        out_proj = self.out_proj(self.norm1(fused))
        return self.norm2(out_proj)

"""Final Gated FUSE model (Phase 3 final deliverable).

Identical to original FUSE except each of the 4 FreDFuse blocks applies a
lightweight spatial gate to the final low/high frequency blend:
    fused = g * F_low + (1 - g) * F_high,  g in (0,1) per patch.
No CLS gate, no degradation-cue network, no attention-increment gate.
When use_gate=False, state_dict and behavior are identical to original FUSE.
"""
from functools import partial
import torch
import torch.nn as nn

from typing import Sequence, Tuple, Union
from model.depth_anything_v2.dpt_metric import DPTHead
from model.depth_anything_v2.dinov2 import DINOv2
from model.depth_anything_v2.dinov2_lora import DINOv2_lora
from model.fuse.utils import clean_pretrained_weight
from model.fuse.spatial_gate import SpatialGatedFreDFuse

depth_anything_model_configs = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}
intermediate_layer_idx = {
    "vits": [2, 5, 8, 11], "vitb": [2, 5, 8, 11],
    "vitl": [4, 11, 17, 23], "vitg": [9, 19, 29, 39],
}


class READ_OUT(nn.Module):
    def __init__(self, in_channels, use_clstoken=False):
        super().__init__()
        self.use_clstoken = use_clstoken

    def forward(self, tokens):
        feature_token = tokens[:, 1:]
        if self.use_clstoken:
            cls_token = tokens[:, 0].unsqueeze(1).expand_as(feature_token)
            return self.readout_project(torch.cat((feature_token, cls_token), -1))
        return feature_token


class FUSEGatedVisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=14, event_voxel_chans=5,
                 embed_dim=768, depth=12, encoder="vitl", max_depth=1,
                 norm_layer=None, depth_anything_pretrained=None,
                 prompt_encoder_pretrained=None, return_feature=False,
                 use_gate=True, gate_mid=32):
        super().__init__()
        self.encoder = encoder
        self.img_size = img_size
        self.patch_size = patch_size
        self.event_voxel_chans = event_voxel_chans
        self.embed_dim = embed_dim
        self.depth = depth
        self.max_depth = max_depth
        self.use_gate = bool(use_gate)
        self.freeze_encoders = False
        self.last_gate_maps = {}
        print(f"max_depth: {max_depth}")

        self.norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        self.depth_anything_pretrained = depth_anything_pretrained
        self.prompt_encoder_pretrained = prompt_encoder_pretrained
        self.blocks_to_take = intermediate_layer_idx[encoder]
        self.depth_anything_config = depth_anything_model_configs[encoder]
        self.return_feature = return_feature

        self.image_encoder = DINOv2(model_name=encoder)
        self.prompt_encoder = DINOv2_lora(model_name=encoder)
        self.num_heads = self.image_encoder.num_heads
        self.depth_head = DPTHead(
            in_channels=embed_dim, features=self.depth_anything_config["features"],
            use_bn=False, out_channels=self.depth_anything_config["out_channels"],
            use_clstoken=False,
        )
        print(f"GatedFUSE depth_head.use_clstoken={self.depth_head.use_clstoken}")

        prompt_fuse, img_read_out, prompt_read_out = [], [], []
        for i in range(depth):
            if i in self.blocks_to_take:
                prompt_fuse.append(SpatialGatedFreDFuse(
                    embed_dim=embed_dim, num_heads=self.num_heads, reduction=2,
                    use_gate=use_gate, gate_mid=gate_mid))
                img_read_out.append(READ_OUT(in_channels=embed_dim))
                prompt_read_out.append(READ_OUT(in_channels=embed_dim))
            else:
                prompt_fuse.append(nn.Identity())
                img_read_out.append(nn.Identity())
                prompt_read_out.append(nn.Identity())
            self.prompt_fuse = nn.Sequential(*prompt_fuse)
            self.img_read_out = nn.Sequential(*img_read_out)
            self.prompt_read_out = nn.Sequential(*prompt_read_out)

        self.init_weights()

    def init_weights(self):
        if self.depth_anything_pretrained is not None:
            self.image_encoder.eval()
            self.prompt_encoder.eval()
            pw = clean_pretrained_weight(torch.load(self.depth_anything_pretrained, map_location="cpu"))
            qw = clean_pretrained_weight(torch.load(self.prompt_encoder_pretrained, map_location="cpu"))
            self.image_encoder.load_state_dict(
                {k.replace("pretrained.", ""): v for k, v in pw.items() if "pretrained" in k}, strict=False)
            self.prompt_encoder.load_state_dict(
                {k.replace("pretrained.", ""): v for k, v in qw.items() if "pretrained" in k}, strict=False)
        else:
            self.image_encoder.init_weights()
            self.prompt_encoder.init_weights()
            print("Initializing encoder parameters without pre-trained weights")

    def set_gate_override_mode(self, mode, fixed_value=None):
        """Diagnostics only: 'learned' | 'spatial_mean' | 'fixed_0.5' | 'fixed'."""
        assert mode in ("learned", "spatial_mean", "fixed_0.5", "fixed"), mode
        for i in self.blocks_to_take:
            layer = self.prompt_fuse[i]
            if hasattr(layer, "gate_override_mode"):
                if mode == "fixed_0.5":
                    layer.gate_override_mode = "fixed"
                    layer.gate_fixed_value = 0.5
                elif mode == "fixed":
                    layer.gate_override_mode = "fixed"
                    layer.gate_fixed_value = fixed_value
                else:
                    layer.gate_override_mode = mode
                    layer.gate_fixed_value = None

    def _get_intermediate_layers_not_chunked(self, x, n=1):
        image = x[:, :3, :, :]
        event = x[:, 3:, :, :]
        B, nc, w, h = image.shape
        patch_grid_size = (w // self.patch_size, h // self.patch_size)
        blocks_to_take = list(self.blocks_to_take)
        output = []

        if self.freeze_encoders:
            with torch.no_grad():
                image_token = self.image_encoder.prepare_tokens_with_masks(image)
                prompt_token = self.prompt_encoder.prepare_tokens_with_masks(event)
                saved = {}
                for i in range(self.depth):
                    image_token = self.image_encoder.blocks[i](image_token)
                    prompt_token = self.prompt_encoder.blocks[i](prompt_token)
                    if i in self.blocks_to_take:
                        saved[i] = (image_token, prompt_token)
            for i in blocks_to_take:
                it, pt = saved[i]
                img_read = self.img_read_out[i](it)
                pro_read = self.prompt_read_out[i](pt)
                fuse_token = self.prompt_fuse[i](img_read, pro_read, patch_grid_size)
                cls_token = it[:, 0].unsqueeze(1)
                output.append(torch.cat((cls_token, fuse_token), dim=1))
            assert len(output) == len(blocks_to_take)
            return output

        image_token = self.image_encoder.prepare_tokens_with_masks(image)
        prompt_token = self.prompt_encoder.prepare_tokens_with_masks(event)
        for i in range(self.depth):
            image_token = self.image_encoder.blocks[i](image_token)
            prompt_token = self.prompt_encoder.blocks[i](prompt_token)
            if i in self.blocks_to_take:
                img_read = self.img_read_out[i](image_token)
                pro_read = self.prompt_read_out[i](prompt_token)
                fuse_token = self.prompt_fuse[i](img_read, pro_read, patch_grid_size)
                cls_token = image_token[:, 0].unsqueeze(1)
                output.append(torch.cat((cls_token, fuse_token), dim=1))
        assert len(output) == len(blocks_to_take)
        return output

    def get_intermediate_layers(self, x, n=1, return_class_token=False, norm=True):
        outputs = self._get_intermediate_layers_not_chunked(x, n)
        if norm:
            outputs = [self.image_encoder.norm(out) for out in outputs]
        class_tokens = [out[:, 0] for out in outputs]
        outputs = [out[:, 1:] for out in outputs]
        if return_class_token:
            return tuple(zip(outputs, class_tokens))
        return tuple(outputs)

    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14
        features = self.get_intermediate_layers(x, self.blocks_to_take, return_class_token=True)
        gates = {}
        gates_raw = {}
        gate_logits = {}
        for i in self.blocks_to_take:
            layer = self.prompt_fuse[i]
            if hasattr(layer, "last_gate") and layer.last_gate is not None:
                gates[i] = layer.last_gate
                if getattr(layer, "last_gate_raw", None) is not None:
                    gates_raw[i] = layer.last_gate_raw
                if getattr(layer, "last_gate_logits", None) is not None:
                    gate_logits[i] = layer.last_gate_logits
        self.last_gate_maps = gates
        self.last_gate_raw_maps = gates_raw
        self.last_gate_logits = gate_logits
        depth = self.depth_head(features, patch_h, patch_w) * self.max_depth
        if self.return_feature:
            return depth.squeeze(1), [f[0] for f in features]
        return depth.squeeze(1)


def fuse_gated_small(**kw):
    return FUSEGatedVisionTransformer(embed_dim=384, depth=12, encoder="vits", **kw)


def fuse_gated_base(**kw):
    return FUSEGatedVisionTransformer(embed_dim=768, depth=12, encoder="vitb", **kw)


def fuse_gated_large(**kw):
    return FUSEGatedVisionTransformer(embed_dim=1024, depth=24, encoder="vitl", **kw)


def fuse_gated_giant2(**kw):
    return FUSEGatedVisionTransformer(embed_dim=1536, depth=40, encoder="vitg", **kw)


def FUSEGated(model_name, max_depth=1, depth_anything_pretrained=None,
              prompt_encoder_pretrained=None, event_voxel_chans=5, norm_layer=None,
              return_feature=False, use_gate=True, gate_mid=32):
    zoo = {"vits": fuse_gated_small, "vitb": fuse_gated_base,
           "vitl": fuse_gated_large, "vitg": fuse_gated_giant2}
    return zoo[model_name](
        img_size=518, patch_size=14,
        event_voxel_chans=event_voxel_chans, max_depth=max_depth,
        depth_anything_pretrained=depth_anything_pretrained,
        prompt_encoder_pretrained=prompt_encoder_pretrained,
        norm_layer=norm_layer, return_feature=return_feature,
        use_gate=use_gate, gate_mid=gate_mid,
    )

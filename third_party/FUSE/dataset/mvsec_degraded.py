"""MVSEC training dataset with deterministic per-(epoch, sample) synthetic degradation.

Degradation is applied on the raw RGB frame at original resolution (346x260) before
the standard FUSE Resize/Normalize transform; blur length is therefore defined in
raw-frame pixels and uses a dynamically sized (L x L) motion-blur kernel.
Event voxel is left untouched.

Same (seed, epoch, item) yields the exact same augmentation parameters regardless of
worker assignment / shuffle order, so A2 and A5 see identical augmented data.
"""
import cv2
import numpy as np
import torch

from dataset.mvsec import MVSEC
from degrade_utils import degrade_image_float01


class MVSECDegraded(MVSEC):
    def __init__(self, filelist_path, mode, normalized_d, size, seed=1234,
                 p_degraded=0.5, p_blur=0.75, p_gamma=0.75,
                 blur_lengths=(7, 11, 15, 21), gamma_range=(1.0, 1.6),
                 extreme_gamma_prob=0.10, extreme_gamma_range=(1.8, 2.2)):
        super().__init__(filelist_path, mode, normalized_d, size)
        self.seed = int(seed)
        self.epoch = 0
        self.p_degraded = float(p_degraded)
        self.p_blur = float(p_blur)
        self.p_gamma = float(p_gamma)
        self.blur_lengths = tuple(blur_lengths)
        self.gamma_range = tuple(gamma_range)
        self.extreme_gamma_prob = float(extreme_gamma_prob)
        self.extreme_gamma_range = tuple(extreme_gamma_range)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def sample_degradation(self, item):
        rng = np.random.default_rng(
            self.seed * 1_000_003 + self.epoch * 100_003 + int(item)
        )
        is_degraded = bool(rng.random() < self.p_degraded)
        gamma, blur_len, blur_angle = 1.0, 0, 0.0
        if is_degraded:
            if rng.random() < self.p_blur:
                blur_len = int(rng.choice(self.blur_lengths))
                blur_angle = float(rng.uniform(0.0, 180.0))
            if rng.random() < self.p_gamma:
                if rng.random() < self.extreme_gamma_prob:
                    lo, hi = self.extreme_gamma_range
                else:
                    lo, hi = self.gamma_range
                gamma = float(rng.uniform(lo, hi))
            if gamma <= 1.0001 and blur_len == 0:
                gamma = 1.1
        return gamma, blur_len, blur_angle

    def __getitem__(self, item):
        reg_factor, d_min, d_max = 3.70378, 1.97041, 80
        img_path, depth_path, event_voxel_path = self.filelist[item].split(" ")[:3]

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        gamma, blur_len, blur_angle = self.sample_degradation(item)
        if gamma != 1.0 or blur_len > 0:
            image = degrade_image_float01(image, gamma=gamma, blur_len=blur_len,
                                          blur_angle=blur_angle)
        depth = np.load(depth_path)
        event_voxel = np.load(event_voxel_path)
        if self.normalized_d:
            depth = self.prepare_depth(depth, reg_factor, d_max)

        sample = self.transform({"image": image, "depth": depth, "event_voxel": event_voxel})

        image_t = torch.from_numpy(sample["image"])
        event_t = torch.from_numpy(sample["event_voxel"])
        sample["depth"] = torch.from_numpy(sample["depth"])
        sample["input"] = torch.cat([image_t, event_t], dim=0)
        del sample["image"], sample["event_voxel"]

        sample["valid_mask"] = torch.logical_and(sample["depth"] > 0, sample["depth"] <= 80)
        sample["depth"] = torch.nan_to_num(sample["depth"], nan=1000.0)
        sample["image_path"] = img_path
        sample["gamma"] = float(gamma)
        sample["blur_len"] = int(blur_len)
        sample["blur_angle"] = float(blur_angle)
        sample["is_degraded"] = bool(gamma != 1.0 or blur_len > 0)
        return sample

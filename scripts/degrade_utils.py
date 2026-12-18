"""Shared degradation primitives for Phase 2 training augmentation and validation.

Blur length definition:
  * `length` is the motion-blur line length in pixels measured at the ORIGINAL
    frame resolution (346x260 for MVSEC DAVIS frames), BEFORE the Dataset resize
    to 266x350.
  * The kernel is generated dynamically with size (L x L) (L forced odd), so a
    21 px blur uses a 21x21 kernel and is never truncated by a fixed 15x15 kernel.
  * Kernel is a normalized line through the center at `angle_deg` (0 = horizontal),
    applied with cv2.filter2D(..., BORDER_REFLECT), followed by low-light gamma:
        I_out = I_blur ** gamma
    Images are float [0,1] (or uint8 converted internally).
"""
import functools

import cv2
import numpy as np


@functools.lru_cache(maxsize=256)
def make_motion_blur_kernel_cached(length, angle_deg):
    length = int(length)
    if length <= 0:
        return None
    if length % 2 == 0:
        length += 1  # odd kernel size
    k = np.zeros((length, length), np.float32)
    c = length // 2
    half = (length - 1) / 2.0
    rad = np.deg2rad(float(angle_deg))
    dx = half * np.cos(rad)
    dy = half * np.sin(rad)
    p1 = (int(round(c - dx)), int(round(c - dy)))
    p2 = (int(round(c + dx)), int(round(c + dy)))
    cv2.line(k, p1, p2, 1.0, 1, cv2.LINE_AA)
    s = k.sum()
    if s <= 0:
        k[c, c] = 1.0
        s = 1.0
    k /= s
    return k


def make_motion_blur_kernel(length, angle_deg):
    k = make_motion_blur_kernel_cached(int(length), float(angle_deg))
    return None if k is None else k.copy()


def apply_motion_blur(img, length, angle_deg):
    """img: float32/uint8 [H,W,3] or [H,W] in [0,1] or [0,255]. Returns same dtype/range."""
    if length is None or int(length) <= 0:
        return img
    k = make_motion_blur_kernel_cached(int(length), float(angle_deg))
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def apply_gamma(img_float01, gamma):
    if gamma is None or float(gamma) == 1.0:
        return img_float01
    return np.power(np.clip(img_float01, 0.0, 1.0), float(gamma))


def degrade_image_float01(img, gamma=1.0, blur_len=0, blur_angle=0.0):
    """Apply motion blur then low-light gamma on float [0,1] image (H,W,3 or H,W)."""
    out = img.astype(np.float32)
    if blur_len and blur_len > 0:
        out = apply_motion_blur(out, blur_len, blur_angle)
    out = np.clip(out, 0.0, 1.0)
    if gamma and gamma != 1.0:
        out = apply_gamma(out, gamma)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def degrade_image_u8(img_u8, gamma=1.0, blur_len=0, blur_angle=0.0):
    """Degrade uint8 grayscale/RGB image; returns uint8 same shape."""
    f = img_u8.astype(np.float32) / 255.0
    d = degrade_image_float01(f, gamma, blur_len, blur_angle)
    return np.clip(np.round(d * 255.0), 0, 255).astype(np.uint8)

"""The seedvr2-detail profile's composite (issue 7, issue 12 "Order"), shared by tools/run_quality.py.

compose(): faithful low frequencies + SeedVR2's fine detail inside a ParseNet face mask
(pipeline/facemask.py), the faithful frame whole in the edge band along the face outline, plain
SeedVR2 outside. It replaces the blurred ellipse of tools/make_christmas_detail.py and
tools/make_epsilon_detail.py.

add_grain(): research.md stage 4, grain last at the noise level around the face.
"""

import math

import cv2
import numpy as np

from . import measure

GRAIN_RING_SHARE = 0.04      # the ring the surrounding noise is read from: this share of the face width outside the mask
GRAIN_MAX_SIGMA = 1.5        # starting value. Never add grain above this (0-255), whatever the ring reads


def compose(noface: np.ndarray, seed: np.ndarray, blend: np.ndarray, band: np.ndarray, sigma: float) -> np.ndarray:
    """The seedvr2-detail profile with a parse mask instead of the ellipse.

    face layer = faithful low frequencies + SeedVR2's fine detail, except in the edge band, where
    it's the faithful frame whole. Outside the blend mask, plain SeedVR2.
    """
    low_n = cv2.GaussianBlur(noface, (0, 0), sigma)
    high_s = seed - cv2.GaussianBlur(seed, (0, 0), sigma)
    b = band[..., None]
    face = low_n + (1.0 - b) * high_s + b * (noface - low_n)
    m = blend[..., None]
    return np.clip(seed * (1.0 - m) + face * m, 0, 1).astype(np.float32)


def bbox_of(mask: np.ndarray, pad: int):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    H, W = mask.shape
    return max(0, ys.min() - pad), min(H, ys.max() + pad + 1), max(0, xs.min() - pad), min(W, xs.max() + pad + 1)


def add_grain(out: np.ndarray, ref: np.ndarray, blend: np.ndarray, skin: np.ndarray, face_w: float, seed: int) -> tuple[np.ndarray, dict]:
    """Grain last (research.md stage 4): fine luma grain inside the face mask, up to the noise level
    of the frame just around it, never more than GRAIN_MAX_SIGMA (the ring can be mostly hair).

    The input's own skin noise isn't used as a cap: an 8-bit JPEG screenshot, resized, has
    perfectly flat patches, and the noise estimate reads them as 0.01 to 0.03, which would
    switch grain off everywhere. Its fine texture is recorded instead (skin_texture), so the
    README can say how the face compares with the input."""
    ring_px = max(4, int(round(GRAIN_RING_SHARE * face_w)))
    bb = bbox_of(blend > 0.02, 2 * ring_px + 8)
    if bb is None:
        return out, {"grain_added_sigma": 0.0, "note": "no face mask, no grain"}
    y0, y1, x0, x1 = bb
    bl = blend[y0:y1, x0:x1]
    g_out = measure.gray255(out[y0:y1, x0:x1])
    outside = bl < 0.02
    ring = cv2.dilate((~outside).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1,) * 2)).astype(bool) & outside
    inner = bl > 0.95
    ring_sigma = measure.noise_sigma(g_out, ring) if ring.sum() > 256 else 0.0
    face_sigma = measure.noise_sigma(g_out, inner) if inner.sum() > 256 else 0.0
    sk = skin[y0:y1, x0:x1].astype(bool)
    target = min(ring_sigma, GRAIN_MAX_SIGMA)
    add = math.sqrt(max(0.0, target ** 2 - face_sigma ** 2))
    info = {"ring_sigma": ring_sigma, "face_sigma_before": face_sigma, "target_sigma": round(target, 3),
            "grain_added_sigma": round(add, 3), "ring_px": ring_px, "seed": seed,
            "input_skin_noise_sigma": measure.noise_sigma(measure.gray255(ref[y0:y1, x0:x1]), sk) if sk.sum() > 256 else None,
            "skin_texture_input": skin_texture(measure.gray255(ref[y0:y1, x0:x1]), sk),
            "skin_texture_before": skin_texture(g_out, sk)}
    if add > 0:
        rng = np.random.default_rng(seed)
        grain = rng.normal(0.0, add / 255.0, size=bl.shape).astype(np.float32)
        out = out.copy()
        out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1] + (bl * grain)[..., None], 0, 1)
        g_new = measure.gray255(out[y0:y1, x0:x1])
        info["face_sigma_after"] = measure.noise_sigma(g_new, inner) if inner.sum() > 256 else 0.0
        info["skin_texture_after"] = skin_texture(g_new, sk)
    return out, info


def skin_texture(gray: np.ndarray, mask: np.ndarray, sigma: float = 1.2):
    """Fine texture on the skin, 0-255: robust spread (1.4826 x MAD) of gray minus a Gaussian blur."""
    if mask.sum() < 256:
        return None
    hp = (gray - cv2.GaussianBlur(gray, (0, 0), sigma))[mask]
    return round(float(1.4826 * np.median(np.abs(hp - np.median(hp)))), 3)

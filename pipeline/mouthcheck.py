"""Mouth check: flag a restored mouth whose teeth changed, and fix it from the input.

check_mouth() compares the teeth in the output's mouth box with the teeth in
the input's own mouth box, both resized to the same width. Teeth are bright,
low-saturation pixels inside the inner part of the mouth. A change in how many
teeth show (the share of teeth pixels, or the count of separate tooth blobs)
is flagged. A flagged mouth is replaced by the input's upscaled mouth, blended
back with a feathered rectangle.

Every threshold is a starting value. Tune them on real photos.
"""

import cv2
import numpy as np

CMP_WIDTH = 128          # both mouth crops are resized to this width before the teeth count
INNER = (0.15, 0.85, 0.2, 0.8)  # inner part of the crop (x0, x1, y0, y1 as fractions) where teeth sit
TEETH_MAX_SAT = 0.28     # starting value. Teeth: saturation at or under this
TEETH_MIN_VAL = 0.62     # starting value. Teeth: brightness at or over this
BLOB_MIN_PX = 6          # starting value. Tooth blobs smaller than this (at CMP_WIDTH) are dust
SHARE_ABS = 0.05         # starting value. Teeth share change that counts, absolute
SHARE_REL = 0.3          # starting value. Teeth share change that counts, relative to the input share
BLOB_DIFF = 4            # starting value. Blob count change that counts, but only with a share change of SHARE_ABS / 2 or more
# Blob counts alone are fragile: a small change in resolution merges or splits tooth gaps,
# so the share of teeth pixels carries the flag and the blob count only backs it up.


def _crop(img: np.ndarray, box) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"mouth box {box} is outside the {w}x{h} image")
    return img[y0:y1, x0:x1]


def teeth_stats(crop_rgb: np.ndarray) -> dict:
    """Teeth share and tooth blob count for one mouth crop (HxWx3 float RGB in [0, 1])."""
    h, w = crop_rgb.shape[:2]
    cw = CMP_WIDTH
    ch = max(4, round(h * cw / w))
    small = cv2.resize(np.clip(crop_rgb, 0, 1).astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)  # float32: S and V in [0, 1]
    s, v = hsv[..., 1], hsv[..., 2]
    x0, x1, y0, y1 = INNER
    ix0, ix1 = int(round(cw * x0)), int(round(cw * x1))
    iy0, iy1 = int(round(ch * y0)), int(round(ch * y1))
    inner_s = s[iy0:iy1, ix0:ix1]
    inner_v = v[iy0:iy1, ix0:ix1]
    teeth = ((inner_s <= TEETH_MAX_SAT) & (inner_v >= TEETH_MIN_VAL)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(teeth, connectivity=4)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.zeros(0, dtype=int)
    return {"teeth_share": round(float(teeth.mean()), 4),
            "blobs": int((areas >= BLOB_MIN_PX).sum())}


def check_mouth(input_rgb: np.ndarray, output_rgb: np.ndarray, input_bbox, scale: float,
                fallback_rgb: np.ndarray | None = None) -> dict:
    """Compare the output mouth with the input mouth and fix it when the teeth changed.

    input_rgb: HxWx3 float RGB in [0, 1], the input photo.
    output_rgb: the restored photo, scale times the input's size.
    input_bbox: [x0, y0, x1, y1] of the mouth in input pixels.
    scale: output pixels per input pixel (2.0 for a 2x frame).
    fallback_rgb: optional upscaled version of the input (for example the faithful
        frame before the faces went in). Its mouth replaces a flagged mouth. When it's
        None, the input's mouth is Lanczos-resized instead.

    Returns the flag, the teeth numbers, whether the mouth was fixed, and result,
    the output with the fix applied (the same array when nothing changed).
    """
    x0, y0, x1, y1 = input_bbox
    in_crop = _crop(input_rgb, input_bbox)
    out_box = [x0 * scale, y0 * scale, x1 * scale, y1 * scale]
    out_crop = _crop(output_rgb, out_box)

    t_in = teeth_stats(in_crop)
    t_out = teeth_stats(out_crop)
    share_tol = max(SHARE_ABS, SHARE_REL * t_in["teeth_share"])
    share_change = abs(t_out["teeth_share"] - t_in["teeth_share"])
    flag = (share_change > share_tol
            or (abs(t_out["blobs"] - t_in["blobs"]) >= BLOB_DIFF and share_change > SHARE_ABS / 2))

    result = output_rgb
    fixed = False
    if flag:
        ox0, oy0, ox1, oy1 = (int(round(v)) for v in out_box)
        ox0, oy0 = max(0, ox0), max(0, oy0)
        ox1, oy1 = min(output_rgb.shape[1], ox1), min(output_rgb.shape[0], oy1)
        bh, bw = oy1 - oy0, ox1 - ox0
        if fallback_rgb is not None:
            src = _crop(fallback_rgb, (ox0, oy0, ox1, oy1))
        else:
            src = cv2.resize(in_crop.astype(np.float32), (bw, bh), interpolation=cv2.INTER_LANCZOS4)
        # Feathered rectangle: full strength in the middle, fading over a fifth of the short side.
        feather = max(2.0, 0.2 * min(bw, bh))
        m = np.zeros((bh, bw), np.float32)
        inset = int(round(feather))
        m[inset:bh - inset, inset:bw - inset] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), feather / 2.0)
        result = output_rgb.copy()
        region = result[oy0:oy1, ox0:ox1]
        region[:] = m[..., None] * np.clip(src, 0, 1) + (1.0 - m[..., None]) * region
        fixed = True

    return {"flag": bool(flag),
            "teeth_share_in": t_in["teeth_share"], "teeth_share_out": t_out["teeth_share"],
            "blobs_in": t_in["blobs"], "blobs_out": t_out["blobs"],
            "fixed": fixed, "result": result}

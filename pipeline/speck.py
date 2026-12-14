"""Speck check (issue 7): small bright or dark spots on the face skin that the input doesn't have.

Neither the identity gate nor the mouth check sees a speck: a pale dot on a cheek barely moves an
AdaFace vector. So this compares local contrast against the input, upscaled to the output size:

1. Luma on a 0-255 scale for both, lightly blurred so single-pixel grain doesn't count.
2. White top-hat (bright spots) and black top-hat (dark spots) with a disk about the size of a
   speck. A top-hat only answers to things smaller than the disk, so edges, shading and the
   difference in tone between a screenshot and our output don't count.
3. The input's own top-hat, grown by a few pixels for registration slack, is taken off. What's
   left is spot contrast the input doesn't have.
4. Spots with at least SPECK_DELTA of new contrast, compact and smaller than the disk, inside the
   skin mask, are reported.

Only face skin is searched (facemask.SKIN_PARTS), kept clear of the eyes, brows, nose and lips,
and only where the input's colour is skin (skin_colour). Eye corners, lash ends, nostrils and lip
corners are real small dark spots that the upscaled input shows softer, and a microphone in front
of the mouth can parse as skin; the first run flagged all of those. The README says so.
"""

import cv2
import numpy as np

SPECK_RADIUS_SHARE = 0.012    # starting value. Top-hat disk radius as a share of the face width (8 px on a 640 px face)
SPECK_DELTA = 9.0             # starting value. New spot contrast (0-255 luma) that counts as a speck
SPECK_MIN_AREA = 3            # pixels; smaller is grain
PRE_BLUR_SHARE = 0.25         # pre-blur sigma as a share of the disk radius
REF_SLACK_PX = 3              # the input's spot map grows this much before it's taken off
NCC_EDGE = 512


def luma255(rgb: np.ndarray) -> np.ndarray:
    return (np.asarray(rgb, np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)) * 255.0


def registration_ncc(out_rgb: np.ndarray, ref_rgb: np.ndarray) -> float:
    """NCC of the two lumas at a small size: about 0.95 and up when the input lines up with the output."""
    h, w = out_rgb.shape[:2]
    s = NCC_EDGE / max(h, w)
    size = (max(8, round(w * s)), max(8, round(h * s)))
    a = cv2.resize(luma255(out_rgb), size, interpolation=cv2.INTER_AREA).ravel()
    b = cv2.resize(luma255(ref_rgb), size, interpolation=cv2.INTER_AREA).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def skin_colour(rgb: np.ndarray, region: np.ndarray) -> np.ndarray:
    """region narrowed to pixels whose input colour is in the YCbCr skin range (grade.py's), grown a
    little. ParseNet calls a microphone in front of the mouth skin; its colour says otherwise."""
    from .grade import SKIN_CB, SKIN_CR
    ys, xs = np.nonzero(region)
    out = np.zeros_like(region, dtype=bool)
    if len(ys) == 0:
        return out
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb8 = (np.clip(rgb[y0:y1, x0:x1], 0, 1) * 255 + 0.5).astype(np.uint8)
    ycc = cv2.cvtColor(rgb8, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    ok = ((cb >= SKIN_CB[0]) & (cb <= SKIN_CB[1]) & (cr >= SKIN_CR[0]) & (cr <= SKIN_CR[1])).astype(np.uint8)
    ok = cv2.morphologyEx(ok, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    out[y0:y1, x0:x1] = region[y0:y1, x0:x1] & ok.astype(bool)
    return out


def spot_maps(gray: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    g = cv2.GaussianBlur(gray, (0, 0), max(0.5, PRE_BLUR_SHARE * radius))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.morphologyEx(g, cv2.MORPH_TOPHAT, disk), cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, disk)


def find_specks(out_rgb: np.ndarray, ref_rgb: np.ndarray, region: np.ndarray, face_width_px: float,
                delta: float = SPECK_DELTA) -> dict:
    """out_rgb, ref_rgb: HxWx3 float in [0, 1], same size. region: HxW bool (face skin).

    Returns {"count", "specks": [{"x", "y", "kind", "contrast", "input_contrast", "area_px"}],
    "radius_px", "delta", "mask": HxW bool of the flagged pixels}. Works on the bounding box of
    region only, so it's quick on big frames.
    """
    if out_rgb.shape != ref_rgb.shape:
        raise ValueError(f"output {out_rgb.shape} and input {ref_rgb.shape} differ in size")
    H, W = region.shape
    radius = max(2, int(round(SPECK_RADIUS_SHARE * face_width_px)))
    res = {"count": 0, "specks": [], "radius_px": radius, "delta": delta, "mask": np.zeros((H, W), bool)}
    ys, xs = np.nonzero(region)
    if len(ys) == 0:
        return res
    pad = 3 * radius + REF_SLACK_PX
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    reg = region[y0:y1, x0:x1]
    wo, bo = spot_maps(luma255(out_rgb[y0:y1, x0:x1]), radius)
    wr, br = spot_maps(luma255(ref_rgb[y0:y1, x0:x1]), radius)
    slack = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * REF_SLACK_PX + 1,) * 2)
    wr, br = cv2.dilate(wr, slack), cv2.dilate(br, slack)
    max_area = np.pi * (1.5 * radius) ** 2
    core = cv2.erode(reg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)).astype(bool)
    for kind, o, r in (("bright", wo, wr), ("dark", bo, br)):
        new = np.where(reg, o - r, 0.0)
        low = (new >= 0.5 * delta).astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(low, connectivity=8)
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            comp = lab[y:y + h, x:x + w] == i
            peak = float(new[y:y + h, x:x + w][comp].max())
            if peak < delta or area < SPECK_MIN_AREA or area > max_area:
                continue
            if max(w, h) > 3 * min(w, h) + 2:
                continue  # long and thin: a stray hair or a crease, not a speck
            iy, ix = np.unravel_index(np.argmax(np.where(comp, new[y:y + h, x:x + w], -1e9)), comp.shape)
            if not core[y + iy, x + ix]:
                continue  # at the edge of the skin: a lash tail, a hair strand or a nail coming in, not a speck
            res["specks"].append({"x": int(x0 + x + ix), "y": int(y0 + y + iy), "kind": kind,
                                  "contrast": round(float(o[y + iy, x + ix]), 1),
                                  "input_contrast": round(float(r[y + iy, x + ix]), 1),
                                  "area_px": area})
            res["mask"][y0 + y:y0 + y + h, x0 + x:x0 + x + w] |= comp
    res["specks"].sort(key=lambda s: -(s["contrast"] - s["input_contrast"]))
    res["count"] = len(res["specks"])
    return res


def summary(res: dict, limit: int = 5) -> str:
    if res["count"] == 0:
        return "no new specks"
    top = ", ".join(f"{s['kind']} at ({s['x']}, {s['y']}) +{s['contrast'] - s['input_contrast']:.0f}"
                    for s in res["specks"][:limit])
    return f"{res['count']} new speck(s): {top}"

"""The OLED grade: true blacks, rich but controlled colour, glowing highlights.

oled_grade(rgb16, face_boxes, strength) takes a 16-bit RGB frame, the face
boxes in the frame's pixels, and returns a 16-bit RGB frame. It's built from
masks and curves on luma, with no global saturation slider:

1. Black floor. The 1st percentile of luma lands near true black. The lift
   fades out by a fixed luma, so mid-dark detail keeps its place.
2. Local contrast on the mid frequencies (fur, castle detail, hair). It's
   lower on faces, and it fades out near strong edges (issue 7: on a jaw
   against a dark background it lifted the skin side of the edge into a
   bright rim). The edge measure is coarse, the step height at the blur's
   own scale, so fine texture like hair and fur keeps its full boost.
3. Highlights. Small bright spots (LED dots, sparkles, mic chrome) get a lift
   before the shoulder, with the same fade at big edges, so the bright side
   of a large edge doesn't count as a spot. The shoulder rolls every
   highlight off smoothly below full white, so white fur never clips to a
   flat white.
4. The new luma is applied as one ratio to all three channels, so hue stays
   put. A per-channel shoulder then keeps any channel that went over the top.
5. Vibrance on the low-saturation pixels only. Skin (YCbCr range inside the
   face boxes, feathered) gets none.

Everything runs in float32 and nothing is random, so the same input gives the
same output. strength=0 returns the input unchanged. strength=1 is the full
grade, and values between blend the two.

That list is v1. v2 (the default since 2026-12-02) reads the black floor off
each pixel's brightest channel with a capped gamma toe, fades local contrast
out in the darks, and keeps every channel inside the gamut by scaling whole
pixels; _oled_grade_v2 says why. version="v1" makes the old files again.
"""

import cv2
import numpy as np

BLACK_TARGET = 0.004       # where the 1st percentile of luma lands. True black on OLED is 0
BLACK_TAPER_MAX = 0.25     # the black lift fades out by the 10th percentile of luma, but never above this luma
BLACK_MAX_LIFT = 0.20      # never push the black floor by more than this (a hazy stage can start near 0.13)
LOCAL_CONTRAST = 0.22      # mid-frequency boost on luma
FACE_CONTRAST_KEEP = 0.4   # share of the local contrast kept on faces
SPOT_LIFT = 0.06           # added to small bright spots before the shoulder
SPOT_CONTRAST = 6.0        # how sharply a pixel must stand above its surroundings to count as a spot
SHOULDER_KNEE = 0.86       # luma above this rolls off
SHOULDER_CEIL = 0.99       # luma asymptote, so nothing reaches full white
CHANNEL_KNEE = 0.92        # per-channel shoulder after the ratio step
CHANNEL_CEIL = 0.995
VIBRANCE = 0.30            # boost for low-saturation pixels, scaled by (1 - saturation)
VIBRANCE_MAX_GAIN = 1.3
SKIN_CB = (77.0, 127.0)    # YCbCr skin range (8-bit scale)
SKIN_CR = (133.0, 173.0)
FACE_BOX_GROW = 1.15       # face boxes grow this much before the feathered ellipse
EDGE_STEP = 0.12           # starting value. A coarse luma step this tall cuts the local contrast and spot lift to 50% there
SQRT_2PI = float(np.sqrt(2.0 * np.pi))
LUMA_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

GRADE_VERSIONS = ("v1", "v2")
GRADE_VERSION = "v2"       # oled_grade's default. "v1" gives the files made up to 2026-12-01 again
# v2 only (2026-12-02, Charles: blotchy near-black shadows in Alpha's red velvet). See _oled_grade_v2.
V2_GAMMA_MAX = 2.0         # the toe's steepest gamma: a dark area's grain grows at most this much against its brightness
V2_TOE_SPAN = 2.5          # the toe reaches at least this many times the black point up
V2_TOE_END_MAX = 0.5       # and never above this max-channel brightness (skin and lit fabric sit higher)
V2_LC_DARK = (0.04, 0.22)  # local contrast fades in over this max-channel brightness, off in the darks
V2_LC_MAX_CHANGE = 0.25    # local contrast moves a pixel's luma by at most this share of it
V2_VIBRANCE_ROOM = 0.9     # vibrance uses at most this share of the pixel's room before a channel leaves the gamut


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ LUMA_W


def _face_mask(shape, face_boxes) -> np.ndarray:
    """Feathered ellipses around the face boxes, 0 to 1."""
    h, w = shape
    out = np.zeros((h, w), np.float32)
    for x0, y0, x1, y1 in face_boxes:
        bw, bh = x1 - x0, y1 - y0
        if bw < 2 or bh < 2:
            continue
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        ax, ay = bw * FACE_BOX_GROW / 2.0, bh * FACE_BOX_GROW / 2.0
        ell = np.zeros((h, w), np.uint8)
        cv2.ellipse(ell, (int(round(cx)), int(round(cy))), (max(1, int(round(ax))), max(1, int(round(ay)))),
                    0, 0, 360, 1, -1)
        out = np.maximum(out, ell.astype(np.float32))
    if out.any():
        sigma = 0.1 * max(1.0, min(h, w) * 0.1)
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    return np.clip(out, 0, 1)


def _skin_mask(rgb8: np.ndarray, face_w: np.ndarray) -> np.ndarray:
    ycc = cv2.cvtColor(rgb8, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycc[..., 1].astype(np.float32), ycc[..., 2].astype(np.float32)
    skin = ((cb >= SKIN_CB[0]) & (cb <= SKIN_CB[1]) & (cr >= SKIN_CR[0]) & (cr <= SKIN_CR[1])).astype(np.float32)
    skin = cv2.GaussianBlur(skin, (0, 0), 1.0)
    return np.clip(skin * face_w, 0, 1)


def _shoulder(x: np.ndarray, knee: float, ceil: float) -> np.ndarray:
    """Identity below knee, then a tanh roll-off that meets the identity smoothly and stays under ceil."""
    span = ceil - knee
    over = np.maximum(x - knee, 0.0)
    rolled = knee + span * np.tanh(over / span)
    return np.where(x <= knee, x, rolled).astype(np.float32)


def edge_keep(blurred: np.ndarray, sigma: float) -> np.ndarray:
    """1 on texture and flat areas, falling towards 0 near big edges.

    blurred is luma after a Gaussian of this sigma. A step of height h shows a gradient peak of
    h / (sqrt(2 pi) sigma) after that blur, so gradient * sqrt(2 pi) * sigma reads the step height
    back. Fine texture (hair, fur, pores) averages out in the blur and reads low.
    """
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    step = np.hypot(gx, gy) * SQRT_2PI * sigma
    return (1.0 / (1.0 + (step / EDGE_STEP) ** 2)).astype(np.float32)


def _black_lift(luma: np.ndarray) -> tuple[np.ndarray, dict]:
    """Lower the 1st percentile to BLACK_TARGET, fading the lift out by the taper luma."""
    sub = luma[::2, ::2]
    p1 = float(np.percentile(sub, 1.0))
    p10 = float(np.percentile(sub, 10.0))
    bp = float(np.clip(p1 - BLACK_TARGET, 0.0, BLACK_MAX_LIFT))
    # The lift fades out by the 10th percentile, so that percentile stays where it was.
    taper = min(max(p10, p1 + 0.02), BLACK_TAPER_MAX)
    t = np.clip((luma - p1) / (taper - p1), 0.0, 1.0)
    taper_w = np.where(luma <= p1, 1.0, 1.0 - t).astype(np.float32)
    out = np.maximum(luma - bp * taper_w, 0.0)
    return out.astype(np.float32), {"p1_before": round(p1, 5), "black_lift": round(bp, 5), "taper_luma": round(taper, 4)}


def oled_grade(rgb16: np.ndarray, face_boxes, strength: float = 1.0,
               local_contrast: float = LOCAL_CONTRAST, version: str = GRADE_VERSION) -> np.ndarray:
    """rgb16: HxWx3 uint16 RGB. face_boxes: list of (x0, y0, x1, y1) in the frame's pixels.

    Returns HxWx3 uint16 RGB. Deterministic. strength=0 returns the input unchanged.
    local_contrast is step 2's boost, which works as an unsharp mask on the mid frequencies. 0 turns it off,
    for a processed photo that already has sharpening rims (docs/processed-photos.md: no extra sharpening).
    version picks the grade: "v2" (the default) or "v1", the grade every OLED file up to 2026-12-01 was made
    with, kept so those files can be made again bit for bit.
    """
    if rgb16.dtype != np.uint16 or rgb16.ndim != 3 or rgb16.shape[2] != 3:
        raise ValueError("oled_grade wants an HxWx3 uint16 RGB array")
    if version not in GRADE_VERSIONS:
        raise ValueError(f"version must be one of {GRADE_VERSIONS}, got {version!r}")
    strength = float(strength)
    if strength <= 0.0:
        return rgb16.copy()
    if version == "v2":
        return _oled_grade_v2(rgb16, face_boxes, strength, local_contrast)
    return _oled_grade_v1(rgb16, face_boxes, strength, local_contrast)


def _oled_grade_v1(rgb16: np.ndarray, face_boxes, strength: float, local_contrast: float) -> np.ndarray:
    """The grade as it was up to 2026-12-01, unchanged. It reads the black point off luma, so a deep red
    (low luma, bright red channel) counts as near black, and its toe can be very steep (see v2)."""
    h, w = rgb16.shape[:2]
    rgb = rgb16.astype(np.float32) / 65535.0
    luma = _luma(rgb)
    face_w = _face_mask((h, w), face_boxes or [])
    mid_sigma = max(4.0, 0.004 * max(h, w))
    spot_sigma = max(8.0, 0.01 * max(h, w))

    y1, black = _black_lift(luma)
    # Local contrast on the mid frequencies, lower on faces and faded out at big edges.
    base = cv2.GaussianBlur(y1, (0, 0), mid_sigma)
    keep = (1.0 - (1.0 - FACE_CONTRAST_KEEP) * face_w) * edge_keep(base, mid_sigma)
    y2 = np.maximum(y1 + local_contrast * keep * (y1 - base), 0.0)
    # Small bright spots get a lift before the shoulder; the bright side of a big edge isn't a spot.
    big = cv2.GaussianBlur(y2, (0, 0), spot_sigma)
    standing = np.clip((y2 - big) * SPOT_CONTRAST, 0.0, 1.0) * edge_keep(big, spot_sigma)
    bright = np.clip((y2 - 0.7) / 0.25, 0.0, 1.0)
    spot = standing * bright * bright * (3.0 - 2.0 * bright)  # smoothstep
    y3 = y2 + SPOT_LIFT * spot
    y4 = _shoulder(y3, SHOULDER_KNEE, SHOULDER_CEIL)

    # One ratio for all channels keeps the hue. The 1e-4 floor keeps near-black pixels stable.
    ratio = np.clip((y4 + 1e-4) / (luma + 1e-4), 0.0, 8.0)
    graded = rgb * ratio[..., None]
    graded = _shoulder(graded, CHANNEL_KNEE, CHANNEL_CEIL)

    # Vibrance on low-saturation pixels only, and not on skin.
    lg = _luma(graded)
    mx, mn = graded.max(axis=2), graded.min(axis=2)
    sat = np.clip((mx - mn) / np.maximum(mx, 1e-6), 0.0, 1.0)
    skin = _skin_mask(np.clip(rgb16 // 257, 0, 255).astype(np.uint8), face_w)
    gain = np.minimum(1.0 + VIBRANCE * (1.0 - sat) * (1.0 - skin), VIBRANCE_MAX_GAIN)
    graded = lg[..., None] + (graded - lg[..., None]) * gain[..., None]
    graded = np.clip(graded, 0.0, CHANNEL_CEIL)

    out = (1.0 - strength) * rgb + strength * graded
    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(np.round(out * 65535.0), 0, 65535).astype(np.uint16)


def black_curve_v2(v: np.ndarray, p1: float, gamma: float, toe_end: float) -> np.ndarray:
    """v2's black floor on max-channel brightness v (0 to 1): a gamma toe, built in log brightness.

    Above toe_end nothing changes. From toe_end down to p1 the local gamma ramps smoothly from 1 to gamma
    (a smoothstep in log brightness), and below p1 it stays at gamma, so the darkest pixels go down as a
    power curve towards 0. d log(out) / d log(v) never passes gamma, which bounds how much a dark area's
    grain grows relative to its brightness, the thing that reads as blotches. Monotonic, f(0) = 0, and
    nothing clips.
    """
    v = np.asarray(v, dtype=np.float32)
    if gamma <= 1.0 or p1 <= 0.0 or toe_end <= p1:
        return v.copy()
    span = float(np.log(toe_end / p1))
    u = np.log(np.maximum(v, 1e-12)).astype(np.float64)
    t = np.clip((np.log(toe_end) - u) / span, 0.0, 1.0)    # 0 at toe_end, 1 at p1
    # The integral of the smoothstep ramp, so the darkening in log terms is (gamma - 1) * area.
    area = np.where(t < 1.0, span * (t ** 3 - 0.5 * t ** 4), 0.5 * span + (np.log(p1) - u))
    out = np.exp(u - (gamma - 1.0) * area)
    return np.where(v > 0.0, out, 0.0).astype(np.float32)


def black_floor_v2(v: np.ndarray) -> dict:
    """v2's black point: the toe runs from the 1st percentile of max-channel brightness up to toe_end, and
    its gamma is what would take p1 to BLACK_TARGET, capped at V2_GAMMA_MAX."""
    sub = v[::2, ::2]
    p1 = float(np.percentile(sub, 1.0))
    p10 = float(np.percentile(sub, 10.0))
    toe_end = min(max(p10, V2_TOE_SPAN * p1), V2_TOE_END_MAX)
    gamma = 1.0
    if BLACK_TARGET < p1 < toe_end:
        span = float(np.log(toe_end / p1))
        gamma = float(min(1.0 + np.log(p1 / BLACK_TARGET) / (0.5 * span), V2_GAMMA_MAX))
    p1_after = p1 * float(np.exp(-(gamma - 1.0) * 0.5 * np.log(toe_end / p1))) if gamma > 1.0 else p1
    return {"p1": p1, "p10": p10, "toe_end": toe_end, "gamma": gamma, "p1_after": p1_after}


def _oled_grade_v2(rgb16: np.ndarray, face_boxes, strength: float, local_contrast: float) -> np.ndarray:
    """The v1 steps with four changes, all for dark and saturated pixels (2026-12-02).

    v1 read the black point off luma. Alpha's red velvet has a bright red channel but low luma (0.15 to
    0.21), so on a hazy stage with no real black the velvet itself was the 1st percentile. v1 pulled it
    down to 0.004 with a toe 0.04 wide: slope 4.7. In the fold the red channel fell from 0.46 to 0.22 and its
    grain grew 13 to 39 times against its brightness, which shows as near-black blotches. v2:

    1. Black floor on max-channel brightness, so a saturated colour isn't read as dark. It's a gamma toe
       capped at V2_GAMMA_MAX (black_curve_v2), so a frame with no real black gets deeper darks without
       its grain blowing up, and it scales the whole pixel, so hue and saturation stay put and no channel
       is pushed to 0.
    2. Local contrast fades out in the darks (V2_LC_DARK) and moves luma by at most V2_LC_MAX_CHANGE of
       itself, so it can't turn dark low-texture areas into blotches.
    3. The shoulder for channels over the top scales the whole pixel on its brightest channel, where v1
       rolled each channel off on its own and flattened a deep red's top.
    4. Vibrance stops before any channel leaves the gamut, where v1 clipped at 0.
    Steps 3 to 5 of the module docstring (spots, the luma shoulder, skin) are as in v1.
    """
    h, w = rgb16.shape[:2]
    rgb = rgb16.astype(np.float32) / 65535.0
    face_w = _face_mask((h, w), face_boxes or [])
    mid_sigma = max(4.0, 0.004 * max(h, w))
    spot_sigma = max(8.0, 0.01 * max(h, w))

    v = rgb.max(axis=2)
    fl = black_floor_v2(v)
    v1 = black_curve_v2(v, fl["p1"], fl["gamma"], fl["toe_end"])
    rgb1 = rgb * (v1 / np.maximum(v, 1e-6))[..., None]
    luma = _luma(rgb1)

    base = cv2.GaussianBlur(luma, (0, 0), mid_sigma)
    d = np.clip((v1 - V2_LC_DARK[0]) / (V2_LC_DARK[1] - V2_LC_DARK[0]), 0.0, 1.0)
    dark_fade = d * d * (3.0 - 2.0 * d)
    keep = (1.0 - (1.0 - FACE_CONTRAST_KEEP) * face_w) * edge_keep(base, mid_sigma) * dark_fade
    change = np.clip(local_contrast * keep * (luma - base), -V2_LC_MAX_CHANGE * luma, V2_LC_MAX_CHANGE * luma)
    y2 = luma + change
    big = cv2.GaussianBlur(y2, (0, 0), spot_sigma)
    standing = np.clip((y2 - big) * SPOT_CONTRAST, 0.0, 1.0) * edge_keep(big, spot_sigma)
    bright = np.clip((y2 - 0.7) / 0.25, 0.0, 1.0)
    spot = standing * bright * bright * (3.0 - 2.0 * bright)
    y4 = _shoulder(y2 + SPOT_LIFT * spot, SHOULDER_KNEE, SHOULDER_CEIL)

    ratio = np.clip((y4 + 1e-4) / (luma + 1e-4), 0.0, 8.0)
    graded = rgb1 * ratio[..., None]
    m = graded.max(axis=2)
    graded = graded * (_shoulder(m, CHANNEL_KNEE, CHANNEL_CEIL) / np.maximum(m, 1e-6))[..., None]

    lg = _luma(graded)
    mx, mn = graded.max(axis=2), graded.min(axis=2)
    sat = np.clip((mx - mn) / np.maximum(mx, 1e-6), 0.0, 1.0)
    skin = _skin_mask(np.clip(rgb16 // 257, 0, 255).astype(np.uint8), face_w)
    gain = np.minimum(1.0 + VIBRANCE * (1.0 - sat) * (1.0 - skin), VIBRANCE_MAX_GAIN)
    dev = graded - lg[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        room = np.where(dev < -1e-6, lg[..., None] / -dev, np.where(dev > 1e-6, (CHANNEL_CEIL - lg[..., None]) / dev, np.inf))
    room = np.maximum(room.min(axis=2), 1.0)
    gain = np.minimum(gain, 1.0 + V2_VIBRANCE_ROOM * (room - 1.0))
    graded = lg[..., None] + dev * gain[..., None]

    out = (1.0 - strength) * rgb + strength * graded
    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(np.round(out * 65535.0), 0, 65535).astype(np.uint16)


def grade_report(rgb16: np.ndarray, graded16: np.ndarray, face_boxes) -> dict:
    """The guardrail numbers for one frame: clipping, black floor, mid-dark and face hue."""
    a = _luma(rgb16.astype(np.float32) / 65535.0)
    b = _luma(graded16.astype(np.float32) / 65535.0)
    clipped = float(np.mean(graded16.max(axis=2) >= 65535))
    near_white = float(np.mean(graded16.max(axis=2) >= 0.98 * 65535))
    face_w = _face_mask(a.shape, face_boxes or [])
    skin = _skin_mask(np.clip(rgb16 // 257, 0, 255).astype(np.uint8), face_w) > 0.5
    hue = {"skin_pixels": int(skin.sum()), "skin_hue_shift_deg": None}
    if skin.sum() > 64:
        ha = cv2.cvtColor(np.clip(rgb16.astype(np.float32) / 65535.0, 0, 1), cv2.COLOR_RGB2HSV)[skin, 0]
        hb = cv2.cvtColor(np.clip(graded16.astype(np.float32) / 65535.0, 0, 1), cv2.COLOR_RGB2HSV)[skin, 0]
        d = (hb - ha + 180.0) % 360.0 - 180.0  # OpenCV float HSV hue is in degrees
        hue["skin_hue_shift_deg"] = round(float(np.degrees(np.arctan2(np.sin(np.radians(d)).mean(),
                                                                     np.cos(np.radians(d)).mean()))), 3)
    return {"clipped_white_share": round(clipped, 6), "near_white_share_0_98": round(near_white, 6),
            "p1_luma_before": round(float(np.percentile(a, 1)), 5),
            "p1_luma_after": round(float(np.percentile(b, 1)), 5),
            "p10_luma_before": round(float(np.percentile(a, 10)), 5),
            "p10_luma_after": round(float(np.percentile(b, 10)), 5),
            "nan_count": int(np.isnan(graded16.astype(np.float32)).sum()), **hue}

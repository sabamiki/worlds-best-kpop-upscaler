"""Effective resolution: how much real detail a photo holds at its stored size.

Issue 8's second comment: bits per pixel and JPEG quality don't prove a photo
was blown up, because a sharp photo with smooth skin and a plain background
also compresses small. So this measures the detail directly.

The test, on the luma channel:
- Take the most detailed 256 px tiles (hair, eyes, fabric), so a soft
  background doesn't decide the answer.
- For each factor s, shrink the tile by s and bring it back with Lanczos. The
  difference is the detail finer than 1/s of the stored grid.
- Divide that by the same difference at s = 8. The result, loss(s), is the
  share of the tile's fine detail that lives above scale s.

A natural photo keeps roughly equal detail per octave, so loss(2) comes out
around a third. A photo blown up by 2 has almost nothing in its top octave,
so loss(2) falls close to zero (only JPEG noise is left there). The cutoffs
below come from a calibration on photos from the index against the same photos
blown up (tools/build_train_lists.py --calibrate), not from theory.
"""

import cv2
import numpy as np

TILE = 256
FACTORS = (2.0, 3.0, 4.0)
REF_FACTOR = 8.0
TOP_TILE_SHARE = 0.125      # use the most detailed eighth of the tiles
MIN_TILES = 4

# loss(s) under this means the photo holds no real detail at that factor, so it
# was blown up by at least s. Calibrated 2026-12-01 (build_train_lists.py --calibrate) on 30 photos from the
# index (names like 20260306_174859 and rn_image_picker) against the same files
# shrunk by k, saved at JPEG q60, and blown back up with Lanczos:
#   loss(2): photos as stored, 5th percentile 0.053; blown up 2x, 95th percentile 0.043
#   loss(3): blown up 2x, 5th percentile 0.106; blown up 3x, 95th percentile 0.089
#   loss(4): blown up 3x, 5th percentile 0.130; blown up 4x, 95th percentile 0.085
# Each cutoff sits between the two groups. A 1.5x blow-up overlaps the
# photos as stored, so it isn't called. Many of the "as stored" photos are vault saves, so
# they aren't proof of native detail; the cutoffs sit just above the blown-up groups. Details in
# docs/issue-10-prep.md.
BLOWN_UP_CUTOFF = {2.0: 0.048, 3.0: 0.098, 4.0: 0.105}


def _round_trip(g: np.ndarray, s: float) -> np.ndarray:
    h, w = g.shape
    small = cv2.resize(g, (max(1, round(w / s)), max(1, round(h / s))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LANCZOS4)


def luma(rgb_u8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb_u8), cv2.COLOR_RGB2GRAY).astype(np.float32)


def detail_tiles(g: np.ndarray) -> list[tuple[int, int]]:
    """Top-left corners of the most detailed tiles, by their energy finer than 1/8 scale."""
    h, w = g.shape
    if h < TILE or w < TILE:
        return [(0, 0)]
    fine = (g - _round_trip(g, REF_FACTOR)) ** 2
    scored = []
    for y in range(0, h - TILE + 1, TILE):
        for x in range(0, w - TILE + 1, TILE):
            scored.append((float(fine[y:y + TILE, x:x + TILE].mean()), y, x))
    scored.sort(reverse=True)
    keep = max(MIN_TILES, int(len(scored) * TOP_TILE_SHARE))
    return [(y, x) for _, y, x in scored[:keep]]


def loss_curve(g: np.ndarray) -> dict[float, float]:
    """loss(s) for each factor in FACTORS, pooled over the detail tiles."""
    tiles = detail_tiles(g)
    out = {}
    for s in FACTORS:
        num = den = 0.0
        for y, x in tiles:
            t = g[y:y + TILE, x:x + TILE]
            num += float(((t - _round_trip(t, s)) ** 2).mean())
            den += float(((t - _round_trip(t, REF_FACTOR)) ** 2).mean())
        out[s] = round(num / den, 4) if den > 1e-6 else 0.0
    return out


def blown_up_factor(curve: dict[float, float]) -> float:
    """The largest factor whose loss sits under its cutoff (1.0 if none does)."""
    best = 1.0
    for s in FACTORS:
        if curve[s] < BLOWN_UP_CUTOFF[s]:
            best = s
    return best


def measure(rgb_u8: np.ndarray) -> dict:
    g = luma(rgb_u8)
    curve = loss_curve(g)
    return {"loss": curve, "blown_up": blown_up_factor(curve)}

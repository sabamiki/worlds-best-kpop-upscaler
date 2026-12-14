"""Stage 0: measure one photo and pick its route (research.md section 1, stage 0).

measure() takes the numbers; route() is a pure function of them, so a change to the
routing rule can be tried again on a saved CSV without reading the photos
(tools/run_measure.py --reroute).

Routing (issue 8, both comments, 2026-12-01):
- A: the stored file is small (phone or social size).
- C: real detail is well below the stored size. loss(2) is the share of a detailed tile's
  fine detail that a 2x round trip (shrink, Lanczos back) loses: about 0.2 to 0.45 on a
  native photo, near 0 on one blown up by 2. Routing takes the median over the most
  detailed tiles (loss2_median), not pipeline/effres.py's energy-pooled number, because a
  crisp watermark or caption laid on after the blow-up dominates the pooled number (a
  stage photo read 0.18 pooled, 0.062 median, and every tile but the watermark round-trips
  unchanged at 100%). That decides C, not file size: a sharp photo with smooth skin and a
  plain background also compresses small, so bits per pixel and JPEG quality only break a
  tie when loss(2) sits right at the cutoff, and are a flag otherwise.
- B: visible grain, measured on a 2x downscaled copy (continuous values, see noise_route()).
- D: the rest.
- Smeared face (docs/processed-photos.md): a B or D photo whose main face has no fine texture in its
  calm skin or in the hair beside it goes to C anyway. Heavy noise reduction then sharpening leaves
  crisp edges that loss(2) reads as detail, over skin and hair that hold none. When the halo check
  (sharpening rims along strong edges) fires too, the photo also gets the "processed" flag, in any class.
The TV-range levels fix applies only to video-like photos (docs/tonight.md section 6).
"""

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import effres, processed

# -- routing thresholds -------------------------------------------------------
SMALL_MAX_MP = 1.2            # starting value, tune on real photos. At or under: class A (phone / social)
# loss2_median under this: blown up by 2 or more, class C. Calibrated 2026-12-01 on 12 native photos
# from the inbox (bpp over 2, loss(2) over 0.2), each shrunk and blown back up with Lanczos, then saved:
#   as stored 0.205 to 0.452; blown up 1.5x 0.067 to 0.164 (all but one over 0.099);
#   blown up 2x then q60 0.024 to 0.0665; blown up 2x then q90 0.020 to 0.052.
# Saving at q60 AFTER the blow-up (the vault's order) puts fake fine detail back, so effres's own
# cutoff (0.048, calibrated with the save before the blow-up) misses some 2x blow-ups. 1.5x isn't
# "well below the stored size" (issue 8 comment 2), so the cutoff sits just over the 2x group.
ROUTE_LOSS2_CUTOFF = 0.07
# Around the cutoff, loss(2) alone can't tell, so bits per pixel and JPEG quality break the tie:
# loss2_median between CUTOFF / BAND and CUTOFF * BAND (0.061 to 0.081) counts as close.
ROUTE_LOSS2_BAND = 1.15
LOW_BPP = 0.8                 # issue 8 comment 1: under this at LOW_BPP_MIN_MP or more ...
LOW_BPP_MIN_MP = 4.0
LOW_JPEG_QUALITY = 70         # ... and JPEG quality at or under this: a squashed file (both needed for the tiebreak)
HIGH_BPP = 1.5                # at or over this with JPEG quality at or over HIGH_JPEG_QUALITY: a well-kept file
HIGH_JPEG_QUALITY = 90
# noise_route() at or over this: visible grain, class B. Set 2026-12-01 from 2x crops of the calmest
# mid-tone patch: 0.4 and 0.8 read clean, 1.2 shows a faint fine grain, 1.6 and up show it plainly.
NOISE_VISIBLE_SIGMA = 1.5
# -- smeared face and the processed flag (pipeline/processed.py, docs/processed-photos.md) --------
# Calibrated 2026-12-01 on the 725 photos with a face among every inbox photo, the X and web originals and the
# Gamma folder (results\\processed-check\\all\\measure.csv on Drive), checked by eye on the phone sheets.
FACE_MIN_PX = 120             # narrower faces aren't judged: the skin box and hair strips get too small to read
                              # (the one 85 px face read 0.05 on everything)
TEXTURE_SMEARED_SKIN = 0.06   # skin under this ... About the 5th percentile of all 725 faces (0.062). The smeared ones
                              # seen at 100%: the Gamma fansite photo 0.043, HLWQJsPa8AASBWe 0.051, HWmv6ndaIAACZMB 0.058.
                              # Clean faces mostly read 0.15 to 0.35, but smooth studio makeup can read low on its own
                              # (HXucjLEbEAAwwWY 0.050), so the hair has to agree:
TEXTURE_SMEARED_HAIR = 0.115  # ... and hair beside the face under this. About the 25th percentile (0.113). The smeared
                              # ones read 0.075, 0.110 and 0.059; the studio shot with clean strands reads 0.19.
HALO_FIRES = 0.06             # halo at or over this on a smeared photo: the processed flag. Two clean web originals
                              # read 0.002 and 0.027 and stayed under 0.05 re-saved at JPEG q40 (ringing); an unsharp
                              # mask on them read 0.03 to 0.16 by strength; the Gamma fansite photo 0.067. One clean
                              # photo reads 0.079 and the 90th percentile over all faces is 0.066, so on its own it
                              # would flag too much; it only counts together with a smeared face.
# eDifFIQA face quality is recorded (face_quality) but doesn't gate the rule: it scores whether a face is
# recognisable, and the waxy Gamma face scored 0.656, above the median of all faces (0.641).
SHARP_EDGE = 1024             # sharpness_fixed is measured on a copy with this long edge
SOFT_SHARPNESS = 60.0         # flag only: sharpness_fixed under this reads soft at SHARP_EDGE px

# Video-like: the TV-range levels fix needs one of these (docs/tonight.md section 6).
VIDEO_ASPECT = 16 / 9
VIDEO_ASPECT_TOL = 0.01
VIDEO_NAME = re.compile(r"(vlcsnap|screen ?shot|screencap|screen_?recording|frame ?grab|framegrab|"
                        r"(^|[^a-z0-9])(4k|2160p|1080p|720p)([^a-z0-9]|$)|캡처|캡쳐|스크린샷)", re.IGNORECASE)

# -- cleanup thresholds (starting values, tune on real photos) -----------------
HEAVY_JPEG_QUALITY = 50       # starting value, tune on real photos. Estimated quality under this: FBCNN
LIGHT_JPEG_QUALITY = 75       # starting value, tune on real photos. 50 to 75: 1xDeJPG, 75 to 90: 1xDeJPG_60
CLEAN_JPEG_QUALITY = 90       # starting value, tune on real photos. At or over: no JPEG cleanup
HEAVY_BLOCKINESS = 1.5        # starting value, tune on real photos. 8x8 grid edges this much stronger than the rest: FBCNN, even for a PNG
NOISE_RESTORE_SIGMA = 3.0     # starting value, tune on real photos. Noise sigma that turns on GaterV3 restore

# -- TV-range signature (docs/tonight.md section 6) ----------------------------
TV_LOW_PCT, TV_HIGH_PCT = 0.1, 99.9   # luma percentiles taken as the black and white points
TV_BLACK_MIN = 12.0           # from tonight.md section 6. Black point at or over this ...
TV_WHITE_MAX = 242.0          # ... and white point at or under this: 16-235 video saved as full range.
                              # tonight.md says about 240; the Gamma Christmas frame (a known one) reaches 241.

# -- double JPEG (non-aligned 8x8 grid, research.md stage 0) -------------------
GRID_MIN = 1.10               # starting value, tune on real photos. Off-grid edge ratio at or over this counts as an old grid
GRID_MARGIN = 0.05            # starting value, tune on real photos. The old grid must beat the other off phases by this much

# Flat areas for the noise estimate: the calmest share of the frame after a light blur,
# leaving out pixels this close to black or white (0-255 scale).
FLAT_SHARE = 0.3
CLIP_MARGIN = 16.0

ROUTES = {
    "A": "phone / social: cleanup, then faithful 4x, then generative only if still mush",
    "B": "high-res, grainy: 1x restore at native size, little or no upscale",
    "C": "high-res, soft: downscale to about 0.35 MP, then generative SR back up",
    "D": "clean high-res: faithful enlarge only if a bigger size is wanted",
}

# IJG standard tables (JPEG spec Annex K), natural order.
_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)
_STD_CHROMA = np.array([
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32, dtype=np.float64)


@dataclass
class Measurements:
    width: int
    height: int
    megapixels: float
    file_format: str | None
    jpeg_quality: int | None = None       # IJG-equivalent quality, None if not a JPEG
    jpeg_table_fit: float | None = None   # mean distance from the best IJG table (0 = standard tables)
    jpeg_subsampling: str | None = None   # "4:4:4", "4:2:2", "4:2:0"
    blockiness: float = 1.0               # 8x8 grid edge strength vs elsewhere (1.0 = no grid)
    grid_offset: list = field(default_factory=lambda: [0, 0])  # strongest grid phase; not [0, 0] hints at a cropped repost
    noise_sigma: float = 0.0              # MAD of the Laplacian on flat areas, 0-255 scale (cleanup's GaterV3 trigger)
    sharpness: float = 0.0                # variance of the Laplacian, full frame
    bpp: float | None = None              # file bits per pixel, None when the byte count isn't known
    loss2: float | None = None            # effres, energy-pooled: share of fine detail above scale 2
    loss2_median: float | None = None     # the same per detail tile, median over tiles: what route() reads
    loss3: float | None = None
    loss4: float | None = None
    blown_up: float = 1.0                 # effres's own factor (its training-prep cutoffs)
    true_mp: float | None = None          # megapixels at the real detail level (route's factor)
    noise_route: float = 0.0              # noise on a 2x downscaled copy, continuous (routing only)
    sharpness_fixed: float = 0.0          # variance of the Laplacian at SHARP_EDGE px long edge
    tv_black: float | None = None
    tv_white: float | None = None
    tv_range: bool = False
    video_like: bool = False
    levels_fix: bool = False              # tv_range and video_like: expand 16-235 to 0-255 before any model
    face_box: list | None = None          # its box, x1 y1 x2 y2, in the EXIF-turned frame (as the sort reads photos)
    face_px: float | None = None          # main (widest) face's box width in stored pixels, None when no face is known
    face_quality: float | None = None     # eDifFIQA on that face (the sort's score), None when not known
    face_source: str = ""                 # "cache" (the sort's caches), "detected" (run_measure), "no face", "" (not looked)
    texture_skin: float | None = None     # processed.calm_detail on the face's calm skin
    texture_hair: float | None = None     # the same on the hair beside the face (mean of both sides)
    halo: float | None = None             # processed.halo: median sharpening rim at strong edges, share of the step
    halo_edges: int = 0                   # how many edges the halo reading used
    route_loss2: str = ""                 # the class before the smeared-face rule (what route() gave before it)
    flags: list = field(default_factory=list)
    route: str = ""
    route_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def gray255(rgb: np.ndarray) -> np.ndarray:
    """HxWx3 float RGB in [0, 1] -> HxW float32 luma on a 0-255 scale."""
    return cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2GRAY) * 255.0


def jpeg_quality(path: Path) -> tuple[int | None, float | None, str | None]:
    """Estimate quality by matching the file's quantization tables to scaled IJG tables.

    Uses table sums, so the table order Pillow returns doesn't matter. Phones
    often use their own tables, so jpeg_table_fit says how good the match is.
    A Samsung multi-picture file (Pillow calls it MPO) is a JPEG with extra
    frames, so its first frame's tables count.
    """
    from PIL import Image, JpegImagePlugin

    with Image.open(path) as im:
        if im.format not in ("JPEG", "MPO"):
            return None, None, None
        tables = getattr(im, "quantization", None) or {}
        try:
            sampling = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(JpegImagePlugin.get_sampling(im))
        except Exception:  # noqa: BLE001  (odd files: just leave it unknown)
            sampling = None
    if not tables:
        return None, None, sampling
    luma = np.array(tables[0], dtype=np.float64)
    chroma = np.array(tables[1], dtype=np.float64) if 1 in tables else None
    best_q, best_err = None, None
    for q in range(1, 101):
        scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
        err = abs(np.clip(np.floor((_STD_LUMA * scale + 50) / 100), 1, 255).sum() - luma.sum())
        if chroma is not None:
            err += abs(np.clip(np.floor((_STD_CHROMA * scale + 50) / 100), 1, 255).sum() - chroma.sum())
        if best_err is None or err < best_err:
            best_q, best_err = q, err
    count = 64 * (2 if chroma is not None else 1)
    return best_q, round(best_err / count, 3), sampling


def blockiness(gray: np.ndarray) -> tuple[float, list[int]]:
    """How much stronger pixel steps are on an 8x8 grid than off it, at the strongest grid phase."""
    dx = np.abs(np.diff(gray, axis=1)).mean(axis=0)  # step between column x and x+1
    dy = np.abs(np.diff(gray, axis=0)).mean(axis=1)

    def ratio(steps: np.ndarray, phase: int) -> float:
        idx = np.arange(steps.size)
        on = (idx + 1 - phase) % 8 == 0
        if not on.any() or on.all():
            return 1.0
        return float(steps[on].mean() / max(steps[~on].mean(), 1e-6))

    rx = [ratio(dx, p) for p in range(8)]
    ry = [ratio(dy, p) for p in range(8)]
    px, py = int(np.argmax(rx)), int(np.argmax(ry))
    return round((rx[px] + ry[py]) / 2, 3), [px, py]


def noise_sigma(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Noise sigma (0-255) from the MAD of Immerkaer's Laplacian on the flattest pixels.

    The kernel cancels smooth gradients. White noise of sigma s comes out
    with sigma 6 s, so sigma = 1.4826 * MAD / 6. Flat pixels are picked on a
    blurred copy, so the noise itself doesn't decide which pixels count.
    mask (optional, same size, bool) limits where pixels are taken from.
    """
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    lap = cv2.filter2D(gray.astype(np.float32), -1, kernel, borderType=cv2.BORDER_REFLECT)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.0)
    grad = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    # Skip near-black and near-white areas: clipping flattens the noise there
    # (the test portrait's black helmet halved the estimate before this).
    valid = (smooth > CLIP_MARGIN) & (smooth < 255.0 - CLIP_MARGIN)
    valid[:3, :] = valid[-3:, :] = valid[:, :3] = valid[:, -3:] = False
    if mask is not None:
        valid &= mask
    if valid.sum() < 64:
        return 0.0
    cut = np.quantile(grad[valid], FLAT_SHARE)
    flat = valid & (grad <= cut)
    vals = lap[flat]
    mad = np.median(np.abs(vals - np.median(vals)))
    return round(float(1.4826 * mad / 6.0), 3)


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian (0-255 scale). Higher is sharper. Depends on content and size too."""
    return round(float(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F).var()), 3)


def bits_per_pixel(nbytes: int, width: int, height: int) -> float:
    """File size in bits over the pixel count. Heavy recompression shows up as a low number."""
    return round(nbytes * 8.0 / max(width * height, 1), 4)


def tv_levels(gray: np.ndarray) -> tuple[float, float]:
    """Black and white points (0.1st and 99.9th luma percentiles, 0-255 scale)."""
    lo, hi = np.percentile(gray, [TV_LOW_PCT, TV_HIGH_PCT])
    return round(float(lo), 2), round(float(hi), 2)


def tv_range(black: float, white: float) -> bool:
    """The TV-range signature: no true blacks and no true whites, as 16-235 video saved as full range."""
    return black >= TV_BLACK_MIN and white <= TV_WHITE_MAX


def grid_ratios(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Edge ratio at each of the 8 grid phases, per axis (as in blockiness(), but every phase kept)."""
    out = []
    for axis in (1, 0):
        steps = np.abs(np.diff(gray.astype(np.float32), axis=axis)).mean(axis=1 - axis)
        idx = np.arange(steps.size)
        ratios = []
        for phase in range(8):
            on = (idx + 1 - phase) % 8 == 0
            if not on.any() or on.all():
                ratios.append(1.0)
            else:
                ratios.append(float(steps[on].mean() / max(steps[~on].mean(), 1e-6)))
        out.append(np.array(ratios))
    return out[0], out[1]


def double_jpeg(gray: np.ndarray) -> bool:
    """True when an older 8x8 grid sits off the file's own grid: a JPEG that was cropped and saved again.

    gray must be in the stored orientation (no EXIF rotation), or the file's own
    grid moves off phase 0. This only sees non-aligned double JPEG. A plain
    re-encode with no crop keeps the grids lined up, so False never proves a
    single save. Next to a strong grid at phase 0, phases 1 and 7 are skipped
    (the file's own grid leaks a pixel either side, common in the vault
    reposts) and so is phase 4 (a JPEG resized by 2x or 1.5x). An old grid
    from a crop sits at one phase only, so phases raised in mirror pairs
    (1 and 7, 2 and 6, 3 and 5) don't count either. That skips crops by 1 or
    4 pixels, so it misses more. It raised no false alarm on synthetic single,
    re-saved or resized JPEGs, but on the real inbox (mostly q60 reposts) the
    hits sat at 1.11 to 1.17 with misses right under them at 1.08 to 1.10, so
    it isn't trusted yet and tools/run_measure.py only fills it on request.
    """
    return any(off_grid(ratios) for ratios in grid_ratios(gray))


def off_grid(ratios) -> bool:
    """The rule behind double_jpeg(), on one axis's 8 phase ratios (phase 0 is the file's own grid)."""
    ratios = np.asarray(ratios, dtype=np.float64)
    off = ratios[1:]
    best = int(np.argmax(off)) + 1
    others = np.delete(off, best - 1)
    if ratios[best] < GRID_MIN or ratios[best] - float(np.median(others)) < GRID_MARGIN:
        return False
    if ratios[0] >= GRID_MIN and best in (1, 4, 7):
        return False
    return best == 4 or ratios[best] - ratios[8 - best] >= GRID_MARGIN


def noise_route(gray: np.ndarray) -> float:
    """Grain for routing: noise_sigma() on a 2x area-downscaled copy.

    On the 8-bit full-size frame the Laplacian is a whole number, so its median moves in steps
    of 1.4826 / 6 = 0.247 and reads 0.0 on most recompressed files. The downscaled copy is a
    float average, so the estimate is continuous, and it looks at grain one octave coarser,
    which JPEG keeps better than single-pixel noise. Values are on the downscaled copy's
    scale (white noise of sigma s reads about s / 2), so the B threshold belongs to this
    function only, not to cleanup's NOISE_RESTORE_SIGMA.
    """
    h, w = gray.shape[:2]
    if min(h, w) < 32:
        return noise_sigma(gray)
    small = cv2.resize(gray.astype(np.float32), (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return noise_sigma(small)


def sharpness_fixed(gray: np.ndarray, edge: int = SHARP_EDGE) -> float:
    """sharpness() on a copy resized to `edge` px on the long side, so photos of any size compare."""
    h, w = gray.shape[:2]
    s = edge / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    small = cv2.resize(gray.astype(np.float32), (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)
    return sharpness(small)


def is_video_like(width: int, height: int, name: str = "", kind: str = "") -> bool:
    """A known video frame (kind), a 16:9 frame size, or a frame-grab file name (docs/tonight.md section 6)."""
    if kind == "video-frame":
        return True
    if width and height:
        aspect = max(width, height) / min(width, height)
        if abs(aspect - VIDEO_ASPECT) / VIDEO_ASPECT <= VIDEO_ASPECT_TOL:
            return True
    return bool(name and VIDEO_NAME.search(name))


def loss2_median(luma: np.ndarray) -> float:
    """effres's loss(2) per detail tile, median over the tiles (robust to an overlay that came after the blow-up)."""
    g = luma.astype(np.float32)
    per = []
    for y, x in effres.detail_tiles(g):
        t = g[y:y + effres.TILE, x:x + effres.TILE]
        den = float(((t - effres._round_trip(t, effres.REF_FACTOR)) ** 2).mean())
        if den > 1e-6:
            per.append(float(((t - effres._round_trip(t, 2.0)) ** 2).mean()) / den)
    return round(float(np.median(per)), 4) if per else 0.0


def low_quality_file(m: Measurements) -> bool:
    """Issue 8 comment 1's signals together: low bpp on a big file and heavy JPEG. A tiebreak, never a trigger."""
    low_bpp = m.bpp is not None and m.bpp < LOW_BPP and m.megapixels >= LOW_BPP_MIN_MP
    low_q = m.jpeg_quality is not None and m.jpeg_quality <= LOW_JPEG_QUALITY
    return low_bpp and low_q


def well_kept_file(m: Measurements) -> bool:
    """A JPEG with plenty of data at a high quality. PNGs never count: a PNG screenshot of a blown-up
    picture has a high bpp too (a Alpha PNG at loss 0.063 tipped to D on bpp alone, 2026-12-01)."""
    return (m.bpp is not None and m.bpp >= HIGH_BPP
            and m.jpeg_quality is not None and m.jpeg_quality >= HIGH_JPEG_QUALITY)


def route_loss(m: Measurements) -> float | None:
    return m.loss2_median if m.loss2_median is not None else m.loss2


def route_factor(m: Measurements) -> float:
    """How far the file was blown up, by the route's cutoff (effres's factor when it says more). 1.0 when it holds detail."""
    loss = route_loss(m)
    if loss is None or loss >= ROUTE_LOSS2_CUTOFF:
        return 1.0
    return max(2.0, m.blown_up)


def smeared_face(m: Measurements) -> bool:
    """A face big enough to judge, with no fine texture in its calm skin or in the hair beside it."""
    return (m.face_px is not None and m.face_px >= FACE_MIN_PX
            and m.texture_skin is not None and m.texture_skin < TEXTURE_SMEARED_SKIN
            and m.texture_hair is not None and m.texture_hair < TEXTURE_SMEARED_HAIR)


def halo_fires(m: Measurements) -> bool:
    return m.halo is not None and m.halo >= HALO_FIRES


def route(m: Measurements) -> tuple[str, str]:
    """Pure function of the measurements (see the module docstring for the rule)."""
    cls, why = route_by_loss2(m)
    if cls in ("B", "D") and smeared_face(m):
        rims = f", sharpening rims at edges (halo {m.halo})" if halo_fires(m) else ""
        return "C", (f"smeared face: skin texture {m.texture_skin} under {TEXTURE_SMEARED_SKIN} and hair "
                     f"{m.texture_hair} under {TEXTURE_SMEARED_HAIR} ({m.face_px:g} px face){rims}; "
                     f"loss(2) alone said {cls}: {why}")
    return cls, why


def route_by_loss2(m: Measurements) -> tuple[str, str]:
    """The route before the smeared-face rule: size, then real detail, then grain."""
    if m.megapixels <= SMALL_MAX_MP:
        return "A", f"{m.megapixels} MP is at or under {SMALL_MAX_MP} MP"
    loss = route_loss(m)
    if loss is not None:
        lo, hi = ROUTE_LOSS2_CUTOFF / ROUTE_LOSS2_BAND, ROUTE_LOSS2_CUTOFF * ROUTE_LOSS2_BAND
        close = lo <= loss < hi
        detail = f"loss(2) {loss} vs cutoff {ROUTE_LOSS2_CUTOFF}"
        if loss < ROUTE_LOSS2_CUTOFF:
            if close and well_kept_file(m):
                detail += (f", just under the cutoff but a well-kept file (bpp {m.bpp}, JPEG quality "
                           f"{m.jpeg_quality}): tiebreak to not-C")
                close = False
            else:
                f = route_factor(m)
                tie = ", close to the cutoff and the file is squashed too" if close and low_quality_file(m) else ""
                return "C", f"real detail well below the stored size: {detail}, blown up about {f:g}x{tie}"
        elif close and low_quality_file(m):
            return "C", (f"close to the cutoff ({detail}) and the file is squashed "
                         f"(bpp {m.bpp}, JPEG quality {m.jpeg_quality}): tiebreak to C")
        if close:
            detail += ", close to the cutoff, file quality didn't tip it"
    else:
        detail = "no effective-resolution number"
    if m.noise_route >= NOISE_VISIBLE_SIGMA:
        return "B", f"holds detail ({detail}) and grainy: noise {m.noise_route} at or over {NOISE_VISIBLE_SIGMA}"
    return "D", f"holds detail at its stored size ({detail}), low noise"


def flags_of(m: Measurements) -> list[str]:
    out = []
    if m.bpp is not None and m.bpp < LOW_BPP and m.megapixels >= LOW_BPP_MIN_MP:
        out.append("low-bpp")
    if m.jpeg_quality is not None and m.jpeg_quality <= LOW_JPEG_QUALITY:
        out.append("low-jpeg-quality")
    if m.sharpness_fixed and m.sharpness_fixed < SOFT_SHARPNESS:
        out.append("soft-at-1024")
    if m.tv_range and not m.video_like:
        out.append("tv-range-not-video")
    if m.levels_fix:
        out.append("levels-fix")
    if smeared_face(m) and halo_fires(m):
        out.append("processed")
    return out


def measure(rgb: np.ndarray, path=None, nbytes: int | None = None, name: str = "", kind: str = "",
            face: dict | None = None, orientation: int | None = None, face_source: str = "") -> Measurements:
    """Stage 0 for one photo. rgb is HxWx3 float32 in [0, 1]; path (a file or a BytesIO) gives the JPEG
    tables and, for a file, the byte count; name and kind feed the video-like check.

    face is the main face ({box, width_px, quality}, processed.main_face() or detect_main_face()) in the
    EXIF-rotated frame the sort reads. orientation is the file's EXIF orientation when rgb is in stored
    orientation (run_measure reads it that way), so the box lands on the face. No face: no smeared-face check."""
    if rgb.dtype == np.uint8 or float(np.max(rgb)) > 1.0 + 1e-3:
        # A 0-255 image here reads as near black and white: loss(2) about 10x too high and no noise, so a
        # soft photo looks clean (the Gamma fansite photo read 0.35 and D that way, 0.034 and C as it should).
        raise ValueError("measure() wants float RGB in [0, 1], got " + (str(rgb.dtype) if rgb.dtype == np.uint8 else "values over 1"))
    h, w = rgb.shape[:2]
    fmt = None
    q = fit = sampling = None
    if path is not None:
        from PIL import Image
        with Image.open(path) as im:
            fmt = im.format
        if hasattr(path, "seek"):
            path.seek(0)
        if fmt in ("JPEG", "MPO"):
            q, fit, sampling = jpeg_quality(path)
        if nbytes is None and isinstance(path, (str, Path)):
            nbytes = Path(path).stat().st_size
        if not name and isinstance(path, (str, Path)):
            name = Path(path).name
    g = gray255(rgb)
    block, offset = blockiness(g)
    mp = round(w * h / 1e6, 3)
    rgb8 = (np.clip(rgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    eff = effres.measure(rgb8)
    black, white = tv_levels(g)
    tv = tv_range(black, white)
    video = is_video_like(w, h, name, kind)
    m = Measurements(
        width=w, height=h, megapixels=mp, file_format=fmt,
        jpeg_quality=q, jpeg_table_fit=fit, jpeg_subsampling=sampling,
        blockiness=block, grid_offset=offset,
        noise_sigma=noise_sigma(g), sharpness=sharpness(g),
        bpp=bits_per_pixel(nbytes, w, h) if nbytes else None,
        loss2=eff["loss"][2.0], loss3=eff["loss"][3.0], loss4=eff["loss"][4.0], blown_up=eff["blown_up"],
        loss2_median=loss2_median(effres.luma(rgb8)),
        noise_route=noise_route(g), sharpness_fixed=sharpness_fixed(g),
        tv_black=black, tv_white=white, tv_range=tv, video_like=video, levels_fix=tv and video,
    )
    m.halo, m.halo_edges = processed.halo(g)
    m.face_source = face_source
    if face:
        m.face_box, m.face_px, m.face_quality = list(face["box"]), face.get("width_px"), face.get("quality")
        m.texture_skin, m.texture_hair = processed.texture(processed.oriented(g, orientation), face["box"])
    m.true_mp = round(mp / route_factor(m) ** 2, 3)
    m.route_loss2 = route_by_loss2(m)[0]
    m.flags = flags_of(m)
    m.route, m.route_reason = route(m)
    return m


def apply_levels_fix(rgb: np.ndarray) -> np.ndarray:
    """16-235 to 0-255, exactly, in float (docs/tonight.md section 6). Only for m.levels_fix photos."""
    return np.clip((rgb - 16.0 / 255.0) * (255.0 / 219.0), 0, 1).astype(np.float32)

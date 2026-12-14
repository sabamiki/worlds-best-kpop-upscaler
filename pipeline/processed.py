"""The processed-photo check: a soft photo that was smoothed and then sharpened (docs/processed-photos.md).

Fansite photos are often run through heavy noise reduction (skin goes waxy, hair turns into soft
clumps with no separate strands) and then sharpened, which leaves bright and dark rims along strong
edges. measure.py's loss(2) can read those crisp edges as real detail, so a smeared photo could route
to D. measure.route() reads texture and halo (the thresholds live in measure.py); face quality is only
recorded:

- face_quality: eDifFIQA on the main face, the same score the sort caches (sort_seeds.ediffiqa_score).
  It scores whether a face is recognisable, not whether it's waxy, so it doesn't gate the rule.
- texture: how much of the fine detail in the calm parts of the face and the hair survives a 2x round
  trip, the same loss(2) idea as measure.py but only on low-contrast pixels. Real skin and hair keep
  detail there; smoothed skin and clumped hair don't, however crisp the edges around them are.
- halo: how far a strong edge overshoots past the flat level on each side, as a share of the edge's
  step. A clean edge (sharp or soft) goes straight from one level to the other; a sharpened one
  rises past the bright level and dips under the dark one right next to the edge.

Pure numpy and OpenCV, except detect_main_face(), which needs the GPU and imports inside.
"""

import numpy as np
import cv2

# -- halo ---------------------------------------------------------------------------------------
HALO_REACH = 10              # px each side of the edge sampled across it
HALO_NEAR = (1, 4)           # px from the edge where a sharpening rim sits (unsharp radius 1 to 3 at stored size)
HALO_FLAT = (6, 10)          # px from the edge taken as the flat level on each side
HALO_MIN_STEP = 30.0         # 0-255: only edges with at least this much contrast count
HALO_FLAT_TOL = 0.04         # each flat side must vary under this share of the step, so texture and
                             # neighbouring edges don't read as a rim (0.15 let in garment trim and lettering)
HALO_MAX_EDGES = 30000       # edge pixels sampled at most (a random pick, fixed seed)
HALO_MIN_EDGES = 50          # fewer usable edges than this: no reading (the check doesn't fire)

# -- texture ------------------------------------------------------------------------------------
TEXTURE_CALM_SHARE = 0.5     # the calmest share of a region's pixels (by gradient after a 2 px blur) counts
TEXTURE_PAD = 8              # px left out at a region's border (the round trip's edge effects)
TEXTURE_MIN_SIDE = 24        # a region smaller than this on either side gives no reading
REF_FACTOR = 8.0             # as effres.REF_FACTOR: loss(2) is over the detail finer than 1/8 scale


def oriented(a: np.ndarray, orientation: int | None) -> np.ndarray:
    """An array in stored orientation turned the way PIL's exif_transpose turns it (the caches' boxes use that)."""
    o = orientation or 1
    if o == 2:
        return a[:, ::-1]
    if o == 3:
        return a[::-1, ::-1]
    if o == 4:
        return a[::-1]
    if o == 5:
        return np.swapaxes(a, 0, 1)
    if o == 6:
        return np.rot90(a, -1)
    if o == 7:
        return np.swapaxes(a, 0, 1)[::-1, ::-1]
    if o == 8:
        return np.rot90(a, 1)
    return a


# -- the face, from the sort's caches or fresh ------------------------------------------------------

def main_face(record: dict | None) -> dict | None:
    """The widest face of an extract cache record, with its box in the record's original pixels.

    The vault and sort caches read inbox copies shrunk to 1500 px (their `scale`), so the box and width
    are divided back by it. Returns {box, width_px, quality} or None when the record has no face.
    """
    if not record or not record.get("faces"):
        return None
    f = max(record["faces"], key=lambda x: x.get("width_px", 0))
    s = float(record.get("scale") or 1.0) or 1.0
    q = f.get("quality")
    return {"box": [round(float(v) / s, 1) for v in f["box"]], "width_px": round(float(f["width_px"]) / s, 1),
            "quality": None if q is None else round(float(q), 4)}


def detect_main_face(rgb: np.ndarray) -> dict | None:
    """Detect faces and score the widest with eDifFIQA, as the sort does (GPU, a few hundred MB).

    rgb: HxWx3 float32 in [0, 1], EXIF-rotated (as the caches read it). Only RetinaFace, SCRFD and
    eDifFIQA load, not the sort's identity models. Call release() when done with a batch.
    """
    from . import faces, score, sort_seeds
    found, _ = faces.detect(rgb)
    if not found:
        return None
    f = max(found, key=lambda x: x.width_px)
    sess = _ediffiqa()
    q = sort_seeds.ediffiqa_score(sess, score.align_112(rgb, f.landmarks))
    return {"box": [round(float(v), 1) for v in f.box], "width_px": round(float(f.width_px), 1), "quality": round(q, 4)}


_sessions: dict = {}


def _ediffiqa():
    if "ediffiqa" not in _sessions:
        from . import loaders, paths
        _sessions["ediffiqa"] = loaders.onnx_session(paths.MODELS / "faces" / "ediffiqa_tiny_jun2024.onnx")
    return _sessions["ediffiqa"]


def release() -> None:
    _sessions.clear()
    from . import gpu
    gpu.free_gpu()


# -- halo ---------------------------------------------------------------------------------------

def edge_profiles(gray: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Profiles across strong, isolated edges, scaled so the dark side's flat level is 0 and the bright side's is 1.

    Edges come from Canny on a 1 px blur; each profile is sampled along the gradient, dark side first.
    Kept only when the step is at least HALO_MIN_STEP and both flat sides are flat (HALO_FLAT_TOL).
    Returns the N x (2 * HALO_REACH + 1) profiles (N can be 0) and the edge pixels' rows and columns.
    """
    g = np.ascontiguousarray(gray, dtype=np.float32)
    h, w = g.shape
    width = 2 * HALO_REACH + 1
    none = (np.zeros((0, width), np.float32), np.zeros(0, int), np.zeros(0, int))
    if min(h, w) <= 2 * (HALO_REACH + 2):
        return none
    sm = cv2.GaussianBlur(g, (0, 0), 1.0)
    gx, gy = cv2.Sobel(sm, cv2.CV_32F, 1, 0), cv2.Sobel(sm, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    edges = cv2.Canny(np.clip(sm, 0, 255).astype(np.uint8), 40, 100) > 0
    m = HALO_REACH + 2
    edges[:m] = edges[-m:] = False
    edges[:, :m] = edges[:, -m:] = False
    ys, xs = np.nonzero(edges)
    if len(ys) > HALO_MAX_EDGES:
        pick = np.random.default_rng(seed).permutation(len(ys))[:HALO_MAX_EDGES]
        ys, xs = ys[pick], xs[pick]
    if not len(ys):
        return none
    nx = gx[ys, xs] / np.maximum(mag[ys, xs], 1e-6)
    ny = gy[ys, xs] / np.maximum(mag[ys, xs], 1e-6)
    ts = np.arange(-HALO_REACH, HALO_REACH + 1, dtype=np.float32)
    prof = np.empty((len(ys), width), np.float32)
    for i in range(0, len(ys), 16000):   # cv2.remap wants under 32767 rows
        sl = slice(i, i + 16000)
        mx = (xs[sl, None] + nx[sl, None] * ts[None]).astype(np.float32)
        my = (ys[sl, None] + ny[sl, None] * ts[None]).astype(np.float32)
        prof[sl] = cv2.remap(g, mx, my, cv2.INTER_LINEAR)
    c, (f0, f1) = HALO_REACH, HALO_FLAT
    hi_side, lo_side = prof[:, c + f0:c + f1 + 1], prof[:, c - f1:c - f0 + 1]
    hi, lo = hi_side.mean(1), lo_side.mean(1)
    step = hi - lo
    tol = HALO_FLAT_TOL * step
    ok = ((step >= HALO_MIN_STEP) & (hi_side.std(1) < tol) & (lo_side.std(1) < tol)
          & (np.abs(hi_side[:, 0] - hi_side[:, -1]) < 2 * tol) & (np.abs(lo_side[:, 0] - lo_side[:, -1]) < 2 * tol))
    return (prof[ok] - lo[ok, None]) / step[ok, None], ys[ok], xs[ok]


def rims(p: np.ndarray) -> np.ndarray:
    """Per profile: overshoot on the bright side plus undershoot on the dark side within HALO_NEAR px."""
    c, (n0, n1) = HALO_REACH, HALO_NEAR
    over = np.maximum(p[:, c + n0:c + n1 + 1].max(1) - 1.0, 0)
    under = np.maximum(-p[:, c - n1:c - n0 + 1].min(1), 0)
    return over + under


def halo(gray: np.ndarray) -> tuple[float | None, int]:
    """(halo, edges): the median overshoot plus undershoot next to strong edges, as a share of the step.

    For each profile from edge_profiles(): how far the bright side rises over its flat level within
    HALO_NEAR px of the edge, plus how far the dark side dips under its own. A clean edge reads 0, an
    edge with a sharpening rim a few tenths. The median over edges, so lettering, trim or a necklace
    that really has a light outline doesn't decide it. None when fewer than HALO_MIN_EDGES edges qualify.
    """
    p, _, _ = edge_profiles(gray)
    if len(p) < HALO_MIN_EDGES:
        return None, int(len(p))
    return round(float(np.median(rims(p))), 4), int(len(p))


def halo_spot(gray: np.ndarray, side: int, cut: float = 0.15) -> tuple[float, float] | None:
    """Center of the side x side window holding the most edges with a rim of at least cut (for the phone sheets)."""
    p, ys, xs = edge_profiles(gray)
    hit = rims(p) >= cut
    if not hit.any():
        return None
    h, w = gray.shape[:2]
    acc = np.zeros((h // side + 2, w // side + 2))
    for oy in (0, side // 2):
        for ox in (0, side // 2):
            grid = np.zeros_like(acc)
            np.add.at(grid, ((ys[hit] + oy) // side, (xs[hit] + ox) // side), 1)
            if grid.max() > acc.max():
                acc, best = grid, (oy, ox)
    gy, gx = np.unravel_index(int(np.argmax(acc)), acc.shape)
    return float(gx * side - best[1] + side / 2), float(gy * side - best[0] + side / 2)


# -- texture ------------------------------------------------------------------------------------

def _round_trip(g: np.ndarray, s: float) -> np.ndarray:
    h, w = g.shape
    small = cv2.resize(g, (max(1, round(w / s)), max(1, round(h / s))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LANCZOS4)


def calm_detail(region: np.ndarray) -> float | None:
    """loss(2) over the calmest TEXTURE_CALM_SHARE of a region's pixels: fine detail away from strong edges.

    Same ratio as effres: the energy a 2x round trip loses over the energy an 8x one loses, but summed only
    where the region is calm (a 2 px blur's gradient in its lowest share), so the eyes, lips and hair
    clump borders don't count. Most faces read 0.11 to 0.27; the smeared ones seen by eye under 0.06 on skin.
    """
    r = np.ascontiguousarray(region, dtype=np.float32)
    if min(r.shape[:2]) < TEXTURE_MIN_SIDE + 2 * TEXTURE_PAD:
        return None
    st = cv2.GaussianBlur(r, (0, 0), 2.0)
    grad = np.hypot(cv2.Sobel(st, cv2.CV_32F, 1, 0), cv2.Sobel(st, cv2.CV_32F, 0, 1))
    calm = grad <= np.quantile(grad, TEXTURE_CALM_SHARE)
    p = TEXTURE_PAD
    calm[:p] = calm[-p:] = False
    calm[:, :p] = calm[:, -p:] = False
    den = float(((r - _round_trip(r, REF_FACTOR)) ** 2)[calm].mean())
    if den < 1e-6:
        return 0.0
    return round(float(((r - _round_trip(r, 2.0)) ** 2)[calm].mean()) / den, 4)


def face_regions(box, shape) -> dict[str, tuple[int, int, int, int]]:
    """Skin and hair boxes (x1, y1, x2, y2) from a face box.

    skin: the face box without its outer tenth at the sides and bottom and its top 15 percent.
    hair_left, hair_right: strips beside the face box, a third of its width wide, as tall as it, where
    hair hangs. A band over the forehead was tried first, but on stage photos it sits mostly on the
    LED wall behind her (the Gamma test photo read 0.145 there, the wall's own pattern).
    """
    h, w = shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    fw, fh = x2 - x1, y2 - y1

    def clip(a, b, c, d):
        return (int(max(0, a)), int(max(0, b)), int(min(w, c)), int(min(h, d)))
    return {"skin": clip(x1 + 0.1 * fw, y1 + 0.15 * fh, x2 - 0.1 * fw, y2 - 0.1 * fh),
            "hair_left": clip(x1 - 0.35 * fw, y1, x1 - 0.02 * fw, y2),
            "hair_right": clip(x2 + 0.02 * fw, y1, x2 + 0.35 * fw, y2)}


def texture(gray: np.ndarray, box) -> tuple[float | None, float | None]:
    """(skin, hair): calm_detail() on the skin box, and the mean over the two hair strips that give a
    reading (face_regions()). gray in the box's orientation."""
    def read(key):
        x1, y1, x2, y2 = face_regions(box, gray.shape)[key]
        return calm_detail(gray[y1:y2, x1:x2]) if x2 > x1 and y2 > y1 else None
    sides = [v for v in (read("hair_left"), read("hair_right")) if v is not None]
    return read("skin"), (round(float(np.mean(sides)), 4) if sides else None)


# -- face caches ---------------------------------------------------------------------------------

DETECTED_CACHE_NAME = "measure_faces.json"   # faces found by run_measure --detect-faces, keyed like the sort's caches


def cache_files(refs_dir) -> list:
    """The sort's three extract caches (seed posts, the 828d0d1 vault sort, the full sort) and run_measure's own."""
    from pathlib import Path
    d = Path(refs_dir)
    return [d / "sort_extract.json", d / "vault_extract.json", d / "extract.json", d / DETECTED_CACHE_NAME]


def load_face_caches(refs_dir) -> list[tuple[str, dict]]:
    """[(name, cache)] for every cache file that exists. Keys are the paths the sort read (B:\\\\ on GPU-HOST)."""
    import json
    out = []
    for f in cache_files(refs_dir):
        if f.is_file():
            out.append((f.name, json.loads(f.read_text(encoding="utf-8"))))
    return out


def cached_face(path: str, caches: list[tuple[str, dict]]) -> tuple[dict | None, bool]:
    """(face, known) for a photo path. known is False when no cache has a record for it at all;
    a record with no face (or a failed read) is known, with face None."""
    for _, cache in caches:
        rec = cache.get(str(path))
        if rec is None:
            continue
        if rec.get("error"):
            continue
        return main_face(rec), True
    return None, False

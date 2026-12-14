"""Flux's skin texture on the faithful frame (compositor v4, Charles's pick "A", 2026-12-02).

The refs run's flux face (issue 6) draws skin Charles likes, but it also invents eyes, lashes, lid
creases, teeth and microphones, shifts the colour and adds shine. v4 takes only the skin's fine
detail from it, and only on plain skin:

1. align_to(): flux drew its features up to 30-40 frame px away from where the faithful frame has
   them (reddit's nose, Beta's nose). A dense optical flow (OpenCV DIS) on blurred copies, one pixel per
   512-crop pixel, smoothed, moves the refs frame onto the faithful frame's geometry. Without it the
   detail of flux's nose outline lands beside the faithful nose as a second, ghost outline.
2. skin_detail(): the faithful frame's low frequencies plus flux's fine detail. The detail is luma only
   (the same value added to R, G and B), so flux's colour, and the small magenta specks on reddit's
   nose, stay out. It's soft-clipped, harder on the bright side (DETAIL_CLIP_BRIGHT) than the dark
   (DETAIL_CLIP), so a glint of shine or an edge the flow didn't line up can't come through at full
   strength; pores and fine lines are well under the clip.
3. skin_mask_512(): where it goes. Face skin and nose in both parses (the faithful frame's and the
   aligned flux frame's), inside the flux paste and away from the face outline, minus generous margins
   around the eyes and brows (the whole eye socket, plus room under the eye for flux's lines there),
   the lips and mouth, the nostrils and hair. Feathered inside its own edge.

Every distance is in 512-crop pixels and scaled to the frame with FaceGeometry.k (frame px per crop px),
so the same numbers work on a 700 px face and a 2300 px one.
"""

from __future__ import annotations

import cv2
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

# Detail split. Flux works on the 512 crop, so its finest detail is one or two crop pixels wide: pores and
# fine lines sit at 1-3 crop px, its shine and colour blotches at 8 crop px and up. Viewed at 1, 1.5 and 2
# crop px with the flow on (Beta, reddit, Gamma; docs/compositor-v4.md): 1 lost most of Beta's forehead
# texture, 2 started to bring the nose ridge's sparkle and soft lobes of shine.
DETAIL_SIGMA_512 = 1.5
DETAIL_CLIP = 6.0            # luma levels (0-255): flux's dark detail (pores, fine lines) is soft-clipped here
DETAIL_CLIP_BRIGHT = 3.0     # and its bright detail here (c * tanh(d / c)). Flux's shine is bright: at 6 a glint
                             # on Delta's nose tip and a white dot on Christmas Epsilon's cheek still showed at
                             # 100%; at 3 they're gone and the forehead's fine lines stay

FLOW_BLUR_512 = 1.0          # the copies the flow reads are blurred this much (crop px)
FLOW_SMOOTH_512 = 2.0        # and the flow itself is smoothed this much, so it moves features, not pores

# ParseNet classes (paste.py's table)
SKIN, NOSE = 1, 2
EYES, BROWS = (4, 5), (6, 7)
MOUTH_PARTS = (10, 11, 12)   # inner mouth and both lips
HAIR = 13
FACE_PARTS = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12)

SOCKET_GROW_512 = 10         # the hull of each eye with its brow, grown this much
UNDER_EYE_512 = 24           # the eye itself grown this much: flux's lines under the eye (Beta, reddit)
MOUTH_GROW_512 = 14          # lips and mouth grown this much (flux's lip edges, Gamma's microphone)
NOSTRIL_DARK = 0.72          # darker than this share of the nose's median luma, in the lower nose: a nostril
NOSTRIL_GROW_512 = 8
EDGE_CLEAR_512 = 14          # away from the face outline: v3's edge band (6) plus its feather, plus slack
HAIR_CLEAR_512 = 8
PASTE_CORE = 0.75            # inside the flux paste at this opacity or more (paste.py's mask, rebuilt)...
PASTE_SLACK_512 = 4          # ...shrunk this much, for the flow's shift. Below 1 the refs frame is flux mixed
                             # with SeedVR2, whose detail is what v3 has there already, so the paste's own
                             # feather fades flux's texture out before the mask's edge does
NOT_SKIN_HF = 2.5            # faithful-frame pixels whose fine detail is this many times the skin's median...
NOT_SKIN_CHROMA = 0.55       # ...or whose colour is this much greyer than the skin's median: not skin. Both
                             # parses call a lit microphone's mesh skin (Gamma, Delta); skin is smooth and
                             # coloured in the faithful frame, a mic head is a fine mesh and near white
NOT_SKIN_GROW_512 = 8
ISLAND_SHARE = 0.10          # pieces smaller than this share of the biggest piece are dropped (a lit microphone
                             # that both parses call skin, Gamma)
FEATHER_512 = 3.0            # the hard mask is shrunk by 2x this and blurred by it: 0 at its own edge


def _disk(r: int) -> np.ndarray:
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def luma(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img[..., :3] @ LUMA, dtype=np.float32)


# -- alignment ---------------------------------------------------------------------------------------

def align_to(base: np.ndarray, moving: np.ndarray, k: float) -> tuple[np.ndarray, dict]:
    """moving resampled onto base's geometry (both HxWx3 float32, same size). k: frame pixels per crop
    pixel. The flow runs on copies where one pixel is one crop pixel."""
    if base.shape != moving.shape:
        raise ValueError(f"base {base.shape} and moving {moving.shape} differ")
    h, w = base.shape[:2]
    s = 1.0 / max(1.0, k)
    sw, sh = max(16, round(w * s)), max(16, round(h * s))

    def g8(a):
        small = luma(cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA))
        small = cv2.GaussianBlur(small, (0, 0), FLOW_BLUR_512)
        return np.clip(small * 255 + 0.5, 0, 255).astype(np.uint8)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(g8(base), g8(moving), None)          # base(x) ~ moving(x + flow(x))
    flow = cv2.GaussianBlur(flow, (0, 0), FLOW_SMOOTH_512)
    fl = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * np.float32(w / sw)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(moving, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    mag = np.hypot(fl[..., 0], fl[..., 1])
    info = {"flow_px_p50": round(float(np.percentile(mag, 50)), 2), "flow_px_p95": round(float(np.percentile(mag, 95)), 2),
            "flow_px_max": round(float(mag.max()), 2), "flow_grid": [sw, sh]}
    return np.clip(out, 0, 1).astype(np.float32), info


# -- the detail split -------------------------------------------------------------------------------------

def soft_clip(d: np.ndarray, c: float) -> np.ndarray:
    return (c * np.tanh(d / c)).astype(np.float32) if c > 0 else d


def skin_detail(faithful: np.ndarray, flux: np.ndarray, sigma: float, clip255: float = DETAIL_CLIP,
                clip_bright255: float = DETAIL_CLIP_BRIGHT) -> np.ndarray:
    """faithful's low frequencies + flux's fine luma detail, soft-clipped at clip255 levels on the dark side
    and clip_bright255 on the bright side (0 for either: no clip), as RGB."""
    low = cv2.GaussianBlur(faithful, (0, 0), sigma)
    y = luma(flux)
    d = (y - cv2.GaussianBlur(y, (0, 0), sigma)) * 255.0
    d = np.where(d > 0, soft_clip(d, clip_bright255), soft_clip(d, clip255)) / 255.0
    return np.clip(low + d[..., None], 0, 1).astype(np.float32)


def detail_stats(img: np.ndarray, core: np.ndarray, sigma: float) -> dict:
    """Fine luma detail on core (0-255): its robust spread and how far its bright tail reaches."""
    y = luma(img) * 255.0
    d = (y - cv2.GaussianBlur(y, (0, 0), sigma))[core]
    if d.size < 256:
        return {}
    return {"spread": round(float(1.4826 * np.median(np.abs(d - np.median(d)))), 3),
            "bright_p999": round(float(np.percentile(d, 99.9)), 3), "dark_p001": round(float(np.percentile(d, 0.1)), 3)}


# -- the mask ---------------------------------------------------------------------------------------------

def _hull(mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mask, np.uint8)
    pts = cv2.findNonZero(mask.astype(np.uint8))
    if pts is not None and len(pts) >= 3:
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out


def _nostrils(lab: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Dark pixels in the lower part of the nose (and just around it): nostrils. ParseNet has no class for them."""
    nose = (lab == NOSE).astype(np.uint8)
    ys = np.nonzero(nose)[0]
    if len(ys) < 50:
        return np.zeros_like(nose)
    y_lo = int(ys.min() + 0.55 * (ys.max() - ys.min()))
    zone = cv2.dilate(nose, _disk(6))
    zone[:y_lo] = 0
    med = float(np.median(gray[nose.astype(bool)]))
    return ((gray < NOSTRIL_DARK * med) & zone.astype(bool)).astype(np.uint8)


def paste_core_512(flux_labels: np.ndarray) -> np.ndarray:
    """Where paste.py pasted the flux face at PASTE_CORE opacity or more, in the 512 crop: its ParseNet
    face mask (from flux's own 512 output), blurred twice and cleared at the crop border, as paste.parse_mask
    builds it. facexlib's square mask only fades the crop's outer edge, which the face skin never reaches."""
    from .paste import FACE_CLASSES, PARSE_BLUR_SIGMA_512, PARSE_EDGE_CLEAR_512
    soft = cv2.GaussianBlur(np.isin(flux_labels, FACE_CLASSES).astype(np.float32), (0, 0), PARSE_BLUR_SIGMA_512)
    soft = cv2.GaussianBlur(soft, (0, 0), PARSE_BLUR_SIGMA_512)
    e = PARSE_EDGE_CLEAR_512
    soft[:e, :] = soft[-e:, :] = soft[:, :e] = soft[:, -e:] = 0.0
    return soft >= PASTE_CORE


def not_skin_512(rgb: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """Pixels inside `skin` that don't look like skin in rgb (the faithful frame's 512 crop): a fine mesh
    (fine detail over NOT_SKIN_HF times the skin's median) or near white (chroma under NOT_SKIN_CHROMA times
    the skin's median), cleaned up and grown."""
    if skin.sum() < 256:
        return np.zeros(skin.shape, np.uint8)
    y = luma(rgb) * 255.0
    hf = cv2.GaussianBlur(np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.0)), (0, 0), 3.0)
    lab = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    chroma = cv2.GaussianBlur(np.hypot(lab[..., 1], lab[..., 2]), (0, 0), 2.0)
    bad = (hf > NOT_SKIN_HF * np.median(hf[skin])) | (chroma < NOT_SKIN_CHROMA * np.median(chroma[skin]))
    bad = cv2.morphologyEx((bad & skin).astype(np.uint8), cv2.MORPH_OPEN, _disk(2))
    return cv2.dilate(bad, _disk(NOT_SKIN_GROW_512))


def skin_mask_512(lab_f: np.ndarray, lab_r: np.ndarray, rgb_f: np.ndarray, gray_r: np.ndarray,
                  paste_core: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, dict]:
    """The face_skin mask in the 512 crop. lab_f / rgb_f: ParseNet labels and pixels of the faithful frame's
    crop (the frame the regions are cut on); lab_r / gray_r: labels and luma of the aligned refs frame;
    paste_core: paste_core_512() of flux's own output, or None. Returns (soft mask 0..1, hard bool mask, info)."""
    gray_f = luma(rgb_f)
    skin = np.isin(lab_f, (SKIN, NOSE)) & np.isin(lab_r, (SKIN, NOSE))
    out = {}
    bad = not_skin_512(rgb_f, skin)
    out["not_skin_look_512"] = int((bad.astype(bool) & skin).sum())
    keep_out = bad.copy()
    for name, lab in (("faithful", lab_f), ("refs", lab_r)):
        socket = np.zeros(lab.shape, np.uint8)
        for eye, brow in zip(EYES, BROWS):
            socket |= cv2.dilate(_hull(np.isin(lab, (eye, brow))), _disk(SOCKET_GROW_512))
        socket |= cv2.dilate(np.isin(lab, EYES).astype(np.uint8), _disk(UNDER_EYE_512))
        mouth = cv2.dilate(np.isin(lab, MOUTH_PARTS).astype(np.uint8), _disk(MOUTH_GROW_512))
        nostril = cv2.dilate(_nostrils(lab, gray_r if name == "refs" else gray_f), _disk(NOSTRIL_GROW_512))
        hair = cv2.dilate((lab == HAIR).astype(np.uint8), _disk(HAIR_CLEAR_512))
        outline = 1 - cv2.erode(np.isin(lab, FACE_PARTS).astype(np.uint8), _disk(EDGE_CLEAR_512))
        for part, m in (("eye_sockets", socket), ("mouth", mouth), ("nostrils", nostril), ("hair", hair), ("outline", outline)):
            out[f"{part}_{name}_512"] = int((m.astype(bool) & skin).sum())
            keep_out |= m
    hard = skin & ~keep_out.astype(bool)
    if paste_core is not None:
        inside = cv2.erode(paste_core.astype(np.uint8), _disk(PASTE_SLACK_512)).astype(bool)
        out["outside_paste_512"] = int((hard & ~inside).sum())
        hard &= inside
    # Small islands (a sliver between two margins, a microphone both parses call skin) are dropped.
    n, cc, stats, _ = cv2.connectedComponentsWithStats(hard.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.zeros(0, int)
    big = np.zeros_like(hard)
    for i, a in enumerate(areas, start=1):
        if a >= max(400, ISLAND_SHARE * areas.max()):
            big |= cc == i
    out["islands_dropped_512"] = int((hard & ~big).sum())
    hard = big
    inner = cv2.erode(hard.astype(np.uint8), _disk(2 * FEATHER_512)).astype(np.float32)
    soft = np.clip(cv2.GaussianBlur(inner, (0, 0), FEATHER_512), 0, 1) * hard
    info = {"both_parses_skin_512": int(skin.sum()), **out, "mask_512": int(hard.sum()),
            "core_512": int((soft > 0.9).sum())}
    return soft.astype(np.float32), hard, info


def frame_sigma(k: float) -> float:
    """The detail split in frame pixels for a face with k frame px per crop px."""
    return max(1.0, DETAIL_SIGMA_512 * k)


def tone_sigma(k: float) -> float:
    """The blur the tone check compares at: well above the detail, below the face's own shading."""
    return max(3.0, 4.0 * DETAIL_SIGMA_512 * k)


def lab_low(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.cvtColor(np.clip(cv2.GaussianBlur(img, (0, 0), sigma), 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)


def tone_numbers(trial: np.ndarray, faithful: np.ndarray, core: np.ndarray, sigma: float) -> dict:
    """How far trial's low frequencies sit from the faithful frame's on core (LAB, L 0-100): the 95th
    percentile of |dL| and of the a*b* distance, and the mean dL (flux's shine lifts L)."""
    if core.sum() < 256:
        return {}
    a, b = lab_low(trial, sigma)[core], lab_low(faithful, sigma)[core]
    d = a - b
    return {"dl_p95": round(float(np.percentile(np.abs(d[:, 0]), 95)), 3),
            "dl_mean": round(float(d[:, 0].mean()), 3),
            "dab_p95": round(float(np.percentile(np.hypot(d[:, 1], d[:, 2]), 95)), 3)}


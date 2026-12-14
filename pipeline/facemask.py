"""Face-parsing masks in frame pixels, for the detail profile and the speck check (issues 7 and 12).

The detail profile used to lay the faithful face over SeedVR2 with one blurred ellipse, which mixed
hair, ears, the jawline and the background inside it. This replaces the ellipse with ParseNet's
own face classes, so the blend follows what's in the picture:

- Kept: face skin, nose, eyes, brows, the inner mouth and both lips. The inner mouth stays in, so
  the teeth come from the faithful frame like the rest of the face (SeedVR2 invents tooth edges).
- Left out: hair, hat, ears, earrings, neck, necklace, clothes, glasses and the background.
- Edge band: along the face's outline (jaw, cheeks, chin against the neck or the background) a
  thin band takes the faithful frame whole, without SeedVR2's fine detail. SeedVR2 rings beside
  that edge (issue 7's jaw rim, Epsilon's Christmas jaw, one pixel column across the edge: old
  natural 104, 86, 66, 74, 56 where the input reads 93, 88, 79, 68, 56), so the outline keeps
  the input's own edge (new: 97, 89, 78, 66, 54).
- Hairline: above the eye line the band stops near hair, and the blend feathers outward into the
  hair, so hair strands keep SeedVR2's detail and the faithful skin fades into them softly. Below
  the eye line, hair hanging beside the cheek is just a dark side, and the band stays.

Every mask is computed in the 512 FFHQ crop (faces.align) and warped back to the frame.

Covered faces: the share of a fixed face oval in the 512 crop that ParseNet calls face. A phone or
a hand in front of the face drops it. Under COVERED_BELOW the face counts as mostly covered and the
caller skips face processing for it.
"""

import cv2
import numpy as np
import torch

from . import faces, gpu, loaders

FACE_PARTS = [1, 2, 4, 5, 6, 7, 10, 11, 12]   # skin, nose, eyes, brows, inner mouth, lips (ParseNet, paste.py's table)
SKIN_PARTS = [1]                               # face skin: where the speck check looks
FEATURE_PARTS = [2, 4, 5, 6, 7, 10, 11, 12]    # nose, eyes, brows, mouth, lips: kept clear of the speck check
FEATURE_CLEAR_512 = 10                         # by this many crop pixels
HAIR = 13
FEATHER_512 = 5.0             # starting value. Feather sigma in 512 crop pixels
BAND_512 = 6                  # starting value. Edge band width on each side of the outline, 512 crop pixels (about 15 px on a 640 px face)
HAIR_REACH_512 = 14           # no edge band within this many crop pixels of hair, above HAIRLINE_BELOW_512
HAIRLINE_BELOW_512 = 250      # the hairline rule stops at the eye line (y 240 in the crop): below it, hair hanging
                              # beside the cheek and jaw is a dark side like any other, and SeedVR2 rims it too
# The oval that a front-facing, uncovered face fills in the 512 FFHQ crop: centred between the eyes
# and the mouth, from the brows to the chin. Checked against the parse maps of the 9 priority photos.
OVAL_CENTER_512 = (256, 300)
OVAL_AXES_512 = (128, 170)
COVERED_BELOW = 0.55          # starting value, set from the 9 priority photos' overlays (docs/issue-7-quality.md)


def _parse(crop_512: np.ndarray, parsenet, device: str = "cuda") -> np.ndarray:
    x = loaders.to_nchw(np.clip(crop_512, 0, 1).astype(np.float32)).to(device) * 2.0 - 1.0
    with torch.inference_mode():
        return parsenet(x)[0].argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)


def oval_512() -> np.ndarray:
    m = np.zeros((512, 512), np.uint8)
    cv2.ellipse(m, OVAL_CENTER_512, OVAL_AXES_512, 0, 0, 360, 1, -1)
    return m.astype(bool)


def visible_share(labels: np.ndarray) -> float:
    """Share of the face oval that ParseNet labels as face (FACE_PARTS). About 0.8 to 0.95 on an open face."""
    oval = oval_512()
    return float(np.isin(labels[oval], FACE_PARTS).mean())


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def soft_masks_512(labels: np.ndarray) -> dict:
    """In crop pixels, 0 to 1: the blend mask (where the face layer goes), the edge band (where the
    face layer is the faithful frame whole) and the skin mask for the speck check."""
    face = np.isin(labels, FACE_PARTS).astype(np.uint8)
    hair = (labels == HAIR).astype(np.uint8)
    blend = cv2.GaussianBlur(cv2.dilate(face, _disk(BAND_512)).astype(np.float32), (0, 0), FEATHER_512)
    ring = cv2.dilate(face, _disk(BAND_512)) & (1 - cv2.erode(face, _disk(BAND_512)))
    near_hair = cv2.dilate(hair, _disk(HAIR_REACH_512))
    near_hair[HAIRLINE_BELOW_512:] = 0
    ring &= 1 - near_hair
    band = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), FEATHER_512 / 2)
    # Speck-check skin: face skin only, kept clear of the eyes, brows, lips and nostrils, whose
    # corners and lash ends are real small dark spots (the first run flagged them on 4 photos).
    features = np.isin(labels, FEATURE_PARTS).astype(np.uint8)
    skin = cv2.erode(np.isin(labels, SKIN_PARTS).astype(np.uint8), _disk(3)) & (1 - cv2.dilate(features, _disk(FEATURE_CLEAR_512)))
    return {"blend": np.clip(blend, 0, 1), "band": np.clip(band, 0, 1), "skin": skin.astype(np.float32)}


def _to_frame(m512: np.ndarray, affine: np.ndarray, hw) -> np.ndarray:
    inv = cv2.invertAffineTransform(np.asarray(affine, np.float64))
    h, w = hw
    return cv2.warpAffine(m512.astype(np.float32), inv, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detect_cpu(rgb: np.ndarray) -> list:
    """faces.detect's two detectors on the CPU, for when another job holds the card: RetinaFace (same
    model and shrink), then SCRFD on a CPU onnxruntime session if RetinaFace finds nothing. Returns
    faces.Face objects with box and landmarks in rgb's pixels."""
    import onnxruntime as ort
    from insightface.model_zoo.scrfd import SCRFD

    from . import paths
    bgr = faces._to_bgr8(rgb)
    h, w = bgr.shape[:2]
    shrink = min(1.0, faces.DETECT_MAX_EDGE / max(h, w))
    small = cv2.resize(bgr, (round(w * shrink), round(h * shrink)), interpolation=cv2.INTER_AREA) if shrink < 1 else bgr
    retina = loaders.load_retinaface("cpu")
    with torch.inference_mode():
        dets = retina.detect_faces(small, conf_threshold=faces.DET_SCORE_MIN)
    found = [(d[:4] / shrink, d[5:15].reshape(5, 2) / shrink, float(d[4]), "retinaface") for d in dets]
    if not found:
        sess = ort.InferenceSession(str(paths.SCRFD), providers=["CPUExecutionProvider"])
        det = SCRFD(model_file=str(paths.SCRFD), session=sess, static_shape_sessions=False)
        det.prepare(-1, input_size=faces.SCRFD_INPUT, det_thresh=faces.DET_SCORE_MIN)
        boxes, kps = det.detect(bgr, input_size=faces.SCRFD_INPUT)
        if kps is not None:
            found = [(b[:4], kps[i], float(b[4]), "scrfd") for i, b in enumerate(boxes)]
    return [faces.Face(index=i, box=[round(float(v), 2) for v in b], score=round(sc, 4),
                       landmarks=np.round(lm, 2).tolist(), landmark_source=src, width_px=round(float(b[2] - b[0]), 1))
            for i, (b, lm, sc, src) in enumerate(found)]


def face_masks(rgb: np.ndarray, boxes, device: str = "cuda") -> dict:
    """Detect the faces in rgb (HxWx3 float, frame pixels), match each to a record box, parse it.

    Returns {"blend": HxW, "band": HxW, "skin": HxW (bool), "faces": [per-face info], "labels_512": [...],
    "crops_512": [...]}. A face that is mostly covered, or that no detection matches, gets no
    blend and no skin pixels, and its info says why. device "cuda" (take the GPU lock) or "cpu".
    """
    H, W = rgb.shape[:2]
    det = faces.detect(rgb)[0] if device == "cuda" else detect_cpu(rgb)
    parsenet = loaders.load_parsenet(device)
    blend = np.zeros((H, W), np.float32)
    band = np.zeros((H, W), np.float32)
    skin = np.zeros((H, W), np.float32)
    info, labels_all, crops = [], [], []
    try:
        for i, box in enumerate(boxes):
            cands = [(f, _iou(f.box, box)) for f in det]
            best = max(cands, key=lambda c: c[1]) if cands else (None, 0.0)
            if best[0] is None or best[1] < 0.2:
                info.append({"face": i, "box": [round(float(v), 1) for v in box], "processed": False,
                             "why": "no detection matches the record box (IoU under 0.2)"})
                labels_all.append(None)
                crops.append(None)
                continue
            f = best[0]
            crop = faces.align(rgb, f)
            labels = _parse(crop, parsenet, device)
            share = visible_share(labels)
            entry = {"face": i, "box": [round(float(v), 1) for v in box], "detected_box": f.box,
                     "iou": round(best[1], 3), "visible_share": round(share, 4)}
            labels_all.append(labels)
            crops.append(crop)
            if share < COVERED_BELOW:
                entry.update(processed=False, why=f"mostly covered: {share:.2f} of the face oval reads as face "
                                                  f"(under {COVERED_BELOW})")
                info.append(entry)
                continue
            m = soft_masks_512(labels)
            blend = np.maximum(blend, _to_frame(m["blend"], f.affine, (H, W)))
            band = np.maximum(band, _to_frame(m["band"], f.affine, (H, W)))
            skin = np.maximum(skin, _to_frame(m["skin"], f.affine, (H, W)))
            entry.update(processed=True, face_width_px=round(float(f.box[2] - f.box[0]), 1))
            info.append(entry)
    finally:
        del parsenet
        if device == "cuda":
            gpu.free_gpu()
    return {"blend": np.clip(blend, 0, 1), "band": np.clip(band, 0, 1), "skin": skin > 0.5, "faces": info,
            "labels_512": labels_all, "crops_512": crops}


def overlay(rgb: np.ndarray, blend: np.ndarray, skin: np.ndarray, max_edge: int = 1600) -> np.ndarray:
    """uint8 RGB preview: the blend mask in green, the speck-check skin area outlined in red."""
    h, w = rgb.shape[:2]
    s = min(1.0, max_edge / max(h, w))
    size = (round(w * s), round(h * s))
    img = cv2.resize(np.clip(rgb, 0, 1), size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(blend, size, interpolation=cv2.INTER_AREA)[..., None]
    out = img * (1 - 0.45 * b) + np.array([0.1, 0.9, 0.2], np.float32) * 0.45 * b
    out = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
    sk = cv2.resize(skin.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(sk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 40, 40), 2)
    return out

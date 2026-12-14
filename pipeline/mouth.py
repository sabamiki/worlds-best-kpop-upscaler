"""Mouth state for one face (docs/issue-5-teeth.md, section 1).

analyze_mouth() finds the face (or takes the box it's given), reads the 106
landmarks from insightface's 2d106det model in models\\faces\\insightface, and
returns one of five states: closed, smile-closed, parted, teeth-smile, open.

The state comes from three numbers, all measured in a roll-corrected frame
(the line between the mouth corners is level) and divided by the mouth width:
- open_ratio: how far apart the inner lips are
- corner_lift: how far the corners sit above the middle of the lips (a smile)
- teeth_share: the share of bright, low-saturation pixels inside the inner lips

Landmark layout (checked on data\\test\\astronaut.png, which shows a teeth
smile): points 52 and 61 are the mouth corners. 64 to 71 run along the top of
the opening, 54 to 60 along the bottom. 53 and 56 and 59 sit on the outer lower
lip, so they stay out of the opening measures. Points 52 to 71 are the mouth.

Everything here runs on the card through loaders.onnx_session (CUDA only).
release() drops the cached models.
"""

import math

import cv2
import numpy as np

from . import loaders, paths

LMK_MODEL = paths.MODELS / "faces" / "insightface" / "models" / "buffalo_l" / "2d106det.onnx"

MOUTH_CORNERS = (52, 61)
UPPER_INNER = (63, 64, 66, 71, 67, 68, 70)      # top edge of the opening
LOWER_INNER = (54, 55, 57, 58, 60)              # bottom edge of the opening
INNER_RING = (52, 65, 64, 66, 71, 67, 68, 70, 69, 61, 58, 57, 60, 54, 55)  # inner lip outline, in order
MOUTH_POINTS = tuple(range(52, 72))

# Thresholds. Starting values, tune on real photos.
OPEN_CLOSED = 0.05        # starting value, tune on real photos. Opening under this (over mouth width) reads as lips together
OPEN_WIDE = 0.30          # starting value, tune on real photos. Opening at or over this reads as open (talking, laughing)
SMILE_LIFT = 0.04         # starting value, tune on real photos. Corner lift at or over this reads as a smile
TEETH_SHARE_MIN = 0.12    # starting value, tune on real photos. Teeth share at or over this means teeth show
TEETH_VALUE_MIN = 150     # starting value, tune on real photos. Brightness (0-255) a tooth pixel needs
TEETH_SAT_MAX = 80        # starting value, tune on real photos. Saturation (0-255) a tooth pixel may have at most

DET_SCORE_MIN = 0.5       # starting value, tune on real photos. Detector score the mouth check accepts
DET_INPUT = (640, 640)

_models: dict = {}


def _get_models():
    """The detector and the 106-point landmark model, loaded once and kept until release()."""
    if not _models:
        from insightface.model_zoo.landmark import Landmark

        det = loaders.load_scrfd(DET_SCORE_MIN, DET_INPUT)
        sess = loaders.onnx_session(LMK_MODEL)
        lmk = Landmark(model_file=str(LMK_MODEL), session=sess)
        _models["det"] = det
        _models["lmk"] = lmk
    return _models["det"], _models["lmk"]


def release() -> None:
    """Drop the cached detector and landmark model, and hand the card's cache back."""
    _models.clear()
    from . import gpu
    gpu.free_gpu()


class _FaceBox(dict):
    """The one thing Landmark.get reads from a face is its bbox attribute."""

    def __init__(self, box):
        super().__init__()
        self.bbox = np.asarray(box, dtype=np.float32)


def classify_state(open_ratio: float, corner_lift: float, teeth_share: float) -> str:
    """Pure function: the mouth state from the three measures. No model, no image."""
    if open_ratio < OPEN_CLOSED:
        return "smile-closed" if corner_lift >= SMILE_LIFT else "closed"
    if open_ratio >= OPEN_WIDE:
        return "open"
    if teeth_share >= TEETH_SHARE_MIN:
        return "teeth-smile" if corner_lift >= SMILE_LIFT else "open"
    return "parted"


def crop_mouth(img_rgb_uint8: np.ndarray, mouth_box, pad: float = 0.35) -> np.ndarray:
    """The mouth with pad (a fraction of the box size) on every side, clipped to the image."""
    h, w = img_rgb_uint8.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in mouth_box]
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    cx0, cy0 = max(0, int(math.floor(x0 - px))), max(0, int(math.floor(y0 - py)))
    cx1, cy1 = min(w, int(math.ceil(x1 + px))), min(h, int(math.ceil(y1 + py)))
    return img_rgb_uint8[cy0:cy1, cx0:cx1].copy()


def _largest_box(img_bgr: np.ndarray, bbox=None):
    if bbox is not None:
        return np.asarray(bbox, dtype=np.float32)[:4]
    det, _ = _get_models()
    boxes, _ = det.detect(img_bgr, input_size=DET_INPUT)
    if boxes is None or len(boxes) == 0:
        return None
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return boxes[int(np.argmax(areas)), :4]


def _roll_frame(pts: np.ndarray):
    """Origin at the corners' midpoint, and unit axes: along the corners (u) and down the face (v)."""
    left, right = pts[MOUTH_CORNERS[0]], pts[MOUTH_CORNERS[1]]
    vec = right - left
    length = float(np.hypot(vec[0], vec[1]))
    if length < 1e-6:
        return None
    e1 = vec / length
    e2 = np.array([-e1[1], e1[0]])  # perpendicular, pointing down the face (image y grows downward)
    origin = (left + right) / 2.0
    return origin, e1, e2, length


def _measures(pts: np.ndarray) -> dict:
    frame = _roll_frame(pts)
    if frame is None:
        return {"open_ratio": 0.0, "corner_lift": 0.0, "width": 0.0}
    origin, e1, e2, width = frame
    rel = pts - origin
    v = rel @ e2
    upper = float(np.mean(v[list(UPPER_INNER)]))
    lower = float(np.mean(v[list(LOWER_INNER)]))
    corners = float(np.mean(v[list(MOUTH_CORNERS)]))
    middle = (upper + lower) / 2.0
    return {"open_ratio": max(0.0, (lower - upper) / width),
            "corner_lift": (middle - corners) / width,
            "width": width}


def _teeth_share(img_rgb: np.ndarray, pts: np.ndarray) -> float:
    """Share of bright, low-saturation pixels inside the inner lip outline."""
    h, w = img_rgb.shape[:2]
    ring = np.round(pts[list(INNER_RING)]).astype(np.int32)
    ring[:, 0] = np.clip(ring[:, 0], 0, w - 1)
    ring[:, 1] = np.clip(ring[:, 1], 0, h - 1)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [ring], 1)
    inside = int(mask.sum())
    if inside == 0:
        return 0.0
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    teeth = (hsv[..., 2] >= TEETH_VALUE_MIN) & (hsv[..., 1] <= TEETH_SAT_MAX) & (mask > 0)
    return float(teeth.sum()) / inside


def analyze_mouth(img_rgb_uint8: np.ndarray, bbox=None) -> dict | None:
    """The mouth state for the face in bbox (x0, y0, x1, y1), or the largest face. None if there's no face."""
    img = np.asarray(img_rgb_uint8)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8) if img.dtype.kind == "f" else img.astype(np.uint8)
    img = np.ascontiguousarray(img[..., :3])
    bgr = np.ascontiguousarray(img[..., ::-1])  # insightface models take BGR

    box = _largest_box(bgr, bbox)
    if box is None:
        return None
    _, lmk = _get_models()
    pts = np.asarray(lmk.get(bgr, _FaceBox(box)), dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 72:
        return None
    mouth = pts[list(MOUTH_POINTS)]
    m = _measures(pts)
    share = _teeth_share(img, pts)
    state = classify_state(m["open_ratio"], m["corner_lift"], share)
    lo = mouth.min(axis=0)
    hi = mouth.max(axis=0)
    return {
        "state": state,
        "open_ratio": round(m["open_ratio"], 4),
        "corner_lift": round(m["corner_lift"], 4),
        "teeth_share": round(share, 4),
        "landmarks": pts.astype(np.float32),
        "mouth_box": [round(float(lo[0]), 2), round(float(lo[1]), 2), round(float(hi[0]), 2), round(float(hi[1]), 2)],
    }

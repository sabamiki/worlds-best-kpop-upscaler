"""PP-OCRv5 mobile text detector and recognizer (Paddle's own ONNX files), in onnxruntime and OpenCV.

Detector (DB): the image goes in as Paddle's DetResizeForTest and NormalizeImage do it (BGR, sides
rounded to multiples of 32, ImageNet mean and std on 0-1 values, in BGR channel order as Paddle
does), and the probability map comes back at the same size. DB post-processing, following
inference.yml's PostProcess: threshold 0.3, each connected piece's minimum-area box, the box's mean
probability at least 0.6, then the box grown by area * 1.5 / perimeter on every side (Paddle uses
pyclipper for the polygon offset; a grown rotated rectangle is the same for a box).

The detector runs at several scales (the long side at 960, as inference.yml has it, and larger),
and big frames also in tiles, because a 4x frame shrunk to 960 loses small watermarks.

Recognizer (CTC): each box is cut out straight (perspective warp of the rotated box), resized to
height 48 keeping its shape, values (x / 255 - 0.5) / 0.5 in BGR, and read greedily: best class per
column, repeats merged, blanks dropped. Class 0 is the blank, then inference.yml's character_dict,
then a space (use_space_char, 18,385 classes in all).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml

from . import paths

OCR_DIR = paths.BIG_MODELS / "ocr"
DET_FILE = OCR_DIR / "ppocrv5_mobile_det" / "inference.onnx"
REC_FILE = OCR_DIR / "ppocrv5_mobile_rec" / "inference.onnx"
REC_YML = OCR_DIR / "ppocrv5_mobile_rec" / "inference.yml"

DET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
DET_STD = np.array([0.229, 0.224, 0.225], np.float32)
DB_THRESH = 0.3
DB_BOX_THRESH = 0.6
DB_UNCLIP = 1.5
DB_MIN_SIDE = 3            # boxes thinner than this (detector pixels) are dropped, as Paddle's min_size
REC_H = 48
REC_MAX_W = 3200


@dataclass
class TextBox:
    """One detected line. quad: 4 corner points (x, y) in the image's pixels, clockwise from top-left."""
    quad: np.ndarray
    det_score: float
    text: str = ""
    rec_score: float = 0.0
    info: dict = field(default_factory=dict)

    @property
    def bbox(self):
        x0, y0 = self.quad.min(axis=0)
        x1, y1 = self.quad.max(axis=0)
        return float(x0), float(y0), float(x1), float(y1)

    @property
    def height(self) -> float:
        a, b, c, d = self.quad
        return float(min(np.linalg.norm(d - a), np.linalg.norm(b - a)))


def available() -> tuple[bool, str]:
    missing = [p.name for p in (DET_FILE, REC_FILE, REC_YML) if not p.exists()]
    return (not missing), ("" if not missing else f"OCR files missing under {OCR_DIR}: {missing}")


class Ocr:
    def __init__(self, threads: int = 0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads = threads
        prov = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(str(DET_FILE), so, providers=prov)
        self.rec = ort.InferenceSession(str(REC_FILE), so, providers=prov)
        y = yaml.safe_load(REC_YML.read_text(encoding="utf-8"))
        self.chars = [""] + list(y["PostProcess"]["character_dict"]) + [" "]
        n_out = self.rec.get_outputs()[0].shape[-1]
        if n_out != len(self.chars):
            raise RuntimeError(f"recognizer has {n_out} classes, character list gives {len(self.chars)}")

    # -- detection --------------------------------------------------------------------------------

    def prob_map(self, bgr8: np.ndarray, long_side: int) -> tuple[np.ndarray, float, float]:
        """DB probability map for the image shrunk (or grown) to long_side. Returns (map, sx, sy):
        map pixel (x, y) is image pixel (x * sx, y * sy)."""
        h, w = bgr8.shape[:2]
        r = long_side / max(h, w)
        rh, rw = max(32, int(round(h * r / 32)) * 32), max(32, int(round(w * r / 32)) * 32)
        x = cv2.resize(bgr8, (rw, rh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        x = ((x.astype(np.float32) / 255.0 - DET_MEAN) / DET_STD).transpose(2, 0, 1)[None]
        p = self.det.run(None, {self.det.get_inputs()[0].name: x})[0][0, 0]
        return p, w / rw, h / rh

    @staticmethod
    def db_boxes(prob: np.ndarray, sx: float, sy: float, ox: float = 0, oy: float = 0) -> list[TextBox]:
        bitmap = (prob > DB_THRESH).astype(np.uint8)
        cnts, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts[:1000]:
            rect = cv2.minAreaRect(c)
            if min(rect[1]) < DB_MIN_SIDE:
                continue
            mask = np.zeros_like(bitmap)
            cv2.fillPoly(mask, [c], 1)
            score = float(prob[mask.astype(bool)].mean())
            if score < DB_BOX_THRESH:
                continue
            (cx, cy), (rw, rh), ang = rect
            area, peri = rw * rh, 2 * (rw + rh)
            d = area * DB_UNCLIP / max(1e-6, peri)
            grown = ((cx, cy), (rw + 2 * d, rh + 2 * d), ang)
            if min(grown[1]) < DB_MIN_SIDE + 2:
                continue
            q = order_quad(cv2.boxPoints(grown))
            q[:, 0] = q[:, 0] * sx + ox
            q[:, 1] = q[:, 1] * sy + oy
            out.append(TextBox(q.astype(np.float32), score))
        return out

    def detect(self, bgr8: np.ndarray, long_sides=(960, 1920), tile: int = 0, tile_side: int = 1280) -> list[TextBox]:
        """Boxes from every scale (and from tiles of `tile` image pixels when tile > 0), merged."""
        boxes = []
        for s in long_sides:
            p, sx, sy = self.prob_map(bgr8, s)
            for b in self.db_boxes(p, sx, sy):
                b.info["scale"] = s
                boxes.append(b)
        if tile:
            h, w = bgr8.shape[:2]
            step = int(tile * 0.8)
            for y0 in range(0, max(1, h - tile // 5), step):
                for x0 in range(0, max(1, w - tile // 5), step):
                    t = bgr8[y0:y0 + tile, x0:x0 + tile]
                    if min(t.shape[:2]) < 64:
                        continue
                    p, sx, sy = self.prob_map(t, min(tile_side, max(t.shape[:2]) * 2))
                    for b in self.db_boxes(p, sx, sy, x0, y0):
                        b.info["scale"] = f"tile {tile}"
                        boxes.append(b)
        return merge_boxes(boxes)

    # -- recognition ------------------------------------------------------------------------------

    def read(self, bgr8: np.ndarray, quad: np.ndarray) -> tuple[str, float]:
        """The text in one box of an image, and the mean confidence of its characters (0 when empty)."""
        crop = warp_quad(bgr8, quad)
        if crop is None:
            return "", 0.0
        h, w = crop.shape[:2]
        if h > 1.5 * w:
            crop = np.rot90(crop)
            h, w = w, h
        rw = int(min(REC_MAX_W, max(16, math.ceil(REC_H * w / h))))
        x = cv2.resize(crop, (rw, REC_H), interpolation=cv2.INTER_AREA if h > REC_H else cv2.INTER_CUBIC)
        x = ((x.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        y = self.rec.run(None, {self.rec.get_inputs()[0].name: x})[0][0]
        idx, conf = y.argmax(axis=1), y.max(axis=1)
        text, scores, last = [], [], -1
        for i, c in zip(idx, conf):
            if i != last and i != 0:
                text.append(self.chars[i])
                scores.append(float(c))
            last = i
        return "".join(text), (float(np.mean(scores)) if scores else 0.0)


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1)[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def warp_quad(img: np.ndarray, quad: np.ndarray):
    q = order_quad(quad)
    w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))))
    h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
    if w < 4 or h < 4:
        return None
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, small)


def merge_boxes(boxes: list[TextBox], overlap: float = 0.6) -> list[TextBox]:
    """Drops a box mostly inside a box already kept (the higher detector score is kept first)."""
    kept: list[TextBox] = []
    for b in sorted(boxes, key=lambda t: -t.det_score):
        if all(_iou(b.bbox, k.bbox) < overlap for k in kept):
            kept.append(b)
    return kept


READABLE_CONF = 0.6       # starting value. Mean character confidence for a line that counts as text
READABLE_CONF_SHORT = 0.8    # ...for a line of two characters ("ho" on a mic clip read 0.62, "20" in reddit's hair 0.77)
LOGO_DET = 0.9            # starting value. An unreadable detection this sure, alone on a plain background, is a logo
LOGO_RING_FLAT = 12.0     # starting value. Luma spread (0-255, 10-90 percentile) around it, at most (slide 3's sky logo 8.7, the table clutter 23-28)
LOGO_MIN_CONTRAST = 25.0  # the mark itself stands this far off the ring's median luma
LOGO_MAX_GROW = 6.0       # the whole mark is at most this many times the detected box (slide 3's logo 4x)
MAX_LINE_SHARE = 0.06     # boxes taller than this share of the long edge are the detector's junk at small scales


def letters(s: str) -> str:
    """The letters and digits of a reading (any script), no punctuation or bullets."""
    return "".join(ch for ch in s if ch.isalnum())


def readable(text: str, conf: float) -> bool:
    n = len(letters(text))
    return (n >= 3 and conf >= READABLE_CONF) or (n == 2 and conf >= READABLE_CONF_SHORT)


def logo_box(gray8: np.ndarray, bbox) -> tuple[bool, tuple, dict]:
    """Is this unreadable detection a mark alone on a plain background (a logo in the sky), and if so the
    box of the whole mark? The detector often boxes part of a logo, so the mark is grown to the pieces
    that stand off the background around it."""
    H, W = gray8.shape
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    g = 2.0
    X0, Y0 = int(max(0, x0 - g * bw)), int(max(0, y0 - g * bh))
    X1, Y1 = int(min(W, x1 + g * bw)), int(min(H, y1 + g * bh))
    win = gray8[Y0:Y1, X0:X1].astype(np.float32)
    if win.size < 64:
        return False, bbox, {}
    win = cv2.GaussianBlur(win, (0, 0), max(1.0, 0.03 * min(bw, bh)))   # grain and JPEG noise out
    ring = np.ones(win.shape, bool)
    ring[int(y0 - Y0):int(y1 - Y0), int(x0 - X0):int(x1 - X0)] = False
    med = float(np.median(win[ring]))
    off = np.abs(win - med)
    lo, hi = np.percentile(win[ring], [10, 90])
    # The mark's own pixels sit in the ring too once it's grown, so the spread is measured on the ring
    # pixels that are near the background level.
    calm = ring & (off < LOGO_MIN_CONTRAST)
    spread = float(np.percentile(win[calm], 90) - np.percentile(win[calm], 10)) if calm.sum() > 32 else 255.0
    inner = off[int(y0 - Y0):int(y1 - Y0), int(x0 - X0):int(x1 - X0)]
    contrast = float(np.percentile(inner, 95)) if inner.size else 0.0
    info = {"ring_spread": round(spread, 1), "mark_contrast": round(contrast, 1)}
    if spread > LOGO_RING_FLAT or contrast < LOGO_MIN_CONTRAST:
        return False, bbox, info
    mark = (off >= LOGO_MIN_CONTRAST).astype(np.uint8)
    mark = cv2.morphologyEx(mark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mark, connectivity=8)
    inside = set(np.unique(lab[int(y0 - Y0):int(y1 - Y0), int(x0 - X0):int(x1 - X0)])) - {0}
    if not inside:
        return False, bbox, info
    xs = [stats[i, 0] for i in inside] + [stats[i, 0] + stats[i, 2] for i in inside]
    ys = [stats[i, 1] for i in inside] + [stats[i, 1] + stats[i, 3] for i in inside]
    box = (X0 + min(xs), Y0 + min(ys), X0 + max(xs), Y0 + max(ys))
    grow = (box[2] - box[0]) * (box[3] - box[1]) / max(1.0, bw * bh)
    info["mark_vs_box"] = round(float(grow), 1)
    if grow > LOGO_MAX_GROW:      # the 'mark' runs on into something big: hair against the sky (reddit, 16x)
        return False, bbox, info
    return True, box, info


DETECT_SCALES = (1920,)
DETECT_TILE = 1600


def find_text(o: "Ocr", faithful_bgr8: np.ndarray, input_bgr8: np.ndarray | None, input_aligned: bool) -> dict:
    """Text lines and logos in a photo. Detection runs on the faithful frame; every box is read on the
    faithful frame and on the input (resized to the frame). The reference reading is the input's when the
    input lines up with the frame and reads cleanly, else the faithful frame's.

    Returns {"lines": [...], "logos": [...], "dropped": n} with boxes in frame pixels."""
    H, W = faithful_bgr8.shape[:2]
    boxes = o.detect(faithful_bgr8, DETECT_SCALES, tile=DETECT_TILE)
    gray8 = cv2.cvtColor(faithful_bgr8, cv2.COLOR_BGR2GRAY)
    lines, logos, dropped = [], [], 0
    for b in boxes:
        tf, cf = o.read(faithful_bgr8, b.quad)
        ti, ci = o.read(input_bgr8, b.quad) if input_bgr8 is not None else ("", 0.0)
        rec = {"quad": [[round(float(x), 1), round(float(y), 1)] for x, y in b.quad], "bbox": [round(v) for v in b.bbox],
               "det": round(b.det_score, 3), "faithful": tf, "faithful_conf": round(cf, 3), "input": ti,
               "input_conf": round(ci, 3)}
        if input_aligned and readable(ti, ci):
            rec.update(reference=ti, reference_from="input")
        elif readable(tf, cf):
            rec.update(reference=tf, reference_from="faithful frame" + ("" if input_aligned else " (input doesn't line up)"))
        if "reference" in rec:
            lines.append(rec)
            continue
        if b.det_score >= LOGO_DET and b.height <= MAX_LINE_SHARE * max(H, W):
            ok, box, info = logo_box(gray8, b.bbox)
            if ok:
                logos.append({**rec, "logo_box": [int(v) for v in box], **info})
                continue
        dropped += 1
    return {"lines": lines, "logos": logos, "dropped": dropped, "detections": len(boxes)}


def norm_text(s: str) -> str:
    """Case and whitespace tolerant form for comparing readings."""
    return re.sub(r"\s+", "", s).casefold()


def same_text(a: str, b: str) -> bool:
    return norm_text(a) == norm_text(b)

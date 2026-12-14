"""Contact sheets for one batch of photos (docs/issue-1-update.md, the sheet rule).

make_sheet(photos, out_dir, title) writes two files into out_dir:

- contact-sheet.html: one self-contained page. Each photo gets a row of full
  images, every version at the same displayed width, then one crop row per
  region (face, hair, background, mouth). Each crop is shown at 100% of its
  own version's pixels. The images are embedded as base64 JPEG, so the page
  opens on a phone without its neighbour files.
- contact-sheet.jpg: the same layout as one tall JPEG for a quick look. It
  stays under JPEG_LIMIT_BYTES by stepping the quality down first and then
  the size.

A region is the same scene box in every version, mapped by each version's
scale. A crop whose largest side would pass CROP_MAX_PX in the largest
version is cut to the middle of its box, and the sheet says so.

Nothing here imports torch, so the sheet can be built after the GPU stages.
"""

import base64
import hashlib
import html as html_lib
import time
from pathlib import Path

import cv2
import numpy as np

from . import imgio
from .upscayl import read_any

FULL_WIDTH = 640          # displayed width of every full image in the full-image row
CROP_MAX_PX = 1024        # largest side of a crop in the largest version before it is cut to its middle
HTML_JPEG_QUALITY = 85
JPEG_LIMIT_BYTES = 25_000_000
JPEG_QUALITIES = (85, 75, 65, 55)
REGION_ORDER = ("face", "hair", "background", "mouth")
REGION_LABELS = {"face": "face", "hair": "hair", "background": "background", "mouth": "mouth (teeth)"}
# Columns, left to right. A version whose file is missing is left out.
VERSION_ORDER = ("original", "Upscayl", "noface", "noface-oled", "faithful", "cf50", "cf50-oled", "oled",
                 "seedvr2", "seedvr2-oled", "seedvr2-detail", "seedvr2-detail-oled")
ALIASES = {"no-face": "noface", "no face stage": "noface", "oled-style": "oled"}  # older labels
VERSION_FILES = ("noface", "noface-oled", "faithful", "cf50", "cf50-oled", "oled", "seedvr2", "seedvr2-oled", "seedvr2-detail", "seedvr2-detail-oled")
MAX_SIDE = 65000          # JPEG's limit on either side
# Crop rows kept at each step of the JPEG ladder: background goes first, then hair. Face and mouth stay.
DROP_LEVELS = (REGION_ORDER, ("face", "hair", "mouth"), ("face", "mouth"))
READ_TRIES = 2            # a version file that won't read is tried once more before it's left out
READ_RETRY_S = 2.0
PARTIAL = "-partial"      # added to the page signature when a file was left out, so the next run rebuilds
_GAP = 8
NOTE_BAR_WIDTH = 2000    # title, note and footer bars; the sheet pads every row to the widest block
_LABEL_H = 28


# -- helpers ---------------------------------------------------------------------

def _to8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    return np.clip(arr.astype(np.float32) * (255.0 / 65535.0) + 0.5, 0, 255).astype(np.uint8)


def _clip_box(box, W: int, H: int):
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = max(0.0, min(x0, W)), max(0.0, min(x1, W))
    y0, y1 = max(0.0, min(y0, H)), max(0.0, min(y1, H))
    return [x0, y0, x1, y1]


def default_boxes(face_box, W: int, H: int):
    """A hair box above the face and a background box in a corner clear of the face.

    Returns (hair_box, background_box) in the original's pixels, or None for a box that doesn't fit.
    """
    if face_box is None:
        return None, None
    x0, y0, x1, y1 = (float(v) for v in face_box)
    fw, fh = x1 - x0, y1 - y0
    hair = _clip_box([x0 - 0.25 * fw, y0 - 0.7 * fh, x1 + 0.25 * fw, y0 + 0.2 * fh], W, H)
    hair = hair if (hair[2] - hair[0] >= 8 and hair[3] - hair[1] >= 8) else None

    side = 0.3 * min(W, H)
    near = [x0 - 0.1 * fw, y0 - 0.7 * fh, x1 + 0.1 * fw, y1 + 0.1 * fh]
    corners = [[0, 0, side, side], [W - side, 0, W, side], [0, H - side, side, H], [W - side, H - side, W, H]]
    bg = None
    for c in corners:
        overlap = max(0.0, min(c[2], near[2]) - max(c[0], near[0])) * max(0.0, min(c[3], near[3]) - max(c[1], near[1]))
        if overlap == 0.0:
            bg = [float(v) for v in c]
            break
    return hair, bg


def _version_scale(v_hw, o_hw):
    return v_hw[1] / o_hw[1], v_hw[0] / o_hw[0]  # sx, sy


def _plan_region(box, o_hw, versions: dict):
    """The scene box in original pixels, cut to CROP_MAX_PX in the largest version. Returns the box and its note."""
    x0, y0, x1, y1 = (float(v) for v in box)
    k_max = max(max(_version_scale(hw, o_hw)) for hw in versions.values())
    side = max(x1 - x0, y1 - y0) * k_max
    cut = None
    if side > CROP_MAX_PX:
        f = CROP_MAX_PX / side
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw_, hh_ = (x1 - x0) * f / 2, (y1 - y0) * f / 2
        x0, x1, y0, y1 = cx - hw_, cx + hw_, cy - hh_, cy + hh_
        cut = round(f, 3)
    return [x0, y0, x1, y1], cut


def _crop(img: np.ndarray, box, o_hw, v_hw):
    """The box in original pixels, mapped into this version's pixels and cropped at 100%."""
    sx, sy = _version_scale(v_hw, o_hw)
    x0, y0, x1, y1 = box
    X0, Y0 = int(max(0, round(x0 * sx))), int(max(0, round(y0 * sy)))
    X1, Y1 = int(min(v_hw[1], round(x1 * sx))), int(min(v_hw[0], round(y1 * sy)))
    if X1 <= X0 or Y1 <= Y0:
        return np.full((8, 8, 3), 40, np.uint8)
    return np.ascontiguousarray(img[Y0:Y1, X0:X1])


def _jpeg_bytes(rgb8: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb8[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def _fit_width(rgb8: np.ndarray, w: int) -> np.ndarray:
    h0, w0 = rgb8.shape[:2]
    h = max(1, round(h0 * w / w0))
    interp = cv2.INTER_AREA if w < w0 else cv2.INTER_CUBIC
    return cv2.resize(rgb8, (w, h), interpolation=interp)


def _bar(text: str, width: int) -> np.ndarray:
    bar = np.full((_LABEL_H, max(width, 1), 3), 30, np.uint8)
    cv2.putText(bar, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def _label(img: np.ndarray, text: str) -> np.ndarray:
    return np.vstack([_bar(text, img.shape[1]), img])


def _row(cells: list[np.ndarray]) -> np.ndarray:
    h = max(c.shape[0] for c in cells)
    w = sum(c.shape[1] for c in cells) + _GAP * (len(cells) - 1)
    out = np.full((h, w, 3), 20, np.uint8)
    x = 0
    for c in cells:
        out[:c.shape[0], x:x + c.shape[1]] = c
        x += c.shape[1] + _GAP
    return out


def _stack(blocks: list[np.ndarray], gap: int = 2 * _GAP) -> np.ndarray:
    w = max(b.shape[1] for b in blocks)
    parts = []
    for b in blocks:
        pad = np.full((b.shape[0], w, 3), 20, np.uint8)
        pad[:, :b.shape[1]] = b
        parts += [pad, np.full((gap, w, 3), 20, np.uint8)]
    return np.vstack(parts[:-1])


# -- the sheet --------------------------------------------------------------------

def version_files(folder, name: str) -> dict:
    """label -> path for each version of one photo that exists in folder, using the sheet labels."""
    folder = Path(folder)
    return {label: str(folder / f"{name}_{label}.png") for label in VERSION_FILES
            if imgio.exists(folder / f"{name}_{label}.png")}


def _photo_files(photo: dict) -> list:
    """(label, path) for every version of one photo whose file exists, labels mapped with ALIASES."""
    files = [("original", photo["original"])]
    if photo.get("upscayl"):
        files.append(("Upscayl", photo["upscayl"]))
    for label, path in (photo.get("ours") or {}).items():
        files.append((ALIASES.get(label, label), path))
    return [(label, str(path)) for label, path in files if imgio.exists(path)]


def _read_version(path: str, unreadable: list, log=print):
    """read_any, tried READ_TRIES times. None when the file still won't read, with a log line and the
    file added to unreadable. One bad PNG (2026-12-01: a libpng IDAT CRC error on a complete file)
    then costs one column instead of the whole sheet."""
    err = None
    for attempt in range(READ_TRIES):
        try:
            return read_any(path)
        except (ValueError, OSError) as e:
            err = e
            if attempt + 1 < READ_TRIES:
                time.sleep(READ_RETRY_S)
    log(f"sheet: left out {path}, it didn't read after {READ_TRIES} tries ({type(err).__name__}: {err})")
    unreadable.append(str(path))
    return None


def _load_versions(photo: dict, unreadable: list | None = None) -> dict:
    """Every version of one photo as an array, in VERSION_ORDER. A version whose file is missing or won't read is left out."""
    order = {k: i for i, k in enumerate(VERSION_ORDER)}
    files = sorted(_photo_files(photo), key=lambda kp: (order.get(kp[0], len(order)), kp[0]))
    unreadable = [] if unreadable is None else unreadable
    arrays = {}
    for label, path in files:
        arr = _read_version(path, unreadable)
        if arr is not None:
            arrays[label] = arr
    return arrays


def _build_photo(photo: dict, unreadable: list | None = None):
    """Loads and lays out one photo. Returns the parts the HTML and the JPEG both use, or None when the
    original won't read (the photo is left off the sheet)."""
    arrays = _load_versions(photo, unreadable)
    if "original" not in arrays:
        return None
    o_hw = arrays["original"].shape[:2]
    hws = {label: a.shape[:2] for label, a in arrays.items()}
    boxes = {"face": photo.get("face_box"), "hair": photo.get("hair_box"),
             "background": photo.get("bg_box"), "mouth": photo.get("mouth_box")}
    regions = {}
    for name in REGION_ORDER:
        if boxes.get(name) is None:
            continue
        box, cut = _plan_region(boxes[name], o_hw, hws)
        regions[name] = {"box": [round(v, 1) for v in box], "cut": cut, "crops": {}}
        for label, arr in arrays.items():
            crop = _crop(arr, box, o_hw, hws[label])
            regions[name]["crops"][label] = _to8(crop)
    fulls = {label: _fit_width(_to8(a), FULL_WIDTH) for label, a in arrays.items()}
    sizes = {label: [int(hw[1]), int(hw[0])] for label, hw in hws.items()}
    return {"name": photo["name"], "notes": photo.get("notes", ""), "sizes": sizes,
            "fulls": fulls, "regions": regions, "labels": list(arrays)}


def _html_page(built: list[dict], title: str, footer=(), signature: str = "") -> str:
    parts = [f"""<!doctype html>
<!-- sheet-signature {signature} -->
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_lib.escape(title)}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 0 16px; background: #141414; color: #eee; }}
h1 {{ font-size: 20px; }} h2 {{ font-size: 17px; margin-top: 28px; }}
.row {{ display: flex; gap: 8px; overflow-x: auto; align-items: flex-start; padding-bottom: 6px; }}
figure {{ margin: 0; flex: 0 0 auto; }}
figcaption {{ font-size: 12px; color: #aaa; padding: 2px 0 6px; }}
img {{ display: block; max-width: none; }}
.crop img {{ image-rendering: auto; }}
.note {{ font-size: 13px; color: #bbb; }}
</style></head><body>
<h1>{html_lib.escape(title)}</h1>
<p class="note">Full images share one displayed width. Crop rows show each version at 100% of its own pixels. A crop marked "cut" shows the middle of its box, because the full box would pass {CROP_MAX_PX} px in the largest version.</p>
"""]
    for line in footer:
        parts.append('<p class="note">' + html_lib.escape(line) + '</p>' + chr(10))
    for b in built:
        parts.append(f"<h2>{html_lib.escape(b['name'])}</h2>\n")
        if b["notes"]:
            parts.append(f'<p class="note">{html_lib.escape(b["notes"])}</p>\n')
        parts.append('<div class="row">\n')
        for label in b["labels"]:
            w, h = b["sizes"][label]
            parts.append(_figure(b["fulls"][label], f"{label}: {w} x {h} px", "full"))
        parts.append("</div>\n")
        for name, reg in b["regions"].items():
            cut_note = f" (cut to {reg['cut']:.3f} of the box)" if reg["cut"] else ""
            parts.append(f'<div class="note">{REGION_LABELS[name]}{cut_note}</div>\n<div class="row crop">\n')
            for label in b["labels"]:
                crop = reg["crops"][label]
                parts.append(_figure(crop, f"{label}: {crop.shape[1]} x {crop.shape[0]} px", "crop"))
            parts.append("</div>\n")
    parts.append("</body></html>\n")
    return "".join(parts)


def _figure(rgb8: np.ndarray, caption: str, kind: str) -> str:
    data = base64.b64encode(_jpeg_bytes(rgb8, HTML_JPEG_QUALITY)).decode("ascii")
    return (f'<figure class="{kind}"><img src="data:image/jpeg;base64,{data}" '
            f'alt="{html_lib.escape(caption)}"><figcaption>{html_lib.escape(caption)}</figcaption></figure>\n')


def _jpeg_grid(built: list[dict], title: str, footer=(), keep=REGION_ORDER) -> np.ndarray:
    """One tall image: per photo, the full-image row, then one 100% crop row per region in keep."""
    blocks = [_bar(title, NOTE_BAR_WIDTH)] + [_bar(line, NOTE_BAR_WIDTH) for line in footer]
    for b in built:
        cells = [_label(b["fulls"][label], f"{label} {b['sizes'][label][0]}x{b['sizes'][label][1]}")
                 for label in b["labels"]]
        blocks.append(_bar(b["name"], NOTE_BAR_WIDTH))
        if b["notes"]:
            blocks.append(_bar(b["notes"], NOTE_BAR_WIDTH))
        blocks.append(_row(cells))
        for name, reg in b["regions"].items():
            if name not in keep:
                continue
            crow = [_label(reg["crops"][label], f"{REGION_LABELS[name]} {label}") for label in b["labels"]]
            blocks.append(_row(crow))
    return _stack(blocks, gap=_GAP)


def _shrink_to_limit(build) -> tuple[bytes, dict]:
    """The JPEG under JPEG_LIMIT_BYTES. Crop rows go first (DROP_LEVELS), then the quality, then the size.

    build(keep) returns the canvas with the crop rows in keep. A side over MAX_SIDE is never written.
    """
    tried = []
    data, scale, q = b"", 1.0, JPEG_QUALITIES[-1]
    for keep in DROP_LEVELS:
        canvas = build(keep)
        for scale in (1.0, 0.8, 0.65, 0.5):
            if scale == 1.0:
                img = canvas
            else:
                img = cv2.resize(canvas, (max(1, round(canvas.shape[1] * scale)),
                                          max(1, round(canvas.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            if max(img.shape[:2]) > MAX_SIDE:
                continue
            for q in JPEG_QUALITIES:
                data = _jpeg_bytes(img, q)
                tried.append({"rows": list(keep), "scale": scale, "quality": q, "bytes": len(data)})
                if len(data) <= JPEG_LIMIT_BYTES:
                    return data, {"scale": scale, "quality": q, "bytes": len(data),
                                  "size": [img.shape[1], img.shape[0]], "rows": list(keep), "tried": tried}
        del canvas
    return data, {"scale": scale, "quality": q, "bytes": len(data), "rows": list(DROP_LEVELS[-1]),
                  "tried": tried, "over_limit": True}


def _signature(photos: list[dict], footer) -> str:
    """Which files and footer lines the sheet shows. A change here rebuilds the sheet even when nothing is newer."""
    lines = []
    for p in photos:
        lines.append(p["name"])
        lines += [f"{label}={path}" for label, path in _photo_files(p)]
    lines += list(footer)
    return hashlib.sha1("\n".join(lines).encode("utf-8")).hexdigest()


def _up_to_date(html_path: Path, jpg_path: Path, photos: list[dict], signature: str) -> bool:
    """True when both files exist, the signature matches and no version file is newer than the sheet."""
    if not (html_path.exists() and jpg_path.exists()):
        return False
    with open(html_path, encoding="utf-8", errors="replace") as f:
        head = f.read(4096)
    if f"sheet-signature {signature} -->" not in head:  # whole, so a "-partial" page never matches
        return False
    sheet_time = min(html_path.stat().st_mtime, jpg_path.stat().st_mtime)
    newest = max((Path(imgio.resolve(path)).stat().st_mtime for p in photos for _, path in _photo_files(p)), default=0.0)
    return newest <= sheet_time


def make_sheet(photos: list[dict], out_dir, title: str, footer=()) -> dict:
    """Write contact-sheet.html and contact-sheet.jpg into out_dir. Returns what was written and how big.

    photos: dicts with name, original, upscayl, ours {label: path}, face_box, hair_box,
    bg_box, mouth_box (each [x0, y0, x1, y1] in the ORIGINAL's pixels, or None), notes.
    The sheet is rebuilt unless both files are current: same versions, same footer, and no
    version file newer than the sheet.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    html_path = out / "contact-sheet.html"
    jpg_path = out / "contact-sheet.jpg"
    signature = _signature(photos, footer)
    if _up_to_date(html_path, jpg_path, photos, signature):
        return {"skipped": True, "html": str(html_path), "html_bytes": html_path.stat().st_size,
                "jpeg": {"path": str(jpg_path), "bytes": jpg_path.stat().st_size, "quality": None, "scale": None},
                "regions": {}}
    built, unreadable = [], []
    for p in photos:
        b = _build_photo(p, unreadable)
        if b is not None:
            built.append(b)
    if unreadable:
        footer = list(footer) + [f"Left out, the file didn't read: {path}" for path in unreadable]
        signature += PARTIAL
    if not built:
        print(f"sheet: nothing to show in {out}, no original read")
        return {"html": str(html_path), "html_bytes": 0, "unreadable": unreadable, "regions": {},
                "jpeg": {"path": str(jpg_path), "bytes": 0, "quality": None, "scale": None}}
    page = _html_page(built, title, footer, signature)
    html_path.write_text(page, encoding="utf-8")

    jpeg_bytes, jpeg_info = _shrink_to_limit(lambda keep: _jpeg_grid(built, title, footer, keep))
    jpg_path.write_bytes(jpeg_bytes)
    regions = {b["name"]: {n: {"box": r["box"], "cut": r["cut"]} for n, r in b["regions"].items()} for b in built}
    return {"html": str(html_path), "html_bytes": html_path.stat().st_size, "unreadable": unreadable,
            "jpeg": {"path": str(jpg_path), **jpeg_info}, "regions": regions}

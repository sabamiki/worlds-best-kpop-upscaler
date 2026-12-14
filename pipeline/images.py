"""Reading photos, writing 16-bit PNGs, and the contact sheet."""

import struct
import zlib
from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path) -> tuple[np.ndarray, dict]:
    """HxWx3 float32 RGB in [0, 1], plus format, bit depth and the raw EXIF block (if any).

    JPEG and HEIC go through Pillow with the EXIF rotation applied. PNG and
    TIFF go through OpenCV so 16-bit files keep their precision.
    """
    from PIL import Image, ImageOps

    from . import imgio
    path = imgio.resolve(path)   # a compacted results PNG reads as its .jpg or .heic
    with imgio.open_result(path) as im:
        fmt = im.format
        exif = im.info.get("exif")
    meta = {"format": fmt, "exif_bytes": len(exif) if exif else 0}
    if fmt in ("PNG", "TIFF"):
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(f"OpenCV couldn't read {path}")
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        arr = arr[..., :3]
        meta["bit_depth"] = 16 if arr.dtype == np.uint16 else 8
        rgb = arr[..., ::-1].astype(np.float32) / (65535.0 if arr.dtype == np.uint16 else 255.0)
    else:
        if fmt == "HEIF":
            import pillow_heif
            pillow_heif.register_heif_opener()
        with imgio.open_result(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            rgb = np.asarray(im, dtype=np.float32) / 255.0
        meta["bit_depth"] = 8
    return np.ascontiguousarray(rgb), {**meta, "_exif": exif}


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def write_png16(path: Path, rgb: np.ndarray, exif: bytes | None = None) -> None:
    """16-bit RGB PNG. When exif is given, it goes in an eXIf chunk right after the header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (np.clip(rgb, 0, 1) * 65535.0 + 0.5).astype(np.uint16)[..., ::-1]
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(arr))
    if not ok:
        raise RuntimeError(f"couldn't encode {path}")
    data = buf.tobytes()
    if exif:
        if exif.startswith(b"Exif\x00\x00"):
            exif = exif[6:]  # the PNG chunk holds the TIFF block without the JPEG prefix
        end_of_header = 8 + 4 + 4 + 13 + 4  # signature, then the IHDR chunk
        data = data[:end_of_header] + _png_chunk(b"eXIf", exif) + data[end_of_header:]
    path.write_bytes(data)


def write_png8(path: Path, rgb: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.ascontiguousarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1]))


# -- contact sheet ----------------------------------------------------------------

def _fit(img: np.ndarray, size: int) -> np.ndarray:
    """Resize so the longer edge is size px, area filter down and Lanczos up."""
    h, w = img.shape[:2]
    f = size / max(h, w)
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_LANCZOS4
    return cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=interp)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((28, img.shape[1], 3), 30, dtype=np.uint8)  # OpenCV 5 draws text on 8-bit only
    cv2.putText(bar, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar.astype(np.float32) / 255.0, img])


def _pad_to(img: np.ndarray, w: int, h: int) -> np.ndarray:
    out = np.full((h, w, 3), 0.2, dtype=np.float32)
    out[:img.shape[0], :img.shape[1]] = img
    return out


def _row(panels: list[tuple[str, np.ndarray]], size: int) -> np.ndarray:
    tiles = [_label(_fit(np.clip(p, 0, 1).astype(np.float32), size), name) for name, p in panels]
    h = max(t.shape[0] for t in tiles)
    gap = np.full((h, 8, 3), 0.2, dtype=np.float32)
    parts = []
    for t in tiles:
        parts += [_pad_to(t, size, h), gap]
    return np.hstack(parts[:-1])


def contact_sheet(rows: list[list[tuple[str, np.ndarray]]], size: int = 640) -> np.ndarray:
    """Rows of labelled panels, every panel fitted to size px. Returns HxWx3 float32."""
    built = [_row(r, size) for r in rows]
    width = max(r.shape[1] for r in built)
    gap = np.full((10, width, 3), 0.2, dtype=np.float32)
    parts = []
    for r in built:
        parts += [_pad_to(r, width, r.shape[0]), gap]
    return np.vstack(parts[:-1])

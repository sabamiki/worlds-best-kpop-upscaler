"""Upscayl baseline, run on the same photos as ours at the same factor.

upscayl-bin.exe with upscayl-standard-4x. That model is 4x only, so the
binary always runs at 4x. A 2x or 1x target is a Lanczos resize of the 4x
file, the same resize our faithful branch uses (lanczos_resize below), so
both sides end at the same size.

Nothing here imports torch. Upscayl runs on the card through Vulkan, so
call it between torch stages, not inside one.
"""

import struct
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import imgio, paths

UPSCAYL_ROOT = paths.MODELS / "baselines" / "upscayl" / "resources"
UPSCAYL_BIN = UPSCAYL_ROOT / "bin" / "upscayl-bin.exe"
UPSCAYL_MODELS = UPSCAYL_ROOT / "models"
UPSCAYL_MODEL = "upscayl-standard-4x"
NATIVE_SCALE = 4
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def png_size(path) -> tuple[int, int]:
    """Width and height from the IHDR chunk. The file is not decoded. A results PNG that was compacted to a
    .jpg or .heic gives its size from that file's header instead."""
    if not Path(path).exists() and imgio.resolve(path) != Path(path):
        with imgio.open_result(path) as im:
            return im.size
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"{path} is not a PNG")
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def read_any(path) -> np.ndarray:
    """RGB array, uint8 or uint16 as the file has it. Goes through imdecode, so Unicode paths work on Windows."""
    path = imgio.resolve(path)   # a results PNG that was compacted reads as its .jpg or .heic
    if path.suffix.lower() == ".heic":
        arr = imgio.imread(path, cv2.IMREAD_UNCHANGED)
    else:
        arr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"OpenCV couldn't read {path}")
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(arr[..., 2::-1][..., :3])  # BGR(A) to RGB


def write_any(path, rgb: np.ndarray) -> None:
    """Write an RGB uint8 or uint16 array as PNG (16-bit PNG for uint16)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError(f"couldn't encode {path}")
    buf.tofile(str(path))


def lanczos_resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Antialiased Lanczos resize (Pillow). uint8 stays uint8; float32 in [0, 1] stays float32.

    cv2's INTER_LANCZOS4 doesn't prefilter when it shrinks, so fine stripes can
    alias. Pillow's Lanczos scales its kernel to the output size.
    """
    if img.dtype == np.uint8:
        return np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize((w, h), Image.LANCZOS))
    if img.dtype != np.float32:
        raise TypeError(f"lanczos_resize takes uint8 or float32, not {img.dtype}")
    out = np.empty((h, w, img.shape[2]), dtype=np.float32)
    for c in range(img.shape[2]):
        plane = Image.fromarray(np.ascontiguousarray(img[..., c]), mode="F")
        out[..., c] = np.asarray(plane.resize((w, h), Image.LANCZOS), dtype=np.float32)
    return out


def run_upscayl(src_path, out_path, scale: int = 4, timeout: float = 3600) -> dict:
    """Upscale src_path with upscayl-standard-4x and write out_path (8-bit PNG).

    scale is 4, 2 or 1. The binary runs at 4x, and a smaller scale is a Lanczos
    resize of that file. Returns what ran and the seconds it took. Raises when
    the binary fails or its output isn't exactly 4x the input.
    """
    if scale not in (1, 2, 4):
        raise ValueError(f"scale must be 1, 2 or 4, not {scale}")
    src, out = Path(src_path).resolve(), Path(out_path).resolve()  # the binary runs from its own folder
    if not src.exists():
        raise FileNotFoundError(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not UPSCAYL_BIN.exists():
        raise FileNotFoundError(UPSCAYL_BIN)

    from PIL import Image as _PIL
    with _PIL.open(src) as im:
        w0, h0 = im.size  # header only, so the photo isn't decoded here
    raw = out if scale == NATIVE_SCALE else out.with_name(out.stem + ".x4-raw.png")

    cmd = [str(UPSCAYL_BIN), "-i", str(src), "-o", str(raw), "-n", UPSCAYL_MODEL,
           "-s", str(NATIVE_SCALE), "-m", str(UPSCAYL_MODELS), "-f", "png"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout,
                          cwd=str(UPSCAYL_BIN.parent), creationflags=_NO_WINDOW)
    run_seconds = time.perf_counter() - t0
    if proc.returncode != 0 or not raw.exists():
        text = (proc.stderr or b"") + b"\n" + (proc.stdout or b"")
        tail = text.decode("utf-8", errors="replace").encode("ascii", "backslashreplace").decode().strip().splitlines()[-5:]
        raise RuntimeError(f"upscayl-bin exit {proc.returncode}, output exists {raw.exists()}: {' | '.join(tail)}")

    got = png_size(raw)
    if got != (w0 * NATIVE_SCALE, h0 * NATIVE_SCALE):
        raise RuntimeError(f"upscayl output {got} is not {NATIVE_SCALE}x the input {(w0, h0)}")

    resize_seconds = 0.0
    if scale != NATIVE_SCALE:
        t1 = time.perf_counter()
        img = read_any(raw)
        small = lanczos_resize(img, w0 * scale, h0 * scale)
        del img
        write_any(out, small)
        del small
        raw.unlink()
        resize_seconds = time.perf_counter() - t1

    final_w, final_h = png_size(out)
    return {
        "tool": "upscayl-bin.exe",
        "model": UPSCAYL_MODEL,
        "native_scale": NATIVE_SCALE,
        "scale": scale,
        "input_size": [w0, h0],
        "output_size": [final_w, final_h],
        "bit_depth": 8,
        "seconds": round(run_seconds, 3),
        "resize_seconds": round(resize_seconds, 3),
        "file": str(out),
    }

"""Ultra HDR gain-map JPEG from one graded 16-bit image.

The SDR base is the graded image itself, so the file looks normal in any
viewer. The HDR rendition is the same image with its highlights lifted in
linear light. Skin and midtones stay where they are, and the gain map carries
only the extra brightness, so an HDR screen shows the LED dots and sparkles
brighter than SDR white and everything else matches.

The encode is Google's libultrahdr sample app (v2.0.2). Build it with
tools\\build-libultrahdr.cmd. Formats used, all through the app's raw inputs:

- HDR intent: linear float16 RGBA (app -a 4 -t 0), BT.709 primaries (-C 0).
  Linear light keeps the lift exact, with no PQ or HLG rounding. In libultrahdr
  1.0 means 203 nits, the SDR white it assumes.
- SDR intent: raw 8-bit RGBA sRGB (app -b 3), BT.709 (-c 0).

Nothing here downloads anything. If the app is missing, the call fails with a
message that names the build script.
"""

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from . import paths

UHDR_ROOT = paths.ROOT / "third_party" / "libultrahdr-build"
UHDR_APP = UHDR_ROOT / "ultrahdr_app.exe"
HDR_TMP = paths.ROOT / "data" / "tmp" / "hdr"

SDR_WHITE_NITS = 203.0
PEAK_NITS_MAX = 10000.0
# Biggest headroom that still fits the app's peak limit (-L must stay at or under 10000 nits).
MAX_HEADROOM_STOPS = float(np.log2(PEAK_NITS_MAX / SDR_WHITE_NITS))
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_BT709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """sRGB transfer curve to linear light. Input and output are float32 in 0-1."""
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _mask_01(mask, shape: tuple[int, int]) -> np.ndarray:
    """A highlight mask as float32 in 0-1. Bool is 0 or 1, uint8 is 0-255, anything else is taken as 0-1."""
    m = np.asarray(mask)
    if m.shape != shape:
        raise ValueError(f"highlight_mask is {m.shape}, the image is {shape}")
    if m.dtype == bool:
        return m.astype(np.float32)
    if m.dtype == np.uint8:
        return m.astype(np.float32) / 255.0
    return np.clip(m.astype(np.float32), 0.0, 1.0)


def make_ultrahdr(
    sdr_rgb16: np.ndarray,
    out_path,
    headroom_stops: float = 2.5,
    highlight_mask=None,
    *,
    knee: float = 0.7,
    quality: int = 95,
    gainmap_quality: int = 95,
) -> dict:
    """Write an Ultra HDR JPEG whose highlights reach 2^headroom_stops over SDR white.

    sdr_rgb16: uint16 HxWx3, sRGB encoded, already graded. It is the SDR base.
    headroom_stops: how many stops the brightest highlights get above SDR white.
    highlight_mask: optional HxW (bool, uint8 0-255, or float 0-1). The lift is
        only applied where it is set, for LED lights and sparkles. None lifts by
        luminance alone.
    knee: linear luminance where the lift starts. Below it nothing changes. It
        ramps up smoothly to the full lift at SDR white.
    quality, gainmap_quality: JPEG quality for the base and for the gain map.

    Returns {"path", "headroom_stops", "seconds", "bytes", "app_args"}. "path" is
    a string. "app_args" is the command line without the app itself.
    """
    sdr16 = np.asarray(sdr_rgb16)
    if sdr16.dtype != np.uint16 or sdr16.ndim != 3 or sdr16.shape[2] != 3:
        raise ValueError("sdr_rgb16 must be a uint16 HxWx3 array")
    headroom = float(headroom_stops)
    if not 0.0 < headroom <= MAX_HEADROOM_STOPS:
        raise ValueError(f"headroom_stops must be in (0, {MAX_HEADROOM_STOPS:.2f}], got {headroom}")
    if not 0.0 <= knee < 1.0:
        raise ValueError("knee must be in [0, 1)")
    if not UHDR_APP.exists():
        raise FileNotFoundError(f"{UHDR_APP} is missing. Run tools\\build-libultrahdr.cmd first.")

    h, w = sdr16.shape[:2]

    # Lift the highlights in linear light, by luminance, with a smooth ramp.
    srgb = sdr16.astype(np.float32) * np.float32(1.0 / 65535.0)
    lin = srgb_to_linear(srgb)
    luma = lin @ _BT709_LUMA
    ramp = np.clip((luma - knee) / (1.0 - knee), 0.0, 1.0)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)
    if highlight_mask is not None:
        ramp = ramp * _mask_01(highlight_mask, (h, w))
    gain = np.exp2(headroom * ramp).astype(np.float32)
    hdr_lin = lin * gain[..., None]

    hdr_rgba = np.empty((h, w, 4), dtype=np.float16)
    hdr_rgba[..., :3] = hdr_lin
    hdr_rgba[..., 3] = 1.0

    sdr_rgba = np.empty((h, w, 4), dtype=np.uint8)
    sdr_rgba[..., :3] = np.rint(sdr16.astype(np.float32) / 257.0).astype(np.uint8)
    sdr_rgba[..., 3] = 255

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    HDR_TMP.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="uhdr_", dir=HDR_TMP))
    try:
        hdr_file = work / "hdr_linear_rgba16f.raw"
        sdr_file = work / "sdr_srgb_rgba8888.raw"
        hdr_file.write_bytes(np.ascontiguousarray(hdr_rgba).tobytes())
        sdr_file.write_bytes(np.ascontiguousarray(sdr_rgba).tobytes())
        del hdr_rgba, sdr_rgba, hdr_lin, lin, srgb, luma, ramp, gain

        args = [
            "-m", "0",
            "-p", str(hdr_file), "-a", "4", "-t", "0", "-C", "0",
            "-y", str(sdr_file), "-b", "3", "-c", "0",
            "-w", str(w), "-h", str(h),
            "-q", str(int(quality)), "-Q", str(int(gainmap_quality)),
            "-k", "1", "-K", f"{2.0 ** headroom:.6f}",
            "-L", f"{SDR_WHITE_NITS * 2.0 ** headroom:.2f}",
            "-M", "1", "-s", "1", "-D", "1",
            "-z", str(out_path.resolve()),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(UHDR_APP), *args],
            cwd=str(work),
            capture_output=True,
            text=True,
            creationflags=_NO_WINDOW,
        )
        seconds = time.perf_counter() - t0
        if proc.returncode != 0 or not out_path.exists():
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
            raise RuntimeError(f"ultrahdr_app failed ({proc.returncode}): {' | '.join(tail)}")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    return {
        "path": str(out_path),
        "headroom_stops": headroom,
        "seconds": round(seconds, 2),
        "bytes": out_path.stat().st_size,
        "app_args": args,
    }

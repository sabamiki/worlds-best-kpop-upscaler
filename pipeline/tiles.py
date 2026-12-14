"""Run an image model in overlapping tiles and blend the seams, so full photos fit on the card.

Each tile's contribution ramps from 0 to 1 across the overlap on every side
that has a neighbour (and stays 1 at the photo's own edges). The output is
the sum of the tiles times their ramps, divided by the sum of the ramps, so
there's no hard line where two tiles meet.
"""

from typing import Callable

import numpy as np
import torch


def tile_starts(size: int, tile: int, overlap: int) -> list[int]:
    """Start offsets along one axis. The last tile is pushed back to end at the edge."""
    if size <= tile:
        return [0]
    step = max(1, tile - overlap)
    starts = list(range(0, size - tile, step)) + [size - tile]
    return sorted(set(starts))


def _ramp(length: int, ramp_in: int, ramp_out: int) -> np.ndarray:
    w = np.ones(length, dtype=np.float32)
    if ramp_in > 0:
        w[:ramp_in] = (np.arange(ramp_in, dtype=np.float32) + 0.5) / ramp_in
    if ramp_out > 0:
        w[length - ramp_out:] = np.minimum(
            w[length - ramp_out:], (np.arange(ramp_out, dtype=np.float32)[::-1] + 0.5) / ramp_out)
    return w


def run_tiled(fn: Callable[[torch.Tensor], torch.Tensor], img: torch.Tensor, scale: int,
              tile: int, overlap: int) -> tuple[torch.Tensor, int]:
    """fn maps a 1x3xhxw float32 CPU tile to a 1x3x(h*scale)x(w*scale) float32 CPU tile.

    img is 1x3xHxW float32 on the CPU. Returns the blended output and the tile count.
    """
    _, c, h, w = img.shape
    ys, xs = tile_starts(h, tile, overlap), tile_starts(w, tile, overlap)
    out = torch.zeros((1, c, h * scale, w * scale), dtype=torch.float32)
    acc = torch.zeros((1, 1, h * scale, w * scale), dtype=torch.float32)
    ramp = overlap * scale
    for y0 in ys:
        th = min(tile, h - y0)
        for x0 in xs:
            tw = min(tile, w - x0)
            part = fn(img[:, :, y0:y0 + th, x0:x0 + tw])
            if part.shape[-2:] != (th * scale, tw * scale):
                raise RuntimeError(f"model returned {tuple(part.shape[-2:])} for a {th}x{tw} tile at scale {scale}")
            wy = _ramp(th * scale, ramp if y0 > 0 else 0, ramp if y0 + th < h else 0)
            wx = _ramp(tw * scale, ramp if x0 > 0 else 0, ramp if x0 + tw < w else 0)
            wt = torch.from_numpy(np.outer(wy, wx))[None, None]
            Y0, X0 = y0 * scale, x0 * scale
            out[:, :, Y0:Y0 + th * scale, X0:X0 + tw * scale] += part * wt
            acc[:, :, Y0:Y0 + th * scale, X0:X0 + tw * scale] += wt
    return out / acc.clamp_min(1e-8), len(ys) * len(xs)


def spandrel_fn(model, device: str, dtype: torch.dtype) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap a spandrel descriptor (already on device and dtype) as a tile function."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            y = model(x.to(device=device, dtype=dtype))
        return y.float().cpu()

    return fn


def onnx_fn(session, multiple: int = 16) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap an onnxruntime 1x image session as a tile function. Pads to a multiple of 16 and crops back."""
    inp = session.get_inputs()[0]
    np_dtype = np.float16 if "float16" in inp.type else np.float32

    def fn(x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        ph, pw = (-h) % multiple, (-w) % multiple
        arr = x.numpy()
        if ph or pw:
            arr = np.pad(arr, ((0, 0), (0, 0), (0, ph), (0, pw)), mode="reflect")
        y = session.run(None, {inp.name: arr.astype(np_dtype)})[0]
        return torch.from_numpy(y[:, :, :h, :w].astype(np.float32))

    return fn

"""Stage 1: native-size cleanup, picked from the stage 0 measurements (research.md section 1, stage 1).

- heavy blocking (low JPEG quality, or a strong 8x8 grid even in a PNG): FBCNN
- moderate JPEG: 1xDeJPG (or its _60 variant for lighter compression)
- noise above a threshold, measured after any JPEG step: GaterV3 restore (onnxruntime)
- clean input: nothing

Never sharpens: stage 2 would enlarge any halos. Chroma cleanup for 4:2:0
JPEGs (research.md) isn't built yet.
"""

import time

import numpy as np
import torch

from . import loaders, measure, paths, tiles

TILE = 512
OVERLAP = 32


def _run_spandrel(rgb: np.ndarray, path, precision: str = "fp16") -> tuple[np.ndarray, dict]:
    model = loaders.load_spandrel(path)
    dtype = loaders.pick_dtype(model, precision)
    model.to("cuda", dtype=dtype)
    start = time.perf_counter()
    out, count = tiles.run_tiled(tiles.spandrel_fn(model, "cuda", dtype), loaders.to_nchw(rgb),
                                 model.scale, TILE, OVERLAP)
    info = {"file": str(path), "runner": "spandrel", "arch": model.architecture.name,
            "dtype": str(dtype).replace("torch.", ""), "tiles": count,
            "seconds": round(time.perf_counter() - start, 3)}
    if model.architecture.name == "FBCNN":
        info["fbcnn_quality_setting"] = "predicted by the model (no override)"
    del model
    torch.cuda.empty_cache()
    return loaders.to_hwc(out), info


def _run_gater(rgb: np.ndarray, rec=None) -> tuple[np.ndarray, dict]:
    session = loaders.onnx_session(paths.GATER_RESTORE, fix_casts=True)
    start = time.perf_counter()
    out, count = tiles.run_tiled(tiles.onnx_fn(session), loaders.to_nchw(rgb), 1, TILE, OVERLAP)
    if rec is not None:
        rec.read_smi()  # onnxruntime memory is gone once the session is
    info = {"file": str(paths.GATER_RESTORE), "runner": "onnxruntime", "provider": session.get_providers()[0],
            "dtype": "float16", "casts_fixed": True, "tiles": count, "seconds": round(time.perf_counter() - start, 3)}
    del session
    return loaders.to_hwc(out), info


def cleanup(rgb: np.ndarray, m: measure.Measurements, rec=None, restore: bool | None = None) -> tuple[np.ndarray, dict]:
    """rgb: HxWx3 float32 in [0, 1]. Returns the cleaned frame and a record of what ran and why.

    restore: None keeps the noise rule below; True runs GaterV3 whatever it reads (class B, grain
    found by measure.noise_route on the routing copy); False never runs it."""
    steps = []
    q = m.jpeg_quality
    heavy = (q is not None and q < measure.HEAVY_JPEG_QUALITY) or m.blockiness >= measure.HEAVY_BLOCKINESS
    moderate = q is not None and measure.HEAVY_JPEG_QUALITY <= q < measure.CLEAN_JPEG_QUALITY

    if heavy:
        rgb, info = _run_spandrel(rgb, paths.FBCNN)
        info.update(step="FBCNN", why=f"heavy blocking: JPEG quality {q}, blockiness {m.blockiness}")
        steps.append(info)
    elif moderate:
        path = paths.DEJPG if q < measure.LIGHT_JPEG_QUALITY else paths.DEJPG_60
        rgb, info = _run_spandrel(rgb, path)
        info.update(step=path.stem, why=f"moderate JPEG: quality {q}")
        steps.append(info)

    # Measure noise again on what the JPEG step left, so GaterV3 only runs when it's still visible.
    noise = measure.noise_sigma(measure.gray255(rgb))
    if restore or (restore is None and noise >= measure.NOISE_RESTORE_SIGMA):
        rgb, info = _run_gater(rgb, rec)
        why = (f"class B: grain on the routing copy ({m.noise_route})" if restore
               else f"noise {noise} at or over {measure.NOISE_RESTORE_SIGMA}")
        info.update(step="GaterV3 restore", why=why)
        steps.append(info)

    record = {
        "steps": steps,
        "noise_before_gater_check": noise,
        "noise_after": measure.noise_sigma(measure.gray255(rgb)),
        "summary": ", ".join(s["step"] for s in steps) if steps else "clean input: nothing ran",
        "not_built": "chroma cleanup for 4:2:0 JPEGs",
    }
    return rgb, record

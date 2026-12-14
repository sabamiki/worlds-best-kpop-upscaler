"""Stage 2: upscale the whole frame (research.md section 1, stage 2).

- faithful(): a spandrel model, loaded safely, in tiles with feathered seams.
  The default is 4xRealWebPhoto_v4_dat2.
- seedvr2(): the generative branch. Starts ComfyUI (tools\\start-comfy.cmd) as
  a child process, runs SeedVR2 7B int8 through its HTTP API, frees the
  card with POST /free and stops the server again, every time.
"""

import atexit
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

from . import gpu, loaders, paths, tiles

DEFAULT_TILE = 384      # starting value: small enough that a 512 photo still gets several tiles
DEFAULT_OVERLAP = 32    # input pixels shared by neighbouring tiles; the blend ramps across all of them

COMFY_URL = "http://127.0.0.1:8188"
SEEDVR2_MAX_LONG_EDGE = 2048  # the only output size measured on this card (docs/smoke.md)
SEEDVR2_UNET = {"7b": paths.SEEDVR2_7B.name, "3b": paths.SEEDVR2_3B.name}


# -- faithful branch ------------------------------------------------------------

def faithful(rgb: np.ndarray, model_name: str = paths.DEFAULT_UPSCALER, tile: int = DEFAULT_TILE,
             overlap: int = DEFAULT_OVERLAP, precision: str = "fp16") -> tuple[np.ndarray, dict]:
    """rgb: HxWx3 float32 in [0, 1]. Returns the upscaled frame and what ran."""
    path = paths.UPSCALE[model_name]
    model = loaders.load_spandrel(path)
    dtype = loaders.pick_dtype(model, precision)
    model.to("cuda", dtype=dtype)
    out, count = tiles.run_tiled(tiles.spandrel_fn(model, "cuda", dtype), loaders.to_nchw(rgb),
                                 model.scale, tile, overlap)
    info = {
        "model": model_name,
        "file": str(path),
        "arch": model.architecture.name,
        "scale": model.scale,
        "dtype": str(dtype).replace("torch.", ""),
        "dtype_note": None if dtype == torch.float16 or precision != "fp16" else
        f"{model.architecture.name} isn't fp16-safe in spandrel (fp16 gave non-finite output on DAT in a test), "
        f"so it ran in {str(dtype).replace('torch.', '')}",
        "tile": tile,
        "overlap": overlap,
        "tiles": count,
    }
    del model
    return loaders.to_hwc(out), info


# -- generative branch: ComfyUI as a child process ---------------------------------

def _comfy_client():
    if str(paths.TOOLS) not in sys.path:
        sys.path.insert(0, str(paths.TOOLS))
    import comfy_client
    return comfy_client


def _port_answers(url: str = COMFY_URL) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url + "/system_stats", timeout=2):
            return True
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        return False


class ComfyServer:
    """Starts tools\\start-comfy.cmd and always stops it again (on exit, on error, at interpreter exit)."""

    def __init__(self, ready_timeout: float = 240.0):
        self.ready_timeout = ready_timeout
        self.proc: subprocess.Popen | None = None
        self.stopped_how: str | None = None

    def __enter__(self) -> "ComfyServer":
        if _port_answers():
            raise RuntimeError("something already answers on 127.0.0.1:8188. Close that ComfyUI first; "
                               "this run starts and stops its own")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        self.proc = subprocess.Popen(["cmd.exe", "/c", str(paths.COMFY_START)], env=os.environ.copy(),
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, creationflags=flags)
        atexit.register(self.stop)
        deadline = time.monotonic() + self.ready_timeout
        while not _port_answers():
            if self.proc.poll() is not None:
                raise RuntimeError(f"ComfyUI exited during start (code {self.proc.returncode}); see logs\\comfy.log")
            if time.monotonic() > deadline:
                self.stop()
                raise RuntimeError(f"ComfyUI didn't answer within {self.ready_timeout:.0f} s; see logs\\comfy.log")
            time.sleep(1.0)
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def stop(self) -> None:
        if self.proc is None or self.stopped_how:
            return
        # Kill the whole tree: cmd.exe and the ComfyUI python under it.
        subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                       capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        deadline = time.monotonic() + 30
        while _port_answers() and time.monotonic() < deadline:
            time.sleep(0.5)
        self.stopped_how = "taskkill /T /F" + ("" if not _port_answers() else ", but the port still answers")


def _write_png8(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1])


def seedvr2(rgb: np.ndarray, stem: str, model: str = "7b", scale: int = 4,
            color_correction: str = "lab") -> tuple[np.ndarray, dict]:
    """Generative upscale through ComfyUI. rgb: HxWx3 float32 in [0, 1].

    The colour match is the native SeedVR2PostProcessing "lab" method:
    wavelet low-frequency transfer plus a LAB histogram match of a and b
    (and a little of L) against the resized input
    (ComfyUI comfy\\ldm\\seedvr\\color_fix.py, lab_color_transfer).
    ComfyUI reads and writes 8-bit PNGs, so this frame is 8-bit.
    """
    cc = _comfy_client()
    h, w = rgb.shape[:2]
    long_edge = min(max(h, w) * scale, SEEDVR2_MAX_LONG_EDGE)
    info = {"model": f"SeedVR2 {model} int8_convrot", "file": str(paths.SEEDVR2_7B if model == "7b" else paths.SEEDVR2_3B),
            "vae": str(paths.SEEDVR2_VAE), "target_long_edge": long_edge, "color_correction": color_correction,
            "bit_depth": 8, "comfy_log_lines": [], "error": None}
    if long_edge < max(h, w) * scale:
        info["note"] = f"capped at {SEEDVR2_MAX_LONG_EDGE} px, the only size measured on this card"

    gpu.free_gpu()
    info["smi_before_start_mib"] = gpu.smi_mib()
    input_name = f"e2e_{stem}_stage1.png"
    _write_png8(cc.INPUT_DIR / "e2e" / input_name, rgb)
    log_start = paths.COMFY_LOG.stat().st_size if paths.COMFY_LOG.exists() else 0
    out_path = paths.OUTPUTS / "comfy" / "e2e"
    server = ComfyServer()
    started = time.perf_counter()
    try:
        with server:
            info["server_start_seconds"] = round(time.perf_counter() - started, 2)
            client = cc.ComfyClient(COMFY_URL)
            client.free(unload_models=True, free_memory=True)
            time.sleep(2.0)
            info["smi_baseline_mib"] = gpu.smi_mib()
            prompt = cc.fill_seedvr2_prompt(
                cc.load_workflow(), image=f"e2e/{input_name}", unet_name=SEEDVR2_UNET[model],
                resolution=long_edge, edge="longer", color_correction=color_correction,
                filename_prefix=f"e2e/{stem}_seedvr2-{model}")
            run_start = time.perf_counter()
            with gpu.VramSampler() as sampler:
                prompt_id = client.queue_prompt(prompt)
                entry = client.wait_for_history(prompt_id, timeout=1800)
            info["client_seconds"] = round(time.perf_counter() - run_start, 2)
            info["server_seconds"] = cc.server_seconds(entry)
            info["smi_peak_mib"] = sampler.peak()
            info["smi_samples"] = len(sampler.samples)
            images = cc.output_images(entry)
            if not images:
                raise RuntimeError("SeedVR2 finished but SaveImage reported no image")
            dest = out_path / f"{stem}_seedvr2-{model}.png"
            client.download(images[0], dest)
            client.free(unload_models=True, free_memory=True)
            time.sleep(2.0)
            info["smi_after_free_mib"] = gpu.smi_mib()
    finally:
        server.stop()
        info["server_stopped"] = server.stopped_how
        info["port_still_answers"] = _port_answers()
        time.sleep(1.0)
        info["smi_after_stop_mib"] = gpu.smi_mib()
        if paths.COMFY_LOG.exists():
            text = paths.COMFY_LOG.read_bytes()[log_start:].decode("utf-8", errors="replace")
            keep = ("Staged", "loaded partially", "loaded completely", "out of memory", "Prompt executed",
                    "Error", "error", "Traceback", "http", "proxy", "Proxy")
            info["comfy_log_lines"] = [line.strip() for line in text.splitlines() if any(k in line for k in keep)][:60]
    out = cv2.imread(str(dest), cv2.IMREAD_UNCHANGED)
    if out is None:
        raise RuntimeError(f"couldn't read the SeedVR2 output {dest}")
    out = out[..., :3][..., ::-1].astype(np.float32) / (65535.0 if out.dtype == np.uint16 else 255.0)
    info["output_file"] = str(dest)
    info["output_size"] = [out.shape[1], out.shape[0]]
    return np.ascontiguousarray(out), info

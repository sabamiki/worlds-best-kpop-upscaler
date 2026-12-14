"""Timing and GPU memory per stage, and freeing the card between stages.

Two memory numbers per stage:
- torch_peak_mib: torch.cuda.max_memory_allocated in this process. It misses
  onnxruntime and ComfyUI, which allocate outside torch.
- smi_mib: one nvidia-smi reading of the whole card, taken at the end of the
  stage before memory is freed. It includes desktop apps (about 5.3 GiB here).
  For the SeedVR2 stage the sampler's peak is recorded instead.
"""

import gc
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager

import torch

NVIDIA_SMI = shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"


def smi_mib(field: str = "memory.used") -> int | None:
    """One nvidia-smi reading of GPU 0 in MiB, or None if it fails."""
    try:
        out = subprocess.run(
            [NVIDIA_SMI, "--id=0", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return int(out.stdout.strip().splitlines()[0]) if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def free_gpu() -> None:
    """Drop unreferenced tensors and hand cached blocks back to the driver."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class VramSampler:
    """Reads nvidia-smi memory.used every interval seconds in a background thread."""

    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.samples: list[tuple[float, int]] = []
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="vram-sampler", daemon=True)

    def __enter__(self) -> "VramSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._halt.set()
        self._thread.join(timeout=10)

    def peak(self) -> int | None:
        return max((m for _, m in self.samples), default=None)

    def _loop(self) -> None:
        while not self._halt.is_set():
            mib = smi_mib()
            if mib is not None:
                self.samples.append((time.perf_counter(), mib))
            self._halt.wait(self.interval)


class StageRecord(dict):
    """One stage's numbers. read_smi() takes the nvidia-smi reading at the
    moment the stage's models are loaded, if the stage wants it earlier than
    the end (onnxruntime frees its memory as soon as the session goes)."""

    def read_smi(self) -> None:
        self["smi_mib"] = smi_mib()


@contextmanager
def stage(records: dict, name: str):
    """Time one stage, record its memory, then free the card."""
    rec = StageRecord(seconds=None, torch_peak_mib=None, smi_mib=None)
    records[name] = rec
    if torch.cuda.is_available():
        free_gpu()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        yield rec
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            rec["torch_peak_mib"] = int(torch.cuda.max_memory_allocated() // 2**20)
        rec["seconds"] = round(time.perf_counter() - start, 3)
        if rec.get("smi_mib") is None:
            rec.read_smi()
        free_gpu()

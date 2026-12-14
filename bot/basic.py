"""The Basic upscale tier (Charles, 2026-12-04): clean the picture, then enlarge it with the fine-tuned DAT2. It runs on
the GPU when the card is free and on the CPU when his experiments hold it (bot/upscale_worker.py decides, per job, and
runs this file as a child process, so a job's memory is all handed back when it ends).

Cleanup follows pipeline/cleanup.py's rules and thresholds: heavy JPEG blocking gets FBCNN, moderate JPEG gets 1xDeJPG
(its _60 variant for lighter compression), and grain still there after that gets GaterV3.

The enlarging always runs (Charles, 2026-12-04: "do the dat2 upscale anyway, it looks exactly the same"), and the picture
comes out at about 4K: "doesn't need to be exactly 3840, 4k ish". DAT2 makes 4x tiles; they're averaged down to 3x or 2x
as they're made when that already reaches 4K, so the model still sees every pixel and the buffers stay small (GPU-HOST's RAM
is shared with his experiments). The model's own result size is kept when it's within 15% of 3840 on the long edge, with
no resampling after it; only a result well over 4K is shrunk to 3840 (a supersampled, cleaner picture), and a picture
that's already 4K or bigger keeps its own size. plan_output() picks the scale and the size; a picture too big for even 2x
within OUTPUT_PIXELS is only cleaned. A last gentle unsharp mask on the brightness only gives it its edge.

Cleanup mirrors the main pipeline (configs/request_v7.yml): a class C photo (real detail well below the stored size, which
on a phone photo is its noise-reduction smear) with shadow noise of SOFT_NOISE_MIN or more gets GaterV3, and so does
visible grain. The shadow noise is measure.noise_route (noise on a 2x-shrunk copy): the full-size reading is a whole-number
Laplacian that reads 0 on a recompressed phone photo.

The file is a q95 JPG (4:4:4) that steps its quality down until it fits the upload cap (MAX_MB), then shrinks if it
still doesn't. A HEIC is written only on request (the NAS plan). No PNG is kept.

On the CPU everything is fp32 (pipeline.cleanup and pipeline.upscale ask for CUDA, and DAT isn't fp16-safe). On the GPU
each model takes pipeline.loaders.pick_dtype's choice (bf16 for DAT), as pipeline.upscale does.

    python -I bot/basic.py --input IN --out DIR --stem STEM --upscaler MODEL --device cpu|cuda --threads 4 --result R.json
"""

import io
import os
import time
from pathlib import Path

import numpy as np

OUTPUT_LONG_EDGE = 3840          # 4K: the long side of the finished picture, or the input's own when that's bigger
OUTPUT_PIXELS = 56_000_000       # the most pixels the tiles may add up to (4x of 3.5 MP, 3x of 6.2 MP, 2x of 14 MP)
SOFT_NOISE_MIN = 0.25            # configs/request_v7.yml routes.soft_noise_min: class C with shadow noise this high restores
SHARPEN_AMOUNT = 1.0             # the unsharp mask's strength on the brightness, 0 for none (0.8 and 1.5 compared by eye)
SHARPEN_RADIUS_4K = 1.6          # its radius in pixels at a 3840 px long edge (it scales with the picture's size)
RAM_BYTES_PER_OUT_PIXEL = 48     # float32 tiles, accumulators, the blend and the copies at the end, with room to spare
RAM_RESERVE = 1_500_000_000      # left free for everything else on the machine
MAX_MB = 9.5                     # under Discord's 10 MB upload cap; the posting code reads the server's real limit
JPEG_QUALITY = 95
HEIC_QUALITY = 90
TILES = {"cpu": (192, 16), "cuda": (384, 32)}   # input tile side and overlap: the CPU timing's fastest, upscale.py's


def hide_gpu() -> None:
    """Call before torch is imported. "-1" hides the card on Windows; an empty string doesn't."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def check_cpu_only(torch) -> None:
    if torch.cuda.is_available():
        raise RuntimeError("the GPU is visible, and the Basic worker must never touch it "
                           "(CUDA_VISIBLE_DEVICES=-1 has to be set before torch is imported)")


def free_ram_bytes() -> int | None:
    """Available physical memory, or None where it can't be read (the memory guard then stands down)."""
    if os.name != "nt":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                    ("page_avail", ctypes.c_ulonglong), ("virt_total", ctypes.c_ulonglong),
                    ("virt_avail", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]

    s = Status()
    s.length = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return int(s.avail)


def plan_output(work_w: int, work_h: int, orig_w: int, orig_h: int, long_edge: int = OUTPUT_LONG_EDGE,
                output_pixels: int = OUTPUT_PIXELS, free_bytes: int | None = None) -> tuple[int, tuple[int, int]]:
    """(k, (w, h)): the scale the tiles are made at (2, 3 or 4; 1 means too big, only cleaned) and the size of the
    finished picture. `work` is the picture the model sees (the input, or the input shrunk to its real detail), `orig`
    the stored one the 4K target is measured on. The size is about 4K on the long edge (the model's own result when it's
    within 15% of it, else shrunk to 4K) and never smaller than the original; k is the smallest scale that reaches 4K,
    lowered when the pixel budget or the free memory can't take it."""
    long_w, long_o = max(work_w, work_h), max(orig_w, orig_h)
    target = max(long_edge, long_o)                     # the long edge we're after
    k = min(4, max(2, -(-target * 1 // long_w)))        # the smallest scale whose result covers it (ceil), 2 to 4
    while k >= 2:
        out = work_w * work_h * k * k
        ok_mem = free_bytes is None or out * RAM_BYTES_PER_OUT_PIXEL + RAM_RESERVE <= free_bytes
        if out <= output_pixels and ok_mem:
            break
        k -= 1
    if k < 2:
        return 1, (orig_w, orig_h)
    reach = k * long_w                                  # the model's own result
    if reach <= 1.15 * target:                          # 4K-ish: keep it exactly as made, nothing to resample
        size = (work_w * k, work_h * k)
    else:                                               # well over 4K: shrink it, which also averages out noise
        f = target / long_o
        size = (round(orig_w * f), round(orig_h * f))
    if max(size) < long_o:                              # never smaller than the picture we were given
        size = (orig_w, orig_h)
    return k, (max(1, size[0]), max(1, size[1]))


def shrink_factor(m) -> float:
    """How much a picture that was enlarged before it got here is shrunk back (to its real detail) before the model sees
    it: the measured blow-up, at most 3x, for a class C picture blown up 1.5x or more; 1.0 (no shrink) for the rest."""
    if m.route == "C" and m.blown_up and m.blown_up >= 1.5:
        return min(float(m.blown_up), 3.0)
    return 1.0


def needs_gater(m, noise_after_jpeg: float) -> tuple[bool, str]:
    """Whether GaterV3 restore runs, and why. The main pipeline's rule (configs/request_v7.yml, pipeline/cleanup.py):
    visible grain (shadow noise of NOISE_VISIBLE_SIGMA or more), a class C photo with shadow noise of SOFT_NOISE_MIN or
    more (a phone's noise-reduction smear), or full-size noise of NOISE_RESTORE_SIGMA or more after the JPEG fix."""
    from pipeline import measure
    reading = round(float(m.noise_route), 3)
    if m.noise_route >= measure.NOISE_VISIBLE_SIGMA:
        return True, f"grain {reading}"
    if m.route == "C" and m.noise_route >= SOFT_NOISE_MIN:
        return True, f"phone smear: class C, shadow noise {reading}"
    if noise_after_jpeg >= measure.NOISE_RESTORE_SIGMA:
        return True, f"noise {round(float(noise_after_jpeg), 2)}"
    return False, ""


def decode(data: bytes) -> np.ndarray:
    """HxWx3 float32 RGB in [0, 1], turned upright by its EXIF."""
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def jpeg_step(m) -> str | None:
    """Which JPEG cleanup the measurements call for, by pipeline/cleanup.py's rule: "fbcnn", "dejpg", "dejpg_60" or
    None for a clean picture."""
    from pipeline import measure
    q = m.jpeg_quality
    if (q is not None and q < measure.HEAVY_JPEG_QUALITY) or m.blockiness >= measure.HEAVY_BLOCKINESS:
        return "fbcnn"
    if q is not None and measure.HEAVY_JPEG_QUALITY <= q < measure.CLEAN_JPEG_QUALITY:
        return "dejpg" if q < measure.LIGHT_JPEG_QUALITY else "dejpg_60"
    return None


class Runner:
    """The models on one device, loaded once per job. On the CPU the card must be hidden before torch is imported."""

    def __init__(self, device: str = "cpu", threads: int = 4):
        import torch
        if device == "cpu":
            check_cpu_only(torch)
            torch.set_num_threads(threads)
        elif not torch.cuda.is_available():
            raise RuntimeError("asked for the GPU, but torch can't see it")
        self.torch = torch
        self.device = device
        self.threads = threads
        self.models = {}
        self.gater_session = None
        self.last_tiles = 0

    def spandrel(self, path: Path, rgb: np.ndarray, out_scale: int | None = None) -> np.ndarray:
        """Run a model over the picture in tiles. `out_scale` below the model's own (DAT's 4) averages each tile down as
        it's made, so a 2x or 3x result keeps the model's detail and the buffers stay small."""
        from pipeline import loaders, tiles
        key = str(path)
        if key not in self.models:
            model = loaders.load_spandrel(Path(path))
            dtype = self.torch.float32 if self.device == "cpu" else loaders.pick_dtype(model, "fp16")
            self.models[key] = (model.to(self.device, dtype=dtype), dtype)
        model, dtype = self.models[key]
        fn, scale = tiles.spandrel_fn(model, self.device, dtype), model.scale
        if out_scale and out_scale != scale:
            pool, run = self.torch.nn.functional.adaptive_avg_pool2d, fn

            def fn(x, run=run, s=out_scale):
                return pool(run(x), (x.shape[-2] * s, x.shape[-1] * s))

            scale = out_scale
        tile, overlap = TILES[self.device]
        out, count = tiles.run_tiled(fn, loaders.to_nchw(rgb), scale, tile, overlap)
        self.last_tiles = count
        return np.clip(loaders.to_hwc(out), 0.0, 1.0)

    def gater(self, rgb: np.ndarray) -> np.ndarray:
        """GaterV3 restore. On the CPU through onnxruntime's CPU provider (pipeline.loaders.onnx_session insists on
        CUDA); on the GPU through that same onnx_session."""
        from pipeline import loaders, paths, tiles
        if self.gater_session is None:
            if self.device == "cuda":
                self.gater_session = loaders.onnx_session(paths.GATER_RESTORE, fix_casts=True)
            else:
                import onnx
                import onnxruntime as ort
                model = onnx.load(str(paths.GATER_RESTORE))
                loaders.fix_fp16_casts(model)
                options = ort.SessionOptions()
                options.log_severity_level = 3
                options.intra_op_num_threads = self.threads
                self.gater_session = ort.InferenceSession(model.SerializeToString(), options,
                                                          providers=["CPUExecutionProvider"])
        out, _ = tiles.run_tiled(tiles.onnx_fn(self.gater_session), loaders.to_nchw(rgb), 1, 512, 32)
        return np.clip(loaders.to_hwc(out), 0.0, 1.0)


def encode_jpeg(im, max_bytes: int | None) -> tuple[bytes, int, tuple[int, int]]:
    """(the JPEG, its quality, its size). Tries q95 4:4:4, steps the quality down, then 4:2:0, then shrinks the picture
    8% at a time until the file is under max_bytes."""
    from PIL import Image

    from PIL import ImageFile

    def save(img, q, sub):
        ImageFile.MAXBLOCK = max(ImageFile.MAXBLOCK, img.width * img.height * 3)   # else optimize=True can break on grain
        b = io.BytesIO()
        img.save(b, "JPEG", quality=q, subsampling=sub, optimize=True)
        return b.getvalue()

    for q, sub in ((JPEG_QUALITY, 0), (92, 0), (88, 0), (85, 0), (82, 2), (78, 2)):
        data = save(im, q, sub)
        if max_bytes is None or len(data) <= max_bytes:
            return data, q, im.size
    scale = 1.0
    while True:
        scale *= 0.92
        small = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
        data = save(small, 78, 2)
        if len(data) <= max_bytes or scale < 0.2:
            return data, 78, small.size


def sharpen(im, amount: float = SHARPEN_AMOUNT, radius_4k: float = SHARPEN_RADIUS_4K):
    """A gentle unsharp mask on the brightness only: the difference between the picture's brightness and a blurred copy
    of it is added to all three channels alike, so colours can't shift or fringe and chroma noise isn't boosted. The
    radius scales with the long edge, so a 4K export and a smaller one look equally crisp at the same viewing size.
    Differences under 2 levels are left alone, so grain isn't sharpened with the edges."""
    from PIL import Image, ImageFilter
    if amount <= 0:
        return im
    radius = min(3.0, max(0.7, radius_4k * max(im.size) / 3840))
    luma = im.convert("L")
    delta = np.asarray(luma, dtype=np.float32) - np.asarray(luma.filter(ImageFilter.GaussianBlur(radius)),
                                                              dtype=np.float32)
    delta[np.abs(delta) < 2.0] = 0.0
    out = np.asarray(im, dtype=np.float32) + (delta * amount)[..., None]
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def write(rgb: np.ndarray, out_dir: Path, stem: str, max_bytes: int | None = None, heic: bool = False,
          size: tuple[int, int] | None = None, sharpen_amount: float = 0.0) -> dict:
    """<stem>.jpg (and <stem>.heic when asked), each written to a temporary name first, so a half-written file never
    has the real name. `size` resizes to that exact size first (Lanczos), `sharpen_amount` sharpens after it.
    Returns {"files", "quality", "size": (w, h) of the JPG}."""
    from PIL import Image
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    if size and tuple(size) != im.size:
        im = im.resize(tuple(size), Image.LANCZOS)
    im = sharpen(im, sharpen_amount)
    data, quality, size = encode_jpeg(im, max_bytes)
    files = []
    final, tmp = out_dir / f"{stem}.jpg", out_dir / f".{stem}.jpg.part"
    tmp.write_bytes(data)
    os.replace(tmp, final)
    files.append(final)
    if heic:
        import pillow_heif
        pillow_heif.register_heif_opener()
        final, tmp = out_dir / f"{stem}.heic", out_dir / f".{stem}.heic.part"
        with open(tmp, "wb") as fh:
            im.save(fh, "HEIF", quality=HEIC_QUALITY)
        os.replace(tmp, final)
        files.append(final)
    return {"files": files, "quality": quality, "size": size}


class Lap:
    """Seconds for each stage of a job, kept for the time log (bot/upscale_timings.py)."""

    def __init__(self):
        self.t = time.perf_counter()
        self.stages = {}

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.stages[name] = round(now - self.t, 2)
        self.t = now


def run(data: bytes, out_dir: Path, stem: str, upscaler: Path, runner: Runner, log=print,
        max_mb: float = MAX_MB, heic: bool = False, output_pixels: int = OUTPUT_PIXELS,
        long_edge: int = OUTPUT_LONG_EDGE, sharpen_amount: float = SHARPEN_AMOUNT,
        shrink_blown_up: bool = True) -> dict:
    """One picture from bytes to finished files. Returns what happened, for the job record and the reply."""
    from pipeline import measure, paths
    start = time.perf_counter()
    lap = Lap()
    rgb = decode(data)
    in_h, in_w = rgb.shape[:2]
    m = measure.measure(rgb, io.BytesIO(data), nbytes=len(data))
    lap.mark("decode_measure")
    steps = []
    step = jpeg_step(m)
    if step:
        path = {"fbcnn": paths.FBCNN, "dejpg": paths.DEJPG, "dejpg_60": paths.DEJPG_60}[step]
        rgb = runner.spandrel(path, rgb)
        steps.append(f"{step} (JPEG quality {m.jpeg_quality}, blockiness {round(m.blockiness, 2)})")
        lap.mark("jpeg_fix")
    run_gater, why = needs_gater(m, measure.noise_sigma(measure.gray255(rgb)))
    if run_gater:
        rgb = runner.gater(rgb)
        steps.append(f"gaterv3 ({why})")
        lap.mark("gater")
    work_h, work_w = rgb.shape[:2]
    shrunk = None
    f = shrink_factor(m)
    if shrink_blown_up and f > 1.0:
        # the picture was enlarged before it got here: the model should see its real pixels, not the interpolation
        from PIL import Image
        small = Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).resize(
            (max(1, round(in_w / f)), max(1, round(in_h / f))), Image.LANCZOS)
        rgb = np.asarray(small, dtype=np.float32) / 255.0
        work_h, work_w = rgb.shape[:2]
        shrunk = (work_w, work_h)
        steps.append(f"shrunk to its real detail ({work_w}x{work_h}, blown up about {f:g}x)")
        lap.mark("shrink")
    k, size = plan_output(work_w, work_h, in_w, in_h, long_edge, output_pixels, free_ram_bytes())
    upscale_tiles = 0
    if k > 1:
        rgb = runner.spandrel(Path(upscaler), rgb, k)
        upscale_tiles = getattr(runner, "last_tiles", 0)
        lap.mark("upscale")
    w = write(rgb, out_dir, stem, int(max_mb * 1_000_000), heic, size if k > 1 else None,
              sharpen_amount if k > 1 else 0.0)
    lap.mark("encode_write")
    out_w, out_h = w["size"]
    seconds = round(time.perf_counter() - start, 1)
    log(f"basic: {stem} {in_w}x{in_h} -> {out_w}x{out_h} (tiles at {k}x) in {seconds}s, jpg q{w['quality']}; "
        f"{', '.join(steps) or 'no cleanup needed'}{'' if k > 1 else '; too big to enlarge, cleaned only'}")
    return {"in_w": in_w, "in_h": in_h, "in_mp": round(in_w * in_h / 1e6, 3), "work_w": work_w, "work_h": work_h,
            "work_mp": round(work_w * work_h / 1e6, 3), "shrink_factor": f if shrunk else 1.0, "w": out_w, "h": out_h,
            "tile_scale": k, "enlarged": k > 1, "upscale_tiles": upscale_tiles, "stages": lap.stages,
            "class": m.route, "noise_route": round(float(m.noise_route), 3), "blown_up": m.blown_up,
            "blockiness": round(float(m.blockiness), 2), "steps": steps, "seconds": seconds,
            "device": getattr(runner, "device", "cpu"), "jpeg_quality": w["quality"], "shrunk": shrunk,
            "files": [f.name for f in w["files"]], "sizes": {f.name: f.stat().st_size for f in w["files"]},
            "out_bytes": sum(f.stat().st_size for f in w["files"])}


def main(argv=None) -> int:
    """One job, run by bot/upscale_worker.py as a child process. Writes the result (or the error) to --result."""
    import argparse
    import json
    import sys
    import traceback
    ap = argparse.ArgumentParser()
    for name in ("--input", "--out", "--stem", "--upscaler", "--result"):
        ap.add_argument(name, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-mb", type=float, default=MAX_MB)
    ap.add_argument("--heic", action="store_true")
    ap.add_argument("--long-edge", type=int, default=OUTPUT_LONG_EDGE)
    ap.add_argument("--sharpen", type=float, default=SHARPEN_AMOUNT)
    ap.add_argument("--keep-size", action="store_true", help="don't shrink a blown-up picture to its real detail first")
    a = ap.parse_args(argv)
    if a.device == "cpu":
        hide_gpu()       # before torch, which pipeline imports
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        res = run(Path(a.input).read_bytes(), Path(a.out), a.stem, Path(a.upscaler), Runner(a.device, a.threads),
                  max_mb=a.max_mb, heic=a.heic, long_edge=a.long_edge, sharpen_amount=a.sharpen,
                  shrink_blown_up=not a.keep_size)
        out = {"ok": True, **res}
    except Exception as e:  # noqa: BLE001  (the worker records it and decides on a retry)
        out = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
    tmp = Path(a.result + ".part")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    os.replace(tmp, a.result)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""The Christmas set: five GROUP frames from the Snowy Christmas video, restored from the 4K source.

Each member's screenshot is a vertical crop of a video frame, scaled up
(about 1.78x, the height ratio 3840 / 2160). Steps, each one resumable:

1. match    find the moment and the crop box. Coarse pass at 2 fps on 1/8
            size frames, fine pass at full frame rate on a 2 s window, then a
            full-resolution refine on the one best frame. Match score is NCC.
2. decode   16-bit crops (ffmpeg, TV to full range, BT.709) for the window
            around the moment, and the sharpest frame by Laplacian variance on
            the face box.
3. denoise  nine frames (sharpest +-4), aligned to the sharpest with DIS optical
            flow and checked forward and back. Trimmed mean.
4. upscale  faithful 4x (4xNomos2_hq_dat2, tiled), Lanczos down to 2x.
5. faces    the size gate (faces.py), CodeFormer on the gate's faces, paste back.
6. mouth    mouth check on every face (mouthcheck.py). A flagged mouth comes
            back from the faithful frame.
7. grade    oled_grade with the face boxes.
8. write    16-bit PNG and JPEG copies in the results folder. One full
            frame for one member.

Each member has a JSON record in data\\christmas\\<member>.json. A step is
skipped when its record says done and its output file is there. Decoded
arrays live in data\\tmp\\christmas and go once the step that used them is done.
"""

import glob
import json
import os
import shutil
import subprocess
import time
import traceback
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import imgio, paths

ROOT = paths.ROOT
VIDEO = Path(r"./data/photos\inbox\video\group-snowy-christmas-amazon-music-2160p60.mp4")
STILLS_DIR = Path(r"./data/photos\inbox\discord\discord-server"
                  r"\upscaler\thread-images-to-upscale\2026-11")
RESULTS_DIR = Path(r"./data/photos\results\2026-12-01\1-christmas")
DATA_DIR = ROOT / "data" / "christmas"
TMP_DIR = ROOT / "data" / "tmp" / "christmas"
LOG_PATH = ROOT / "logs" / "christmas.log"
HDR_READY = ROOT / "data" / "hdr_ready.txt"
MEMBERS = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
FULLFRAME_MEMBER = "Alpha"
STEPS = ["match", "decode", "denoise", "upscale", "faces", "mouth", "grade", "write"]

FFMPEG = shutil.which("ffmpeg") or r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"
FFPROBE = shutil.which("ffprobe") or r"C:\ProgramData\chocolatey\bin\ffprobe.exe"

DIV = 8                      # coarse and fine matching run on the video at 1/8 size (480 x 270)
COARSE_FPS = 2
FINE_SECONDS = 1.0           # the fine pass covers this much each side of the coarse hit
SCALE_GRID = [16 / 9 + 0.02 * i for i in range(35)]   # screenshot over video crop: 1.778 to 2.46 (Alpha's is about 2.10)
REFINE_SCALES = np.arange(-0.01, 0.0101, 0.0005)      # 4K refine around the best coarse scale (0.0005 keeps the box within a pixel)
POSE_NCC_TOL = 0.02          # the sharpest frame must match the screenshot this closely (NCC) to count as the same pose
NCC_FLOOR = 0.8              # below this the match is reported as poor, never invented over
WINDOW = 14                  # frames decoded each side of the matched frame
SHARP_RANGE = 10             # the sharpest frame is picked within this many frames of the NCC peak
NEIGHBOURS = 4               # the denoise takes this many frames each side of the sharpest one
CONSISTENCY_PX = 1.0         # forward and back flow must agree to this many pixels
TRIM_DIV = 6                 # trimmed mean drops n // TRIM_DIV values from each end
CUT_NCC = 0.9                # a neighbour whose luma NCC with the centre frame is under this is across a cut
MAX_FLOW_PX = 48             # a flow vector longer than this (crop pixels, a few 60 fps frames) is a mismatch
UP_MODEL = "4xNomos2_hq_dat2"
OUT_OVER_SHOT = 1.125        # the result is this much bigger than the screenshot (the brief: bigger than the screenshots)
MIN_UP = 2.0                 # and never less than 2x the video crop
UP_TILE, UP_OVERLAP = 384, 32
GPU_WAIT_MIB = 11000         # wait while another job holds more than this on the card
GPU_WAIT_MAX_S = 2400


# -- logging and records ------------------------------------------------------------

def log(msg: str, member: str = "-") -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} [{member}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _plain(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)


class Config:
    """Where everything goes. The defaults are the real run; tests point these at scratch folders."""

    def __init__(self, video=VIDEO, results_dir=RESULTS_DIR, data_dir=DATA_DIR, tmp_dir=TMP_DIR,
                 log_path=LOG_PATH, write_results=True, fullframe_member=FULLFRAME_MEMBER):
        self.video = Path(video)
        self.results_dir = Path(results_dir)
        self.data_dir = Path(data_dir)
        self.tmp_dir = Path(tmp_dir)
        self.write_results = write_results
        self.fullframe_member = fullframe_member
        self.info = None  # video_info(), filled on first use


def load_record(cfg: Config, member: str) -> dict:
    p = cfg.data_dir / f"{member}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"member": member, "steps": {}}


def save_record(cfg: Config, rec: dict) -> None:
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    p = cfg.data_dir / f"{rec['member']}.json"
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=2, default=_plain), encoding="utf-8")
    os.replace(tmp, p)


def step_done(rec: dict, step: str, *files) -> bool:
    s = rec["steps"].get(step)
    return bool(s and s.get("done")) and all(Path(f).exists() for f in files)


def mark(cfg: Config, rec: dict, step: str, seconds: float, **info) -> None:
    rec["steps"][step] = {"done": True, "seconds": round(seconds, 2), **info}
    save_record(cfg, rec)


def tmp_file(cfg: Config, member: str, name: str) -> Path:
    cfg.tmp_dir.mkdir(parents=True, exist_ok=True)
    return cfg.tmp_dir / f"{member}_{name}"


# -- ffmpeg helpers -----------------------------------------------------------------

def _ff(args: list[str]) -> bytes:
    r = subprocess.run([FFMPEG, "-v", "error", "-nostdin", *args], capture_output=True, check=False)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + r.stderr.decode(errors="replace")[-800:])
    return r.stdout


def video_info(cfg: Config) -> dict:
    if cfg.info is None:
        out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height,r_frame_rate,pix_fmt,color_range,color_space",
                              "-of", "json", str(cfg.video)], capture_output=True, text=True, check=True).stdout
        s = json.loads(out)["streams"][0]
        cfg.info = {"width": int(s["width"]), "height": int(s["height"]), "fps": float(Fraction(s["r_frame_rate"])),
                    "fps_text": s["r_frame_rate"], "pix_fmt": s.get("pix_fmt"),
                    "color_range": s.get("color_range"), "color_space": s.get("color_space")}
    return cfg.info


def coarse_frames(cfg: Config) -> np.ndarray:
    """Every frame at 2 fps, 1/8 size, gray. Frame k is at time k / COARSE_FPS seconds. Cached in tmp."""
    info = video_info(cfg)
    cache = cfg.tmp_dir / "coarse_2fps_gray.npy"
    if cache.exists():
        return np.load(cache)
    w, h = info["width"] // DIV, info["height"] // DIV
    data = _ff(["-i", str(cfg.video), "-vf", f"fps={COARSE_FPS},scale={w}:{h}:flags=area,format=gray",
                "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    arr = np.frombuffer(data, np.uint8).reshape(-1, h, w).copy()
    cfg.tmp_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache, arr)
    return arr


def small_window(cfg: Config, f0: int, n: int) -> np.ndarray:
    """n frames at full frame rate from absolute frame f0, 1/8 size, gray."""
    info = video_info(cfg)
    w, h = info["width"] // DIV, info["height"] // DIV
    ss = max(0.0, f0 - 0.5) / info["fps"]
    data = _ff(["-ss", f"{ss:.6f}", "-i", str(cfg.video), "-frames:v", str(n),
                "-vf", f"scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    return np.frombuffer(data, np.uint8).reshape(-1, h, w).copy()


def full_gray(cfg: Config, f: int) -> np.ndarray:
    info = video_info(cfg)
    data = _ff(["-ss", f"{max(0.0, f - 0.5) / info['fps']:.6f}", "-i", str(cfg.video), "-frames:v", "1",
                "-vf", "format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    return np.frombuffer(data, np.uint8).reshape(info["height"], info["width"]).copy()


def crop_rgb16(cfg: Config, f0: int, n: int, box) -> np.ndarray:
    """n frames from absolute frame f0, cropped to box (x0, y0, x1, y1), 16-bit RGB, TV to full range.

    The decode filter is the one from docs/tonight.md section 8.
    """
    info = video_info(cfg)
    x0, y0, x1, y1 = box
    rx0, ry0 = max(0, x0 - x0 % 2), max(0, y0 - y0 % 2)
    rx1 = min(info["width"], x1 + (x1 % 2))
    ry1 = min(info["height"], y1 + (y1 % 2))
    rw, rh = rx1 - rx0, ry1 - ry0
    ss = max(0.0, f0 - 0.5) / info["fps"]
    vf = (f"crop={rw}:{rh}:{rx0}:{ry0},scale=in_range=tv:out_range=pc:in_color_matrix=bt709,format=rgb48le")
    data = _ff(["-ss", f"{ss:.6f}", "-i", str(cfg.video), "-frames:v", str(n), "-vf", vf,
                "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"])
    arr = np.frombuffer(data, "<u2").reshape(-1, rh, rw, 3).copy()
    # The decode area is the box rounded out to even pixels. Cut back to the exact box.
    return arr[:, y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0]


# -- the screenshot ------------------------------------------------------------------

def load_still(path: Path) -> np.ndarray:
    """Screenshot as a gray float32 array (0 to 255 luma). Read as an array only, never shown."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(f"couldn't read {path}")
    return g.astype(np.float32)


def still_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"couldn't read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def template_for(shot: np.ndarray, scale: float, div: float) -> np.ndarray:
    """The screenshot shrunk to the size its crop has in the video, at `div` times below video size."""
    sh, sw = shot.shape
    th, tw = max(2, round(sh / (scale * div))), max(2, round(sw / (scale * div)))
    return cv2.resize(shot, (tw, th), interpolation=cv2.INTER_AREA)


def _best_on(frames: np.ndarray, shot: np.ndarray, scales) -> tuple[float, int, int, int, float]:
    """Best (ncc, frame index, x, y, scale) over frames and scales. Frames are gray uint8 at 1/DIV size."""
    best = (-2.0, -1, -1, -1, float("nan"))
    fh, fw = frames.shape[1:]
    for s in scales:
        t = template_for(shot, s, DIV)
        if t.shape[0] > fh or t.shape[1] > fw:
            continue
        for i in range(frames.shape[0]):
            r = cv2.matchTemplate(frames[i].astype(np.float32), t, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            if mx > best[0]:
                best = (float(mx), i, int(loc[0]), int(loc[1]), float(s))
    return best


def find_moment(cfg: Config, shot: np.ndarray) -> dict:
    """Steps 1: coarse 2 fps, then the fine window at full rate, then the 4K refine."""
    info = video_info(cfg)
    fps = info["fps"]
    coarse = coarse_frames(cfg)
    ncc_c, k, _, _, s_c = _best_on(coarse, shot, SCALE_GRID)
    t_c = k / COARSE_FPS
    f_c = round(t_c * fps)

    n_fine = round(2 * FINE_SECONDS * fps) + 1
    f0 = max(0, round(f_c - FINE_SECONDS * fps))
    fine = small_window(cfg, f0, n_fine)
    ncc_f, i_f, _, _, s_f = _best_on(fine, shot, [s_c])
    f_best = f0 + i_f

    full = full_gray(cfg, f_best)
    shot_h, shot_w = shot.shape
    best = (-2.0, 0, 0, float("nan"), 0, 0)
    for ds in REFINE_SCALES:
        s = s_f + ds
        th, tw = round(shot_h / s), round(shot_w / s)
        if th > full.shape[0] or tw > full.shape[1]:
            continue
        t = cv2.resize(shot, (tw, th), interpolation=cv2.INTER_AREA)
        r = cv2.matchTemplate(full.astype(np.float32), t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx > best[0]:
            best = (float(mx), int(loc[0]), int(loc[1]), float(s), tw, th)
    ncc4k, x0, y0, s_best, tw, th = best
    box = [x0, y0, x0 + tw, y0 + th]
    return {
        "coarse": {"fps": COARSE_FPS, "frame": k, "time_s": round(t_c, 3), "ncc": round(ncc_c, 4), "scale": round(s_c, 4)},
        "fine": {"window_start_frame": f0, "frames": n_fine, "frame": f_best, "ncc": round(ncc_f, 4),
                 "time_s": round(f_best / fps, 4)},
        "frame": int(f_best), "time_s": round(f_best / fps, 4), "fps": fps,
        "scale": round(s_best, 5), "crop_box": box, "crop_size": [tw, th],
        "ncc": round(ncc4k, 4), "ncc_floor": NCC_FLOOR, "ncc_ok": bool(ncc4k >= NCC_FLOOR),
        "still_size": [shot_w, shot_h],
    }


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


# -- luma and sharpness ----------------------------------------------------------------

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def luma01(rgb01: np.ndarray) -> np.ndarray:
    return rgb01.astype(np.float32) @ LUMA


def sharp_box(box_xyxy, shape) -> tuple[int, int, int, int]:
    """The middle 80% of a face box (or the middle of the frame when there's none), clipped to the frame."""
    h, w = shape[:2]
    x0, y0, x1, y1 = box_xyxy
    bw, bh = x1 - x0, y1 - y0
    return (int(max(0, x0 + 0.1 * bw)), int(max(0, y0 + 0.1 * bh)),
            int(min(w, x1 - 0.1 * bw)), int(min(h, y1 - 0.1 * bh)))


def face_sharpness(rgb01: np.ndarray, box) -> float:
    from . import measure
    x0, y0, x1, y1 = sharp_box(box, rgb01.shape)
    return float(measure.sharpness(measure.gray255(rgb01[y0:y1, x0:x1])))


def pick_face_box(rgb01: np.ndarray) -> tuple[list[float], str]:
    """The largest face in the crop, from faces.detect. Falls back to the middle of the frame."""
    from . import faces
    found, _ = faces.detect(rgb01)
    if found:
        f = max(found, key=lambda x: x.box[2] - x.box[0])
        return [float(v) for v in f.box], "face box from faces.detect"
    h, w = rgb01.shape[:2]
    return [0.3 * w, 0.2 * h, 0.7 * w, 0.6 * h], "no face found: middle of the crop"


# -- step 2: decode ---------------------------------------------------------------------

def decode_window(cfg: Config, rec: dict) -> dict:
    """Step 2. Decode +-WINDOW frames, find the frame the screenshot matches best (NCC at the
    refined crop), then the sharpest frame among those that look like the screenshot too."""
    m = rec["match"]
    box = m["crop_box"]
    f0 = m["frame"] - WINDOW
    n = 2 * WINDOW + 1
    win = crop_rgb16(cfg, f0, n, box)
    shot = load_still(rec["still_path"])
    tw, th = m["crop_size"]
    template = cv2.resize(shot, (tw, th), interpolation=cv2.INTER_AREA)
    ncc_all = {}
    for j in range(n):
        g = luma01(win[j].astype(np.float32) / 65535.0) * 255.0
        ncc_all[j] = ncc(g, template)
    peak = max(ncc_all, key=ncc_all.get)
    # Frame numbers: the window starts at f0 with ss = (f0 - 0.5) / fps, so index j is frame f0 + j.
    center_rgb = win[peak].astype(np.float32) / 65535.0
    face_box, face_note = pick_face_box(center_rgb)
    cands = [j for j in range(max(0, peak - SHARP_RANGE), min(n, peak + SHARP_RANGE + 1))
             if ncc_all[j] >= ncc_all[peak] - POSE_NCC_TOL]
    sharp = {j: face_sharpness(win[j].astype(np.float32) / 65535.0, face_box) for j in cands}
    sharpest = max(sharp, key=sharp.get)
    np.save(tmp_file(cfg, rec["member"], "window.npy"), win)
    return {"window_frames": n, "window_first_frame": f0, "peak_index": int(peak),
            "peak_frame": int(f0 + peak), "peak_ncc": round(ncc_all[peak], 4),
            "ncc_by_offset": {str(j - WINDOW): round(v, 4) for j, v in ncc_all.items() if abs(j - WINDOW) <= 3 or j == peak},
            "face_box": [round(v, 1) for v in face_box], "face_note": face_note,
            "pose_candidates": [int(j - peak) for j in cands],
            "sharp_scores": {str(j - peak): round(v, 3) for j, v in sharp.items()},
            "sharpest_index": int(sharpest), "sharpest_offset": int(sharpest - peak),
            "sharpest_frame": int(f0 + sharpest), "sharpest_face_sharpness": round(sharp[sharpest], 3),
            "peak_face_sharpness": round(sharp[peak], 3) if peak in sharp else None}


# -- step 3: temporal denoise -------------------------------------------------------------

def same_shot(stack16: np.ndarray, center: int) -> list[int]:
    """Indices of the frames in the same shot as the centre: walk out from the centre each way and
    stop at the first frame whose luma NCC with the centre is under CUT_NCC.

    Issue 7: Epsilon's window ran across a cut one frame after the centre. The flow to the other
    shot is noise (about 195 px), one such frame passed the consistency check by chance, and with
    five frames left nothing was trimmed, so a white value from the other shot made a pale sliver
    on her cheek, which SeedVR2 then grew into a speck.
    """
    c = luma01(stack16[center].astype(np.float32) / 65535.0)
    keep = [center]
    for step in (-1, 1):
        k = center + step
        while 0 <= k < stack16.shape[0]:
            if ncc(luma01(stack16[k].astype(np.float32) / 65535.0), c) < CUT_NCC:
                break
            keep.append(k)
            k += step
    return sorted(keep)


def temporal_denoise(stack16: np.ndarray, center: int) -> tuple[np.ndarray, dict]:
    """stack16: (N, H, W, 3) uint16 RGB frames. center: index of the sharpest. Returns float32 RGB in [0, 1].

    Each neighbour is warped onto the centre with DIS optical flow and cubic
    resampling (bilinear blurred the detail enough to lose more than the noise
    cut gained, in the synthetic test). A pixel is kept from a neighbour only
    where the forward and backward flow agree within CONSISTENCY_PX. The result
    is a trimmed mean over the kept values, dropping n // TRIM_DIV from each end
    (one each for nine frames), and the centre frame where fewer than three
    frames agree. A flow vector longer than MAX_FLOW_PX never counts.
    """
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    n_frames, H, W = stack16.shape[:3]
    c_rgb = stack16[center].astype(np.float32) / 65535.0
    c_gray = np.clip(luma01(c_rgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    frames = [c_rgb]
    valids = [np.ones((H, W), bool)]
    for k in range(n_frames):
        if k == center:
            continue
        n_rgb = stack16[k].astype(np.float32) / 65535.0
        n_gray = np.clip(luma01(n_rgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        fwd = dis.calc(c_gray, n_gray, None)     # centre -> neighbour
        bwd = dis.calc(n_gray, c_gray, None)     # neighbour -> centre
        mx = gx + fwd[..., 0]
        my = gy + fwd[..., 1]
        warped = cv2.remap(n_rgb, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        bx = cv2.remap(bwd[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        by = cv2.remap(bwd[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err = np.hypot(fwd[..., 0] + bx, fwd[..., 1] + by)
        inside = (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
        inside &= np.hypot(fwd[..., 0], fwd[..., 1]) <= MAX_FLOW_PX
        frames.append(warped)
        valids.append(inside & (err < CONSISTENCY_PX))
    stack = np.stack(frames)                       # (N, H, W, 3)
    valid = np.stack(valids)                       # (N, H, W)
    n = valid.sum(axis=0)                          # valid frames per pixel
    vals = np.where(valid[..., None], stack, np.nan).astype(np.float32)
    srt = np.sort(vals, axis=0)                    # NaN sorts last
    k_trim = n // TRIM_DIV
    idx = np.arange(stack.shape[0])[:, None, None]
    keep = (idx >= k_trim[None]) & (idx < (n - k_trim)[None])
    total = np.where(keep[..., None], np.nan_to_num(srt, nan=0.0), 0.0).sum(axis=0)
    cnt = np.maximum(n - 2 * k_trim, 1)
    out = total / cnt[..., None]
    out = np.where((n >= 3)[..., None], out, c_rgb).astype(np.float32)
    info = {"frames": int(n_frames), "frames_per_pixel_mean": round(float(n.mean()), 3),
            "share_pixels_center_only": round(float((n < 3).mean()), 5),
            "consistency_px": CONSISTENCY_PX}
    return np.clip(out, 0, 1), info


def denoise_step(cfg: Config, rec: dict) -> dict:
    win = np.load(tmp_file(cfg, rec["member"], "window.npy"), mmap_mode="r")
    d = rec["decode"]
    s = d["sharpest_index"]
    lo, hi = max(0, s - NEIGHBOURS), min(win.shape[0] - 1, s + NEIGHBOURS)
    window = np.asarray(win[lo:hi + 1])
    shot = same_shot(window, s - lo)
    idxs = [lo + k for k in shot]
    center_pos = idxs.index(s)
    stack = window[shot]
    out, info = temporal_denoise(stack, center_pos)
    info["dropped_across_cut"] = [k for k in range(lo, hi + 1) if k not in idxs]
    box = d["face_box"]
    before = face_sharpness(stack[center_pos].astype(np.float32) / 65535.0, box)
    after = face_sharpness(out, box)
    info.update({"window_indices": idxs, "center_frame": d["sharpest_frame"],
                 "sharpness_before": round(before, 3), "sharpness_after": round(after, 3),
                 "sharpness_measure": "variance of Laplacian, face box middle 80%, 0-255 luma"})
    np.save(tmp_file(cfg, rec["member"], "denoised.npy"), out.astype(np.float32))
    return info


# -- step 4: upscale -------------------------------------------------------------------

def wait_for_gpu(member: str) -> None:
    from . import gpu
    waited = 0.0
    while True:
        used = gpu.smi_mib()
        if used is None or used <= GPU_WAIT_MIB:
            return
        if waited >= GPU_WAIT_MAX_S:
            raise RuntimeError(f"the GPU still holds {used} MiB after {GPU_WAIT_MAX_S} s")
        log(f"GPU holds {used} MiB, waiting for the card", member)
        time.sleep(30)
        waited += 30


def upscale_step(cfg: Config, rec: dict) -> dict:
    from . import gpu, upscale
    wait_for_gpu(rec["member"])
    rgb1 = np.load(tmp_file(cfg, rec["member"], "denoised.npy"))
    h1, w1 = rgb1.shape[:2]
    # The screenshot is the video crop scaled by match.scale (about 2.1 for these), so 2x the crop is
    # smaller than the screenshot. Target: OUT_OVER_SHOT times the screenshot, and at least MIN_UP times the crop.
    shot_scale = float(rec["match"]["scale"])
    target = max(MIN_UP, OUT_OVER_SHOT * shot_scale)
    out_w, out_h = round(w1 * target), round(h1 * target)
    up4, info = upscale.faithful(rgb1, UP_MODEL, tile=UP_TILE, overlap=UP_OVERLAP)
    gpu.free_gpu()
    up2 = cv2.resize(up4, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    del up4
    up2 = np.clip(up2, 0, 1).astype(np.float32)
    np.save(tmp_file(cfg, rec["member"], "up2.npy"), up2)
    info.update({"out_size": [out_w, out_h], "in_size": [w1, h1], "target_scale": round(target, 4),
                 "shot_scale": round(shot_scale, 4), "final_resize": f"Lanczos to {round(target, 4)}x the crop"})
    return info


# -- step 5: faces ---------------------------------------------------------------------

def face_extras(member: str, rgb1: np.ndarray, face) -> dict:
    """Mouth state, mouth box and the member's references for one face. Each part fails soft and says so."""
    out = {"mouth_state": None, "mouth_box": None, "mouth_note": None, "refs": [], "mouth_reference": None,
           "refs_note": None}
    try:
        from . import mouth as mouth_mod
        res = mouth_mod.analyze_mouth(rgb1, bbox=face.box)
        if res:
            out["mouth_state"] = res["state"]
            out["mouth_box"] = [float(v) for v in res["mouth_box"]]
            out["mouth_note"] = f"analyze_mouth: teeth_share {res['teeth_share']}"
        else:
            out["mouth_note"] = "analyze_mouth found no landmarks: landmark box used"
    except Exception as exc:  # noqa: BLE001
        out["mouth_note"] = f"analyze_mouth failed ({exc}): landmark box used"
    try:
        from . import refs as refs_mod
        picked = refs_mod.pick_references(member, pose=None, mouth_state=out["mouth_state"], k=3)
        out["refs"] = picked
        out["mouth_reference"] = picked[0].get("mouth_reference") if picked else "none"
        out["refs_note"] = f"{len(picked)} reference(s) picked"
    except Exception as exc:  # noqa: BLE001
        out["refs_note"] = f"no references ({exc})"
    return out


def mouth_box_for(face, shape) -> list[float]:
    """Mouth box in the input's pixels: the two mouth corners from the 5 landmarks, with room for the lips."""
    lm = np.asarray(face.landmarks, dtype=np.float32)
    left, right = lm[3], lm[4]
    w = float(np.linalg.norm(right - left))
    cx, cy = float((left[0] + right[0]) / 2), float((left[1] + right[1]) / 2)
    h, wd = shape[:2]
    x0, x1 = min(left[0], right[0]) - 0.2 * w, max(left[0], right[0]) + 0.2 * w
    y0, y1 = cy - 0.35 * w, cy + 0.35 * w
    return [float(max(0, x0)), float(max(0, y0)), float(min(wd, x1)), float(min(h, y1))]


def faces_step(cfg: Config, rec: dict) -> dict:
    from . import faces, gpu, paste
    member = rec["member"]
    wait_for_gpu(member)
    rgb1 = np.load(tmp_file(cfg, member, "denoised.npy"))
    stage2 = np.load(tmp_file(cfg, member, "up2.npy"))
    h1, w1 = rgb1.shape[:2]
    found, det_info = faces.detect(rgb1)
    aligned, restored, extras = {}, {}, {}
    for f in found:
        extras[f.index] = face_extras(member, rgb1, f)
        aligned[f.index] = faces.align(rgb1, f)
        if f.gate != "skip":
            restored[f.index] = faces.restore_face(aligned[f.index], references=extras[f.index]["refs"])
    faces.release_restorer()
    frame = stage2.copy()
    paste_info = {}
    if restored:
        paster = paste.Paster()
        rng = np.random.default_rng(paste.GRAIN_SEED)
        for f in found:
            if f.index in restored:
                frame, paste_info[f.index] = paster.paste(frame, f, restored[f.index], (h1, w1), rng)
        paster.close()
    gpu.free_gpu()
    records = []
    for f in found:
        ex = extras[f.index]
        records.append({"index": f.index, "box": f.box, "landmarks": np.asarray(f.landmarks).tolist(),
                        "width_px": f.width_px, "gate": f.gate,
                        "detectors": f.detectors, "restored": f.index in restored,
                        "paste": paste_info.get(f.index),
                        "mouth_state": ex["mouth_state"], "mouth_reference": ex["mouth_reference"],
                        "mouth_note": ex["mouth_note"], "refs_note": ex["refs_note"],
                        "refs_used": [r.get("ref_path") for r in ex["refs"]],
                        "mouth_box": ex["mouth_box"] or mouth_box_for(f, (h1, w1))})
    np.save(tmp_file(cfg, member, "faces.npy"), frame.astype(np.float32))
    return {"faces_found": len(found), "faces": records, "detection": det_info,
            "face_stage_used": bool(restored),
            "restorer": "CodeFormer (fidelity 0.7); references are passed, restore_face ignores them until flux-restoration"}


# -- step 6: mouth check ---------------------------------------------------------------

def mouth_step(cfg: Config, rec: dict) -> dict:
    from . import mouthcheck
    member = rec["member"]
    rgb1 = np.load(tmp_file(cfg, member, "denoised.npy"))
    stage2 = np.load(tmp_file(cfg, member, "up2.npy"), mmap_mode="r")
    frame = np.load(tmp_file(cfg, member, "faces.npy"))
    scale = frame.shape[1] / rgb1.shape[1]
    checks = []
    for fr in rec["faces"]["faces"]:
        bbox = fr["mouth_box"]
        res = mouthcheck.check_mouth(rgb1, frame, bbox, scale, fallback_rgb=np.asarray(stage2))
        if res["fixed"]:
            frame = res["result"]
        checks.append({"face": fr["index"], "gate": fr["gate"], "restored": fr["restored"],
                       "mouth_box_in": [round(v, 1) for v in bbox], **{k: v for k, v in res.items() if k != "result"}})
    np.save(tmp_file(cfg, member, "final.npy"), frame.astype(np.float32))
    return {"checks": checks, "flagged": sum(c["flag"] for c in checks), "fixed": sum(c["fixed"] for c in checks)}


# -- step 7: OLED grade -------------------------------------------------------------------

def grade_step(cfg: Config, rec: dict) -> dict:
    from . import grade
    member = rec["member"]
    final = np.load(tmp_file(cfg, member, "final.npy"))
    in_w = np.load(tmp_file(cfg, member, "denoised.npy"), mmap_mode="r").shape[1]
    scale = final.shape[1] / in_w
    boxes = [tuple(int(round(v * scale)) for v in f["box"]) for f in rec["faces"]["faces"]]
    faithful16 = to_u16(final)
    oled16 = grade.oled_grade(faithful16, boxes, 1.0)
    rep = grade.grade_report(faithful16, oled16, boxes)
    np.save(tmp_file(cfg, member, "oled16.npy"), oled16)
    return {"face_boxes_out": boxes, "guardrails": rep}


def to_u16(rgb01: np.ndarray) -> np.ndarray:
    return np.clip(np.round(rgb01 * 65535.0), 0, 65535).astype(np.uint16)


# -- step 8: write -------------------------------------------------------------------------

def _write_png16(path: Path, rgb16: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.ascontiguousarray(rgb16[..., ::-1]))


def _write_jpg(path: Path, rgb16: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb8 = ((rgb16.astype(np.uint32) + 128) // 257).astype(np.uint8)
    cv2.imwrite(str(path), np.ascontiguousarray(rgb8[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])


def _publish(cfg: Config, src: Path, name: str) -> Path:
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    dest = cfg.results_dir / name
    shutil.copy2(src, dest)
    return dest


def identity_check(cfg: Config, rec: dict) -> list[dict]:
    """AdaFace cosine of each restored face against the input: the final result, and the frame from
    just before the face stage (the no-face frame). Plumbing numbers, recorded in summary.json."""
    from . import gpu, score
    member = rec["member"]
    rgb1 = np.load(tmp_file(cfg, member, "denoised.npy"))
    stage2 = np.load(tmp_file(cfg, member, "up2.npy"))
    final = np.load(tmp_file(cfg, member, "final.npy"))
    sx = stage2.shape[1] / rgb1.shape[1]
    sy = stage2.shape[0] / rgb1.shape[0]
    faces_rec = [f for f in rec["faces"]["faces"] if f["restored"]]
    if not faces_rec:
        return []
    pairs, meta = [], []
    for f in faces_rec:
        lm_in = np.asarray(f["landmarks"], dtype=np.float32)
        lm_out = score.scale_landmarks(lm_in, sx, sy)
        a = score.align_112(rgb1, lm_in)
        pairs.append((a, score.align_112(final, lm_out)))
        pairs.append((a, score.align_112(stage2, lm_out)))
        meta.append(f["index"])
    res = score.identity(pairs, None)
    gpu.free_gpu()
    return [{"face": idx, "final_vs_input": res[2 * i]["cosine"], "noface_vs_input": res[2 * i + 1]["cosine"],
             "note": "AdaFace IR101, 112 px ArcFace-aligned, RGB. Plumbing numbers, not a gate."}
            for i, idx in enumerate(meta)]


def write_step(cfg: Config, rec: dict) -> dict:
    member = rec["member"]
    out = {"written": []}
    final = np.load(tmp_file(cfg, member, "final.npy"))
    oled16 = np.load(tmp_file(cfg, member, "oled16.npy"))
    faithful16 = to_u16(final)
    stage = cfg.tmp_dir
    jobs = [("faithful.png", faithful16, "png"), ("oled.png", oled16, "png"),
            ("faithful.jpg", faithful16, "jpg"), ("oled.jpg", oled16, "jpg")]
    if rec.get("faces", {}).get("face_stage_used"):
        # Lead's request: the frame from just before the face stage, for comparison when a face went through it.
        noface16 = to_u16(np.load(tmp_file(cfg, member, "up2.npy"), mmap_mode="r"))
        jobs += [("noface.png", noface16, "png"), ("noface.jpg", noface16, "jpg")]
    out["identity"] = identity_check(cfg, rec) if rec.get("faces", {}).get("face_stage_used") else []
    for suffix, arr, kind in jobs:
        name = f"{member}_{suffix}"
        if cfg.write_results and imgio.exists(cfg.results_dir / name):
            continue
        tmp = stage / name
        tmp.parent.mkdir(parents=True, exist_ok=True)
        if kind == "png":
            _write_png16(tmp, arr)
        else:
            _write_jpg(tmp, arr)
        if cfg.write_results:
            _publish(cfg, tmp, name)
        tmp.unlink(missing_ok=True)
        out["written"].append(name)
    if member == cfg.fullframe_member and not (cfg.results_dir / f"{member}_fullframe.jpg").exists():
        info = video_info(cfg)
        d = rec["decode"]
        full = crop_rgb16(cfg, d["sharpest_frame"], 1, [0, 0, info["width"], info["height"]])[0]
        tmp = stage / f"{member}_fullframe.jpg"
        _write_jpg(tmp, full)
        if cfg.write_results:
            _publish(cfg, tmp, f"{member}_fullframe.jpg")
        tmp.unlink(missing_ok=True)
        out["written"].append(f"{member}_fullframe.jpg (native 4K, one decoded frame, not upscaled)")
    out["hdr"] = hdr_step(cfg, rec, oled16)
    return out


def hdr_step(cfg: Config, rec: dict, oled16: np.ndarray) -> str:
    """Write <Member>_oled-hdr.jpg when pipeline/hdr.py is ready (data/hdr_ready.txt). Never stops the run."""
    member = rec["member"]
    if not HDR_READY.exists():
        return "skipped: HDR not ready (no data/hdr_ready.txt)"
    dest = cfg.results_dir / f"{member}_oled-hdr.jpg"
    if cfg.write_results and dest.exists():
        return "already there"
    try:
        from . import hdr
        tmp = cfg.tmp_dir / f"{member}_oled-hdr.jpg"
        hdr.make_ultrahdr(oled16, tmp, headroom_stops=2.5, highlight_mask=None)
        if cfg.write_results:
            _publish(cfg, tmp, dest.name)
        tmp.unlink(missing_ok=True)
        return "written"
    except Exception as exc:  # noqa: BLE001  (an HDR failure never stops the faithful and oled outputs)
        return f"failed: {exc}"


# -- the run ------------------------------------------------------------------------------

def _shape_of_npy(path: Path) -> tuple:
    return tuple(np.load(path, mmap_mode="r").shape[:2])


def run_member(cfg: Config, member: str, still: Path, steps=STEPS) -> dict:
    rec = load_record(cfg, member)
    rec["still_path"] = str(still)
    rec["still_name"] = Path(still).name
    save_record(cfg, rec)
    step = None
    try:
        for step in STEPS:
            if step not in steps:
                continue
            t0 = time.perf_counter()
            if step == "match":
                if step_done(rec, step):
                    continue
                shot = load_still(still)
                rec["match"] = find_moment(cfg, shot)
                log(f"match: frame {rec['match']['frame']} at {rec['match']['time_s']} s, scale {rec['match']['scale']}, "
                    f"crop {rec['match']['crop_box']}, NCC {rec['match']['ncc']}", member)
                mark(cfg, rec, step, time.perf_counter() - t0)
            elif step == "decode":
                if step_done(rec, step, tmp_file(cfg, member, "window.npy")):
                    continue
                rec["decode"] = decode_window(cfg, rec)
                log(f"decode: NCC peak frame {rec['decode']['peak_frame']} (NCC {rec['decode']['peak_ncc']}), "
                    f"sharpest frame {rec['decode']['sharpest_frame']} (offset {rec['decode']['sharpest_offset']})", member)
                mark(cfg, rec, step, time.perf_counter() - t0, **{k: v for k, v in rec["decode"].items()})
            elif step == "denoise":
                if step_done(rec, step, tmp_file(cfg, member, "denoised.npy")):
                    continue
                info = denoise_step(cfg, rec)
                rec["denoise"] = info
                log(f"denoise: {info['frames']} frames, centre-only pixels {info['share_pixels_center_only']}", member)
                mark(cfg, rec, step, time.perf_counter() - t0, **info)
            elif step == "upscale":
                if step_done(rec, step, tmp_file(cfg, member, "up2.npy")):
                    continue
                info = upscale_step(cfg, rec)
                rec["upscale"] = info
                mark(cfg, rec, step, time.perf_counter() - t0, **info)
                log(f"upscale: {info['out_size']} in {round(time.perf_counter() - t0, 1)} s", member)
            elif step == "faces":
                if step_done(rec, step, tmp_file(cfg, member, "faces.npy")):
                    continue
                info = faces_step(cfg, rec)
                rec["faces"] = info
                mark(cfg, rec, step, time.perf_counter() - t0, **info)
                log(f"faces: {info['faces_found']} found, face stage used: {info['face_stage_used']}", member)
            elif step == "mouth":
                if step_done(rec, step, tmp_file(cfg, member, "final.npy")):
                    continue
                info = mouth_step(cfg, rec)
                rec["mouth"] = info
                mark(cfg, rec, step, time.perf_counter() - t0, **info)
                log(f"mouth: {info['flagged']} flagged, {info['fixed']} fixed", member)
            elif step == "grade":
                if step_done(rec, step, tmp_file(cfg, member, "oled16.npy")):
                    continue
                info = grade_step(cfg, rec)
                rec["grade"] = info
                mark(cfg, rec, step, time.perf_counter() - t0, **info)
                log(f"grade: {info['guardrails']}", member)
            elif step == "write":
                if step_done(rec, step):
                    continue
                info = write_step(cfg, rec)
                mark(cfg, rec, step, time.perf_counter() - t0, **info)
                log(f"write: {info['written']}  hdr: {info['hdr']}", member)
                _cleanup_member(cfg, member)
        rec.pop("error", None)
        save_record(cfg, rec)
    except Exception as exc:  # noqa: BLE001  (one member's failure must not stop the others)
        rec["error"] = {"step": step, "message": str(exc),
                        "trace": traceback.format_exc()[-1500:]}
        save_record(cfg, rec)
        log(f"FAILED: {exc}", member)
    return rec


def _cleanup_member(cfg: Config, member: str) -> None:
    for name in ("window.npy", "denoised.npy", "up2.npy", "faces.npy", "final.npy", "oled16.npy"):
        p = tmp_file(cfg, member, name)
        if p.exists():
            p.unlink()


def find_stills(stills_dir: Path = STILLS_DIR, members=MEMBERS) -> dict:
    found = {}
    for m in members:
        hits = sorted(glob.glob(os.path.join(str(stills_dir), f"*-{m}_Christmas_4K.jpg")))
        if len(hits) != 1:
            raise RuntimeError(f"expected one {m} still in {stills_dir}, found {len(hits)}")
        found[m] = Path(hits[0])
    return found


def run_all(cfg: Config, stills: dict, steps=STEPS) -> dict:
    coarse_frames(cfg)  # once, shared by every member
    records = {}
    for member, still in stills.items():
        log(f"start, still {Path(still).name}", member)
        records[member] = run_member(cfg, member, Path(still), steps)
    write_summary(cfg, records)
    return records


def write_summary(cfg: Config, records: dict) -> dict:
    summary = {"generated": datetime.now().isoformat(timespec="seconds"), "video": str(cfg.video),
               "video_info": video_info(cfg), "members": {}}
    for member in MEMBERS:
        rec = load_record(cfg, member)
        if not rec.get("steps"):
            continue
        s = rec["steps"]
        m = rec.get("match", {})
        d = rec.get("decode", {})
        dn = rec.get("denoise", {})
        mo = rec.get("mouth", {})
        summary["members"][member] = {
            "still": rec.get("still_name"),
            "matched_frame": d.get("peak_frame", m.get("frame")),
            "matched_time_s": round(d["peak_frame"] / m["fps"], 4) if d.get("peak_frame") is not None and m.get("fps") else m.get("time_s"),
            "sharpest_frame": d.get("sharpest_frame"), "sharpest_offset": d.get("sharpest_offset"),
            "crop_box": m.get("crop_box"), "scale": m.get("scale"), "ncc": m.get("ncc"), "ncc_ok": m.get("ncc_ok"),
            "frames_averaged": dn.get("frames"),
            "sharpness_before": dn.get("sharpness_before"),
            "sharpness_after": dn.get("sharpness_after"),
            "face_stage_used": rec.get("faces", {}).get("face_stage_used"),
            "faces_found": rec.get("faces", {}).get("faces_found"),
            "identity_cosines": rec.get("write", {}).get("identity"),
            "mouth_checks": mo.get("checks"),
            "seconds_per_step": {k: v.get("seconds") for k, v in s.items()},
            "error": rec.get("error", {}).get("message") if rec.get("error") else None,
        }
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    (cfg.data_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_plain), encoding="utf-8")
    return summary

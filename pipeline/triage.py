"""Decide whether a request in the images-to-upscale post needs upscaling at all.

Friends post photos in the Discord "images to upscale" post. Often a full-size original is already
online, or the posted photo is already great. Each request gets one verdict in _index\\triage.csv:

- already great: the best copy we have (posted, X original or web original) is big and clean enough
  to hand over as it is. Still fine for training and tuning, just not upscaled for delivery.
- upscale from better copy: a better copy exists but still needs work, so upscale that one.
- upscale: nothing better exists, so upscale what was posted.
- upscale (from video): the Christmas frames, cut from the 4K video in inbox\\video. Never searched.
- ask Charles: just under the line. He files a copy in triage\\check\\great or
  triage\\check\\upscale.

The lines live in config/triage.json. Charles's calls are kept in data\\refs\\triage_labels.json
(with a copy in Drive _index\\) and always beat the lines.

load_triage() and upscale_source() are what the upscale runner calls (docs/triage.md).
Pure file reading and numpy here, no GPU.
"""

import csv
import datetime
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "triage.json"
DRIVE = Path(os.environ.get("TT_DRIVE") or r"./data/photos")
LABELS = Path(os.environ.get("TT_TRIAGE_LABELS") or ROOT / "data" / "refs" / "triage_labels.json")
REQUESTS = ("inbox", "discord", "discord-server", "upscaler", "thread-images-to-upscale")
VIDEO_DIR = ("inbox", "video")
INDEX = "_index"
CSV_NAME = "triage.csv"
LABELS_NAME = "triage_labels.json"
CHECK = ("triage", "check")
IMAGE_EXTS = (".jpg", ".jpeg", ".jfif", ".png", ".webp")

GREAT = "already great"
BETTER = "upscale from better copy"
UPSCALE = "upscale"
VIDEO = "upscale (from video)"
ASK = "ask Charles"
VERDICTS = (GREAT, BETTER, UPSCALE, VIDEO, ASK)
CALLS = {"great": GREAT, "upscale": UPSCALE}   # triage\check\<folder> -> what Charles means

COLUMNS = [
    "request", "short", "folder", "verdict", "threshold_verdict", "charles_call", "best_copy",
    "source", "page_url", "source_url", "posted_px", "best_px", "real_long_side", "stretch",
    "jpeg_quality", "damage_class", "why", "x_check", "web_check", "checked_at",
]

DEFAULTS = {
    "great_long_side": 3000,
    "ask_long_side": 2400,
    "great_quality": 85,
    "ask_quality": 80,
    "bad_damage_classes": ["A", "B", "C"],
    "bad_flags": ["processed"],
    "stretch_steps": [2, 2.5, 3, 4],
    "stretch_cutoff": 1.42,
    "stretch_margin": 0.05,
    "video_frame_pattern": r"_Christmas_4K\.",
    "own_copy_folders": ["manual"],
}


def load_config(path: Path = CONFIG) -> dict:
    """Load config/triage.json over DEFAULTS, skipping comment keys starting with `_`."""
    settings = dict(DEFAULTS)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    settings.update({k: value for k, value in data.items() if not k.startswith("_")})
    return settings


# -- the requests ----------------------------------------------------------------------------------

def short_name(file_name: str) -> str:
    """Shorten a request filename for display by stripping Discord IDs and long picker tokens."""
    stem = Path(file_name).stem
    stem = re.sub(r"^\d+-\d+-", "", stem)
    match = re.match(r"rn_image_picker_lib_temp_([0-9a-f]{8})", stem)
    return match.group(1) if match else stem


def list_requests(drive: Path) -> list[dict]:
    """Return every request photo dict `{file_name, path, folder, short}`, skipping sidecars."""
    root = Path(drive).joinpath(*REQUESTS)
    out = []
    if not root.is_dir():
        return out
    for item_path in sorted(root.rglob("*")):
        if item_path.is_file() and item_path.suffix.lower() in IMAGE_EXTS:
            rel = item_path.relative_to(root).parts
            out.append({
                "file_name": item_path.name,
                "path": item_path,
                "folder": rel[0] if len(rel) > 1 else "",
            })
    seen = {}
    for entry in out:
        seen.setdefault(short_name(entry["file_name"]), []).append(entry)
    for short, group in seen.items():
        for entry in group:
            entry["short"] = short if len(group) == 1 else Path(entry["file_name"]).stem
    return out


def is_video_frame(file_name: str, settings: dict) -> bool:
    """Return whether `file_name` matches the configured video-frame pattern."""
    return bool(re.search(settings["video_frame_pattern"], file_name, re.IGNORECASE))


def is_own_copy(request: dict, settings: dict) -> bool:
    """Return whether `request` sits in one of the configured own-copy folders."""
    return request.get("folder") in set(settings["own_copy_folders"])


def read_sidecar(path: Path) -> dict:
    """Read the JSON sidecar next to `path`, or return an empty dict if missing or invalid."""
    try:
        data = json.loads(Path(str(path) + ".json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


# -- how much real detail a copy has ---------------------------------------------------------------

# One-pixel window shifts averaged per reading: a whole number of resampling cycles at 1.5x..4x.
SHIFTS = 12


def _center_stretch_mean(grey, small, scales: tuple[float, float], center: tuple, shifts: int):
    """Measure the mean detail_ratio across `shifts` one-pixel window moves around `center`."""
    from tools import find_web_originals

    h, w = grey.shape
    scale_x, scale_y = scales
    center_x, center_y = center
    base_x = min(max(center_x, 600), max(600, w - 600 - shifts))
    base_y = min(max(center_y, 600), max(600, h - 600 - shifts))
    vals = []
    for offset in range(shifts):
        x, y = base_x + offset, base_y + offset
        box = [
            max(0, int(x - 600)),
            max(0, int(y - 600)),
            min(w, int(x + 600)),
            min(h, int(y + 600)),
        ]
        meta = {"scale": scale_x, "crop_box": box, "affine": [[scale_x, 0, 0], [0, scale_y, 0]]}
        ratio = find_web_originals.detail_ratio(small, grey, meta)
        if ratio is not None:
            vals.append(ratio)
    return sum(vals) / len(vals) if vals else 0.0


def stretch_readings(grey, steps, centers=None, shifts: int = SHIFTS) -> list[float]:
    """Measure detail_ratio across shrink steps for each window center.

    A copy that was blown up by k loses almost nothing when it goes down by less than k and back,
    so it reads about the same as its own shrunk copy (a ratio near 1). A real photo reads well
    over. Each step is read in a window around each center (the middle, plus the face when there
    is one) and the highest counts, so a soft background in the middle can't make a sharp photo
    look stretched.

    One window's reading swings with where it sits against the resampling grid (1.27 to 1.63 on
    one real photo at 1.5x, repeating every 3 px), so each center's reading is the mean over
    `shifts` one-pixel moves.
    """
    import cv2

    h, w = grey.shape
    centers = centers or [(w / 2, h / 2)]
    out = []
    for step in steps:
        small_size = (max(1, round(w / step)), max(1, round(h / step)))
        small = cv2.resize(grey, small_size, interpolation=cv2.INTER_AREA)
        scales = (w / small.shape[1], h / small.shape[0])
        best = max(_center_stretch_mean(grey, small, scales, center, shifts) for center in centers)
        out.append(round(best, 3))
    return out


def real_size(long_side: int, readings: list[float], settings: dict) -> tuple[int, float, bool]:
    """Estimate `(real_long_side, stretch, near)` from `stretch_readings()`.

    The stretch is the biggest step that still read under the cutoff, counting up from the first
    step and stopping at the first one over it. `near` is True when the first step read just over
    the cutoff, so it's too close to call.
    """
    cut, steps = settings["stretch_cutoff"], settings["stretch_steps"]
    stretch = 1.0
    for step, r in zip(steps, readings):
        if r >= cut:
            break
        stretch = float(step)
    near = stretch == 1.0 and bool(readings) and readings[0] < cut + settings["stretch_margin"]
    return round(long_side / stretch), stretch, near


# -- the verdict -----------------------------------------------------------------------------------

def _format_labels(metrics: dict, real: int, quality: int | None) -> tuple[str, str]:
    """Build readable size and quality labels for triage verdict explanations."""
    extra_size = ""
    if metrics.get("stretch", 1) > 1 and metrics.get("long"):
        extra_size = f" (stored {metrics['long']} px, blown up {metrics['stretch']:g}x)"
    size_txt = f"{real} px of real detail{extra_size}"
    if metrics.get("lossless"):
        q_txt = "lossless"
    elif quality is not None:
        q_txt = f"q{quality}"
    else:
        q_txt = "quality unknown"
    return size_txt, q_txt


def decide(metrics: dict, settings: dict, better_copy: bool) -> tuple[str, str]:
    """Compute `(threshold_verdict, why)` for a measured best copy.

    `metrics` holds `real_long` (int), `stretch_near` (bool), `quality` (int or None),
    `lossless` (bool), `damage_class` (str), and optional `flags` (such as `processed`).
    `better_copy` is True when the best copy isn't what the friend posted.
    """
    real = int(metrics["real_long"])
    quality = metrics.get("quality")
    damage_class = metrics.get("damage_class") or ""
    bad_flags = sorted(set(metrics.get("flags") or []) & set(settings["bad_flags"]))
    great_size = real >= settings["great_long_side"]
    near_size = settings["ask_long_side"] <= real < settings["great_long_side"]
    great_q = bool(metrics.get("lossless")) or (
        quality is not None and quality >= settings["great_quality"]
    )
    # None means a lossy file with no readable quality header.
    near_q = not great_q and (quality is None or quality >= settings["ask_quality"])
    clean = damage_class not in set(settings["bad_damage_classes"]) and not bad_flags
    size_txt, q_txt = _format_labels(metrics, real, quality)
    if great_size and great_q and clean and not metrics.get("stretch_near"):
        return GREAT, f"{size_txt}, {q_txt}, class {damage_class}"
    if clean and (great_size or near_size) and (great_q or near_q):
        close = []
        if near_size:
            close.append(f"{size_txt} is just under {settings['great_long_side']}")
        if not great_q:
            close.append(f"{q_txt} is just under q{settings['great_quality']}")
        if great_size and metrics.get("stretch_near"):
            close.append(f"{size_txt}, but it might be blown up a little")
        return ASK, "; ".join(close) + f", class {damage_class}"
    short = []
    if real < settings["ask_long_side"]:
        short.append(f"{size_txt}, under {settings['ask_long_side']}")
    if not (great_q or near_q):
        short.append(f"{q_txt}, under q{settings['ask_quality']}")
    if damage_class in set(settings["bad_damage_classes"]):
        short.append(f"damage class {damage_class}")
    if bad_flags:
        short.append("flagged " + " ".join(bad_flags))
    return (BETTER if better_copy else UPSCALE), "; ".join(short)


def final_verdict(threshold: str, call: str | None, better_copy: bool) -> str:
    """Apply Charles's override call over the threshold verdict; video frames stay video frames."""
    if threshold == VIDEO or not call:
        return threshold
    if CALLS.get(call) == GREAT:
        return GREAT
    return BETTER if better_copy else UPSCALE


def agreement(rows: list[dict]) -> dict:
    """Count how often the threshold agreed with, disagreed with, or asked about Charles's calls."""
    out = {"calls": 0, "agreed": 0, "disagreed": 0, "asked": 0, "misses": []}
    for r in rows:
        call = r.get("charles_call")
        if not call:
            continue
        out["calls"] += 1
        threshold = r.get("threshold_verdict")
        if threshold == ASK:
            out["asked"] += 1
        elif (threshold == GREAT) == (CALLS.get(call) == GREAT):
            out["agreed"] += 1
        else:
            out["disagreed"] += 1
            out["misses"].append((r.get("short") or r["request"], threshold, call))
    return out


# -- Charles's calls -------------------------------------------------------------------------------

def now() -> str:
    """Return the current local timestamp in ISO-8601 format to the second."""
    return datetime.datetime.now().isoformat(timespec="seconds")


def load_labels(path: Path = LABELS) -> dict:
    """Load saved triage label overrides from JSON, or return an empty label mapping."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("labels"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"labels": {}}


def save_json(path: Path, obj) -> None:
    """Write `obj` as formatted JSON atomically via a temporary sibling file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def filed_calls(check_dir: Path) -> dict[str, tuple[str, float]]:
    """Map each filed stem to `(call, mtime)` from `check\\great` and `check\\upscale`.

    A stem present in both folders counts under whichever folder received it last.
    """
    out = {}
    for call in CALLS:
        folder = Path(check_dir) / call
        if not folder.is_dir():
            continue
        for image_path in folder.iterdir():
            if not (image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS):
                continue
            mtime = image_path.stat().st_mtime
            if image_path.stem not in out or mtime > out[image_path.stem][1]:
                out[image_path.stem] = (call, mtime)
    return out


def record_calls(
    labels: dict,
    filed: dict[str, tuple[str, float]],
    by_stem: dict[str, dict],
    threshold: dict[str, tuple[str, str]],
) -> list[str]:
    """Write new or changed filed calls into `labels` and return human-readable change lines.

    The threshold's verdict at the time of the first call is kept once (`threshold_at_call`), so
    later tuning can't rewrite history. A file that leaves the folders keeps its call.
    """
    changes = []
    for stem, (call, _) in sorted(filed.items()):
        request = by_stem.get(stem)
        if request is None:
            changes.append(f"not a request (left alone): {stem}")
            continue
        name = request["file_name"]
        lab = labels["labels"].get(name)
        if lab and lab.get("call") == call:
            continue
        verdict, why = threshold.get(name, ("", ""))
        if lab is None:
            lab = {
                "call": call,
                "filed_at": now(),
                "threshold_at_call": verdict,
                "why_at_call": why,
            }
            hint = verdict or "nothing yet"
            changes.append(f"{request['short']}: {call} (threshold said {hint})")
        else:
            changes.append(f"{request['short']}: {lab['call']} -> {call}")
            lab.update(call=call, changed_at=now())
        labels["labels"][name] = lab
    return changes


# -- the csv and what the upscale runner calls -----------------------------------------------------

def write_csv(path: Path, rows: list[dict]) -> None:
    """Write triage rows sorted by `(folder, request)` to `path` atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in sorted(rows, key=lambda r: (r.get("folder", ""), r["request"])):
            writer.writerow(r)
    os.replace(tmp, path)


def read_csv(path: Path) -> list[dict]:
    """Read rows from a CSV file, or return an empty list if the file is missing."""
    if not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def drive_path(drive: Path, rel: str) -> Path:
    """Resolve a Drive-relative path string (with either slash) against `drive`."""
    return Path(drive).joinpath(*re.split(r"[\\/]", rel)) if rel else Path()


def load_triage(drive: Path | None = None) -> dict[str, dict]:
    """Load `triage.csv` rows keyed by request name, adding `best_copy_path`.

    Returns an empty dict when triage hasn't run yet so callers upscale what was posted.
    """
    drive = Path(drive or DRIVE)
    out = {}
    for r in read_csv(drive / INDEX / CSV_NAME):
        row = dict(r)
        row["best_copy_path"] = drive_path(drive, row.get("best_copy", ""))
        out[row["request"]] = row
    return out


def upscale_source(row: dict | None, posted: Path) -> Path | None:
    """Choose the start file for the upscale runner, or return None to skip upscaling.

    Returns `posted` when no triage row exists, None for already great / ask Charles / video,
    and `best_copy_path` when a better copy exists on disk.
    """
    if not row:
        return Path(posted)
    verdict = row.get("verdict")
    if verdict in (GREAT, ASK, VIDEO):
        return None
    if verdict == BETTER:
        best_path = row.get("best_copy_path")
        return Path(best_path) if best_path and Path(best_path).is_file() else Path(posted)
    return Path(posted)

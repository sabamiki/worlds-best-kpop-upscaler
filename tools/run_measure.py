"""Stage 0 for the whole inbox: measure every photo and record its damage class (issue #8, part one).

    .venv\\Scripts\\python.exe -I tools\\run_measure.py              every photo not measured yet
    .venv\\Scripts\\python.exe -I tools\\run_measure.py --limit 20   a quick sample
    .venv\\Scripts\\python.exe -I tools\\run_measure.py --force      measure everything again
    .venv\\Scripts\\python.exe -I tools\\run_measure.py --double-jpeg  also fill double_jpeg (not trusted yet)
    .venv\\Scripts\\python.exe -I tools\\run_measure.py --all --out DIR --force   every source, into DIR
    .venv\\Scripts\\python.exe -I tools\\run_measure.py --out DIR --reroute     route() again on DIR's CSV, no photo read
    .venv\\Scripts\\python.exe -I tools\\run_measure.py --detect-faces --force   also find faces the sort's caches lack (GPU)

TT_DRIVE picks the Drive root (default ./data/photos).
Reads every image under inbox\\discord\\ (skipping sidecars marked duplicate_of)
and writes one row per photo to _index\\measure.csv, keyed by the inbox file
name. Nothing in inbox\\ is ever written. Another builder merges measure.csv
into _index\\photos.csv by file name, so this script never touches photos.csv.

--out DIR writes measure.csv and measure-summary.md to DIR instead of _index\\ and
docs\\ (the night 2 split: this session writes to results\\, the Mac session owns
_index\\). --all adds the full-size originals in inbox-upgraded\\ (web and x-orig,
each under its original's post) and the top-level files of MemberC\\ (post
member_c-folder, file_name prefixed MemberC-); those rows say so in source.

The measurements and route() come from pipeline/measure.py. The photos are
read in their stored orientation (no EXIF rotation), so the 8x8 JPEG grid
stays at phase 0 for the double-JPEG check, and width and height are the
stored size.

The smeared-face rule (docs/processed-photos.md) needs the main face: it comes from the sort's extract
caches in data\\refs\\ (and measure_faces.json, which --detect-faces fills on the GPU for photos no cache
covers). Without a face the photo just keeps its loss(2) route. EXIF-rotated photos are fine: the caches'
boxes are in the turned frame and the texture check turns the photo the same way.

kind is a cheap first pass from captions, post names, file names and a few
image cues that need no model, marked kind_source=text so the CLIP pass can
override it. The summary goes to the console and docs/measure-summary.md.
"""

import argparse
import collections
import csv
import datetime
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # python -I leaves the repo off sys.path

from pipeline import measure, processed, refs  # noqa: E402
from pipeline.sort_seeds import IMAGE_EXTS, KIND_WORDS  # noqa: E402

DEFAULT_DRIVE = r"./data/photos"
SUMMARY_MD = ROOT / "docs" / "measure-summary.md"
COLUMNS = ["file_name", "post", "width", "height", "megapixels", "bytes", "bpp", "jpeg_quality", "double_jpeg",
           "noise", "sharpness", "tv_black", "tv_white", "tv_range", "damage_class", "kind", "kind_source",
           # added for issue 8's route() fixes; the columns above keep their names and order
           "loss2", "loss2_median", "loss3", "loss4", "blown_up", "true_mp", "noise_route", "sharpness_fixed", "video_like",
           "levels_fix", "flags", "route_reason", "source", "upgrade_of", "path",
           # added for the smeared-face rule and the processed flag (docs/processed-photos.md)
           "face_px", "face_quality", "face_source", "texture_skin", "texture_hair", "halo", "halo_edges",
           "class_loss2", "face_box"]
SAVE_EVERY = 20             # rows between saves, so a crash loses little

# Extra kinds the issue lists that sort_seeds.KIND_WORDS doesn't cover.
VIDEO_WORDS = ["screenshot", "screen shot", "screencap", "screen cap", "screen_recording", "vlcsnap",
               "video frame", "frame grab", "framegrab", "캡처", "캡쳐", "스크린샷", "vlive", "vlog",
               "livestream", "live stream", "weverse live", "ig live"]
CANDID_WORDS = ["airport", "공항", "출국", "입국", "candid", "commute", "출근길", "퇴근길", "paparazzi", "dispatch"]
# First match wins: a video frame or an airport shot of a stage outfit is still a frame or a candid.
_WORDS = dict(KIND_WORDS)
KIND_ORDER = [("video-frame", VIDEO_WORDS), ("fansign", _WORDS["fansign"]), ("airport/candid", CANDID_WORDS),
              ("stage", _WORDS["stage"]), ("selfie", _WORDS["selfie"]), ("magazine", _WORDS["magazine"])]
KINDS = [k for k, _ in KIND_ORDER] + ["other"]
PHONE_MAKES = ("apple", "samsung", "google", "xiaomi", "huawei", "oppo", "vivo", "oneplus", "realme",
               "motorola", "nothing", "honor", "lg electronics")


def drive_root() -> Path:
    return Path(os.environ.get("TT_DRIVE") or DEFAULT_DRIVE)


# -- finding the photos -----------------------------------------------------------

def read_sidecar(image: Path) -> dict | None:
    side = image.with_name(image.name + ".json")
    if not side.is_file():
        return None
    try:
        return json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def post_of(path: Path, inbox: Path) -> str:
    """The thread-* folder the photo sits in, or the first folder under the channel when there's none."""
    parts = path.relative_to(inbox).parts[:-1]
    threads = [p for p in parts if p.startswith("thread-")]
    if threads:
        return threads[-1]
    return parts[-2] if len(parts) >= 2 else (parts[0] if parts else "")


def list_extra(drive: Path) -> list[dict]:
    """The full-size originals in inbox-upgraded and the top-level files of MemberC (--all)."""
    out = []
    for sub, source in (("web", "upgraded-web"), ("x-orig", "upgraded-x")):
        folder = drive / "inbox-upgraded" / sub
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            side = read_sidecar(path) or {}
            out.append({"path": path, "file_name": path.name, "post": side.get("post", ""), "sidecar": None,
                        "source": source, "upgrade_of": side.get("file_name", "")})
    member_c = drive / "MemberC"
    if member_c.is_dir():
        for path in sorted(member_c.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                out.append({"path": path, "file_name": f"MemberC-{path.name}", "post": "member_c-folder",
                            "sidecar": None, "source": "member_c-folder", "upgrade_of": ""})
    return out


def list_photos(inbox: Path) -> list[dict]:
    """Every image under the inbox with its post and sidecar, minus the _state folder and marked duplicates."""
    out, seen = [], {}
    for dirpath, dirnames, filenames in os.walk(inbox):
        dirnames[:] = sorted(d for d in dirnames if d != "_state")
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            sidecar = read_sidecar(path)
            if sidecar and sidecar.get("duplicate_of"):
                continue
            if name in seen:
                raise SystemExit(f"two photos share the file name {name}: {seen[name]} and {path}")
            seen[name] = path
            out.append({"path": path, "file_name": name, "post": post_of(path, inbox), "sidecar": sidecar,
                        "source": "inbox", "upgrade_of": ""})
    return out


# -- kind (cheap first pass) ---------------------------------------------------------

def text_kind(sidecar: dict | None, file_name: str, post: str = "") -> str:
    """A kind from the caption, thread, note and file names, or other."""
    parts = [post, file_name]
    if sidecar:
        for key in ("message_text", "forwarded_text", "thread_name", "filename", "note"):
            parts.append(str(sidecar.get(key) or ""))
    text = " ".join(parts).lower()
    for kind, words in KIND_ORDER:
        if any(w in text for w in words):
            return kind
    return "other"


def image_kind(make: str, lens: str) -> str | None:
    """A kind from EXIF cues that need no model, or None. Used only when the text gave other.

    The TV-range signature isn't used here: on the vault it also fires on
    matte-graded photoshoots and stage photos, not only video frames.
    """
    if "front" in lens.lower():
        return "selfie"              # phones name the front camera in LensModel
    if make.lower().startswith(PHONE_MAKES):
        return "airport/candid"      # a phone camera, not a fansite or press camera
    return None


# -- one photo --------------------------------------------------------------------------

def load(data: bytes) -> tuple[np.ndarray, str | None, str, str]:
    """Stored-orientation RGB float32 in [0, 1], the format, and the EXIF Make and LensModel."""
    import cv2
    from PIL import Image

    try:
        import pillow_heif  # HEIC, as images.read_image reads it
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    with Image.open(io.BytesIO(data)) as im:
        fmt = im.format
        exif = im.getexif()
        make = str(exif.get(271) or "").strip("\x00 ")
        lens = str(exif.get_ifd(0x8769).get(0xA434) or "").strip("\x00 ")
        if fmt not in ("PNG", "TIFF"):
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    if fmt in ("PNG", "TIFF"):
        # OpenCV keeps 16-bit precision, as images.read_image does.
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError("OpenCV couldn't decode it")
        if arr.ndim == 2:
            arr = arr[..., None]
        arr = np.repeat(arr[..., :1], 3, axis=2) if arr.shape[2] < 3 else arr[..., :3][..., ::-1]
        rgb = arr.astype(np.float32) / (65535.0 if arr.dtype == np.uint16 else 255.0)
    return np.ascontiguousarray(rgb), fmt, make, lens


def exif_orientation(data: bytes) -> int:
    """The EXIF orientation tag (1 when there's none). The sort's face boxes are in the turned frame."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            return int(im.getexif().get(274) or 1)
    except Exception:  # noqa: BLE001  (odd files: no turn)
        return 1


def measure_one(photo: dict, check_double: bool = False, face: dict | None = None, face_source: str = "") -> dict:
    data = photo["path"].read_bytes()
    rgb, fmt, make, lens = load(data)
    kind = text_kind(photo["sidecar"], photo["file_name"], photo["post"])
    if kind == "other":
        kind = image_kind(make, lens) or "other"
    m = measure.measure(rgb, io.BytesIO(data), nbytes=len(data), name=photo["file_name"], kind=kind,
                        face=face, orientation=exif_orientation(data), face_source=face_source)
    gray = measure.gray255(rgb)
    return {
        "file_name": photo["file_name"], "post": photo["post"],
        "width": m.width, "height": m.height, "megapixels": m.megapixels, "bytes": len(data),
        "bpp": measure.bits_per_pixel(len(data), m.width, m.height),
        "jpeg_quality": "" if m.jpeg_quality is None else m.jpeg_quality,
        # Blank unless asked for: no clear gap between hits and misses on the real inbox (measure.double_jpeg).
        # With --double-jpeg, 1 means an off-grid old save showed, and blank still means "not seen".
        "double_jpeg": 1 if check_double and fmt in ("JPEG", "MPO") and measure.double_jpeg(gray) else "",
        "noise": m.noise_sigma, "sharpness": m.sharpness,
        "tv_black": m.tv_black, "tv_white": m.tv_white, "tv_range": int(m.tv_range),
        "damage_class": m.route, "kind": kind, "kind_source": "text",
        **route_columns(m),
        "source": photo.get("source", "inbox"), "upgrade_of": photo.get("upgrade_of", ""), "path": str(photo["path"]),
    }


def blank(v):
    return "" if v is None else v


def route_columns(m: measure.Measurements) -> dict:
    return {"loss2": m.loss2, "loss2_median": m.loss2_median, "loss3": m.loss3, "loss4": m.loss4, "blown_up": m.blown_up, "true_mp": m.true_mp,
            "noise_route": m.noise_route, "sharpness_fixed": m.sharpness_fixed, "video_like": int(m.video_like),
            "levels_fix": int(m.levels_fix), "flags": " ".join(m.flags), "route_reason": m.route_reason,
            "face_px": blank(m.face_px), "face_quality": blank(m.face_quality), "face_source": m.face_source,
            "texture_skin": blank(m.texture_skin), "texture_hair": blank(m.texture_hair), "halo": blank(m.halo),
            "halo_edges": m.halo_edges, "class_loss2": m.route_loss2,
            "face_box": " ".join(f"{v:g}" for v in m.face_box) if m.face_box else ""}


def face_for(photo: dict, caches) -> tuple[dict | None, str]:
    """(main face, face_source) from the sort's caches and run_measure's own (processed.cached_face)."""
    face, known = processed.cached_face(str(photo["path"]), caches)
    if face:
        return face, "cache"
    return None, "no face" if known else ""


def detect_faces(photos: list[dict], log=print) -> None:
    """Find and score the main face of photos no cache covers, on the GPU, into data\\refs\\measure_faces.json.

    Only RetinaFace, SCRFD and eDifFIQA load (a few hundred MB). The photo is read EXIF-rotated, as the sort
    reads it, so the box is in the same frame as the caches' boxes."""
    if not photos:
        return
    from pipeline import images
    path = refs.REFS_DIR / processed.DETECTED_CACHE_NAME
    cache = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def save():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        os.replace(tmp, path)

    try:
        for i, p in enumerate(photos, 1):
            try:
                rgb, _ = images.read_image(p["path"])
                face = processed.detect_main_face(rgb)
                cache[str(p["path"])] = {"width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
                                         "faces": [face] if face else [], "detected_by": "run_measure"}
            except Exception as e:  # noqa: BLE001  (one bad file never stops the run)
                log(f"  face detection failed for {p['file_name']}: {type(e).__name__}: {e}")
            if i % 10 == 0 or i == len(photos):
                save()
                log(f"  faces found for {i}/{len(photos)}")
    finally:
        processed.release()


def measurements_from_row(row: dict) -> measure.Measurements:
    """Rebuild the numbers route() reads from a CSV row (for --reroute)."""
    def num(key, cast=float):
        v = row.get(key, "")
        return None if v in ("", None) else cast(float(v))
    m = measure.Measurements(width=num("width", int), height=num("height", int), megapixels=num("megapixels"),
                             file_format="JPEG" if row.get("jpeg_quality") else None)
    m.jpeg_quality = num("jpeg_quality", int)
    m.bpp = num("bpp")
    m.noise_sigma, m.sharpness = num("noise") or 0.0, num("sharpness") or 0.0
    m.loss2, m.loss3, m.loss4 = num("loss2"), num("loss3"), num("loss4")
    m.loss2_median = num("loss2_median")
    m.blown_up = num("blown_up") or 1.0
    m.noise_route, m.sharpness_fixed = num("noise_route") or 0.0, num("sharpness_fixed") or 0.0
    m.tv_black, m.tv_white = num("tv_black"), num("tv_white")
    m.tv_range = str(row.get("tv_range")) == "1"
    m.video_like = str(row.get("video_like")) == "1"
    m.levels_fix = m.tv_range and m.video_like
    m.face_px, m.face_quality = num("face_px"), num("face_quality")
    m.face_source = row.get("face_source") or ""
    m.texture_skin, m.texture_hair, m.halo = num("texture_skin"), num("texture_hair"), num("halo")
    m.halo_edges = num("halo_edges", int) or 0
    box = str(row.get("face_box") or "").split()
    m.face_box = [float(v) for v in box] if len(box) == 4 else None
    return m


def reroute(row: dict) -> dict:
    """route() again on a saved row, after a threshold change. No photo is read."""
    m = measurements_from_row(row)
    m.true_mp = round(m.megapixels / measure.route_factor(m) ** 2, 3)
    m.route_loss2 = measure.route_by_loss2(m)[0]
    m.flags = measure.flags_of(m)
    m.route, m.route_reason = measure.route(m)
    return {**row, "damage_class": m.route, **route_columns(m)}


# -- the CSV ----------------------------------------------------------------------------

def read_rows(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["file_name"]: r for r in csv.DictReader(f)}


def write_rows(path: Path, rows: dict[str, dict]) -> None:
    """Through a temp file and a rename, so a reader never sees a part-written CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for name in sorted(rows, key=lambda n: (rows[n].get("post", ""), n)):
            w.writerow(rows[name])
    os.replace(tmp, path)


# -- the summary ------------------------------------------------------------------------

def summary(rows: dict[str, dict], failed: list[str], run_line: str, check_double: bool = False,
            csv_name: str = "_index/measure.csv") -> str:
    vals = list(rows.values())
    classes = collections.Counter(r["damage_class"] for r in vals)
    kinds = collections.Counter(r["kind"] for r in vals)
    posts = collections.defaultdict(collections.Counter)
    for r in vals:
        posts[r["post"]][r["damage_class"]] += 1
    tv = sum(1 for r in vals if str(r["tv_range"]) == "1")
    dj = sum(1 for r in vals if str(r["double_jpeg"]) == "1")
    jpegs = sum(1 for r in vals if str(r["jpeg_quality"]) != "")
    lines = [
        "# Measure summary",
        "",
        f"Written by `tools/run_measure.py` from `{csv_name}` ({len(vals)} photos). {run_line}",
        "",
        "## Damage classes",
        "",
        "| Class | What it is | Photos |",
        "|---|---|---|",
    ]
    for c in "ABCD":
        lines.append(f"| {c} | {measure.ROUTES[c].split(':')[0]} | {classes.get(c, 0)} |")
    lines += ["", "## Per post", "", "| Post | A | B | C | D | All |", "|---|---|---|---|---|---|"]
    for post in sorted(posts):
        cnt = posts[post]
        lines.append(f"| {post} | " + " | ".join(str(cnt.get(c, 0)) for c in "ABCD") + f" | {sum(cnt.values())} |")
    sources = collections.defaultdict(collections.Counter)
    for r in vals:
        sources[r.get("source") or "inbox"][r["damage_class"]] += 1
    if len(sources) > 1:
        lines += ["", "## Per source", "", "| Source | A | B | C | D | All |", "|---|---|---|---|---|---|"]
        for src in sorted(sources):
            cnt = sources[src]
            lines.append(f"| {src} | " + " | ".join(str(cnt.get(c, 0)) for c in "ABCD") + f" | {sum(cnt.values())} |")
    flag_counts = collections.Counter(f for r in vals for f in str(r.get("flags") or "").split())
    if flag_counts:
        lines += ["", "## Flags (reported, not routing triggers)", "", "| Flag | Photos |", "|---|---|"]
        lines += [f"| {f} | {n} |" for f, n in sorted(flag_counts.items())]
    lines += ["", "## Kind (first pass from text and EXIF, before CLIP)", "", "| Kind | Photos |", "|---|---|"]
    for k in KINDS:
        if kinds.get(k):
            lines.append(f"| {k} | {kinds[k]} |")
    lines += [
        "",
        "## Signatures",
        "",
        f"- TV-range signature (black point at or over {measure.TV_BLACK_MIN:g}, white point at or under "
        f"{measure.TV_WHITE_MAX:g}): {tv} photos.",
    ]
    if check_double:
        lines.append(f"- Double JPEG seen (an old 8x8 grid off the file's own grid): {dj} of {jpegs} JPEGs. The check "
                     "only sees crop-and-resave, so a blank cell means not seen, not a single save.")
    else:
        lines.append("- Double JPEG: not filled. The grid check showed no clear gap between hits and misses on these "
                     "photos (see `measure.double_jpeg`), so the column stays empty unless `--double-jpeg` is passed.")
    lines.append("- The TV-range signature also fires on matte-graded photoshoots and stage photos, so a levels "
                 "fix needs a video-like source too (docs/tonight.md section 6).")
    if failed:
        lines += ["", f"## Unreadable ({len(failed)}, no row written, a rerun tries them again)", ""]
        lines += [f"- {name}" for name in failed]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", action="store_true", help="measure photos that already have a row")
    ap.add_argument("--limit", type=int, default=0, help="measure at most this many photos")
    ap.add_argument("--workers", type=int, default=4, help="photos read at once")
    ap.add_argument("--no-summary-file", action="store_true", help="print the summary but don't write the doc")
    ap.add_argument("--double-jpeg", action="store_true", help="fill double_jpeg with the grid check (not trusted yet)")
    ap.add_argument("--out", type=Path, help="write measure.csv and measure-summary.md here, not _index and docs")
    ap.add_argument("--all", action="store_true", help="also inbox-upgraded originals and the MemberC folder's files")
    ap.add_argument("--reroute", action="store_true", help="route() again on the CSV's rows, no photo read")
    ap.add_argument("--detect-faces", action="store_true",
                    help="find and score faces on the GPU for photos the sort's caches don't cover (small burst)")
    args = ap.parse_args()

    drive = drive_root()
    inbox = drive / "inbox" / "discord"
    out_csv = (args.out / "measure.csv") if args.out else drive / "_index" / "measure.csv"
    summary_md = (args.out / "measure-summary.md") if args.out else SUMMARY_MD
    csv_name = str(out_csv) if args.out else "_index/measure.csv"
    if not inbox.is_dir():
        raise SystemExit(f"no inbox at {inbox} (set TT_DRIVE to the Drive root)")

    start = time.time()
    if args.reroute:
        rows = {k: reroute(r) for k, r in read_rows(out_csv).items()}
        write_rows(out_csv, rows)
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        text = summary(rows, [], f"Rerouted {stamp} from the saved numbers.", args.double_jpeg, csv_name)
        print(text)
        if not args.no_summary_file:
            summary_md.write_text(text, encoding="utf-8")
        return

    photos = list_photos(inbox) + (list_extra(drive) if args.all else [])
    rows = read_rows(out_csv)
    todo = [p for p in photos if args.force or p["file_name"] not in rows]
    if args.limit:
        todo = todo[:args.limit]
    print(f"measure: {len(photos)} photos found, {len(rows)} rows already, {len(todo)} to measure", flush=True)

    caches = processed.load_face_caches(refs.REFS_DIR)
    if args.detect_faces:
        missing = [p for p in todo if not processed.cached_face(str(p["path"]), caches)[1]]
        print(f"measure: {len(missing)} photos with no cached face record, detecting on the GPU", flush=True)
        detect_faces(missing)
        caches = processed.load_face_caches(refs.REFS_DIR)

    failed, done = [], 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        jobs = {pool.submit(measure_one, p, args.double_jpeg, *face_for(p, caches)): p for p in todo}
        for job in as_completed(jobs):
            photo = jobs[job]
            try:
                row = job.result()
            except Exception as e:  # noqa: BLE001  (one bad file never stops the run)
                failed.append(photo["file_name"])
                print(f"  failed {photo['file_name']}: {e}", flush=True)
                continue
            rows[row["file_name"]] = row
            done += 1
            if done % SAVE_EVERY == 0:
                write_rows(out_csv, rows)
                print(f"  {done}/{len(todo)} measured, {time.time() - start:.0f} s", flush=True)
    write_rows(out_csv, rows)

    took = time.time() - start
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    run_line = f"Last run {stamp}: {done} measured, {len(failed)} failed, {took / 60:.1f} min."
    text = summary(rows, failed, run_line, args.double_jpeg, csv_name)
    print(text)
    if not args.no_summary_file:
        summary_md.parent.mkdir(parents=True, exist_ok=True)
        summary_md.write_text(text, encoding="utf-8")
    print(f"measure: wrote {out_csv} ({len(rows)} rows) in {took:.0f} s")


if __name__ == "__main__":
    main()

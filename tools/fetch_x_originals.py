"""Fetch the full-size X originals of inbox photos named by their X media ID (inbox-upgraded\\x-orig).

    .venv\\Scripts\\python.exe -I tools\\fetch_x_originals.py              check every X-named photo not checked yet
    .venv\\Scripts\\python.exe -I tools\\fetch_x_originals.py --list-only  say what it would fetch, fetch nothing
    .venv\\Scripts\\python.exe -I tools\\fetch_x_originals.py --only NAME  one photo (report goes to report-test.csv)

community archive copies were squashed to JPEG q60. When a photo's file name is an X media ID
(`HPxOUhqagAAqz_t.jpg`, or the grab's `<message>-<attachment>-HPxOUhqagAAqz_t.jpg`), the original
is at pbs.twimg.com/media/<ID>?name=orig. Each one is fetched, checked to be the same picture
(same aspect ratio, and a 48 px grey thumbnail that correlates at 0.9 or better), and kept as
`<inbox stem>.orig.<ext>` with a sidecar `<saved name>.json` when it beats the inbox copy (more
pixels, or the same size with at least 30% more data). pipeline/upgrades.py reads those.

Every photo checked goes into report.csv with its verdict, kept across runs. A photo with an
upgrade sidecar, or with any report.csv verdict except an error, is skipped, so the hourly run
only asks X about new photos. Errors are tried again next run.

Reads only from inbox\\. Writes only inside inbox-upgraded\\x-orig\\.
"""

import argparse
import csv
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

DRIVE = Path(os.environ.get("TT_DRIVE") or r"./data/photos")
OUT_PARTS = ("inbox-upgraded", "x-orig")
REPORT = "report.csv"
REPORT_TEST = "report-test.csv"
KEYS = ["file_name", "post", "media_id", "verdict", "old_px", "new_px", "old_bytes", "new_bytes", "similarity", "url"]
IMAGE_EXTS = ("jpg", "jpeg", "png", "webp")
SAME_PICTURE = 0.9         # thumbnail correlation at or above this is the same picture
ASPECT_TOLERANCE = 0.03    # aspect ratios further apart than this are a different crop
BIGGER = 1.05              # more than this many times the pixels counts as bigger
SAME_SIZE = 0.95           # at least this share of the pixels counts as the same size
MORE_DATA = 1.3            # and then at least this many times the bytes counts as less compressed
PAUSE_S = 0.5              # between requests to pbs.twimg.com

# An optional "<message id>-<attachment id>-" prefix from the Discord grab, then the 15 character media ID.
NAME = re.compile(r"^(?:\d+-\d+-)?([A-Za-z0-9_-]{15})\.(" + "|".join(IMAGE_EXTS) + r")$", re.IGNORECASE)


def media_id(file_name: str) -> str | None:
    """The X media ID in a file name, or None.

    Real IDs are 15 base64url characters with letters in them. A phone's date stamp
    (`20260517_090737.jpg`) is also 15 characters, but only digits and underscores, so it's left out.
    """
    m = NAME.match(file_name)
    if not m:
        return None
    mid = m.group(1)
    if re.fullmatch(r"[\d_]+", mid):
        return None
    return mid


def post_of(path: Path, inbox: Path) -> str:
    """The Discord post a photo came from (the `thread-...` folder), else its folder name."""
    parts = path.relative_to(inbox).parts[:-1]
    return next((p for p in parts if p.startswith("thread-")), parts[-1] if parts else "")


def list_x_photos(inbox: Path) -> list[dict]:
    """Every inbox photo with an X media ID in its name: {file_name, path, post, media_id}."""
    out = []
    for p in sorted(Path(inbox).rglob("*")):
        if not p.is_file() or p.name.endswith(".json"):
            continue
        mid = media_id(p.name)
        if mid:
            out.append({"file_name": p.name, "path": p, "post": post_of(p, inbox), "media_id": mid})
    return out


def read_report(path: Path) -> dict[str, dict]:
    if not Path(path).is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["file_name"]: r for r in csv.DictReader(fh)}


def upgraded_names(out_dir: Path) -> set[str]:
    """Inbox file names that already have an upgrade sidecar."""
    names = set()
    for side in Path(out_dir).glob("*.json"):
        try:
            meta = json.loads(side.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict) and meta.get("file_name"):
            names.add(meta["file_name"])
    return names


def is_checked(file_name: str, report: dict[str, dict], upgraded: set[str]) -> bool:
    """Already done: it has an upgrade sidecar, or report.csv has a verdict for it that isn't an error."""
    if file_name in upgraded:
        return True
    verdict = str((report.get(file_name) or {}).get("verdict") or "")
    return bool(verdict) and not verdict.startswith("error")


def verdict(old_wh: tuple[int, int], old_bytes: int, new_wh: tuple[int, int], new_bytes: int,
            similarity: float) -> str:
    old_px, new_px = old_wh[0] * old_wh[1], new_wh[0] * new_wh[1]
    if similarity < SAME_PICTURE:
        return "different picture or crop"
    if new_px > old_px * BIGGER:
        return "upgrade: bigger"
    if new_px >= old_px * SAME_SIZE and new_bytes > old_bytes * MORE_DATA:
        return "upgrade: same size, less compressed"
    return "no better"


def thumb(im: Image.Image) -> np.ndarray:
    g = np.asarray(im.convert("L").resize((48, 48), Image.BILINEAR), dtype=np.float32).ravel()
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def similarity(old: Image.Image, new: Image.Image) -> float:
    """Thumbnail correlation, or 0 when the aspect ratios differ (a different crop)."""
    ar_old, ar_new = old.width / old.height, new.width / new.height
    if abs(ar_old - ar_new) / ar_old >= ASPECT_TOLERANCE:
        return 0.0
    return float(thumb(old) @ thumb(new))


def fetch(mid: str) -> tuple[str, bytes | None]:
    """(url, bytes) for the original, trying JPEG then PNG. bytes is None when X says 404."""
    last = None
    for fmt in ("jpg", "png"):
        url = f"https://pbs.twimg.com/media/{mid}?format={fmt}&name=orig"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return url, r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return url, None
            last = e
        except Exception as e:  # noqa: BLE001  (network trouble: try the other format, then report it)
            last = e
    raise last


def check_one(photo: dict, out_dir: Path, drive: Path) -> dict:
    """Fetch, compare and (for an upgrade) save one photo. Returns its report row."""
    src = photo["path"]
    rec = {"file_name": photo["file_name"], "media_id": photo["media_id"], "post": photo["post"]}
    with Image.open(src) as old:
        old.load()
        rec["old_px"] = f"{old.width}x{old.height}"
        rec["old_bytes"] = src.stat().st_size
        try:
            url, data = fetch(photo["media_id"])
        except Exception as e:  # noqa: BLE001
            rec["verdict"] = f"error {e}"
            return rec
        rec["url"] = url
        if data is None:
            rec["verdict"] = "gone (404)"
            return rec
        with Image.open(io.BytesIO(data)) as new:
            new.load()
            rec["new_px"] = f"{new.width}x{new.height}"
            rec["new_bytes"] = len(data)
            sim = similarity(old, new)
            rec["similarity"] = round(sim, 4)
            rec["verdict"] = verdict(old.size, rec["old_bytes"], new.size, len(data), sim)
    if rec["verdict"].startswith("upgrade"):
        ext = "png" if "format=png" in url else "jpg"
        dst = out_dir / f"{src.stem}.orig.{ext}"
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
        side = {**rec, "inbox_file": str(src.relative_to(drive)), "saved": dst.name}
        (out_dir / (dst.name + ".json")).write_text(json.dumps(side, indent=2), encoding="utf-8")
    return rec


def write_report(path: Path, rows: dict[str, dict]) -> None:
    """report.csv through a temp file, so pipeline/upgrades.report_ready never sees it missing or cut short."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=KEYS, extrasaction="ignore")
        w.writeheader()
        for name in sorted(rows):
            w.writerow(rows[name])
    os.replace(tmp, path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--drive", type=Path, default=DRIVE, help="the upscaler Drive folder")
    p.add_argument("--list-only", action="store_true", help="say what would be fetched, fetch nothing")
    p.add_argument("--only", help="one inbox file name (report goes to report-test.csv)")
    p.add_argument("--limit", type=int, help="fetch at most this many (report goes to report-test.csv)")
    args = p.parse_args()

    drive = args.drive
    out_dir = drive.joinpath(*OUT_PARTS)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / REPORT
    report = read_report(report_path)
    upgraded = upgraded_names(out_dir)
    photos = list_x_photos(drive / "inbox")
    todo = [ph for ph in photos if not is_checked(ph["file_name"], report, upgraded)]
    if args.only:
        todo = [ph for ph in photos if ph["file_name"] == args.only]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"x originals: {len(photos)} X-named photos in the inbox, {len(photos) - len(todo)} already checked, "
          f"{len(todo)} to fetch", flush=True)
    if args.list_only:
        for ph in todo:
            print(f"  would fetch {ph['media_id']} for {ph['file_name']}")
        return 0
    if not todo:
        return 0

    done = {}
    for ph in todo:
        try:
            rec = check_one(ph, out_dir, drive)
        except Exception as e:  # noqa: BLE001  (an unreadable inbox file or a reply that isn't a picture)
            rec = {"file_name": ph["file_name"], "media_id": ph["media_id"], "post": ph["post"],
                   "verdict": f"error {type(e).__name__}: {e}"}
        done[ph["file_name"]] = rec
        print(f"  {rec['verdict']} | {rec['file_name']} {rec.get('old_px')} -> {rec.get('new_px')}, "
              f"{rec.get('old_bytes')} -> {rec.get('new_bytes')} bytes, similarity {rec.get('similarity')}", flush=True)
        time.sleep(PAUSE_S)

    if args.only or args.limit is not None:
        write_report(out_dir / REPORT_TEST, done)
    else:
        write_report(report_path, {**report, **done})
    print("x originals: " + ", ".join(f"{v} {n}" for v, n in Counter(r["verdict"] for r in done.values()).most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

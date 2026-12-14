"""Find full-size originals of squashed inbox photos by reverse image search (inbox-upgraded\\web).

    .venv\\Scripts\\python.exe -I tools\\find_web_originals.py --dry-run     which photos it would search, calls nothing
    .venv\\Scripts\\python.exe -I tools\\find_web_originals.py --limit 10    the first 10 (references and targets first)
    .venv\\Scripts\\python.exe -I tools\\find_web_originals.py --only NAME   one photo, even if it was checked before
                                                                         or isn't squashed (repeat it for several;
                                                                         tools\\triage.py does, for requests)
    .venv\\Scripts\\python.exe -I tools\\find_web_originals.py --new-only --quiet-without-key --max-minutes 15
                                                                         the hourly run (tools\\hourly-sort.cmd)

Tier 3, after the X originals (tools/fetch_x_originals.py). community archive copies were squashed to
JPEG q60. For every squashed inbox photo with no upgrade yet, a 1600 px copy goes to Google Cloud
Vision's Web Detection, which lists the same picture elsewhere on the web: full matches, partial
matches (crops) and the pages that show it. Each link is rewritten to its site's biggest version
where there's a known trick (SIZE_RULES), then downloaded and checked against Han's copy:

- Same picture: SIFT keypoints fitted with a scale-and-shift model (no real rotation), then the
  candidate is warped onto Han's frame and the two have to correlate at SAME_PICTURE or better.
  That's the match score. A pair the keypoints can't fit falls back to tier 1's check (same aspect
  ratio, 48 px grey thumbnails). SSCD isn't used, because its TorchScript file waits for Charles.
- Crops count, but not ones that lose the picture: the face boxes from the sort's extraction cache
  have to stay inside the candidate, and without boxes it has to keep most of the frame.
- Better: more pixels over the same content (and not just an upscale of a small copy), or the same
  size as a JPEG of higher quality with clearly more data. The candidate that beats Han's copy by
  the most wins.

A win is saved as `<inbox stem>.web.<ext>` with a sidecar `<saved name>.json` in the same shape as
tier 1's, so pipeline/upgrades.py swaps it in for the sort (best upgrade wins) and the next full
sort lists it in _index\\real_pairs.csv. Every photo searched gets a verdict in report.csv: upgraded,
found but no better, no match, or error (errors are tried again next run).

Each raw API answer is kept in data\\web-originals\\responses\\, so redoing the matching never pays
again. Web Detection is free for the first 1,000 images a month, so a counter next to the key file
stops the run at FREE_STOP calls in a month unless --allow-paid is passed. The key is read from
the key file, sent only in the X-Goog-Api-Key header, and never printed or written anywhere.

Reads only from inbox\\. Writes inside inbox-upgraded\\web\\, data\\web-originals\\ and the counter file.
"""

import argparse
import base64
import contextlib
import csv
import datetime
import io
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # the hourly run uses python -I, which leaves the repo off the path

MAX_PIXELS = 150_000_000      # downloads bigger than this are refused before decoding
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

DRIVE = Path(os.environ.get("TT_DRIVE") or r"./data/photos")
KEY_FILE = Path(os.environ.get("TT_VISION_KEY_FILE") or Path.home() / ".config" / "upscaler" / "vision-key")
DATA = Path(os.environ.get("TT_WEB_DATA") or ROOT / "data" / "web-originals")
REFS = Path(os.environ.get("TT_REFS") or ROOT / "data" / "refs")   # the sort's extraction caches, for face boxes
OUT_PARTS = ("inbox-upgraded", "web")
REPORT = "report.csv"
KEYS = ["file_name", "post", "role", "verdict", "why", "old_px", "new_px", "old_bytes", "new_bytes", "score",
        "coverage", "site", "source_url", "page_url", "candidates", "downloaded", "checked_at"]
IMAGE_EXTS = (".jpg", ".jpeg", ".jfif", ".png", ".webp")
SAVE_FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}

API_URL = "https://vision.googleapis.com/v1/images:annotate"
MAX_RESULTS = 20
UPLOAD_EDGE = 1600
UPLOAD_QUALITY = 90
FREE_STOP = 900               # calls in a calendar month (UTC) before the run stops, under the free 1,000

SQUASHED_QUALITY = 70         # JPEG quality at or below this is squashed (Han's copies are q60)
LOW_BPP = 0.35                # or this few bits per pixel
PRIORITY_ROLES = ("reference", "target", "both")

MAX_CANDIDATES = 10           # links tried per photo
MAX_FETCHES = 20              # downloads per photo, counting size fallbacks
FETCH_TIMEOUT_S = 20
MAX_DOWNLOAD_BYTES = 40 * 1024 * 1024
PAUSE_S = 0.5                 # between downloads
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0.0.0 Safari/537.36")
SKIP_HOSTS = re.compile(r"(^|\.)(discordapp\.com|discordapp\.net|discord\.com|encrypted-tbn\d*\.gstatic\.com)$")

WORK_EDGE = 1000              # long side the keypoint match runs at
SAME_PICTURE = 0.9            # correlation over the overlap, at or above this is the same picture
THUMB_SAME = 0.9              # tier 1's thumbnail check for the fallback
ASPECT_TOLERANCE = 0.03
MAX_ROTATION_DEG = 2.0
MIN_INLIERS = 15
FACE_INSIDE = 0.9             # share of each face box that has to stay inside a crop
MAIN_FACE = 0.3               # faces narrower than this share of the biggest one don't count
MIN_COVERAGE_FACES = 0.6      # with face boxes, the candidate keeps at least this much of Han's frame
MIN_COVERAGE = 0.85           # without them
BIGGER = 1.1                  # this many times the pixels over the same content counts as bigger
SAME_SIZE = 0.9
MORE_DATA = 1.3               # bits per pixel against Han's copy, for the same-size upgrade
BETTER_QUALITY = 10           # and at least this much higher JPEG quality
MAX_API_ERRORS = 3            # API errors in a row before the run stops, whatever the status code
UPSCALED = 1.35               # detail_ratio below this: the bigger copy is a blown-up small one


class ApiStop(Exception):
    """The API said no in a way every later photo would hit too (bad key, no billing, quota). The run stops."""


class ApiError(RuntimeError):
    """The API turned down one photo. Several in a row stop the run (MAX_API_ERRORS)."""


class TooBig(Exception):
    pass


# -- HTTP (one class, so the tests swap in a fake) --------------------------------------------------

class Http:
    def post(self, url: str, headers: dict, body: bytes, timeout: float = 60) -> tuple[int, bytes]:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def get(self, url: str, headers: dict, timeout: float = FETCH_TIMEOUT_S,
            max_bytes: int = MAX_DOWNLOAD_BYTES) -> tuple[int, bytes]:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                size = r.headers.get("Content-Length")
                if size and size.isdigit() and int(size) > max_bytes:
                    raise TooBig(f"{int(size)} bytes")
                data = r.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise TooBig(f"over {max_bytes} bytes")
                return r.status, data
        except urllib.error.HTTPError as e:
            return e.code, b""


KEY_SHAPE = re.compile(r"AIza[0-9A-Za-z_-]{35}")


def scrub(text: str, key: str | None) -> str:
    """Error text with the key taken out, in case a server or a library ever echoes it.

    Python can print a header as an escaped bytes value, so the key's escaped form goes too, and so does
    anything shaped like a Google key."""
    text = str(text)
    if key:
        for form in {key, repr(key)[1:-1], repr(key.encode("utf-8"))[2:-1]}:
            if form:
                text = text.replace(form, "[key]")
    return KEY_SHAPE.sub("[key]", text)


# -- the key and the monthly counter ---------------------------------------------------------------

class BadKeyFile(Exception):
    """The key file holds something that isn't a Google API key. Its contents are never printed."""


def read_key(path: Path = KEY_FILE) -> str | None:
    """The API key, or None when the file is missing or empty. Raises BadKeyFile when the file holds
    anything other than one Google API key (AIza plus 35 characters), for example a pasted command."""
    try:
        key = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not key:
        return None
    if not KEY_SHAPE.fullmatch(key):
        raise BadKeyFile(f"{path} doesn't hold a Google API key (one line, starting with AIza, 39 characters). "
                         "Nothing was searched, and the file's contents weren't printed.")
    return key


def counter_file(key_file: Path = KEY_FILE) -> Path:
    """Next to the key, so every copy of the repo on this computer shares one count."""
    return Path(os.environ.get("TT_VISION_COUNTER") or Path(key_file).parent / "vision-calls.json")


def month(now: datetime.datetime | None = None) -> str:
    return (now or datetime.datetime.now(datetime.timezone.utc)).strftime("%Y-%m")


def calls_this_month(path: Path, now=None) -> int:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return int(data.get(month(now), 0))
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


LOCK_STALE_S = 60             # a lock file older than this was left by a crashed run and gets cleared
LOCK_WAIT_S = 30              # how long a run waits for the lock before giving up


@contextlib.contextmanager
def counter_lock(path: Path, stale: float = LOCK_STALE_S, wait: float = LOCK_WAIT_S):
    """Holds `<counter>.lock` while the count is read and written, because the hourly run and the finder bot
    both count calls in the same file, and two read-then-write updates at once would lose one."""
    lock = Path(path).with_name(Path(path).name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + wait
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > stale:
                    lock.unlink()
                    continue
            except OSError:
                continue   # the other run let go between the two checks
            if time.time() > deadline:
                raise TimeoutError(f"{lock} has been held for over {wait:.0f} s")
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


def _read_counts(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_counts(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def add_call(path: Path, now=None) -> int:
    """Counts one call before it's sent (a call that dies on the way may still be billed). Returns the new count."""
    with counter_lock(path):
        data = _read_counts(path)
        m = month(now)
        data[m] = int(data.get(m, 0)) + 1
        _write_counts(path, data)
        return data[m]


def take_call(path: Path, stop: int, now=None) -> int | None:
    """add_call for a caller with its own stop (the finder bot): checks the count and adds one under the same
    lock, so two runs can't both take the last call. Returns the new count, or None when the month is at stop."""
    with counter_lock(path):
        data = _read_counts(path)
        m = month(now)
        if int(data.get(m, 0)) >= stop:
            return None
        data[m] = int(data.get(m, 0)) + 1
        _write_counts(path, data)
        return data[m]


def may_call(count: int, allow_paid: bool) -> bool:
    return allow_paid or count < FREE_STOP


# -- which photos ----------------------------------------------------------------------------------

def post_of(path: Path, inbox: Path) -> str:
    parts = path.relative_to(inbox).parts[:-1]
    return next((p for p in parts if p.startswith("thread-")), parts[-1] if parts else "")


def list_photos(inbox: Path) -> list[dict]:
    out = []
    for p in sorted(Path(inbox).rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out.append({"file_name": p.name, "path": p, "post": post_of(p, inbox)})
    return out


def read_csv(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def base_name(path_text: str) -> str:
    return re.split(r"[\\/]", str(path_text))[-1]


def roles_by_name(photo_rows: list[dict]) -> dict[str, dict]:
    """File name -> {"role", "member"} from photos.csv; a reference, target or both role beats the others."""
    out = {}
    for r in photo_rows:
        name = base_name(r.get("inbox_path") or "")
        role = r.get("role") or ""
        if name not in out or (role in PRIORITY_ROLES and out[name]["role"] not in PRIORITY_ROLES):
            out[name] = {"role": role, "member": r.get("members") or ""}
    return out


def measure_one(path: Path) -> dict:
    """jpeg_quality and bpp for a photo measure.csv doesn't have yet (headers only, no full decode)."""
    from pipeline.measure import jpeg_quality
    with Image.open(path) as im:
        w, h = im.size
    q, _, _ = jpeg_quality(path)
    return {"jpeg_quality": "" if q is None else str(q), "bpp": f"{path.stat().st_size * 8 / max(w * h, 1):.4f}",
            "width": str(w), "height": str(h)}


def is_squashed(row: dict) -> bool:
    try:
        q = int(row.get("jpeg_quality") or 0)
    except ValueError:
        q = 0
    if q and q <= SQUASHED_QUALITY:
        return True
    try:
        bpp = float(row.get("bpp") or 0)
    except ValueError:
        bpp = 0.0
    return 0 < bpp < LOW_BPP


def upgraded_names(upgraded_dir: Path) -> set[str]:
    """Inbox file names with an upgrade sidecar in any inbox-upgraded\\* folder."""
    names = set()
    for side in Path(upgraded_dir).glob("*/*.json"):
        try:
            meta = json.loads(side.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict) or not str(meta.get("verdict") or "").lower().startswith("upgrade"):
            continue
        if meta.get("file_name"):
            names.add(meta["file_name"])
        if meta.get("inbox_file"):
            names.add(base_name(meta["inbox_file"]))
    return names


def read_report(path: Path) -> dict[str, dict]:
    return {r["file_name"]: r for r in read_csv(path)}


def is_done(name: str, report: dict, upgraded: set[str]) -> bool:
    if name in upgraded:
        return True
    verdict = str((report.get(name) or {}).get("verdict") or "")
    return bool(verdict) and not verdict.startswith("error")


def pick_photos(photos: list[dict], measure: dict[str, dict], roles: dict[str, dict], report: dict,
                upgraded: set[str], new_only_names: set[str] | None = None, measure_fn=measure_one) -> list[dict]:
    """Squashed photos not done yet, references and targets first. new_only_names: only these (the hourly run)."""
    out = []
    for ph in photos:
        name = ph["file_name"]
        if new_only_names is not None and name not in new_only_names:
            continue
        if is_done(name, report, upgraded):
            continue
        row = measure.get(name)
        if row is None:
            try:
                row = measure_fn(ph["path"])
            except Exception:  # noqa: BLE001  (an unreadable file waits for the sort to look at it)
                continue
        if not is_squashed(row):
            continue
        r = roles.get(name) or {}
        out.append({**ph, "role": r.get("role", ""), "member": r.get("member", "")})
    out.sort(key=lambda ph: (ph["role"] not in PRIORITY_ROLES, ph["role"] == "dropped"))
    return out


# -- the API call ----------------------------------------------------------------------------------

def upload_bytes(path: Path) -> bytes:
    """A JPEG q90 copy, UPLOAD_EDGE on the long side at most, with no EXIF or other metadata."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((UPLOAD_EDGE, UPLOAD_EDGE), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=UPLOAD_QUALITY)
    return buf.getvalue()


def annotate(http: Http, key: str, image: bytes) -> dict:
    """One Web Detection call. Returns the parsed answer, raises ApiStop or RuntimeError."""
    body = {"requests": [{"image": {"content": base64.b64encode(image).decode("ascii")},
                          "features": [{"type": "WEB_DETECTION", "maxResults": MAX_RESULTS}]}]}
    status, data = http.post(API_URL, {"Content-Type": "application/json", "X-Goog-Api-Key": key},
                             json.dumps(body).encode("utf-8"))
    try:
        parsed = json.loads(data.decode("utf-8") or "{}")
    except ValueError:
        parsed = {}
    if status != 200:
        msg = scrub((parsed.get("error") or {}).get("message") or f"HTTP {status}", key)
        bad_key = "API_KEY" in data.decode("utf-8", "replace") or "api key" in msg.lower()
        if status in (401, 403, 429) or status >= 500 or bad_key:
            raise ApiStop(f"Vision API HTTP {status}: {msg}")
        raise ApiError(f"Vision API HTTP {status}: {msg}")
    first = (parsed.get("responses") or [{}])[0]
    if first.get("error"):
        raise ApiError("Vision API: " + scrub(first["error"].get("message") or "error", key))
    return parsed


def response_path(data_dir: Path, file_name: str) -> Path:
    return Path(data_dir) / "responses" / (Path(file_name).stem + ".json")


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# -- candidates and size rules ---------------------------------------------------------------------

def candidates(response: dict) -> list[dict]:
    """[{"url", "page_url", "kind"}]: full matches, then partial matches, then images listed only under a page."""
    wd = ((response.get("responses") or [{}])[0].get("webDetection")) or {}
    page_of = {}
    page_imgs = []
    for page in wd.get("pagesWithMatchingImages") or []:
        for kind in ("fullMatchingImages", "partialMatchingImages"):
            for img in page.get(kind) or []:
                u = img.get("url")
                if u:
                    page_of.setdefault(u, page.get("url", ""))
                    page_imgs.append((u, "page " + ("full" if kind.startswith("full") else "partial")))
    out, seen = [], set()
    listed = [(i.get("url"), "full") for i in wd.get("fullMatchingImages") or []]
    listed += [(i.get("url"), "partial") for i in wd.get("partialMatchingImages") or []]
    for u, kind in listed + page_imgs:
        if not u or u in seen:
            continue
        seen.add(u)
        parts = urllib.parse.urlsplit(u)
        if parts.scheme not in ("http", "https") or not parts.hostname or SKIP_HOSTS.search(parts.hostname):
            continue
        out.append({"url": u, "page_url": page_of.get(u, ""), "kind": kind})
    return out


def _twitter(p):
    m = re.match(r"^/media/([A-Za-z0-9_-]+)(?:\.(\w+))?", p.path)
    if not m:
        return []
    q = urllib.parse.parse_qs(p.query)
    fmt = (m.group(2) or (q.get("format") or ["jpg"])[0]).lower()
    return [f"https://pbs.twimg.com/media/{m.group(1)}?format={fmt}&name=orig"]


def _sina(p):
    segs = p.path.split("/")
    if len(segs) != 3:   # "", size folder, file
        return []
    return [urllib.parse.urlunsplit((p.scheme, p.netloc, f"/{size}/{segs[2]}", "", "")) for size in ("large", "mw2000")]


def _naver(p):
    q = [(k, v) for k, v in urllib.parse.parse_qsl(p.query, keep_blank_values=True) if k != "type"]
    return [urllib.parse.urlunsplit((p.scheme, p.netloc, p.path, urllib.parse.urlencode(q), ""))]


def _pinterest(p):
    segs = p.path.split("/")
    if len(segs) < 3 or not re.fullmatch(r"\d+x\d*(_RS)?", segs[1]):
        return []
    return [urllib.parse.urlunsplit((p.scheme, p.netloc, "/originals/" + "/".join(segs[2:]), "", ""))]


def _reddit(p):
    name = p.path.rsplit("/", 1)[-1]
    if "-v0-" in name:
        name = name.split("-v0-")[-1]
    return [f"https://i.redd.it/{name}"] if name else []


def _wordpress(p):
    path = re.sub(r"-\d{2,5}x\d{2,5}(\.\w+)$", r"\1", p.path)
    return [urllib.parse.urlunsplit((p.scheme, p.netloc, path, "", ""))]


def _google(p):
    path = re.sub(r"/[swh]\d+(-[a-z0-9-]+)?/", "/s0/", p.path)
    path = re.sub(r"=[swh]\d+[^/]*$", "=s0", path)
    return [urllib.parse.urlunsplit((p.scheme, p.netloc, path, "", ""))]


def _as_is(p):
    return []


# (name, host pattern, path pattern or None, rule). The first row whose host and path match is used.
SIZE_RULES = [
    ("twitter", r"^pbs\.twimg\.com$", r"^/media/", _twitter),
    ("weibo", r"(^|\.)sinaimg\.cn$", None, _sina),
    ("naver", r"(^|\.)pstatic\.net$", None, _naver),
    ("pinterest", r"^i\.pinimg\.com$", None, _pinterest),
    ("reddit", r"^preview\.redd\.it$", None, _reddit),
    ("wordpress", r".", r"/wp-content/uploads/", _wordpress),
    ("wordpress", r"^i\d\.wp\.com$", None, _wordpress),
    ("google", r"(^|\.)(googleusercontent\.com|bp\.blogspot\.com)$", None, _google),
    ("tumblr", r"(^|\.)media\.tumblr\.com$", None, _as_is),
    ("instagram", r"(^|\.)(cdninstagram\.com|fbcdn\.net)$", None, _as_is),   # signed links: changing them breaks them
]

REFERERS = {r"(^|\.)sinaimg\.cn$": "https://weibo.com/", r"(^|\.)pstatic\.net$": "https://m.blog.naver.com/"}


def site_of(url: str) -> str:
    host = urllib.parse.urlsplit(url).hostname or ""
    for name, host_re, path_re, _ in SIZE_RULES:
        if re.search(host_re, host) and (path_re is None or re.search(path_re, urllib.parse.urlsplit(url).path)):
            return name
    return host


def biggest_versions(url: str) -> list[str]:
    """The link rewritten to its site's biggest versions, best first, ending with the link as found."""
    p = urllib.parse.urlsplit(url)
    host = p.hostname or ""
    out = []
    for _, host_re, path_re, rule in SIZE_RULES:
        if re.search(host_re, host) and (path_re is None or re.search(path_re, p.path)):
            out = rule(p)
            break
    out.append(url)
    return list(dict.fromkeys(out))


def download(http: Http, url: str) -> bytes:
    p = urllib.parse.urlsplit(url)
    if p.scheme not in ("http", "https"):
        raise RuntimeError("not an http link")
    headers = {"User-Agent": USER_AGENT, "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8"}
    for host_re, ref in REFERERS.items():
        if re.search(host_re, p.hostname or ""):
            headers["Referer"] = ref
    status, data = http.get(url, headers)
    if status != 200 or not data:
        raise RuntimeError(f"HTTP {status}")
    return data


def open_image(data: bytes) -> Image.Image:
    """Decode a download. Only JPEG, PNG and WebP, and nothing over MAX_PIXELS."""
    im = Image.open(io.BytesIO(data))
    if im.format not in SAVE_FORMATS:
        raise RuntimeError(f"not a photo format ({im.format})")
    if im.width * im.height > MAX_PIXELS:
        raise TooBig(f"{im.width}x{im.height}")
    im.load()
    return im


# -- is it the same picture, and is it better --------------------------------------------------------

def jpeg_quality_of(data: bytes) -> int | None:
    from pipeline.measure import jpeg_quality
    return jpeg_quality(io.BytesIO(data))[0]


def grey(im: Image.Image) -> np.ndarray:
    return np.asarray(ImageOps.exif_transpose(im).convert("L"), dtype=np.uint8)


def _shrink(g: np.ndarray, edge: int) -> tuple[np.ndarray, float]:
    import cv2
    h, w = g.shape
    r = min(1.0, edge / max(h, w))
    if r < 1.0:
        g = cv2.resize(g, (max(1, round(w * r)), max(1, round(h * r))), interpolation=cv2.INTER_AREA)
    return g, r


def _thumb(g: np.ndarray) -> np.ndarray:
    import cv2
    t = cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def _corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    a, b = a[mask].astype(np.float64), b[mask].astype(np.float64)
    if a.size < 100:
        return 0.0
    a -= a.mean()
    b -= b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def match(old: np.ndarray, new: np.ndarray) -> dict | None:
    """Where Han's picture (old, grey) sits in the candidate (new, grey), or None when it isn't the same picture.

    Returns {"score", "inliers", "scale" (candidate px per Han px, linear), "coverage" (share of Han's frame
    inside the candidate), "crop_box" (Han's frame in candidate pixels, clipped), "affine", "method"}.
    """
    import cv2
    oh, ow = old.shape
    nh, nw = new.shape
    ow_img, ro = _shrink(old, WORK_EDGE)
    nw_img, rn = _shrink(new, WORK_EDGE)
    fit = None
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(ow_img, None)
    k2, d2 = sift.detectAndCompute(nw_img, None)
    if d1 is not None and d2 is not None and len(k1) >= 8 and len(k2) >= 8:
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) >= MIN_INLIERS:
            src = np.float32([k1[m.queryIdx].pt for m in good])
            dst = np.float32([k2[m.trainIdx].pt for m in good])
            M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0,
                                                 maxIters=5000, confidence=0.995)
            if M is not None and inl is not None and int(inl.sum()) >= MIN_INLIERS:
                fit = (M, int(inl.sum()))
    if fit is not None:
        M, inliers = fit
        a, b = float(M[0, 0]), float(M[1, 0])
        if abs(math.degrees(math.atan2(b, a))) > MAX_ROTATION_DEG:
            return None
        # warp the candidate onto Han's frame (both at work size) and correlate over the overlap
        size = (ow_img.shape[1], ow_img.shape[0])
        warped = cv2.warpAffine(nw_img, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        mask = cv2.warpAffine(np.full(nw_img.shape, 255, np.uint8), M, size,
                              flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        k = min(1.0, 256 / max(size))
        small = (max(1, round(size[0] * k)), max(1, round(size[1] * k)))
        o_s = cv2.GaussianBlur(cv2.resize(ow_img, small, interpolation=cv2.INTER_AREA), (0, 0), 1.0)
        w_s = cv2.GaussianBlur(cv2.resize(warped, small, interpolation=cv2.INTER_AREA), (0, 0), 1.0)
        m_s = cv2.resize(mask.astype(np.uint8), small, interpolation=cv2.INTER_NEAREST) > 0
        m_s = cv2.erode(m_s.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        score = _corr(o_s, w_s, m_s)
        full = M.astype(np.float64).copy()
        full[:, :2] *= ro / rn
        full[:, 2] /= rn
        method = "keypoints"
    else:
        if abs(ow / oh - nw / nh) / (ow / oh) >= ASPECT_TOLERANCE:
            return None
        score = float(_thumb(old) @ _thumb(new))
        if score < THUMB_SAME:
            return None
        full = np.array([[nw / ow, 0, 0], [0, nw / ow, 0]], dtype=np.float64)
        inliers = 0
        method = "same aspect"
    if score < SAME_PICTURE:
        return None
    corners = np.array([[0, 0], [ow, 0], [ow, oh], [0, oh]], dtype=np.float64)
    mapped = corners @ full[:, :2].T + full[:, 2]
    x0, y0 = mapped.min(axis=0)
    x1, y1 = mapped.max(axis=0)
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x1, nw), min(y1, nh)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    coverage = inter / max((x1 - x0) * (y1 - y0), 1e-6)
    scale = float(math.hypot(full[0, 0], full[1, 0]))
    return {"score": round(float(score), 4), "inliers": int(inliers), "scale": round(scale, 4),
            "coverage": round(float(coverage), 4),
            "crop_box": [int(round(v)) for v in (ix0, iy0, ix1, iy1)], "affine": full.round(5).tolist(),
            "method": method}


def full_frame(box: list[int], w: int, h: int, slack: float = 0.01) -> bool:
    """Han's frame fills the candidate edge to edge (within 1%), so it isn't a crop either way."""
    x0, y0, x1, y1 = box
    return x0 <= w * slack and y0 <= h * slack and x1 >= w * (1 - slack) and y1 >= h * (1 - slack)


def faces_inside(boxes: list[list[float]], m: dict, new_wh: tuple[int, int]) -> bool:
    """Every face box (Han's full-size pixels) keeps FACE_INSIDE of its area inside the candidate."""
    full = np.array(m["affine"], dtype=np.float64)
    nw, nh = new_wh
    for x0, y0, x1, y1 in boxes:
        pts = np.array([[x0, y0], [x1, y1]], dtype=np.float64) @ full[:, :2].T + full[:, 2]
        (a0, b0), (a1, b1) = pts.min(axis=0), pts.max(axis=0)
        area = max((a1 - a0) * (b1 - b0), 1e-6)
        inside = max(0.0, min(a1, nw) - max(a0, 0)) * max(0.0, min(b1, nh) - max(b0, 0))
        if inside / area < FACE_INSIDE:
            return False
    return True


def _loss(region: np.ndarray, s: float) -> float:
    """Mean grey change (0-255) when a region goes down by s and back up."""
    import cv2
    h, w = region.shape
    small = cv2.resize(region, (max(1, round(w / s)), max(1, round(h / s))), interpolation=cv2.INTER_AREA)
    back = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return float(np.abs(region.astype(np.float32) - back.astype(np.float32)).mean())


def detail_ratio(old: np.ndarray, new: np.ndarray, m: dict) -> float | None:
    """How much more fine detail the bigger candidate has than Han's copy blown up to the same size.

    Both go down to Han's size and back up; a real bigger photo loses a lot more than a blown-up copy
    (1.5x to 5.2x on the 15 bigger X originals), and an upscale of Han's copy loses about the same
    (1.0x to 1.3x for a Lanczos upscale saved again at q85).
    It looks at a window of up to 1200 px from the middle of the matched part, at full size.
    None when there's nothing to compare (not bigger, or a sliver).
    """
    import cv2
    s = m["scale"]
    x0, y0, x1, y1 = m["crop_box"]
    if s <= 1.0 or x1 - x0 < 32 or y1 - y0 < 32:
        return None
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    hw, hh = min(600, (x1 - x0) // 2 - 2), min(600, (y1 - y0) // 2 - 2)
    wx0, wy0, wx1, wy1 = cx - hw, cy - hh, cx + hw, cy + hh
    region = new[wy0:wy1, wx0:wx1]
    # Han's copy blown up onto the same window through the match's own fit, so both share one pixel grid
    full = np.array(m["affine"], dtype=np.float64)
    shift = full.copy()
    shift[:, 2] -= (wx0, wy0)
    blown = cv2.warpAffine(old, shift, (region.shape[1], region.shape[0]), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT)
    return _loss(region, s) / max(_loss(blown, s), 1e-3)


def judge(old_info: dict, cand: dict, m: dict, faces: list | None, old_grey: np.ndarray | None = None,
          new_grey: np.ndarray | None = None) -> tuple[str, str]:
    """(sidecar verdict, why). The verdict starts with "upgrade" when the candidate beats Han's copy."""
    if faces:
        if not faces_inside(faces, m, (cand["w"], cand["h"])):
            return "no better", "crop cuts into a face"
        if m["coverage"] < MIN_COVERAGE_FACES:
            return "no better", f"crop keeps only {m['coverage']:.0%} of the picture"
    elif m["coverage"] < MIN_COVERAGE:
        return "no better", f"crop keeps only {m['coverage']:.0%} of the picture (no face boxes to check)"
    gain = m["scale"] ** 2
    if gain >= BIGGER:
        ratio = detail_ratio(old_grey, new_grey, m) if old_grey is not None and new_grey is not None else None
        if ratio is not None and ratio < UPSCALED:
            return "no better", f"{gain:.2f}x the pixels but blown up from a small copy (detail {ratio:.2f})"
        return "upgrade: bigger", f"{gain:.2f}x the pixels" + (f", detail {ratio:.2f}" if ratio is not None else "")
    old_q, new_q = old_info.get("quality"), cand.get("quality")
    old_bpp = old_info["bytes"] * 8 / (old_info["w"] * old_info["h"])
    new_bpp = cand["bytes"] * 8 / (cand["w"] * cand["h"])
    if (gain >= SAME_SIZE and cand.get("format") == "JPEG" and old_q and new_q and new_q >= old_q + BETTER_QUALITY
            and new_bpp >= old_bpp * MORE_DATA):
        return "upgrade: same size, less compressed", f"JPEG q{new_q} against q{old_q}, {new_bpp / old_bpp:.1f}x the data"
    return "no better", f"{gain:.2f}x the pixels" + (f", q{new_q}" if new_q else "")


def rank(cand: dict, m: dict, verdict: str) -> tuple:
    """Bigger beats less compressed; then the most pixels over Han's content, then the most bytes."""
    return (verdict.startswith("upgrade"), verdict == "upgrade: bigger",
            m["scale"] ** 2 * min(m["coverage"], 1.0), cand["bytes"])


# -- one photo -------------------------------------------------------------------------------------

def face_boxes(path: Path, caches: list[dict], wh: tuple[int, int] | None = None) -> list | None:
    """Han's face boxes in full-size pixels from the sort's extraction caches, or None when it has none.

    Boxes are clipped to the frame (a detector box can poke past the edge), and faces under MAIN_FACE
    of the biggest one's width are left out, so a crop may lose a stranger in the background.
    """
    for cache in caches:
        rec = cache.get(str(path))
        if not rec or not rec.get("faces"):
            continue
        s = float(rec.get("scale") or 1.0) or 1.0
        boxes = [[v / s for v in f["box"]] for f in rec["faces"] if f.get("box")]
        if wh:
            w, h = wh
            boxes = [[min(max(x0, 0), w), min(max(y0, 0), h), min(max(x1, 0), w), min(max(y1, 0), h)]
                     for x0, y0, x1, y1 in boxes]
        boxes = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
        if boxes:
            widest = max(b[2] - b[0] for b in boxes)
            return [b for b in boxes if b[2] - b[0] >= MAIN_FACE * widest]
    return None


def load_caches(refs_dir: Path = REFS) -> list[dict]:
    out = []
    for name in ("sort_extract.json", "vault_extract.json"):
        try:
            out.append(json.loads((Path(refs_dir) / name).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return out


def check_photo(ph: dict, response: dict, http: Http, out_dir: Path, drive: Path, caches: list[dict],
                log=print, pause: float = PAUSE_S) -> dict:
    """Try the candidates for one photo, save the best upgrade. Returns its report row."""
    from pipeline.measure import jpeg_quality
    src = ph["path"]
    rec = {"file_name": ph["file_name"], "post": ph["post"], "role": ph.get("role", ""),
           "checked_at": datetime.datetime.now().isoformat(timespec="seconds")}
    with Image.open(src) as im:
        old_grey = grey(im)
    old_h, old_w = old_grey.shape
    oq, _, _ = jpeg_quality(src)
    old_info = {"w": old_w, "h": old_h, "bytes": src.stat().st_size, "quality": oq}
    rec.update(old_px=f"{old_w}x{old_h}", old_bytes=old_info["bytes"])
    cands = candidates(response)[:MAX_CANDIDATES]
    rec["candidates"] = len(cands)
    if not cands:
        rec.update(verdict="no match", why="the search found no copies")
        return rec
    faces = face_boxes(src, caches, (old_w, old_h))
    best = None
    fetches, downloaded, failures, matched = 0, 0, [], 0
    for c in cands:
        versions = biggest_versions(c["url"])
        for url in versions:
            if fetches >= MAX_FETCHES:
                break
            fetches += 1
            try:
                data = download(http, url)
                im = open_image(data)
            except Exception as e:  # noqa: BLE001  (a dead or odd link: try the next size, then the next link)
                failures.append(f"{site_of(url)}: {type(e).__name__}: {e}")
                time.sleep(pause)
                continue
            downloaded += 1
            time.sleep(pause)
            fmt = im.format
            new_grey = grey(im)
            im.close()
            cand = {"url": url, "page_url": c["page_url"], "kind": c["kind"], "bytes": len(data), "format": fmt,
                    "w": new_grey.shape[1], "h": new_grey.shape[0], "data": data,
                    "quality": jpeg_quality_of(data) if fmt == "JPEG" else None}
            try:
                m = match(old_grey, new_grey)
            except Exception as e:  # noqa: BLE001
                failures.append(f"{site_of(url)}: match failed: {e}")
                m = None
            if m is None:
                if url != c["url"]:
                    continue   # a rewrite can land on a placeholder picture, so the next version gets its turn
                break
            matched += 1
            verdict, why = judge(old_info, cand, m, faces, old_grey, new_grey)
            key = rank(cand, m, verdict)
            if best is None or key > best["key"]:
                best = {"key": key, "cand": cand, "m": m, "verdict": verdict, "why": why}
            break   # this link's biggest working version is checked
    rec["downloaded"] = downloaded
    if best is None:
        if downloaded == 0:
            rec.update(verdict="error: no download worked", why="; ".join(failures[:3]))
        else:
            rec.update(verdict="no match", why=f"{downloaded} downloaded, none the same picture")
        return rec
    c, m = best["cand"], best["m"]
    rec.update(new_px=f"{c['w']}x{c['h']}", new_bytes=c["bytes"], score=m["score"], coverage=m["coverage"],
               site=site_of(c["url"]), source_url=c["url"], page_url=c["page_url"], why=best["why"])
    if not best["verdict"].startswith("upgrade"):
        rec["verdict"] = "found but no better"
        return rec
    rec["verdict"] = "upgraded"
    dst = out_dir / f"{src.stem}.web.{SAVE_FORMATS[c['format']]}"
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(c["data"])
    os.replace(tmp, dst)
    side = {"file_name": ph["file_name"], "inbox_file": str(src.relative_to(drive)), "saved": dst.name,
            "verdict": best["verdict"], "why": best["why"], "post": ph["post"], "role": ph.get("role", ""),
            "member": ph.get("member", ""), "site": rec["site"], "source_url": c["url"], "page_url": c["page_url"],
            "match_kind": c["kind"], "old_px": rec["old_px"], "new_px": rec["new_px"], "old_bytes": rec["old_bytes"],
            "new_bytes": c["bytes"], "old_quality": oq, "new_quality": c["quality"], "score": m["score"],
            "inliers": m["inliers"], "scale": m["scale"], "coverage": m["coverage"], "method": m["method"],
            "crop_box": None if full_frame(m["crop_box"], c["w"], c["h"]) else m["crop_box"],
            "found_at": rec["checked_at"]}
    (out_dir / (dst.name + ".json")).write_text(json.dumps(side, indent=2), encoding="utf-8")
    return rec


def write_report(path: Path, rows: dict[str, dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=KEYS, extrasaction="ignore")
        w.writeheader()
        for name in sorted(rows):
            w.writerow(rows[name])
    os.replace(tmp, path)


def merge_report(path: Path, done: dict[str, dict]) -> None:
    """Rows from this run over whatever report.csv holds now (read again, in case another run wrote it)."""
    write_report(path, {**read_report(path), **done})


# -- the run ---------------------------------------------------------------------------------------

def run(args, http: Http | None = None, log=print) -> int:
    http = http or Http()
    drive = Path(args.drive)
    key_file = Path(args.key_file)
    try:
        key = read_key(key_file)
    except BadKeyFile as e:
        log(str(e))
        return 2
    if key is None and not args.dry_run:
        if args.quiet_without_key:
            return 0
        log(f"No Vision API key at {key_file}, so nothing was searched.")
        return 2
    upgraded_dir = drive / OUT_PARTS[0]
    out_dir = drive.joinpath(*OUT_PARTS)
    report_path = out_dir / REPORT
    report = read_report(report_path)
    photo_rows = read_csv(drive / "_index" / "photos.csv")
    new_names = None
    if args.new_only:
        if not photo_rows:
            log("web originals: photos.csv is missing or empty, so the hourly run can't tell new photos apart. Skipped.")
            return 0
        known = {base_name(r.get("inbox_path") or "") for r in photo_rows}
        new_names = {ph["file_name"] for ph in list_photos(drive / "inbox")} - known
    measure = {r["file_name"]: r for r in read_csv(drive / "_index" / "measure.csv")}
    photos = list_photos(drive / "inbox")
    upgraded = upgraded_names(upgraded_dir)
    if args.only:
        only = set(args.only)
        todo = [{**ph, **(roles_by_name(photo_rows).get(ph["file_name"]) or {})}
                for ph in photos if ph["file_name"] in only]
        for ph in todo:
            ph.setdefault("role", "")
            ph.setdefault("member", "")
    else:
        todo = pick_photos(photos, measure, roles_by_name(photo_rows), report, upgraded, new_names)
    if args.limit is not None:
        todo = todo[:args.limit]
    counter = counter_file(key_file)
    used = calls_this_month(counter)
    cached = sum(1 for ph in todo if response_path(args.data, ph["file_name"]).is_file())
    if args.dry_run or not (args.new_only and not todo):
        log(f"web originals: {len(todo)} squashed photos to search ({cached} already have an answer saved), "
            f"{used} API calls used this month, free stop at {FREE_STOP}")
    if args.dry_run:
        for ph in todo:
            saved = response_path(args.data, ph["file_name"]).is_file()
            log(f"  would search {ph['file_name']} [{ph.get('role') or 'no role'}]{' (answer saved)' if saved else ''}")
        return 0
    if not todo:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    caches = load_caches(args.refs)
    deadline = time.time() + args.max_minutes * 60 if args.max_minutes else None
    done, stopped, api_errors = {}, None, 0
    for ph in todo:
        if deadline and time.time() > deadline:
            stopped = f"time's up after {args.max_minutes} minutes"
            break
        rpath = response_path(args.data, ph["file_name"])
        try:
            if rpath.is_file():
                response = json.loads(rpath.read_text(encoding="utf-8"))
            else:
                if not may_call(calls_this_month(counter), args.allow_paid):
                    stopped = f"{FREE_STOP} API calls this month, the free tier guard (pass --allow-paid to go on)"
                    break
                image = upload_bytes(ph["path"])
                add_call(counter)
                try:
                    response = annotate(http, key, image)
                    api_errors = 0
                except ApiError:
                    api_errors += 1
                    if api_errors >= MAX_API_ERRORS:
                        stopped = f"{MAX_API_ERRORS} API errors in a row"
                    raise
                save_json(rpath, response)
            rec = check_photo(ph, response, http, out_dir, drive, caches, log=log, pause=args.pause)
        except ApiStop as e:
            stopped = scrub(e, key)
            break
        except Exception as e:  # noqa: BLE001  (one bad photo must not stop the run)
            rec = {"file_name": ph["file_name"], "post": ph["post"], "role": ph.get("role", ""),
                   "verdict": f"error: {type(e).__name__}: {scrub(e, key)}",
                   "checked_at": datetime.datetime.now().isoformat(timespec="seconds")}
        done[ph["file_name"]] = rec
        log(f"  {rec['verdict']} | {rec['file_name']} {rec.get('old_px')} -> {rec.get('new_px', '-')}, "
            f"{rec.get('old_bytes')} -> {rec.get('new_bytes', '-')} bytes, {rec.get('site') or ''} "
            f"score {rec.get('score', '-')} | {rec.get('why', '')}")
        merge_report(report_path, {ph["file_name"]: rec})   # after every photo, so a crash keeps what was paid for
        if stopped:
            break
    if stopped:
        log(f"web originals: stopped, {stopped}")
    log("web originals: " + (", ".join(f"{v} {n}" for v, n in Counter(
        r["verdict"].split(":")[0] for r in done.values()).most_common()) or "nothing searched")
        + f"; {calls_this_month(counter)} API calls used this month")
    return 1 if stopped and not done else 0


def main(argv=None, http: Http | None = None, log=print) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--drive", type=Path, default=DRIVE, help="the upscaler Drive folder")
    p.add_argument("--key-file", type=Path, default=KEY_FILE, help="the file holding the Vision API key")
    p.add_argument("--data", type=Path, default=DATA, help="where the raw API answers are kept")
    p.add_argument("--refs", type=Path, default=REFS, help="the sort's extraction caches (face boxes)")
    p.add_argument("--dry-run", action="store_true", help="say which photos it would search, call and write nothing")
    p.add_argument("--only", action="append", help="an inbox file name, searched even if it was checked before or "
                   "isn't squashed; repeat it for several")
    p.add_argument("--limit", type=int, help="search at most this many")
    p.add_argument("--new-only", action="store_true", help="the hourly run: only photos photos.csv doesn't list yet")
    p.add_argument("--quiet-without-key", action="store_true", help="exit quietly when the key file is missing")
    p.add_argument("--allow-paid", action="store_true", help=f"keep going past {FREE_STOP} calls this month")
    p.add_argument("--max-minutes", type=float, help="stop starting new photos after this long")
    p.add_argument("--pause", type=float, default=PAUSE_S, help="seconds between downloads")
    return run(p.parse_args(argv), http, log)


if __name__ == "__main__":
    sys.exit(main())

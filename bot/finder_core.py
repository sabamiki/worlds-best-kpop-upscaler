"""The finder bot's search, with no Discord code in it: picture bytes in, a result case and its facts out.

    .venv\\Scripts\\python.exe -I bot\\finder_bot.py --check PHOTO.jpg     runs this on a local file

Issue #18. Order for one picture:

1. **Cache.** The same bytes asked about before get the saved answer, free.
2. **X fast path.** A file named by its X media id, or a pbs.twimg.com link, gets the `name=orig` copy, free.
3. **Google Vision Web Detection** through tools/find_web_originals.py's own pieces (annotate, candidates,
   biggest_versions, download, match, judge, rank). The monthly count is shared with the hourly run through
   `take_call`, so the bot stops at the same 900 free searches a month.

The download-match-judge loop is a copy of check_photo's, with no face boxes (a friend's picture isn't in the
sort, so judge uses its no-faces coverage rule), fewer downloads and a deadline, because someone is waiting.
Downloads refuse any host that resolves to a loopback or private address, redirects included, because
GPU-HOST runs ComfyUI and the model router on localhost.
"""

import datetime
import hashlib
import io
import ipaddress
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import find_web_originals as W  # noqa: E402
from fetch_x_originals import media_id  # noqa: E402

try:  # iPhone photos: GPU-HOST's venv has pillow_heif (constraints.txt)
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:  # noqa: BLE001
    pass

MAX_FETCHES = 12              # downloads per picture, counting size fallbacks (the batch run allows 20)
FETCH_TIMEOUT_S = 15
DEADLINE_S = 120              # one picture's search, after which the best so far wins or it's a timeout
ATTACH_CAP = 20 * 1024 * 1024 # Discord's upload cap for bots
# links that won't open in a browser on their own: Weibo and Naver want their own Referer, Instagram's are signed
NEEDS_ATTACHING = ("weibo", "naver", "instagram")
LOCKED_HOSTS = re.compile(r"(^|\.)(instagram\.com|facebook\.com|fb\.com|tiktok\.com|threads\.net|threads\.com)$")
X_HOST = "pbs.twimg.com"

# result cases (bot/lines.py has the lines for each)
BIGGER, CLEANER, ALREADY, LOCKED, NO_COPIES, DEAD = (
    "bigger", "cleaner", "already_biggest", "locked", "no_copies", "downloads_dead")
NOT_A_PHOTO, UNREADABLE = "not_a_photo", "unreadable"
MONTH_GONE, SEARCH_DOWN, SEARCH_DEAD, TIMEOUT = "month_gone", "search_down", "search_dead", "timeout"
CACHEABLE = (BIGGER, CLEANER, ALREADY, LOCKED, NO_COPIES)
CACHE_VERSION = 2   # answers saved before the same-picture check (2026-12-04) are searched again; Google's replies are kept, so it costs no searches

# -- is it the same photo, or another frame of the same shoot ------------------------------------------------
# Charles, 2026-12-04: an upscale of two women on a beach was made from a different frame of that sunset (the people
# posed differently, the ripples were different), because the matcher's score is one correlation over the whole picture
# and the shared sky and sea carry it (0.98). A true copy, however it was resized, recompressed, cropped or colour-graded,
# leaves no spot that differs once it's lined up; a different frame leaves many.
DIFF_LEVEL = 25         # grey levels of difference (after blurring and evening out the brightness) that mark a different spot
MIN_SPOT_PCT = 0.02     # a differing spot smaller than this share of the picture is noise
MAX_OVERLAY_PCT = 8.0   # a logo, caption or bar: every differing spot near the border, and no more of the picture than this
BORDER_BAND = 0.12      # near the border: within this share of the width or height


def spot_report(old_grey: np.ndarray, new_grey: np.ndarray, m: dict) -> dict | None:
    """Lines the candidate up with the request (through the matcher's own fit), evens out the brightness and finds the spots
    that still differ. Returns {"spots": [(share of the picture in %, x, y as shares of the width and height)], "total_pct"},
    or None when the overlap is too small to judge."""
    import cv2
    ow_img, ro = W._shrink(old_grey, W.WORK_EDGE)
    nw_img, rn = W._shrink(new_grey, W.WORK_EDGE)
    full = np.array(m["affine"], dtype=np.float64)           # the match's fit, in full-size pixels: back to work size
    M = full.copy()
    M[:, :2] *= rn / ro
    M[:, 2] *= rn
    size = (ow_img.shape[1], ow_img.shape[0])
    warped = cv2.warpAffine(nw_img, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    valid = cv2.warpAffine(np.full(nw_img.shape, 255, np.uint8), M, size,
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if valid.sum() < 2000:
        return None                                          # too little overlap to judge: the match's own score stands
    weight = valid.astype(np.float32)

    def blur(img: np.ndarray, sigma: float) -> np.ndarray:
        """A blur that only counts the part of the picture the candidate covers (a cropped copy has empty edges)."""
        return cv2.GaussianBlur(img * weight, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), 1e-3)

    a = blur(ow_img.astype(np.float32), 2.0)
    b = blur(warped.astype(np.float32), 2.0)
    # even out the brightness: a slow gain across the frame (vignettes, gradients), then the tone curve (filters)
    low_a, low_b = blur(a, 50.0), blur(b, 50.0)
    b = b * np.clip((low_a + 1.0) / (low_b + 1.0), 0.5, 2.0)
    q = np.linspace(0, 100, 129)
    b = np.interp(b, np.percentile(b[valid], q), np.percentile(a[valid], q))
    spots = (np.abs(a - b) > DIFF_LEVEL) & valid
    spots = cv2.erode(spots.astype(np.uint8), np.ones((5, 5), np.uint8))    # thin lines of misalignment vanish, patches stay
    n, _, stats, cent = cv2.connectedComponentsWithStats(spots)
    total = float(valid.sum())
    h, w = ow_img.shape
    found = [(stats[i, cv2.CC_STAT_AREA] / total * 100, cent[i][0] / w, cent[i][1] / h) for i in range(1, n)
             if stats[i, cv2.CC_STAT_AREA] / total * 100 >= MIN_SPOT_PCT]
    return {"spots": found, "total_pct": sum(f[0] for f in found)}


def content_differs(old_grey: np.ndarray, new_grey: np.ndarray, m: dict) -> str | None:
    """None when the candidate is the same photo as the requested one: any size or crop, recompressed, colour-graded, or with
    a logo or caption near the border. Otherwise a short reason: it's another frame, or edited in the middle."""
    rep_ = spot_report(old_grey, new_grey, m)
    if rep_ is None or not rep_["spots"]:
        return None

    def near_border(x: float, y: float) -> bool:
        return min(x, 1 - x, y, 1 - y) <= BORDER_BAND

    if rep_["total_pct"] <= MAX_OVERLAY_PCT and all(near_border(x, y) for _, x, y in rep_["spots"]):
        return None                                          # a logo, a caption or a stamp on the edge (a bar over a busy
                                                             # picture breaks into several pieces, all along the border)
    return f"another frame or an edited picture: {len(rep_['spots'])} spots differ, {rep_['total_pct']:.1f}% of it"


@dataclass
class Result:
    case: str
    facts: dict = field(default_factory=dict)
    prefixes: list = field(default_factory=list)   # "cache_hit", "x_free"
    attach: bytes | None = None
    attach_name: str | None = None
    searched: bool = False   # a Vision call was made for it, so it counts against the day caps
    detail: str = ""         # for the log, never shown to friends


# -- downloads that can't reach GPU-HOST's own services --------------------------------------------------

def public_host(host: str) -> bool:
    """True when every address the host resolves to is a public one."""
    if not host:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
                or ip.is_unspecified):
            return False
    return True


class Refused(Exception):
    pass


class _CheckRedirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, check):
        self.check = check

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not self.check(urllib.parse.urlsplit(newurl).hostname or ""):
            raise Refused(f"redirect to a private address ({urllib.parse.urlsplit(newurl).hostname})")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class SafeHttp(W.Http):
    """W.Http with every GET (and every redirect) checked against private addresses."""

    def __init__(self, host_ok=public_host):
        self.host_ok = host_ok
        self.opener = urllib.request.build_opener(_CheckRedirects(host_ok))

    def get(self, url, headers, timeout=FETCH_TIMEOUT_S, max_bytes=W.MAX_DOWNLOAD_BYTES):
        host = urllib.parse.urlsplit(url).hostname or ""
        if not self.host_ok(host):
            raise Refused(f"{host} isn't a public address")
        req = urllib.request.Request(url, headers=headers)
        try:
            with self.opener.open(req, timeout=timeout) as r:
                size = r.headers.get("Content-Length")
                if size and size.isdigit() and int(size) > max_bytes:
                    raise W.TooBig(f"{int(size)} bytes")
                data = r.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise W.TooBig(f"over {max_bytes} bytes")
                return r.status, data
        except urllib.error.HTTPError as e:
            return e.code, b""


# -- small helpers --------------------------------------------------------------------------------------

def mb(n: int) -> str:
    return f"{n / 1_000_000:.1f}"


def x_media_id(file_name: str, source_url: str) -> str | None:
    """The X media id from a pbs.twimg.com link or an X-named file, or None."""
    if source_url:
        p = urllib.parse.urlsplit(source_url)
        m = re.match(r"^/media/([A-Za-z0-9_-]{10,20})", p.path)
        if p.hostname == X_HOST and m:
            return m.group(1)
    return media_id(Path(file_name or "").name) if file_name else None


def locked_pages(response: dict) -> list[str]:
    """Pages on login-walled sites (Instagram, Facebook, TikTok, Threads) that show the picture."""
    wd = ((response.get("responses") or [{}])[0].get("webDetection")) or {}
    out = []
    for page in wd.get("pagesWithMatchingImages") or []:
        u = page.get("url") or ""
        if LOCKED_HOSTS.search(urllib.parse.urlsplit(u).hostname or ""):
            out.append(u)
    return out


MEMBER_NAMES = ("alpha", "beta", "gamma", "delta", "epsilon")


def member_from_labels(response: dict) -> str | None:
    """The one GROUP member Google's labels name for the picture (web entities and best-guess labels), or None
    when they name none or several."""
    wd = ((response.get("responses") or [{}])[0].get("webDetection")) or {}
    text = " ".join([e.get("description", "") for e in wd.get("webEntities") or []]
                    + [b.get("label", "") for b in wd.get("bestGuessLabels") or []]).lower()
    found = [m for m in MEMBER_NAMES if re.search(rf"\b{m}\b", text)]
    return found[0] if len(found) == 1 else None


def locked_site(url: str) -> str:
    host = urllib.parse.urlsplit(url).hostname or ""
    for name in ("instagram", "facebook", "tiktok", "threads"):
        if name in host:
            return name
    return host


def facts_block(r: Result) -> str:
    """The plain lines under the joke. The code writes these, never the line bank."""
    f = r.facts
    out = []
    if r.case in (BIGGER, CLEANER, ALREADY) and f.get("new_w"):
        size = f"{f['new_w']}x{f['new_h']} from {f.get('site') or 'the web'}"
        if r.case == BIGGER:
            size += f" ({f['times']}x the pixels of yours, {f['new_mb']} MB)"
        elif r.case == CLEANER:
            size += f" (same size as yours, {f['new_mb']} MB against your {f['old_mb']} MB)"
        elif f["new_w"] * f["new_h"] > f["old_w"] * f["old_h"]:
            # bigger on paper but judged no better: say why, so it doesn't read as "yours is the max" next to a bigger number
            why = f.get("why") or ""
            reason = ("it's just a blown-up copy with no extra detail" if "blown up" in why
                      else "it's cropped and cuts off part of the picture" if "crop" in why
                      else "it doesn't have any more real detail than yours")
            size = (f"{f['new_w']}x{f['new_h']} on {f.get('site') or 'the web'} is bigger on paper, but {reason} "
                    f"(yours is {f['old_w']}x{f['old_h']})")
        else:
            size += f" (yours is {f['old_w']}x{f['old_h']})"
        out.append(size)
        if f.get("direct"):
            out.append(f"direct: <{f['direct']}>" if r.attach else f"direct: {f['direct']}")
        if f.get("page"):
            out.append(f"page: <{f['page']}>")
        if r.attach:
            out.append("(file attached, because that link won't open on its own)")
        po = f.get("passed_over")
        if po:
            out.append(f"{po['site']} has a {po['w']}x{po['h']} too, but it looks blown up from a smaller copy, so "
                       f"this one has more real detail: <{po['url']}>")
        if f.get("near"):
            out.append("-# heads up: this isn't your exact picture, it's another frame from the same shoot or an edited "
                       "version" + (" (yours is already the biggest of its own frame)" if f.get("exact_is_biggest") else ""))
    elif r.case == LOCKED and f.get("page"):
        out.append(f"page: <{f['page']}>")
    return "\n".join(out)


# -- the finder --------------------------------------------------------------------------------------------

class Finder:
    def __init__(self, data_dir: Path, key_file: Path = W.KEY_FILE, stop: int = W.FREE_STOP, http: W.Http | None = None,
                 clock=time.monotonic, max_fetches: int = MAX_FETCHES, deadline_s: float = DEADLINE_S,
                 pause: float = 0.3, log=print):
        self.data = Path(data_dir)
        self.key_file = Path(key_file)
        self.counter = W.counter_file(self.key_file)
        self.stop = stop
        self.http = http or SafeHttp()
        self.clock = clock
        self.max_fetches = max_fetches
        self.deadline_s = deadline_s
        self.pause = pause
        self.log = log

    # cache ----------------------------------------------------------------------------------------------
    def _cache_paths(self, sha: str) -> tuple[Path, Path]:
        d = self.data / "cache"
        return d / f"{sha}.json", d / f"{sha}.file"

    def _cached(self, sha: str) -> Result | None:
        meta, blob = self._cache_paths(sha)
        try:
            rec = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if rec.get("version", 1) < CACHE_VERSION:
            return None
        r = Result(rec["case"], rec.get("facts") or {}, ["cache_hit"], attach_name=rec.get("attach_name"))
        if r.attach_name:
            try:
                r.attach = blob.read_bytes()
            except OSError:
                r.attach_name = None
        return r

    def _save(self, sha: str, r: Result) -> None:
        if r.case not in CACHEABLE:
            return
        meta, blob = self._cache_paths(sha)
        meta.parent.mkdir(parents=True, exist_ok=True)
        if r.attach:
            blob.write_bytes(r.attach)
        rec = {"version": CACHE_VERSION, "case": r.case, "facts": r.facts, "attach_name": r.attach_name if r.attach else None,
               "found_at": datetime.datetime.now().isoformat(timespec="seconds")}
        W.save_json(meta, rec)

    def months_left(self) -> int:
        return max(0, self.stop - W.calls_this_month(self.counter))

    # one picture ---------------------------------------------------------------------------------------------
    def find(self, data: bytes, file_name: str = "", source_url: str = "", spin: bool = False) -> Result:
        """The biggest copy of `data` online. `spin` is original roulette: a free X answer was bigger than theirs, and
        they bet a search that something online beats X's copy too. It skips the cache, always searches with X's
        copy as the one to beat, and sets facts["beat_x"] to whether something did."""
        start = self.clock()
        try:
            with Image.open(io.BytesIO(data)) as im:
                if im.width * im.height > W.MAX_PIXELS:
                    return Result(UNREADABLE, detail=f"{im.width}x{im.height} is too big")
                im.load()
                old_grey = W.grey(im)   # turned upright by its EXIF; a GIF's first frame counts as the photo
        except UnidentifiedImageError:
            return Result(NOT_A_PHOTO, detail="Pillow doesn't know this format")
        except Exception as e:  # noqa: BLE001
            return Result(UNREADABLE, detail=f"{type(e).__name__}: {e}")
        old_h, old_w = old_grey.shape
        old_info = {"w": old_w, "h": old_h, "bytes": len(data), "quality": W.jpeg_quality_of(data)
                    if data[:2] == b"\xff\xd8" else None}
        sha = hashlib.sha256(data).hexdigest()
        if spin:
            return self._spin(data, sha, file_name, source_url, old_info, old_grey, start)
        cached = self._cached(sha)
        if cached:
            return cached
        r, x_copy = self._x_fast_path(data, file_name, source_url, old_info, old_grey)
        if r is None:
            r = self._vision(data, sha, old_info, old_grey, start, x_copy)
        self._save(sha, r)
        return r

    def _facts(self, old_info: dict, cand: dict, m: dict, page: str = "") -> dict:
        return {"old_w": old_info["w"], "old_h": old_info["h"], "old_mb": mb(old_info["bytes"]),
                "new_w": cand["w"], "new_h": cand["h"], "new_mb": mb(cand["bytes"]),
                "times": f"{m['scale'] ** 2:.1f}".rstrip("0").rstrip("."), "site": W.site_of(cand["url"]),
                "direct": cand["url"], "page": page or cand.get("page_url", "")}

    def _result(self, verdict: str, old_info: dict, cand: dict, m: dict, prefixes=None, copies: int = 1,
                why: str = "") -> Result:
        case = BIGGER if verdict == "upgrade: bigger" else CLEANER if verdict.startswith("upgrade") else ALREADY
        facts = self._facts(old_info, cand, m)
        facts["copies"] = copies
        facts["why"] = why
        r = Result(case, facts, list(prefixes or []))
        if facts["site"] in NEEDS_ATTACHING and len(cand["data"]) <= ATTACH_CAP:
            r.attach = cand["data"]
            r.attach_name = f"biggest.{W.SAVE_FORMATS.get(cand['format'], 'jpg')}"
        return r

    def _spin(self, data, sha, file_name, source_url, old_info, old_grey, start) -> Result:
        """The bot passes the X answer's own link as `source_url`, so X's copy is found even when the picture was
        posted as "image.png". Without X's copy there's nothing to beat, so nothing is searched or charged."""
        _, x_copy = self._x_fast_path(data, file_name, source_url, old_info, old_grey, always_search=True)
        if x_copy is None:
            return Result(SEARCH_DOWN, detail="original roulette: X's copy couldn't be fetched, so nothing was searched")
        r = self._vision_search(data, sha, old_info, old_grey, start, x_copy)
        if r.case in CACHEABLE:
            x = x_copy["cand"]
            # a win needs more pixels than X's copy: a same-size repost with a few more bytes doesn't count
            r.facts["beat_x"] = (r.facts.get("direct") != x["url"]
                                 and (r.facts.get("new_w") or 0) * (r.facts.get("new_h") or 0) > x["w"] * x["h"])
            self._save(sha, r)   # searched now, so the next ask gets this answer and no roulette offer
        return r

    def _x_fast_path(self, data, file_name, source_url, old_info, old_grey,
                     always_search: bool = False) -> tuple[Result | None, dict | None]:
        """X's full-size copy of a picture named by its media id, for free. It's the final answer only when it's
        bigger than theirs. When it's the same size, X's copy isn't always the biggest online (fansites post bigger
        ones elsewhere), so the search still runs, with X's copy as a candidate it has to beat."""
        mid = x_media_id(file_name, source_url)
        if not mid:
            return None, None
        for fmt in ("jpg", "png"):
            url = f"https://{X_HOST}/media/{mid}?format={fmt}&name=orig"
            try:
                got = W.download(self.http, url)
                im = W.open_image(got)
            except Exception as e:  # noqa: BLE001  (gone or blocked: Vision gets its turn)
                self.log(f"finder: X fast path {url}: {type(e).__name__}: {e}")
                continue
            new_grey = W.grey(im)
            cand = {"url": url, "page_url": "", "bytes": len(got), "format": im.format, "data": got,
                    "w": new_grey.shape[1], "h": new_grey.shape[0],
                    "quality": W.jpeg_quality_of(got) if im.format == "JPEG" else None}
            im.close()
            m = W.match(old_grey, new_grey)
            if m is not None and (why := content_differs(old_grey, new_grey, m)):
                self.log(f"finder: X copy {mid} is {why}")
                m = None
            if m is None:
                return None, None   # a different picture under that id: let Vision look
            verdict, why = W.judge(old_info, cand, m, None, old_grey, new_grey)
            if verdict == "upgrade: bigger" and not always_search:
                r = self._result(verdict, old_info, cand, m, ["x_free"], why=why)
                r.facts["x_unsearched"] = True   # nobody searched past X, so the bot offers original roulette
                return r, None
            return None, {"key": W.rank(cand, m, verdict), "cand": cand, "m": m, "verdict": verdict, "why": why}
        return None, None

    def _x_only(self, old_info, x_copy, failed: Result) -> Result:
        """The search couldn't run, so X's copy is the answer after all."""
        r = self._result(x_copy["verdict"], old_info, x_copy["cand"], x_copy["m"], ["x_free"], why=x_copy["why"])
        r.detail = f"search didn't run ({failed.case}: {failed.detail}), answered from X"
        return r

    def _vision(self, data, sha, old_info, old_grey, start, x_copy: dict | None = None) -> Result:
        r = self._vision_search(data, sha, old_info, old_grey, start, x_copy)
        if x_copy is not None and r.case in (MONTH_GONE, SEARCH_DOWN, TIMEOUT):
            return self._x_only(old_info, x_copy, r)   # a broken key (SEARCH_DEAD) still goes through, so Charles hears about it
        return r

    def _vision_search(self, data, sha, old_info, old_grey, start, x_copy) -> Result:
        try:
            key = W.read_key(self.key_file)
        except W.BadKeyFile as e:
            return Result(SEARCH_DEAD, detail=str(e))
        if key is None:
            return Result(SEARCH_DEAD, detail=f"no Vision key at {self.key_file}")
        rpath = self.data / "responses" / f"{sha}.json"
        searched = False
        if rpath.is_file():
            response = json.loads(rpath.read_text(encoding="utf-8"))
        else:
            if W.take_call(self.counter, self.stop) is None:
                return Result(MONTH_GONE, detail=f"{self.stop} searches used this month")
            searched = True
            try:
                response = W.annotate(self.http, key, W.upload_bytes(io.BytesIO(data)))
            except W.ApiStop as e:
                msg = W.scrub(e, key)
                status = re.search(r"HTTP (\d+)", msg)
                down = status and (status.group(1) == "429" or status.group(1).startswith("5"))
                return Result(SEARCH_DOWN if down else SEARCH_DEAD, searched=True, detail=msg)
            except (W.ApiError, OSError, ValueError) as e:
                return Result(SEARCH_DOWN, searched=True, detail=W.scrub(f"{type(e).__name__}: {e}", key))
            W.save_json(rpath, response)
        r = self._match_candidates(response, old_info, old_grey, start, x_copy)
        r.searched = searched
        named = member_from_labels(response)
        if named:
            r.facts["label_member"] = named
        return r

    def _match_candidates(self, response, old_info, old_grey, start, x_copy: dict | None = None) -> Result:
        cands = W.candidates(response)[:W.MAX_CANDIDATES]
        locked = locked_pages(response)

        def locked_result(why):
            return Result(LOCKED, {"page": locked[0], "site": locked_site(locked[0])}, detail=why)

        if not cands and x_copy is None:
            return locked_result("only login-walled pages") if locked else Result(NO_COPIES, detail="no copies found")
        best, fetches, downloaded, matched, failures = x_copy, 0, 0, int(x_copy is not None), []
        near = None   # the best candidate that isn't his exact picture (another frame, or edited): offered with a heads-up
        biggest = x_copy   # the matched copy with the most pixels, to own up when it loses for being blown up
        seen = {x_copy["cand"]["url"]} if x_copy else set()
        out_of_time = False
        for c in cands:
            for url in W.biggest_versions(c["url"]):
                if fetches >= self.max_fetches:
                    break
                if self.clock() - start > self.deadline_s:
                    out_of_time = True
                    break
                if url in seen:
                    break   # X's copy, already in the running
                fetches += 1
                try:
                    got = W.download(self.http, url)
                    im = W.open_image(got)
                except Exception as e:  # noqa: BLE001  (a dead or odd link: next size, then next link)
                    failures.append(f"{W.site_of(url)}: {type(e).__name__}: {e}")
                    time.sleep(self.pause)
                    continue
                downloaded += 1
                time.sleep(self.pause)
                new_grey = W.grey(im)
                cand = {"url": url, "page_url": c["page_url"], "kind": c["kind"], "bytes": len(got),
                        "format": im.format, "data": got, "w": new_grey.shape[1], "h": new_grey.shape[0],
                        "quality": W.jpeg_quality_of(got) if im.format == "JPEG" else None}
                im.close()
                near_why = None
                try:
                    m = W.match(old_grey, new_grey)
                    if m is not None and (near_why := content_differs(old_grey, new_grey, m)):
                        failures.append(f"{W.site_of(url)}: {near_why}")
                        self.log(f"finder: {W.site_of(url)} looked like a copy but is {near_why}")
                except Exception as e:  # noqa: BLE001
                    failures.append(f"{W.site_of(url)}: match failed: {e}")
                    m = None
                if m is None:
                    if url != c["url"]:
                        continue   # a rewrite can land on a placeholder, so the next version gets its turn
                    break
                verdict, why = W.judge(old_info, cand, m, None, old_grey, new_grey)
                key = W.rank(cand, m, verdict)
                entry = {"key": key, "cand": cand, "m": m, "verdict": verdict, "why": why, "near_why": near_why}
                if near_why:
                    if near is None or key > near["key"]:
                        near = entry
                    break      # not a copy of his picture: kept aside, and not counted with the copies
                matched += 1
                if best is None or key > best["key"]:
                    best = entry
                if biggest is None or cand["w"] * cand["h"] > biggest["cand"]["w"] * biggest["cand"]["h"]:
                    biggest = entry
                break
            if out_of_time:
                break
        if near is not None and near["verdict"].startswith("upgrade") and (
                best is None or not best["verdict"].startswith("upgrade")):
            # no exact copy is better than his, but another frame of the shoot, or an edited version, is bigger: offer it
            # with a heads-up (Charles, 2026-12-04: "if its retouched or slightly different we can still return it")
            r = self._result(near["verdict"], old_info, near["cand"], near["m"], copies=matched, why=near["why"])
            r.facts.update(near=True, near_why=near["near_why"], exact_is_biggest=best is not None)
            r.detail = f"near copy: {near['near_why']}"
            return r
        if best is not None:
            r = self._result(best["verdict"], old_info, best["cand"], best["m"], copies=matched, why=best["why"])
            r.detail = best["why"]
            b = biggest["cand"]
            if (biggest is not best and "blown up" in biggest["why"] and r.case in (BIGGER, CLEANER)
                    and b["w"] * b["h"] > best["cand"]["w"] * best["cand"]["h"]):
                r.facts["passed_over"] = {"w": b["w"], "h": b["h"], "site": W.site_of(b["url"]), "url": b["url"]}
            return r
        if out_of_time and downloaded == 0:
            return Result(TIMEOUT, detail="deadline before any download")
        if locked:
            return locked_result(f"{downloaded} downloaded, none usable; login-walled pages exist")
        if downloaded == 0:
            return Result(DEAD, detail="; ".join(failures[:3]))
        return Result(NO_COPIES, detail=f"{downloaded} downloaded, none the same picture")

"""Triage the images-to-upscale requests: already great, upscale from a better copy, or upscale (_index\\triage.csv).

    .venv\\Scripts\\python.exe -I tools\\triage.py             every request, then the check folder and its phone sheet
    .venv\\Scripts\\python.exe -I tools\\triage.py --dry-run   measure and print the verdicts, search and write nothing
    .venv\\Scripts\\python.exe -I tools\\triage.py --hourly    tools\\hourly-sort.cmd: prints nothing and does nothing
                                                            unless there's a new request or a new call from Charles

For each request in inbox\\...\\thread-images-to-upscale (pipeline/triage.py has the verdicts):

1. The X check and the web search have to have run on it. An X-named request with no verdict in
   inbox-upgraded\\x-orig\\report.csv runs tools\\fetch_x_originals.py; a request with no verdict in
   inbox-upgraded\\web\\report.csv goes to tools\\find_web_originals.py --only, which searches it even
   when it isn't squashed. The Christmas frames (from the 4K video) and our own full-size downloads in
   manual\\ are never searched.
2. The best copy is the upgrade pipeline/upgrades.py picks for it, else the posted file. It's measured
   again: pixels, JPEG quality, damage class and flags (pipeline/measure.py, with the main face from the
   sort's caches for the smeared-face rule) and how much real detail it has
   (pipeline/triage.real_size, so a blown-up copy counts at its true size). Measurements are cached in
   data\\triage\\measure.json, so a rerun only measures new or changed files.
3. The lines in config/triage.json give the threshold verdict; Charles's call beats it.
4. Every already great and ask Charles request gets a copy of its best copy in Drive triage\\check\\
   (named by its short name) and a phone sheet in triage\\check\\sheets\\, listed in triage\\check\\index.html.
   Charles drags each copy into triage\\check\\great or triage\\check\\upscale. The next run records it in
   data\\refs\\triage_labels.json (copied to Drive _index\\) and reports how often the line agreed with him.

Rerunning is safe: searches only happen for requests with no verdict yet, calls already recorded stay,
copies he has filed aren't made again, and every file is written through a temp file.
Reads inbox\\ and inbox-upgraded\\ only. Writes _index\\triage.csv, _index\\triage_labels.json, triage\\,
data\\triage\\ and data\\refs\\triage_labels.json.
"""

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))           # python -I leaves the repo off sys.path
sys.path.insert(1, str(ROOT / "tools"))

from pipeline import processed, refs  # noqa: E402
from pipeline import triage as T  # noqa: E402
from pipeline import upgrades  # noqa: E402

DATA = Path(os.environ.get("TT_TRIAGE_DATA") or ROOT / "data" / "triage")
LOCK_STALE_S = 2 * 3600


# -- a lock, so the hourly run and a hand run don't write at once ------------------------------------

@contextmanager
def lock(path: Path, stale_s: float = LOCK_STALE_S):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.exists() and time.time() - path.stat().st_mtime > stale_s:
            path.unlink()
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        yield False
        return
    os.write(fd, f"{os.getpid()} {T.now()}".encode())
    os.close(fd)
    try:
        yield True
    finally:
        try:
            path.unlink()
        except OSError:
            pass


# -- what the other tools already know ----------------------------------------------------------------

def rel(drive: Path, p: Path) -> str:
    try:
        return str(Path(p).relative_to(drive))
    except ValueError:
        return str(p)


def needs_x(req: dict, x_report: dict, upgraded: set) -> bool:
    import fetch_x_originals as X
    name = req["file_name"]
    return bool(X.media_id(name)) and not X.is_checked(name, x_report, upgraded)


def needs_web(req: dict, web_report: dict, upgraded: set) -> bool:
    import find_web_originals as W
    return not W.is_done(req["file_name"], web_report, upgraded)


def searchable(req: dict, cfg: dict) -> bool:
    return not T.is_video_frame(req["file_name"], cfg) and not T.is_own_copy(req, cfg)


def reports(drive: Path) -> tuple[dict, dict, set]:
    import find_web_originals as W
    import fetch_x_originals as X
    x_report = X.read_report(drive.joinpath(*X.OUT_PARTS) / X.REPORT)
    web_report = W.read_report(drive.joinpath(*W.OUT_PARTS) / W.REPORT)
    upgraded = W.upgraded_names(drive / W.OUT_PARTS[0])
    return x_report, web_report, upgraded


def run_x_check(drive: Path, log) -> None:
    """The plain run (its --only writes report-test.csv, which nothing reads)."""
    log("triage: X check for new X-named requests")
    res = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "fetch_x_originals.py"), "--drive", str(drive)],
                         capture_output=True, text=True)
    for line in (res.stdout + res.stderr).splitlines():
        log("  " + line)


def run_web_search(drive: Path, names: list[str], max_minutes: float, log, key_file: Path | None = None) -> None:
    import find_web_originals as W
    argv = ["--drive", str(drive), "--quiet-without-key", "--max-minutes", str(max_minutes)]
    if key_file:
        argv += ["--key-file", str(key_file)]
    for n in names:
        argv += ["--only", n]
    log(f"triage: web search for {len(names)} request(s) with no verdict yet")
    W.main(argv, log=lambda line: log("  " + str(line)))


# -- measuring a copy ---------------------------------------------------------------------------------

MEASURE_VERSION = "processed-1"   # bump when measure.route() changes, so cached classes are measured again


def measure_copy(path: Path, cfg: dict, centers=None, face: dict | None = None) -> dict:
    """Pixels, format, JPEG quality, damage class, flags and the stretch readings for one file.

    face: the main face from the sort's caches or run_measure --detect-faces (processed.cached_face), so the
    smeared-face rule can see it. Without one the class comes from loss(2), size and grain only."""
    from PIL import Image
    import find_web_originals as W
    import run_measure
    from pipeline import measure
    data = Path(path).read_bytes()
    rgb, fmt, _, _ = run_measure.load(data)
    m = measure.measure(rgb, io.BytesIO(data), nbytes=len(data), face=face, face_source="cache" if face else "",
                        orientation=run_measure.exif_orientation(data))
    del rgb
    q = measure.jpeg_quality(io.BytesIO(data))[0] if fmt in ("JPEG", "MPO") else None
    with Image.open(io.BytesIO(data)) as im:
        grey = W.grey(im)
    h, w = grey.shape
    readings = T.stretch_readings(grey, cfg["stretch_steps"], centers)
    return {"width": w, "height": h, "format": fmt, "quality": q, "lossless": fmt in ("PNG", "TIFF"),
            "damage_class": m.route, "flags": list(m.flags), "noise": m.noise_sigma, "sharpness": m.sharpness,
            "steps": list(cfg["stretch_steps"]), "readings": readings}


def face_key(face: dict | None) -> list | None:
    return None if not face else [face.get("box"), face.get("quality")]


def cached_measure(path: Path, cfg: dict, cache: dict, key: str, centers=None, face: dict | None = None) -> dict:
    """measure_copy() through the cache: measured again when the file, the stretch steps, the route version
    or the face record changed."""
    st = Path(path).stat()
    stamp = [st.st_size, int(st.st_mtime)]
    hit = cache.get(key)
    if (hit and hit.get("stamp") == stamp and hit.get("steps") == list(cfg["stretch_steps"])
            and hit.get("shifts") == T.SHIFTS and hit.get("version") == MEASURE_VERSION
            and hit.get("face") == face_key(face)):
        return hit
    m = measure_copy(path, cfg, centers, face)
    m["stamp"], m["shifts"], m["version"], m["face"] = stamp, T.SHIFTS, MEASURE_VERSION, face_key(face)
    cache[key] = m
    return m


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).size


def face_in_best(posted: Path, posted_wh, best_wh, meta: dict | None, caches: list) -> list[float] | None:
    """The biggest face box from the sort's cache, moved into the best copy's pixels."""
    import find_web_originals as W
    boxes = W.face_boxes(posted, caches, posted_wh)
    if not boxes:
        return None
    b = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    meta = meta or {}
    s = float(meta.get("scale") or best_wh[0] / posted_wh[0])
    ox, oy = (meta.get("crop_box") or [0, 0])[:2]
    return [b[0] * s + ox, b[1] * s + oy, b[2] * s + ox, b[3] * s + oy]


# -- one request --------------------------------------------------------------------------------------

def triage_one(req: dict, drive: Path, cfg: dict, ups: dict, x_report: dict, web_report: dict, upgraded: set,
               cache: dict, caches: list, video: Path | None, face_caches: list = ()) -> tuple[dict, dict]:
    """(triage.csv row without the final verdict, extra facts for the check folder)."""
    import fetch_x_originals as X
    name, posted = req["file_name"], req["path"]
    side = T.read_sidecar(posted)
    pw, ph = image_size(posted)
    row = {"request": name, "short": req["short"], "folder": req["folder"], "posted_px": f"{pw}x{ph}",
           "checked_at": T.now()}
    if T.is_video_frame(name, cfg):
        row.update(threshold_verdict=T.VIDEO, best_copy=rel(drive, posted), source="4K video",
                   page_url=rel(drive, video) if video else "", best_px=f"{pw}x{ph}",
                   why="a frame from the 4K video; the Christmas runner works from the video",
                   x_check="not searched (video frame)", web_check="not searched (video frame)")
        return row, {"best": posted, "meta": None, "better": False}

    if T.is_own_copy(req, cfg):
        best, meta, better = posted, None, False
        row.update(source=f"{side.get('source') or 'web'} (our own full-size download)",
                   page_url=side.get("post_url") or side.get("image_url") or "", source_url=side.get("image_url", ""),
                   x_check="not searched (our own copy)", web_check="not searched (our own copy)")
    else:
        up = ups.get(name)
        if up:
            best, meta, better = Path(up["path"]), up["meta"], True
            src = "x" if up["source"] == "x-orig" else (meta.get("site") or "web")
            row.update(source=src, page_url=meta.get("page_url", ""),
                       source_url=meta.get("source_url") or meta.get("url") or "")
        else:
            best, meta, better = posted, None, False
            row.update(source="posted on discord", page_url=side.get("message_url", ""))
        xr = x_report.get(name)
        row["x_check"] = ("not an X file name" if not X.media_id(name)
                          else (xr or {}).get("verdict") or ("upgraded" if name in upgraded else "not checked yet"))
        wr = web_report.get(name)
        row["web_check"] = (f"{wr['verdict']}: {wr.get('why', '')}".strip(": ") if wr and wr.get("verdict")
                            else ("upgraded" if name in upgraded else "not searched yet"))

    bw, bh = image_size(best)
    face = face_in_best(posted, (pw, ph), (bw, bh), meta, caches)
    centers = [(bw / 2, bh / 2)] + ([((face[0] + face[2]) / 2, (face[1] + face[3]) / 2)] if face else [])
    main_face = processed.cached_face(str(best), face_caches)[0]
    m = cached_measure(best, cfg, cache, rel(drive, best), centers, main_face)
    long_side = max(m["width"], m["height"])
    real, stretch, near = T.real_size(long_side, m["readings"], cfg)
    verdict, why = T.decide({"real_long": real, "long": long_side, "stretch": stretch, "stretch_near": near,
                             "quality": m["quality"], "lossless": m["lossless"],
                             "damage_class": m["damage_class"], "flags": m.get("flags", [])}, cfg, better)
    row.update(threshold_verdict=verdict, why=why, best_copy=rel(drive, best), best_px=f"{m['width']}x{m['height']}",
               real_long_side=real, stretch=f"{stretch:g}", jpeg_quality="" if m["quality"] is None else m["quality"],
               damage_class=m["damage_class"])
    return row, {"best": best, "meta": meta, "better": better, "face": face}


# -- the check folder ---------------------------------------------------------------------------------

def sync_check(check: Path, rows: list[dict], extra: dict, labels: dict, log, dry_run: bool) -> list[dict]:
    """Copies of the best copy for every great or ask request Charles hasn't called, and nothing else at the top.

    Returns the rows that belong on the sheet (waiting, or already called by him)."""
    shorts = {r["short"]: r for r in rows}
    want = {}
    sheet_rows = []
    for r in rows:
        called = labels["labels"].get(r["request"], {}).get("call")
        if r["threshold_verdict"] not in (T.GREAT, T.ASK) and not called:
            continue
        sheet_rows.append(r)
        if not called:
            best = extra[r["request"]]["best"]
            want[r["short"] + Path(best).suffix.lower()] = best
    if dry_run:
        return sheet_rows
    check.mkdir(parents=True, exist_ok=True)
    for call in T.CALLS:
        (check / call).mkdir(exist_ok=True)
    for p in check.iterdir():   # only our own copies at the top: a known short name that isn't wanted any more
        if p.is_file() and p.suffix.lower() in T.IMAGE_EXTS and p.name not in want and p.stem in shorts:
            p.unlink()
            log(f"  check: took out {p.name} (no longer needs a look)")
    for fname, src in want.items():
        dst = check / fname
        if not dst.exists() or dst.stat().st_size != Path(src).stat().st_size:
            tmp = check / f".{fname}.part"
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
            log(f"  check: copied {fname}")
    return sheet_rows


def make_sheets(check: Path, sheet_rows: list[dict], extra: dict, drive: Path, labels: dict, log, data: Path) -> None:
    """A sheet is made again when it's missing, its best copy changed, or its text changed (a new verdict)."""
    import triage_sheets as S
    sheets = check / "sheets"
    made_path = data / "sheets.json"
    try:
        made = json.loads(made_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        made = {}
    index = []
    for r in sheet_rows:
        e = extra[r["request"]]
        out = sheets / f"{r['short']}.jpg"
        best = Path(e["best"])
        call = labels["labels"].get(r["request"], {}).get("call")
        lines = [f"line says: {r['threshold_verdict']}. {r['why']}",
                 f"best copy from {r['source']}; real detail {r['real_long_side']} px, "
                 f"q{r['jpeg_quality'] or '?'}, class {r['damage_class']}"]
        stamp = {"best": str(best), "lines": lines}
        if not out.exists() or out.stat().st_mtime < best.stat().st_mtime or made.get(r["short"]) != stamp:
            try:
                S.build(e["posted"], best, e.get("face"), out, f"{r['short']}  ({r['folder']})", lines)
                made[r["short"]] = stamp
                log(f"  sheet: {out.name}")
            except Exception as ex:  # noqa: BLE001  (one bad file must not stop the sheet)
                log(f"  sheet failed for {r['short']}: {type(ex).__name__}: {ex}")
                continue
        status = f"you said {call}" if call else "waiting for your call"
        index.append({"short": r["short"], "sheet": out.name, "verdict": r["threshold_verdict"],
                      "why": r["why"], "status": status})
    S.write_index(check, index)
    T.save_json(made_path, made)


# -- the run ------------------------------------------------------------------------------------------

def run(args, log=print) -> int:
    drive = Path(args.drive)
    cfg = T.load_config(args.config)
    reqs = T.list_requests(drive)
    csv_path = drive / T.INDEX / T.CSV_NAME
    check = drive.joinpath(*T.CHECK)
    labels = T.load_labels(args.labels)
    existing = {r["request"]: r for r in T.read_csv(csv_path)}
    filed = T.filed_calls(check)
    by_stem = {}
    for r in reqs:
        by_stem[r["short"]] = r
        by_stem.setdefault(Path(r["file_name"]).stem, r)

    if args.hourly:
        new = [r for r in reqs if r["file_name"] not in existing]
        changed = [s for s, (call, _) in filed.items()
                   if s in by_stem and labels["labels"].get(by_stem[s]["file_name"], {}).get("call") != call]
        # a search that failed or never ran (no key yet, time limit, call guard) is tried again once there's a key
        retry = [r for r in reqs if r["file_name"] in existing and searchable(r, cfg) and Path(args.key_file).is_file()
                 and str(existing[r["file_name"]].get("web_check", "")).startswith(("not searched yet", "error"))]
        if not new and not changed and not retry:
            return 0
        log(f"triage: {len(new)} new request(s), {len(changed)} new call(s) from Charles, "
            f"{len(retry)} search(es) to try again")

    x_report, web_report, upgraded = reports(drive)
    if not args.dry_run and not args.no_search:
        if any(searchable(r, cfg) and needs_x(r, x_report, upgraded) for r in reqs):
            run_x_check(drive, log)
            x_report, web_report, upgraded = reports(drive)
        todo = [r["file_name"] for r in reqs if searchable(r, cfg) and needs_web(r, web_report, upgraded)]
        if todo:
            run_web_search(drive, todo, args.max_minutes, log, args.key_file)
            x_report, web_report, upgraded = reports(drive)
    elif args.dry_run:
        todo = [r["file_name"] for r in reqs if searchable(r, cfg) and needs_web(r, web_report, upgraded)]
        log(f"triage: would search {len(todo)} request(s) with no web verdict yet" + "".join(f"\n  {n}" for n in todo))

    import find_web_originals as W
    ups = {Path(k).name: u for k, u in upgrades.load_upgrades(drive).items()}
    caches = W.load_caches(args.refs)
    face_caches = processed.load_face_caches(args.refs or refs.REFS_DIR)   # main face with its eDifFIQA score
    video = next(iter(sorted(drive.joinpath(*T.VIDEO_DIR).glob("*.mp4"))), None) if drive.joinpath(*T.VIDEO_DIR).is_dir() else None
    cache_path = args.data / "measure.json"
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}

    rows, extra = [], {}
    for req in reqs:
        try:
            row, e = triage_one(req, drive, cfg, ups, x_report, web_report, upgraded, cache, caches, video, face_caches)
        except Exception as ex:  # noqa: BLE001  (one unreadable file waits for the next run)
            log(f"  failed: {req['file_name']}: {type(ex).__name__}: {ex}")
            continue
        e["posted"] = req["path"]
        rows.append(row)
        extra[row["request"]] = e

    threshold = {r["request"]: (r["threshold_verdict"], r.get("why", "")) for r in rows}
    changes = T.record_calls(labels, filed, by_stem, threshold)
    for c in changes:
        log("  call: " + c)
    for r in rows:
        call = labels["labels"].get(r["request"], {}).get("call", "")
        r["charles_call"] = call
        r["verdict"] = T.final_verdict(r["threshold_verdict"], call, extra[r["request"]]["better"])

    if not args.dry_run:
        args.data.mkdir(parents=True, exist_ok=True)
        T.save_json(cache_path, cache)
        T.save_json(args.labels, labels)
        T.save_json(drive / T.INDEX / T.LABELS_NAME, labels)
        T.write_csv(csv_path, rows)
    sheet_rows = sync_check(check, rows, extra, labels, log, args.dry_run)
    if not args.dry_run and not args.no_sheets:
        make_sheets(check, sheet_rows, extra, drive, labels, log, args.data)

    summary(rows, log)
    return 0


def summary(rows: list[dict], log) -> None:
    counts = Counter(r["verdict"] for r in rows)
    log("triage: " + ", ".join(f"{n} {v}" for v, n in counts.most_common()))
    a = T.agreement(rows)
    if a["calls"]:
        judged = a["agreed"] + a["disagreed"]
        log(f"triage: the line agreed with Charles on {a['agreed']} of {judged} calls it made a guess on"
            f" ({a['asked']} more were asks)" + "".join(f"\n  missed {s}: line said {t}, he said {c}"
                                                       for s, t, c in a["misses"]))
    log(f"  {'request':<28} {'posted':>10} {'best':>10} {'real':>5} {'q':>3} cls  {'source':<34} verdict")
    for r in sorted(rows, key=lambda r: (T.VERDICTS.index(r["verdict"]), r["folder"], r["short"])):
        log(f"  {r['short'][:28]:<28} {r['posted_px']:>10} {r.get('best_px', ''):>10} {str(r.get('real_long_side', '')):>5} "
            f"{str(r.get('jpeg_quality', '')):>3} {r.get('damage_class', ''):<3}  {r.get('source', '')[:34]:<34} "
            f"{r['verdict']}{' (his call)' if r.get('charles_call') else ''}  | {r.get('why', '')}")


def main(argv=None, log=print) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--drive", type=Path, default=T.DRIVE, help="the upscaler Drive folder")
    p.add_argument("--config", type=Path, default=T.CONFIG, help="the lines (config/triage.json)")
    p.add_argument("--labels", type=Path, default=T.LABELS, help="Charles's calls (data\\refs\\triage_labels.json)")
    p.add_argument("--data", type=Path, default=DATA, help="the measurement cache folder")
    p.add_argument("--refs", type=Path, default=None, help="the sort's extraction caches (face boxes)")
    p.add_argument("--dry-run", action="store_true", help="measure and print, search and write nothing")
    p.add_argument("--hourly", action="store_true", help="quiet no-op unless there's a new request or a new call")
    p.add_argument("--no-search", action="store_true", help="don't run the X check or the web search")
    p.add_argument("--no-sheets", action="store_true", help="skip the phone sheets")
    p.add_argument("--max-minutes", type=float, default=15, help="time limit for the web search")
    p.add_argument("--key-file", type=Path, default=None, help="the Vision API key file (only checked for, never read here)")
    args = p.parse_args(argv)
    import find_web_originals as W
    if args.refs is None:
        args.refs = W.REFS
    if args.key_file is None:
        args.key_file = W.KEY_FILE
    with lock(args.data / "triage.lock") as held:
        if not held:
            if not args.hourly:
                log(f"another triage run holds {args.data / 'triage.lock'}; try again in a few minutes")
            return 3
        return run(args, log)


if __name__ == "__main__":
    sys.exit(main())

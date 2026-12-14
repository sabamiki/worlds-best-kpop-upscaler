"""The member sort for every inbox photo outside the five seed posts (issues #9 and #11).

Pieces shared by tools/apply_review.py (Charles's hand sort) and tools/run_autosort.py
(the full sort):

- Which photos: every image in the vault, unsorted and images-to-upscale posts, minus
  sidecars marked duplicate_of.
- Which file: the X original from inbox-upgraded\\x-orig when one exists (pipeline/upgrades.py),
  read at its full size, otherwise the inbox copy, shrunk to CAP_EDGE on the long side as the
  828d0d1 vault sort did (Han's copies were blown up and squashed, so their full size is fake).
- Charles's labels: data\\refs\\manual_labels.json, written by apply_review. His call always
  wins for the photo. The model's guess when he filed it is kept as model_guess, from the
  828d0d1 rule on the inbox copy, and is never overwritten.
- The gallery (pipeline/gallery.py): the seed faces, plus his faces when it's clear which face
  in the photo is hers, plus his not-GROUP faces as known negatives, plus auto-accepted faces that
  clear the learning bar.
- Roles: reference and target by the rules in docs/issue-1-sorting.md section 2. A photo can be both.

The GPU side (extraction) imports inside its function, so the tests run without torch.
"""

import contextlib
import csv
import datetime
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

from . import gallery as G
from . import refs, sort_seeds

DRIVE = sort_seeds.DRIVE
INBOX = sort_seeds.INBOX
VAULT_POST = "thread-community-archive"
SORT_POSTS = (VAULT_POST, "thread-unsorted", "thread-images-to-upscale")
TARGET_POSTS = ("thread-images-to-upscale",)   # issue-1-sorting.md: always targets, never references
VAULT_CACHE = refs.REFS_DIR / "vault_extract.json"   # 828d0d1's cache: inbox copies at the cap, keyed by inbox path
SORT_CACHE = refs.REFS_DIR / "sort_extract.json"     # this sort's cache, keyed by the file actually read
LABELS_FILE = refs.REFS_DIR / "manual_labels.json"
GALLERY_FILE = refs.REFS_DIR / "gallery.npz"
UPGRADE_MEASURE = refs.REFS_DIR / "upgrade_measure.json"   # measure.csv numbers for files it hasn't measured (upgrades, new photos)
LOCK_FILE = refs.REFS_DIR / "autosort.lock"
LOCK_STALE_S = 2 * 3600     # a lock older than this is left over from a crash

CAP_EDGE = 1500             # from tonight.md: inbox copies are scored at about 1500 px on the long side
GALLERY_MIN_PX = 64         # starting value, tune on real photos. Narrower faces are too rough to teach the gallery
TARGET_FACE_PX = 256        # issue-1-sorting.md section 2: a face under about 256 px wide (in the full file) is worth improving
TARGET_CLASSES = ("A", "B", "C")   # damage classes the pipeline improves (D is clean)
BATCH = 20                  # photos per extraction burst, so the shared GPU gets breaks
PAUSE_S = 3.0               # seconds between bursts
TOP_K_BUMP = 20             # as run_vault_sort: a member with more than sort_seeds.TOP_K references copies this many

NOT_GROUP = G.NOT_GROUP
GROUP_FOLDER, SKIP_FOLDER = "group shot", "skip"
FOLDERS = tuple(refs.MEMBERS) + (NOT_GROUP, GROUP_FOLDER, SKIP_FOLDER)
CSV_COLUMNS = ["inbox_path", "post", "members", "role", "damage_class", "kind", "face_px", "sharpness", "bpp",
               "tv_range", "dup_group", "review_reason",
               "file_path", "upgraded_from", "label_source", "model_guess", "role_reason", "flags", "face_px_full",
               "width", "height", "megapixels", "bytes", "jpeg_quality", "noise", "frame_sharpness",
               "tv_black", "tv_white"]
# measure.csv names its whole-frame sharpness "sharpness"; photos.csv already uses that name for the face crop.
MEASURE_RENAME = {"sharpness": "frame_sharpness"}
MEASURE_COPY = ("damage_class", "bpp", "tv_range", "width", "height", "megapixels", "bytes", "jpeg_quality", "noise",
                "frame_sharpness", "tv_black", "tv_white")

NAME_WORDS = {"Alpha": ["alpha", "alpha_alias"], "Beta": ["beta", "beta_alias"], "Gamma": ["gamma", "gamma_alias"],
              "Delta": ["delta", "delta_alias"], "Epsilon": ["epsilon", "epsilon_alias"]}


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def save_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path, default):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


# -- listing -----------------------------------------------------------------------------

def message_id(name: str, sidecar: dict | None) -> str | None:
    if sidecar and sidecar.get("message_id"):
        return str(sidecar["message_id"])
    head = name.split("-", 1)[0]
    return head if head.isdigit() else None


def caption_members(sidecar: dict | None, name: str) -> list[str]:
    """Members named in the caption, forwarded text or file name (Gamma_Christmas_4K.jpg), first mention first."""
    parts = [name]
    if sidecar:
        for key in ("message_text", "forwarded_text", "filename"):
            parts.append(str(sidecar.get(key) or ""))
    text = " ".join(parts).lower()
    found = []
    for member, words in NAME_WORDS.items():
        hits = [m.start() for w in words for m in re.finditer(rf"(?<![a-z]){re.escape(w)}(?![a-z])", text)]
        if hits:
            found.append((min(hits), member))
    return [m for _, m in sorted(found)]


def list_items(inbox: Path = INBOX, posts=SORT_POSTS) -> list[dict]:
    """Every photo the sort covers, with its sidecar, shoot (message id) and caption hints."""
    out = []
    for post in posts:
        folder = Path(inbox) / post
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in sort_seeds.IMAGE_EXTS:
                continue
            side = sort_seeds.read_sidecar(path)
            if side and side.get("duplicate_of"):
                continue
            out.append({"post": post, "name": path.name, "path": str(path), "sidecar": side,
                        "message_id": message_id(path.name, side), "caption_members": caption_members(side, path.name),
                        "post_member": None, "key": f"{post}/{path.name}"})
    return out


def new_items(items: list[dict], photo_rows: list[dict], labels: dict, recheck=()) -> list[dict]:
    """Photos no sort has placed yet: not in photos.csv and not filed by Charles. The hourly run sorts only these.

    recheck: file names to treat as new anyway (for checking the hourly run against rows it already has).
    """
    known = {r.get("inbox_path") for r in photo_rows}
    filed = set(labels.get("labels", {}))
    recheck = set(recheck)
    return [it for it in items if it["name"] in recheck or (it["path"] not in known and it["name"] not in filed)]


@contextlib.contextmanager
def sort_lock(path: Path = LOCK_FILE, stale_s: float = LOCK_STALE_S):
    """Yields True when this run holds the lock, False when another sort is running. Two sorts at once
    would write photos.csv over each other."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if time.time() - path.stat().st_mtime > stale_s:
            path.unlink()
    except FileNotFoundError:
        pass
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        yield False
        return
    try:
        os.write(fd, f"{os.getpid()} {now()}\n".encode())
        os.close(fd)
        yield True
    finally:
        path.unlink(missing_ok=True)


def working_file(item: dict, ups: dict) -> tuple[str, int | None]:
    """(the file the sort reads, the long-edge cap or None for full size)."""
    u = ups.get(item["path"])
    return (u["path"], None) if u else (item["path"], CAP_EDGE)


# -- extraction (GPU), cached per file --------------------------------------------------------

FULL_SUFFIX = "|full"        # cache key for an inbox copy read at full size (only for the X originals comparison)


def cached_record(path: str, cap, sort_cache: dict, vault_cache: dict) -> dict | None:
    rec = sort_cache.get(path)
    if rec is not None:
        return rec
    if cap == CAP_EDGE and path in vault_cache:
        return vault_cache[path]   # 828d0d1 read the same inbox copy at the same cap
    return None


def extract_files(todo: list[tuple[str, int | None]], sort_cache: dict, log=print, batch: int = BATCH,
                  pause: float = PAUSE_S) -> list[str]:
    """Extract faces for (path, cap) or (path, cap, cache key) entries in short bursts, saving the cache after each burst.

    Returns the errors. The cache key defaults to the path.
    """
    if not todo:
        return []
    import cv2

    from . import images
    errors = []
    models = sort_seeds._load_models()
    try:
        for start in range(0, len(todo), batch):
            for entry in todo[start:start + batch]:
                path, cap = entry[0], entry[1]
                key = entry[2] if len(entry) > 2 else path
                try:
                    rgb, _ = images.read_image(Path(path))
                    h, w = rgb.shape[:2]
                    f = min(1.0, cap / max(h, w)) if cap else 1.0
                    if f < 1.0:
                        rgb = cv2.resize(rgb, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
                    rec = sort_seeds.extract_rgb(np.ascontiguousarray(rgb), models)
                    rec.update({"orig_w": int(w), "orig_h": int(h), "scale": round(f, 5), "cap": cap})
                except Exception as e:  # noqa: BLE001  (one bad file must not stop the run)
                    errors.append(f"{Path(path).name}: {type(e).__name__}: {e}")
                    rec = {"width": 0, "height": 0, "faces": [], "error": str(e), "orig_w": 0, "orig_h": 0,
                           "scale": 1.0, "cap": cap}
                sort_cache[key] = rec
            save_json(SORT_CACHE, sort_cache)
            done = min(start + batch, len(todo))
            log(f"  extracted {done}/{len(todo)}")
            if done < len(todo):
                time.sleep(pause)
    finally:
        sort_seeds.release_models()
    return errors


# -- the seed gallery and the 828d0d1 rule ------------------------------------------------------

def seed_gallery(seeds: list[dict], cache: dict) -> tuple[G.Gallery, dict]:
    """Seed faces that passed the seed sort's identity gates, labeled by their post. Returns (gallery, sort result)."""
    res = sort_seeds.sort_members(seeds, cache, ada_key="ada_rgb", arc_key="arc")
    g = G.Gallery()
    for p in res["photos"]:
        f = p["chosen"]
        if f is None or p.get("identity_reason") is not None or p.get("group"):
            continue
        idx = next((i for i, q in enumerate(cache.get(p["seed"]["path"], {}).get("faces", [])) if q is f), 0)
        g.add(f"{p['seed']['post']}/{p['seed']['name']}#{idx}", p["member"], G.SEED, f["ada_rgb"], f["arc"])
    return g, res


def old_guess(rec: dict, rule: dict) -> dict:
    """What the 828d0d1 rule (one AdaFace centroid per member) made of a photo: its best face's member and cosine."""
    best = None
    for f in rec.get("faces") or []:
        if f.get("width_px", 0) < sort_seeds.TINY_PX:
            continue
        v = G.unit(f["ada_rgb"])
        sims = sorted(((m, float(v @ c)) for m, c in rule["centroids"].items()), key=lambda kv: -kv[1])
        if best is None or sims[0][1] > best[1]:
            best = (sims[0][0], sims[0][1], G.old_rule_decide(f, rule)["status"])
    if best is None:
        return {"model_guess": None, "model_score": None, "model_status": "no face" if not rec.get("faces") else "too small"}
    status = {"accept": "assigned", "review": "ambiguous", "unknown": "not GROUP"}.get(best[2], best[2])
    return {"model_guess": best[0], "model_score": round(best[1], 4), "model_status": status}


# -- Charles's labels ------------------------------------------------------------------------

def load_labels() -> dict:
    return load_json(LABELS_FILE, {"labels": {}})


def save_labels(data: dict, drive: Path | None = None) -> None:
    """data\\refs\\manual_labels.json, plus a copy in the Drive _index folder: his calls are the one thing a rerun can't remake."""
    save_json(LABELS_FILE, data)
    try:
        save_json(Path(drive or DRIVE) / "_index" / "manual_labels.json", data)
    except OSError as e:
        print(f"  couldn't copy manual_labels.json to Drive: {e}")


def charles_face(rec: dict, label: str, base: G.Gallery, members=refs.MEMBERS) -> dict:
    """Which face in a photo Charles filed under a member (or not GROUP) is the one he meant, and whether it teaches.

    For a member: among faces at least GALLERY_MIN_PX wide, the one that one of the models ranks as
    her first, best combined score first. If none does, the photo keeps his label but no face joins
    the gallery: the face found may be someone else in the shot, or too rough to read.
    For not GROUP: the largest usable face.
    """
    faces = rec.get("faces") or []
    usable = [(i, f) for i, f in enumerate(faces) if f.get("width_px", 0) >= GALLERY_MIN_PX]
    if not usable:
        why = "no face found" if not faces else f"no face {GALLERY_MIN_PX} px or wider"
        return {"face_index": None, "joins": False, "why": why}
    if label == NOT_GROUP:
        i, _ = max(usable, key=lambda t: t[1]["width_px"])
        return {"face_index": i, "joins": True, "why": "largest face"}
    best, best_key = None, None
    for i, f in usable:
        ranks_first, total = False, 0.0
        for model, key in G.MODELS:
            sc = {m: s for m, s in G.knn_scores(base, model, f[key]).items() if m in members}
            if sc and max(sc, key=sc.get) == label:
                ranks_first = True
            total += sc.get(label, -1.0)
        k = (ranks_first, total)
        if best_key is None or k > best_key:
            best, best_key = i, k
    if not best_key[0]:
        return {"face_index": best, "joins": False,
                "why": f"neither model ranks {label} first for any face, so the face found may be someone else"}
    return {"face_index": best, "joins": True, "why": "a model ranks her first" if len(usable) > 1 else "only usable face"}


def add_charles(g: G.Gallery, labels: dict, recs: dict) -> list[str]:
    """Adds every joined Charles face. recs: inbox path -> the extract record the label's face_index refers to."""
    added = []
    for name, lab in sorted(labels.get("labels", {}).items()):
        if not lab.get("joins") or lab.get("face_index") is None:
            continue
        if lab["label"] not in refs.MEMBERS and lab["label"] != NOT_GROUP:
            continue
        rec = recs.get(lab["inbox_path"])
        if not rec or lab["face_index"] >= len(rec.get("faces") or []):
            continue
        f = rec["faces"][lab["face_index"]]
        key = f"{lab['post']}/{name}#{lab['face_index']}"
        g.add(key, lab["label"], G.CHARLES, f["ada_rgb"], f["arc"])
        added.append(key)
    return added


# -- roles ------------------------------------------------------------------------------------

def is_group(face: dict, faces: list[dict]) -> bool:
    return any(g is not face and g["width_px"] >= sort_seeds.TINY_PX and g["width_px"] >= sort_seeds.GROUP_RATIO * face["width_px"]
               for g in faces)


def roles(face: dict | None, rec: dict, post: str, measure_row: dict | None, kind: str, group: bool = False) -> dict:
    """reference and target for one member's face in a photo, each with its reason (docs/issue-1-sorting.md section 2).

    The reference gates read the face at the size it was extracted (as the seed and 828d0d1
    gates did). The target size check reads the face in the full file, since that's what gets
    upscaled.
    """
    m = measure_row or {}
    target_why = []
    if post in TARGET_POSTS:
        target_why.append("images to upscale")
    if face is not None:
        scale = float(rec.get("scale") or 1.0) or 1.0
        if face["width_px"] / scale < TARGET_FACE_PX:
            target_why.append("small face")
        if face["sharpness"] < sort_seeds.SHARP_MIN:
            target_why.append("soft face")
    if str(m.get("damage_class") or "") in TARGET_CLASSES:
        target_why.append(f"damage {m['damage_class']}")
    if kind == "video-frame":
        target_why.append("video frame")
    if face is None:
        ref_why = "no face"
    elif post in TARGET_POSTS:
        ref_why = "images to upscale never give references"
    else:
        ref_why = sort_seeds.quality_reason(face["width_px"], face["sharpness"], face["pose"][0], face["quality"], group)
    return {"reference": ref_why is None, "ref_reason": ref_why, "target": bool(target_why),
            "target_reason": ", ".join(target_why)}


def role_name(r: dict) -> str:
    if r["reference"] and r["target"]:
        return "both"
    if r["reference"]:
        return "reference"
    if r["target"]:
        return "target"
    return "matched"


# -- copies -----------------------------------------------------------------------------------

def copy_file(src: Path, dst: Path, replace: bool = False) -> str:
    """Copy src to dst. An existing dst stays unless replace is set and its size differs. Returns what happened."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not replace or dst.stat().st_size == src.stat().st_size:
            return "kept"
        shutil.copy2(src, dst)
        return "replaced"
    shutil.copy2(src, dst)
    return "copied"


def dest_name(item: dict) -> str:
    """Copies keep the inbox file name, so each traces back to its sidecar (even when the bytes come from an upgrade)."""
    return item["name"]


# -- photos.csv -------------------------------------------------------------------------------

def measure_csv(index_dir: Path) -> Path:
    """_index\\measure.csv, or the newest "measure (N).csv" when the Drive sync renamed it after a clash."""
    index_dir = Path(index_dir)
    plain = index_dir / "measure.csv"
    if plain.is_file():
        return plain
    clashes = sorted(index_dir.glob("measure (*).csv"), key=lambda q: q.stat().st_mtime)
    return clashes[-1] if clashes else plain


def read_measure(path: Path) -> dict[str, dict]:
    if not Path(path).is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["file_name"]: r for r in csv.DictReader(fh)}


def measure_columns(row: dict | None) -> dict:
    """measure.csv columns as photos.csv names them (whole-frame sharpness becomes frame_sharpness)."""
    if not row:
        return {}
    out = {MEASURE_RENAME.get(k, k): v for k, v in row.items()}
    return {k: out.get(k, "") for k in MEASURE_COPY}


def read_csv_rows(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv_rows(path: Path, rows: list[dict]) -> None:
    """photos.csv through a temp file. Unknown extra columns from older writers are dropped."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.csv")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in CSV_COLUMNS})
    os.replace(tmp, path)


def upsert_csv_rows(path: Path, new_rows: list[dict]) -> None:
    """Replace rows with the same inbox_path, append the rest, keep everything else as it was."""
    rows = read_csv_rows(path)
    by_path = {r["inbox_path"]: r for r in new_rows}
    out = [by_path.pop(r["inbox_path"], r) for r in rows]
    out.extend(by_path.values())
    write_csv_rows(path, out)


def face_px(face: dict | None, rec: dict) -> tuple:
    if face is None:
        return "", ""
    scale = float(rec.get("scale") or 1.0) or 1.0
    return int(round(face["width_px"])), int(round(face["width_px"] / scale))


# -- measuring the upgraded files (CPU) ---------------------------------------------------------

def measure_row_for(item: dict, wpath: str, ups: dict, measure_rows: dict, up_cache: dict, measure_fn=None) -> dict | None:
    """measure.csv's row for an inbox copy, or the same numbers (cached) for an upgraded original or for a
    photo measure.csv doesn't have yet (one the hourly grab just brought in).

    measure_fn(photo dict) -> row, as tools/run_measure.measure_one. Without it the inbox copy's
    row is used, or None.
    """
    if item["path"] not in ups and item["name"] in measure_rows:
        return measure_rows[item["name"]]
    if wpath in up_cache:
        return up_cache[wpath]
    if measure_fn is None:
        return measure_rows.get(item["name"])
    try:
        row = measure_fn({"path": Path(wpath), "file_name": item["name"], "post": item["post"], "sidecar": item["sidecar"]})
    except Exception as e:  # noqa: BLE001
        row = dict(measure_rows.get(item["name"]) or {}, measure_error=f"{type(e).__name__}: {e}")
    up_cache[wpath] = row
    return row


def kind_for(item: dict, measure_row: dict | None) -> str:
    """measure.csv's kind (it knows video frames and candids), else the seed sort's text kind."""
    if measure_row and measure_row.get("kind") and measure_row["kind"] != "other":
        return measure_row["kind"]
    return sort_seeds.kind_of(item["sidecar"], item["name"])


# -- one Charles label, placed --------------------------------------------------------------

def place_label(item: dict, lab: dict, rec: dict, wpath: str, ups: dict, mrow: dict | None, base: G.Gallery,
                full: G.Gallery, cal: dict, drive: Path = DRIVE, copy: bool = True, refs_dir: Path | None = None) -> dict:
    """Role, copies and the photos.csv row for one photo Charles filed. Updates lab in place with the face it used.

    base: the seed gallery, for picking his face. full: the gallery the group-shot faces are matched against.
    Returns {"row", "faces": [(member, face, roles dict)], "copies": [(kind, path, what)], "role"}.
    """
    label = lab["label"]
    faces = rec.get("faces") or []
    kind = kind_for(item, mrow)
    upgraded = item["path"] in ups
    out = {"faces": [], "copies": []}
    row = {"inbox_path": item["path"], "post": item["post"], "kind": kind, "file_path": wpath,
           "upgraded_from": item["path"] if upgraded else "", "label_source": "charles",
           "model_guess": f"{lab.get('model_guess')}:{lab.get('model_score')}" if lab.get("model_guess") else
           (lab.get("model_status") or ""),
           "review_reason": "", "dup_group": "", "flags": "", **measure_columns(mrow)}
    if label in refs.MEMBERS or label == NOT_GROUP:
        cf = charles_face(rec, label, base)
        lab.update(face_index=cf["face_index"], joins=cf["joins"], gallery_note=cf["why"])
    if label in refs.MEMBERS:
        face = faces[lab["face_index"]] if lab.get("face_index") is not None else None
        r = roles(face, rec, item["post"], mrow, kind, group=bool(face) and is_group(face, faces))
        if not r["reference"] and not r["target"]:
            # He kept it, so it lands in her folder: a photo of her that gives no reference is a target.
            r.update(target=True, target_reason="filed by Charles")
        role = role_name(r)
        px, px_full = face_px(face, rec)
        row.update(members=f"{label}:charles", role=role, face_px=px, face_px_full=px_full,
                   sharpness=round(face["sharpness"], 2) if face else "",
                   role_reason="; ".join(x for x in (f"target: {r['target_reason']}" if r["target"] else "",
                                                     f"not a reference: {r['ref_reason']}" if not r["reference"] else "") if x))
        if face is not None:
            out["faces"].append((label, face, r))
        if copy:
            # His call beats the face match: a copy an earlier sort put in another member's folder goes.
            for other in refs.MEMBERS:
                if other == label:
                    continue
                for stale in (Path(drive) / other / "references" / dest_name(item), Path(drive) / other / "targets" / dest_name(item),
                              Path(refs_dir or refs.REFS_DIR) / other / dest_name(item)):
                    if stale.is_file():
                        stale.unlink()
                        out["copies"].append(("removed from", other, str(stale)))
            src = Path(wpath)
            if r["reference"]:
                out["copies"].append(("reference", label, copy_file(src, Path(drive) / label / "references" / dest_name(item), upgraded)))
                copy_file(src, Path(refs_dir or refs.REFS_DIR) / label / dest_name(item), upgraded)
            if r["target"]:
                out["copies"].append(("target", label, copy_file(src, Path(drive) / label / "targets" / dest_name(item), upgraded)))
        out["role"] = role
    elif label == NOT_GROUP:
        row.update(members="", role="not-group", role_reason="Charles: not GROUP")
        out["role"] = "not-group"
    elif label == "group":
        decided = G.decide_photo(rec, full, cal, item["key"])
        found = sorted({d["member"] for d in decided["decisions"] if d["status"] == "accept"})
        for d in decided["decisions"]:
            if d["status"] == "accept":
                out["faces"].append((d["member"], d["face"], roles(d["face"], rec, item["post"], mrow, kind, group=True)))
        row.update(members=";".join(f"{d['member']}:{d['views']['ada']['scores'][d['member']]:.3f}"
                                    for d in decided["decisions"] if d["status"] == "accept"),
                   role="group", role_reason="Charles: group shot" + (f" ({', '.join(found)})" if found else ""))
        if copy:
            out["copies"].append(("group", "", copy_file(Path(wpath), Path(drive) / "group" / dest_name(item), upgraded)))
        out["role"] = "group"
    else:
        row.update(members="", role="skipped", role_reason="Charles: skip")
        out["role"] = "skipped"
    out["row"] = row
    return out


def charles_summary(labels: dict) -> list[str]:
    """Lines for the README: what Charles filed per folder, and how often the 828d0d1 guess agreed, per member."""
    labs = labels.get("labels", {})
    if not labs:
        return []
    per_folder: dict[str, int] = {}
    agree: dict[str, list[int]] = {}
    no_face = 0
    for lab in labs.values():
        per_folder[lab["folder"]] = per_folder.get(lab["folder"], 0) + 1
        if lab["label"] in refs.MEMBERS:
            if lab.get("model_guess") is None:
                no_face += 1
                continue
            a = agree.setdefault(lab["label"], [0, 0])
            a[1] += 1
            a[0] += int(lab["model_guess"] == lab["label"])
    lines = ["Filed by Charles (data\\refs\\manual_labels.json):", ""]
    lines += [f"- {folder}: {n}" for folder, n in sorted(per_folder.items())]
    right = sum(a[0] for a in agree.values())
    total = sum(a[1] for a in agree.values())
    lines += ["", f"The 828d0d1 sort's top guess matched his call on {right} of {total} member photos with a face"
              + (f" ({100.0 * right / total:.0f}%)" if total else "") + ":"]
    lines += [f"- {m}: {a[0]} of {a[1]}" for m, a in sorted(agree.items())]
    if no_face:
        lines.append(f"- {no_face} more had no face the detector could find, so there was no guess to check")
    return lines + [""]


# -- the review folder ------------------------------------------------------------------------

FOLDER_LABEL = {**{m: m for m in refs.MEMBERS}, NOT_GROUP: NOT_GROUP, GROUP_FOLDER: "group", SKIP_FOLDER: "skip"}


def scan_review(review: Path) -> tuple[dict[str, str], list[str]]:
    """{file name: folder} for every photo in a sorting subfolder, and the loose ones still at the top."""
    filed, loose = {}, []
    if not review.is_dir():
        return filed, loose
    for p in sorted(review.iterdir()):
        if p.is_file() and p.suffix.lower() in sort_seeds.IMAGE_EXTS:
            loose.append(p.name)
        elif p.is_dir() and p.name in FOLDER_LABEL:
            for f in sorted(p.iterdir()):
                if f.is_file() and f.suffix.lower() in sort_seeds.IMAGE_EXTS:
                    filed[f.name] = p.name
    return filed, loose


def record_labels(labels: dict, filed: dict[str, str], by_name: dict, inbox_recs: dict, rule: dict) -> list[str]:
    """New and moved photos into labels. A model_guess already recorded stays. Returns what changed."""
    changes = []
    store = labels.setdefault("labels", {})
    for name, folder in filed.items():
        item = by_name.get(name)
        if item is None:
            continue
        lab = store.get(name)
        if lab is None:
            lab = {"inbox_path": item["path"], "post": item["post"], "first_filed": now(),
                   "model_rule": "828d0d1: one AdaFace centroid per member, inbox copy at 1500 px",
                   **old_guess(inbox_recs.get(item["path"]) or {"faces": []}, rule)}
            store[name] = lab
            changes.append(f"new: {name} -> {folder}")
        elif lab.get("folder") != folder:
            lab["moved_from"] = lab.get("folder")
            lab["moved_at"] = now()
            changes.append(f"moved: {name} {lab.get('folder')} -> {folder}")
        lab["folder"] = folder
        lab["label"] = FOLDER_LABEL[folder]
    return changes

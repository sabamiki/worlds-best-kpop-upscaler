"""The reduced sort: reference faces for each member, from the seed posts only (docs/issue-1-update.md).

Seeds are the five member posts (thread-delta, thread-alpha, thread-beta,
thread-gamma, thread-epsilon). The post name is the label. Each photo gets one
face: the one closest to its member's centroid. Every photo is kept or dropped
with a reason, and the kept ones are ranked by kind (fansign, stage, selfie,
magazine, other), then quality.

Stages:
1. extract(): detect faces (faces.detect), align, measure sharpness, score
   eDifFIQA, read head pose, read the mouth state, embed with AdaFace (both
   channel orders) and ArcFace. Results are cached in data\\refs\\extract.json,
   so a rerun or a threshold change never re-reads Drive or the card.
2. sort_members(): centroids from the largest faces, refined over a few
   rounds, then the drop gates, then the leave-one-out check.
3. write_outputs(): copies the best TOP_K per member into Drive and data\\refs,
   writes index.json, centroids.npz and the numbers in sort.md.

Pure functions (kind, gates, leave-one-out) import nothing heavy, so the tests
run without torch. Everything GPU-side imports inside the functions.
"""

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from . import refs

ROOT = Path(__file__).resolve().parent.parent
# GPU-HOST mounts Drive at B:. Another computer (the Mac) sets TT_DRIVE to its own copy of the same folder,
# so the same code finds the inbox and the member folders there.
DRIVE = Path(os.environ.get("TT_DRIVE") or r"./data/photos")
INBOX = DRIVE / "inbox" / "discord" / "discord-server" / "upscaler"
RESULTS_MD = DRIVE / "results" / "2026-12-01" / "_parts" / "sort.md"
EXTRACT_FILE = refs.REFS_DIR / "extract.json"
LOCAL_REFS = refs.REFS_DIR

SEED_POSTS = {"thread-delta": "Delta", "thread-alpha": "Alpha", "thread-beta": "Beta",
              "thread-gamma": "Gamma", "thread-epsilon": "Epsilon"}
IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".heic", ".heif", ".gif", ".bmp", ".tif", ".tiff"}
# Extra seed folders: photos Charles put straight in a member folder. Top level only, never the
# references\ subfolder (that holds copies of picks). Labels come from the member name, as for posts.
EXTRA_SEED_FOLDERS = ((DRIVE / "Gamma", "Gamma"),)

# Thresholds. Starting values, calibrated on the seed photos (see sort.md for the numbers they gave).
TINY_PX = 40                # starting value, tune on real photos. Faces narrower than this can't be identified (docs: about 40 px)
REF_MIN_PX = 256            # fixed by the reference rule (docs/issue-1-sorting.md section 2): a reference is at least 256 px wide
SHARP_MIN = 30.0            # calibrated on the seed faces 256 px and wider (10th percentile about 41, 5th about 26). Laplacian variance on the 512 aligned face under this is too blurry
FAR_COS = 0.20              # starting value, tune on real photos. AdaFace cosine to the own centroid under this: not that member
GROUP_RATIO = 0.8           # starting value, tune on real photos. Another face at least this share of the member's width: group shot
POSE_MAX_YAW = 50.0         # starting value, tune on real photos. Past this many degrees of yaw is profile, not a reference
QUALITY_MIN = 0.40          # calibrated on the seed faces 256 px and wider (5th percentile about 0.50). eDifFIQA under this is a bad reference
TOP_K = 12                  # from the brief: the best 12 per member are copied, or all kept if fewer
ROUNDS = 3                  # centroid refinement rounds

KIND_RANK = {"fansign": 0, "stage": 1, "selfie": 2, "magazine": 3, "other": 4}
KIND_WORDS = [
    ("fansign", ["fansign", "fan sign", "fan-sign", "fansign event", "팬사인", "사인회", "싸인회", "팬싸인"]),
    ("stage", ["stage", "music show", "music bank", "inkigayo", "mcountdown", "m countdown", "concert",
               "fancam", "performance", "encore", "무대", "공연", "직캠", "음악방송", "음방"]),
    ("selfie", ["selfie", "셀카", "mirror pic", "거울"]),
    ("magazine", ["magazine", "pictorial", "photoshoot", "photo shoot", "화보", "매거진", "scanned", "vogue", "elle"]),
]
REASONS = ("no face", "too small", "not that member", "group shot", "too blurry", "other")


# -- seeds and sidecars --------------------------------------------------------

def read_sidecar(image: Path) -> dict | None:
    side = image.with_name(image.name + ".json")
    if not side.is_file():
        return None
    try:
        return json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def list_seeds(inbox: Path = INBOX, extra=EXTRA_SEED_FOLDERS) -> list[dict]:
    """Every seed image with its member label and sidecar. Sidecars marked duplicate_of are skipped.

    extra: (folder, member) pairs. Their photos are read from the folder's top level only, with no sidecar.
    """
    out = []
    for post, member in SEED_POSTS.items():
        folder = inbox / post
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            side = read_sidecar(path)
            if side and side.get("duplicate_of"):
                continue
            out.append({"post": post, "member": member, "path": str(path), "name": path.name, "sidecar": side})
    for folder, member in extra:
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            out.append({"post": f"{member.lower()}-folder", "member": member, "path": str(path),
                        "name": path.name, "sidecar": None})
    return out


def kind_of(sidecar: dict | None, filename: str) -> str:
    """fansign, stage, selfie, magazine or other, from the sidecar text and the file name."""
    parts = []
    if sidecar:
        for key in ("message_text", "forwarded_text", "thread_name", "filename"):
            parts.append(str(sidecar.get(key) or ""))
    parts.append(filename)
    text = " ".join(parts).lower()
    for kind, words in KIND_WORDS:
        if any(w in text for w in words):
            return kind
    return "other"


# -- the drop gates -------------------------------------------------------------

def identity_reason(cos_own: float, cos_best_other: float, has_small: bool, has_face: bool) -> str | None:
    """The first identity gate that fails, or None. Pure: takes the cosines, not the faces."""
    if not has_face:
        return "no face"
    if not has_small:
        return "too small"
    if cos_best_other > cos_own or cos_own < FAR_COS:
        return "not that member"
    return None


def quality_reason(width_px: float, sharp: float, yaw: float | None, quality: float | None,
                   group: bool) -> str | None:
    """The first reference gate that fails, or None (the face is a reference). Pure."""
    if group:
        return "group shot"
    if width_px < REF_MIN_PX:
        return "too small"
    if sharp < SHARP_MIN:
        return "too blurry"
    if yaw is not None and abs(yaw) > POSE_MAX_YAW:
        return "other"  # profile
    if quality is not None and quality < QUALITY_MIN:
        return "other"  # weak eDifFIQA
    return None


# -- centroids and leave-one-out ---------------------------------------------------

def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def build_centroids(embs: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    """Member -> unit centroid, from each member's list of unit embeddings. Members with none are left out."""
    return {m: _unit(np.mean(np.stack(v), axis=0)) for m, v in embs.items() if v}


def nearest(vec: np.ndarray, centroids: dict[str, np.ndarray]) -> tuple[str, dict[str, float]]:
    sims = {m: float(vec @ c) for m, c in centroids.items()}
    return max(sims, key=sims.get), sims


def leave_one_out(samples: list[tuple[str, np.ndarray, str]], members=refs.MEMBERS) -> dict:
    """samples: (true member, unit embedding, sample id) for every kept face.

    Each sample is held out, its member's centroid is rebuilt from the other
    samples of that member, and the sample is classified by nearest centroid.
    Returns percent correct per member, and a confusion table (rows true, columns predicted).
    """
    by_member: dict[str, list[int]] = {m: [] for m in members}
    for i, (m, _, _) in enumerate(samples):
        by_member.setdefault(m, []).append(i)
    full = {m: [samples[i][1] for i in idx] for m, idx in by_member.items() if idx}
    names = list(members)
    conf = {t: {p: 0 for p in names} for t in names}
    for i, (true, vec, _) in enumerate(samples):
        rest = [samples[j][1] for j in by_member[true] if j != i]
        cents = {m: _unit(np.mean(np.stack(v), axis=0)) for m, v in full.items() if m != true and v}
        if rest:
            cents[true] = _unit(np.mean(np.stack(rest), axis=0))
        if not cents:
            continue
        pred, _ = nearest(vec, cents)
        conf[true][pred] = conf[true].get(pred, 0) + 1
    per = {}
    for t in names:
        total = sum(conf[t].values())
        per[t] = {"n": total, "correct": conf[t][t],
                  "percent": round(100.0 * conf[t][t] / total, 1) if total else None}
    return {"per_member": per, "confusion": conf, "members": names}


# -- stage 1: extraction (GPU), cached -------------------------------------------------

_models: dict = {}


def _load_models() -> dict:
    if _models:
        return _models
    from . import loaders, paths, score
    _models["adaface"] = score.load_adaface("cuda")
    _models["arcface"] = loaders.onnx_session(paths.MODELS / "faces" / "insightface" / "models" / "buffalo_l" / "w600k_r50.onnx")
    _models["ediffiqa"] = loaders.onnx_session(paths.MODELS / "faces" / "ediffiqa_tiny_jun2024.onnx")
    _models["headpose"] = loaders.onnx_session(paths.MODELS / "faces" / "headpose_resnet18.onnx")
    return _models


def release_models() -> None:
    from . import faces, gpu, mouth
    _models.clear()
    faces.release_restorer()
    mouth.release()
    gpu.free_gpu()


def adaface_vec(net, face112_rgb: np.ndarray) -> np.ndarray:
    import torch
    x = torch.from_numpy(np.ascontiguousarray(face112_rgb)).permute(2, 0, 1).float().div(255)
    x = ((x - 0.5) / 0.5).unsqueeze(0).cuda()
    with torch.inference_mode():
        raw = net(x)
    return _unit(raw.squeeze(0).float().cpu().numpy().astype(np.float64))


def arcface_vec(sess, face112_rgb: np.ndarray) -> np.ndarray:
    x = ((face112_rgb.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    return _unit(out.astype(np.float64))


def ediffiqa_score(sess, face112_rgb: np.ndarray) -> float:
    x = ((face112_rgb.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    return float(np.ravel(out)[0])


def headpose_angles(sess, face512_rgb: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees from the rotation matrix the model returns (ZYX convention)."""
    import cv2
    x = cv2.resize(face512_rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    R = sess.run(None, {sess.get_inputs()[0].name: x})[0][0].astype(np.float64)
    sy = float(np.hypot(R[0, 0], R[1, 0]))
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(-R[2, 0], sy))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return float(yaw), float(pitch), float(roll)


def extract_photo(path: str, models: dict) -> dict:
    """Everything the sort needs about one photo, as plain numbers and lists."""
    from . import images
    rgb, _ = images.read_image(Path(path))
    return extract_rgb(rgb, models)


def extract_rgb(rgb: np.ndarray, models: dict) -> dict:
    """The same numbers for a photo already in memory (HxWx3 float32 RGB in [0, 1])."""
    from . import faces, mouth, score
    rgb_u8 = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    found, _ = faces.detect(rgb)
    out_faces = []
    for f in found:
        crop512 = faces.align(rgb, f)
        face112 = score.align_112(rgb, f.landmarks)
        m = mouth.analyze_mouth(rgb_u8, bbox=f.box)
        out_faces.append({
            "box": [float(v) for v in f.box],
            "width_px": float(f.width_px),
            "det_score": float(f.score),
            "sharpness": float(f.sharpness_aligned or 0.0),
            "quality": ediffiqa_score(models["ediffiqa"], face112),
            "pose": list(headpose_angles(models["headpose"], crop512)),
            "mouth_state": m["state"] if m else None,
            "ada_rgb": adaface_vec(models["adaface"], face112).tolist(),
            "ada_bgr": adaface_vec(models["adaface"], np.ascontiguousarray(face112[..., ::-1])).tolist(),
            "arc": arcface_vec(models["arcface"], face112).tolist(),
        })
    return {"width": int(rgb.shape[1]), "height": int(rgb.shape[0]), "faces": out_faces}


def load_extract_cache() -> dict:
    if EXTRACT_FILE.is_file():
        return json.loads(EXTRACT_FILE.read_text(encoding="utf-8"))
    return {}


def save_extract_cache(cache: dict) -> None:
    EXTRACT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = EXTRACT_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache), encoding="utf-8")
    tmp.replace(EXTRACT_FILE)


def extract_all(seeds: list[dict], log=print) -> tuple[dict, list[str]]:
    """Fill the cache for every seed photo that isn't cached yet. Returns (cache, errors)."""
    cache = load_extract_cache()
    errors = []
    todo = [s for s in seeds if s["path"] not in cache]
    if todo:
        models = _load_models()
        for i, s in enumerate(todo, 1):
            try:
                cache[s["path"]] = extract_photo(s["path"], models)
            except Exception as e:  # noqa: BLE001  (one bad file must not stop the sort)
                errors.append(f"{s['post']}/{s['name']}: {type(e).__name__}: {e}")
                cache[s["path"]] = {"width": 0, "height": 0, "faces": [], "error": str(e)}
            if i % 10 == 0 or i == len(todo):
                save_extract_cache(cache)
                log(f"  extracted {i}/{len(todo)}")
        release_models()
    return cache, errors


# -- stage 2: the sort ---------------------------------------------------------------

def _cos(a, b) -> float:
    return float(np.dot(a, b))


def sort_members(seeds: list[dict], cache: dict, ada_key: str = "ada_rgb", arc_key: str = "arc") -> dict:
    """Assigns one face per photo, builds the centroids, and applies the drop gates.

    Returns {"photos": [...], "centroids": {...}, "arc_centroids": {...}, "loo": {...}, "loo_arc": {...}}.
    """
    photos = []
    for s in seeds:
        rec = cache.get(s["path"], {"faces": []})
        emb_faces = [f for f in rec.get("faces", [])]
        photos.append({"seed": s, "faces": emb_faces, "member": s["member"], "kind": kind_of(s["sidecar"], s["name"]),
                       "chosen": None})

    def vec(f, key):
        return np.asarray(f[key], dtype=np.float64)

    # initial centroids: each member's photos, their largest face
    cents: dict[str, np.ndarray] = {}
    init = {}
    for p in photos:
        if not p["faces"]:
            continue
        big = max(p["faces"], key=lambda f: f["width_px"])
        init.setdefault(p["member"], []).append(_unit(vec(big, ada_key)))
    cents = build_centroids(init)

    for _ in range(ROUNDS):
        collected: dict[str, list[np.ndarray]] = {}
        for p in photos:
            m = p["member"]
            usable = [f for f in p["faces"] if f["width_px"] >= TINY_PX]
            if not usable or m not in cents:
                p["chosen"] = None
                continue
            best = max(usable, key=lambda f: _cos(vec(f, ada_key), cents[m]))
            p["chosen"] = best
            own = _cos(vec(best, ada_key), cents[m])
            others = [_cos(vec(best, ada_key), c) for k, c in cents.items() if k != m]
            if (not others or max(others) <= own) and own >= FAR_COS:
                collected.setdefault(m, []).append(_unit(vec(best, ada_key)))
        cents = build_centroids(collected) or cents

    # one more choice with the final centroids, then the gates
    for p in photos:
        m = p["member"]
        usable = [f for f in p["faces"] if f["width_px"] >= TINY_PX]
        p["chosen"] = None
        if usable and m in cents:
            p["chosen"] = max(usable, key=lambda f: _cos(vec(f, ada_key), cents[m]))
    for p in photos:
        m = p["member"]
        f = p["chosen"]
        usable = [g for g in p["faces"] if g["width_px"] >= TINY_PX]
        p["cos_own"] = p["cos_best_other"] = None
        p["reason"] = None
        if f is None:
            p["reason"] = identity_reason(0.0, 0.0, bool(usable), bool(p["faces"])) or "too small"
            p["role"] = "dropped"
            continue
        own = _cos(vec(f, ada_key), cents[m]) if m in cents else -1.0
        others = [_cos(vec(f, ada_key), c) for k, c in cents.items() if k != m]
        p["cos_own"] = own
        p["cos_best_other"] = max(others) if others else -1.0
        p["identity_reason"] = identity_reason(own, p["cos_best_other"], True, True)
        group = any(g is not f and g["width_px"] >= GROUP_RATIO * f["width_px"] for g in usable)
        p["group"] = group
        if p["identity_reason"] is None and group:
            p["identity_reason"] = "group shot"
        if p["identity_reason"] is not None:
            p["reason"] = p["identity_reason"]
            p["role"] = "dropped"
            continue
        p["reason"] = quality_reason(f["width_px"], f["sharpness"], f["pose"][0], f["quality"], False)
        p["role"] = "dropped" if p["reason"] else "reference"

    # leave-one-out on the faces that passed the identity gates
    samples, arc_samples = [], []
    for p in photos:
        f = p["chosen"]
        if f is None or p.get("identity_reason") is not None or p.get("group"):
            continue
        samples.append((p["member"], _unit(vec(f, ada_key)), f"{p['seed']['post']}/{p['seed']['name']}"))
        arc_samples.append((p["member"], _unit(vec(f, arc_key)), f"{p['seed']['post']}/{p['seed']['name']}"))
    loo = leave_one_out(samples)
    loo_arc = leave_one_out(arc_samples)

    # centroids that go in the file: from the kept identity faces
    final_ada: dict[str, list[np.ndarray]] = {}
    final_arc: dict[str, list[np.ndarray]] = {}
    for m, v, _ in samples:
        final_ada.setdefault(m, []).append(v)
    for m, v, _ in arc_samples:
        final_arc.setdefault(m, []).append(v)
    return {"photos": photos, "centroids": build_centroids(final_ada),
            "arc_centroids": build_centroids(final_arc), "loo": loo, "loo_arc": loo_arc,
            "ada_key": ada_key, "arc_key": arc_key}


def face_record(p: dict, ada_key: str) -> dict:
    """One index record for one seed photo."""
    s = p["seed"]
    f = p["chosen"]
    base = {"name": s["name"], "inbox_path": s["path"], "post": s["post"], "kind": p["kind"],
            "ref_path": None, "ref_drive_path": None, "mouth_reference": None}
    if f is None:
        return {**base, "bbox": None, "face_px": 0, "pose": None, "mouth_state": None, "quality": None,
                "cos_to_centroid": None, "sharpness": None, "role": "dropped",
                "drop_reason": p["reason"] or "no face"}
    yaw, pitch, roll = f["pose"]
    return {**base, "bbox": [round(v, 2) for v in f["box"]], "face_px": int(round(f["width_px"])),
            "pose": {"yaw": round(yaw, 2), "pitch": round(pitch, 2), "roll": round(roll, 2)},
            "mouth_state": f["mouth_state"], "quality": round(f["quality"], 4),
            "cos_to_centroid": round(p.get("cos_own") or 0.0, 4) if p.get("cos_own") is not None else None,
            "sharpness": round(f["sharpness"], 2), "role": p.get("role", "dropped"),
            "drop_reason": p["reason"] if p.get("role", "dropped") == "dropped" else None}


def choose_copies(result: dict, ada_key: str) -> dict[str, list[dict]]:
    """Per member: the best TOP_K reference records (kind rank, then quality), skipping burst frames."""
    out: dict[str, list[dict]] = {}
    for member in refs.MEMBERS:
        cands = [p for p in result["photos"] if p["member"] == member and p.get("role") == "reference"]
        cands.sort(key=lambda p: (KIND_RANK[p["kind"]], -p["chosen"]["quality"]))
        picked, vecs = [], []
        for p in cands:
            v = _unit(np.asarray(p["chosen"][ada_key], dtype=np.float64))
            if any(_cos(v, w) > refs.BURST_COS for w in vecs):
                continue
            picked.append(p)
            vecs.append(v)
            if len(picked) >= TOP_K:
                break
        out[member] = picked
    return out


def write_outputs(result: dict, ada_key: str, arc_key: str, copy_files: bool = True, log=print) -> dict:
    """Copies the picks (unless copy_files is False), writes index.json and centroids.npz."""
    picks = choose_copies(result, ada_key)
    pick_ids = {id(p) for ps in picks.values() for p in ps}
    index = {}
    emb_rows: dict[str, list] = {m: [] for m in refs.MEMBERS}
    for member in refs.MEMBERS:
        members_photos = [p for p in result["photos"] if p["member"] == member]
        faces_out = []
        for p in members_photos:
            rec = face_record(p, ada_key)
            if copy_files and id(p) in pick_ids and p.get("role") == "reference":
                local_dir = LOCAL_REFS / member
                drive_dir = DRIVE / member / "references"
                local_dir.mkdir(parents=True, exist_ok=True)
                drive_dir.mkdir(parents=True, exist_ok=True)
                src = Path(p["seed"]["path"])
                local = local_dir / src.name
                drive = drive_dir / src.name
                shutil.copy2(src, local)
                if not drive.exists():
                    shutil.copy2(src, drive)
                rec["ref_path"] = str(local)
                rec["ref_drive_path"] = str(drive)
            faces_out.append(rec)
            if rec["role"] == "reference":
                emb_rows[member].append((f"{rec['post']}/{rec['name']}", p["chosen"][ada_key]))
        index[member] = {"faces": faces_out, "centroid_file": str(refs.CENTROIDS_FILE)}
        log(f"  {member}: {len(faces_out)} photos, {sum(1 for r in faces_out if r['role'] == 'reference')} references, "
            f"{len(picks[member])} copied")

    # mouth state for each reference, for the teeth check
    refs.REFS_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for member in refs.MEMBERS:
        rows = emb_rows[member]
        arrays[f"{member}.emb"] = np.asarray([v for _, v in rows], dtype=np.float32).reshape(-1, 512)
        arrays[f"{member}.keys"] = np.asarray([k for k, _ in rows], dtype=str)
        cent = result["centroids"].get(member)
        arrays[f"{member}.centroid"] = np.asarray(cent if cent is not None else np.zeros(512), dtype=np.float32)
        acent = result["arc_centroids"].get(member)
        arrays[f"{member}.centroid_arc"] = np.asarray(acent if acent is not None else np.zeros(512), dtype=np.float32)
    # Both files are written beside the old ones and swapped in last, so a run that stops early
    # leaves the previous index and centroids in place.
    tmp_npz = refs.REFS_DIR / "centroids.tmp.npz"
    tmp_idx = refs.REFS_DIR / "index.tmp.json"
    np.savez(tmp_npz, **arrays)
    tmp_idx.write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_npz, refs.CENTROIDS_FILE)
    os.replace(tmp_idx, refs.INDEX_FILE)
    return {"index": index, "picks": picks}



"""Reference faces per member, read by the face stage (docs/issue-1-sorting.md, docs/issue-5-teeth.md).

The sort (pipeline/sort_seeds.py) writes two files:
- data\\refs\\index.json: {member: {"faces": [...], "centroid_file": path}}, one
  record per seed photo, with role "reference" or "dropped" and a drop reason.
- data\\refs\\centroids.npz: each member's AdaFace and ArcFace centroid, and the
  AdaFace embeddings of that member's reference faces (for the burst check).

pick_references() ranks a member's reference faces for one target face. It
ranks by pose first (in POSE_BUCKET_DEG steps, so near-equal poses tie and the
mouth can decide), then by mouth state, then by exact pose distance, then by
quality. Lighting isn't measured yet, so it doesn't count. The signature
stays as the other builders expect it.

Burst frames: a face whose AdaFace cosine to an already picked face is above
BURST_COS is skipped, so the same moment never fills all the slots.

Optional filter (issue 6, Charles 2026-12-01): pick_references(check=...,
skip=...) runs a check on each candidate in rank order and skips the ones it
flags. inspect_face() is that check for one aligned 512 reference face. It
reads the face itself, never the index:
- glasses: ParseNet's eyeglass class (3) covers more than GLASSES_MIN_PX.
- closed_eye: per eye, the ParseNet eye-class area divided by the eye's
  corner-to-corner width squared (from insightface's 106 points). Dividing by
  the width keeps a turned head's far eye from reading as closed. The 106
  points alone miss a wink (they draw an open lid over a closed eye), so the
  area comes from ParseNet. Glasses frames hide part of the eye, so the bar is
  lower when glasses are found.
- hand: ParseNet has no hand class. It draws the face outline around a hand
  and calls the hand background, clothes or hair. Two signs count: a blob of
  her own skin colour (within HAND_SKIN_DIST of the face skin's a*, b*) that
  ParseNet calls background, hat or clothes, touches her face skin and sits
  beside the face above the chin; or a mouth that's mostly hidden (lips and
  mouth classes cover under MOUTH_VISIBLE_MIN of the 106-point mouth). Hair is
  left out because blonde hair passes as skin colour, so a hand ParseNet calls
  hair is missed. This check catches some hands, not all (2026-12-01 test in
  docs/issue-6-refs-run.md).
prefer_turn=True ranks a reference turned the same way as the target first
(yaw sign, then yaw distance), ahead of the mouth.
"""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REFS_DIR = ROOT / "data" / "refs"
INDEX_FILE = REFS_DIR / "index.json"
CENTROIDS_FILE = REFS_DIR / "centroids.npz"

MEMBERS = ("Delta", "Alpha", "Beta", "Gamma", "Epsilon")
BURST_COS = 0.95            # fixed by the brief: skip a reference this close to one already picked
POSE_BUCKET_DEG = 15.0      # starting value, tune on real photos. Poses this close in degrees share a bucket

MOUTH_FALLBACK = {"open": ["open", "teeth-smile"]}  # ranking only: "open" falls back to teeth-smile

YAW_SIGN_MIN_DEG = 8.0      # starting value. A target turned less than this has no side to match

# inspect_face() thresholds. Starting values, set on the references on 2026-12-01 (tools\run_refs.py check).
REF_FLAGS = ("glasses", "hand", "closed_eye")
GLASSES_MIN_PX = 1500       # ParseNet eyeglass pixels in the aligned 512 face
EYE_OPEN_MIN = 0.10         # eye-class area / eye width squared, under this the eye reads as closed
EYE_OPEN_MIN_GLASSES = 0.06 # the same with glasses on, since the frames hide part of the eye
HAND_SHARE_MIN = 0.02       # skin-coloured blob beside the face, as a share of the face outline
HAND_SKIN_DIST = 2.0        # Mahalanobis distance in a*, b* from the face skin that still counts as her skin
HAND_BLOB_MIN_PX = 150      # smaller skin-coloured blobs are ignored (aligned 512 pixels)
HAND_MARGIN = 0.15          # how far beside the outline to look, as a share of the face width
MOUTH_VISIBLE_MIN = 0.6     # lips and mouth classes over this share of the mouth, or it reads as covered

# insightface 2d106det points, checked on the smoke-test references (image left and image right eye).
EYE_POINTS = {
    "left": {"ring": (35, 36, 33, 37, 39, 42, 40, 41), "corners": (35, 39), "pupil": 38},
    "right": {"ring": (89, 90, 87, 91, 93, 96, 94, 95), "corners": (89, 93), "pupil": 88},
}
JAW_POINTS = tuple(range(0, 33))
BROW_POINTS = tuple(range(43, 52)) + tuple(range(97, 106))
PARSE_EYES = (4, 5)
PARSE_GLASSES = 3
PARSE_HAND = (0, 14, 18)      # background, hat, clothes: what ParseNet calls a hand beside the face
PARSE_SKIN = 1
PARSE_MOUTH = (10, 11, 12)
LANDMARK_BOX_512 = (96, 96, 416, 470)  # where the face sits in an aligned 512 crop, for the 106-point model


def pose_of(face: dict) -> tuple[float, float, float] | None:
    """(yaw, pitch, roll) in degrees for one index face, or None when it has no pose."""
    pose = face.get("pose")
    if not pose:
        return None
    return (float(pose["yaw"]), float(pose["pitch"]), float(pose["roll"]))


def load_index() -> dict:
    """The whole index, read fresh from disk. {} when the file doesn't exist yet."""
    if not INDEX_FILE.is_file():
        return {}
    return json.loads(INDEX_FILE.read_text(encoding="utf-8"))


def _embeddings() -> dict:
    """{member: {"keys": [...], "emb": (N, 512)}} from centroids.npz, or {} when missing."""
    if not CENTROIDS_FILE.is_file():
        return {}
    out = {}
    with np.load(CENTROIDS_FILE, allow_pickle=False) as z:
        for member in MEMBERS:
            if f"{member}.emb" in z.files:
                out[member] = {"keys": [str(k) for k in z[f"{member}.keys"]], "emb": z[f"{member}.emb"]}
    return out


def _key(face: dict) -> str:
    return f"{face['post']}/{face['name']}"


def _pose_distance(a: tuple, b: tuple) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _mouth_tier(face_state, wanted) -> int:
    if wanted is None:
        return 0
    prefs = MOUTH_FALLBACK.get(wanted, [wanted])
    return prefs.index(face_state) if face_state in prefs else len(prefs)


def _turn_rank(p, target) -> tuple[int, int]:
    """(0 if turned the same way as the target else 1, yaw distance bucket). (0, 0) for a front-on target."""
    if p is None:
        return (1, 99)
    t_yaw, yaw = target[0], p[0]
    other_side = abs(t_yaw) >= YAW_SIGN_MIN_DEG and (yaw * t_yaw < 0)
    return (int(other_side), int(abs(yaw - t_yaw) // POSE_BUCKET_DEG))


def pick_references(member: str, pose=None, mouth_state=None, k: int = 3, *, check=None, skip=(),
                    prefer_turn: bool = False, report: list | None = None, index: dict | None = None) -> list[dict]:
    """Up to k reference faces for one target face, as copies. [] if there's no index or no references.

    pose: (yaw, pitch, roll) of the target in degrees, or None for a front-on target.
    mouth_state: the target's mouth state, or None to skip the mouth check.
    Every returned dict has "mouth_reference": "match" when the member has a
    reference with exactly mouth_state, "none" when it doesn't. With no
    mouth_state asked for, it's "match" (nothing is missing).

    Optional, all off by default:
    check: a function taking one index face (a copy) and returning a dict with
        "flags" (a list of REF_FLAGS names). Called in rank order, only until k
        faces are picked. A face whose flags meet skip is passed over.
    skip: the flag names that rule a face out, e.g. REF_FLAGS.
    prefer_turn: rank by head turn first (same yaw side, then yaw distance).
    report: a list that gets one entry per candidate looked at, in order, with
        its rank, the check result and "picked" or the reason it was skipped.
    index: an index already read (load_index()), so a caller can read it once per photo.
    """
    index = load_index() if index is None else index
    if member not in index:
        return []
    refs = [dict(f) for f in index[member].get("faces", []) if f.get("role") == "reference"]
    if not refs:
        return []

    target = tuple(pose) if pose is not None else (0.0, 0.0, 0.0)

    def rank(face):
        p = pose_of(face)
        dist = _pose_distance(p, target) if p is not None else 180.0
        tail = (_mouth_tier(face.get("mouth_state"), mouth_state), dist, -float(face.get("quality") or 0.0))
        if prefer_turn:
            return _turn_rank(p, target) + tail
        return (int(dist // POSE_BUCKET_DEG),) + tail

    emb = _embeddings().get(member)
    vectors = {}
    if emb is not None:
        vectors = {key: emb["emb"][i] for i, key in enumerate(emb["keys"])}

    picked, picked_vecs = [], []
    for n, face in enumerate(sorted(refs, key=rank)):
        entry = {"rank": n, "key": _key(face), "pose": face.get("pose"), "mouth_state": face.get("mouth_state")}
        v = vectors.get(_key(face))
        if v is not None and any(float(v @ w) > BURST_COS for w in picked_vecs):
            if report is not None:
                report.append({**entry, "result": "skipped: burst frame of a picked face"})
            continue
        if check is not None:
            res = check(face)
            entry["check"] = res
            hit = [f for f in (res or {}).get("flags", []) if f in skip]
            if hit:
                if report is not None:
                    report.append({**entry, "result": "skipped: " + ", ".join(hit)})
                continue
            face["check"] = res
        if report is not None:
            report.append({**entry, "result": "picked"})
        picked.append(face)
        if v is not None:
            picked_vecs.append(v)
        if len(picked) >= k:
            break

    have_wanted = mouth_state is None or any(f.get("mouth_state") == mouth_state for f in refs)
    status = "match" if have_wanted else "none"
    for face in picked:
        face["mouth_reference"] = status
    return picked


# -- reference checks on the image itself ------------------------------------------------

def landmarks_106(aligned_512_rgb: np.ndarray, lmk) -> np.ndarray:
    """106 points (insightface 2d106det) for an aligned 512 face. lmk: pipeline.mouth's landmark model."""
    from .mouth import _FaceBox
    bgr = np.ascontiguousarray((np.clip(aligned_512_rgb, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1])
    return np.asarray(lmk.get(bgr, _FaceBox(LANDMARK_BOX_512)), np.float64).reshape(-1, 2)


def parse_labels(aligned_512_rgb: np.ndarray, parsenet) -> np.ndarray:
    """ParseNet's 512x512 label map (19 CelebAMask-HQ classes) for an aligned face."""
    import torch
    from . import loaders
    x = loaders.to_nchw(np.clip(aligned_512_rgb, 0, 1).astype(np.float32)).to("cuda") * 2.0 - 1.0
    with torch.inference_mode():
        return parsenet(x)[0].argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)


def _poly_mask(pts: np.ndarray, shape=(512, 512)) -> np.ndarray:
    import cv2
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def inspect_face(aligned_512_rgb: np.ndarray, parsenet, lmk) -> dict:
    """Glasses, hand on the face and closed eyes for one aligned 512 face. Returns numbers and "flags"."""
    import cv2
    labels = parse_labels(aligned_512_rgb, parsenet)
    pts = landmarks_106(aligned_512_rgb, lmk)

    out = {"glasses_px": int((labels == PARSE_GLASSES).sum())}

    # Eyes: give each eye-class pixel to the nearer eye (by the 106-point eye centres), so the
    # class order (left/right from whose side) doesn't matter.
    eye_px = np.argwhere(np.isin(labels, PARSE_EYES))  # (row, col)
    centres = {side: pts[list(spec["ring"])].mean(0) for side, spec in EYE_POINTS.items()}
    eyes = {}
    for side, spec in EYE_POINTS.items():
        other = "right" if side == "left" else "left"
        c, o = centres[side], centres[other]
        if len(eye_px):
            d_self = np.hypot(eye_px[:, 1] - c[0], eye_px[:, 0] - c[1])
            d_other = np.hypot(eye_px[:, 1] - o[0], eye_px[:, 0] - o[1])
            area = int(((d_self < d_other) & (d_self < 60)).sum())
        else:
            area = 0
        a, b = spec["corners"]
        width = float(np.hypot(*(pts[a] - pts[b])))
        eyes[side] = {"area_px": area, "width_px": round(width, 1),
                      "openness": round(area / max(width, 1.0) ** 2, 4)}
    out["eyes"] = eyes

    # Hand: a blob of her own skin colour beside the face that ParseNet doesn't call face, or a hidden mouth.
    hull = cv2.convexHull(np.round(pts[list(JAW_POINTS + BROW_POINTS)]).astype(np.int32)).reshape(-1, 2)
    outline = _poly_mask(hull)
    lab = cv2.cvtColor(np.clip(aligned_512_rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    skin = labels == PARSE_SKIN
    hand_share = 0.0
    if skin.sum() > 500:
        ab = lab[..., 1:][skin]
        inv = np.linalg.inv(np.cov(ab.T) + np.eye(2))
        d = lab[..., 1:] - ab.mean(0)
        dist = np.sqrt(np.einsum("...i,ij,...j->...", d, inv, d))
        lo, hi = np.percentile(lab[..., 0][skin], [2, 99.5])
        skinlike = (dist < HAND_SKIN_DIST) & (lab[..., 0] > lo - 10) & (lab[..., 0] < hi + 5)
        r = int(HAND_MARGIN * np.ptp(pts[list(JAW_POINTS), 0]))
        near = cv2.dilate(outline.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
        above_chin = np.arange(512)[:, None] < pts[16, 1]
        cand = near & above_chin & np.isin(labels, PARSE_HAND) & skinlike
        touch = cv2.dilate(skin.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        n, cc, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
        blobs = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > HAND_BLOB_MIN_PX and touch[cc == i].any()]
        hand_share = sum(int(st[i, cv2.CC_STAT_AREA]) for i in blobs) / max(int(outline.sum()), 1)
    mouth_hull = cv2.convexHull(np.round(pts[52:72]).astype(np.int32)).reshape(-1, 2)
    mouth_area = _poly_mask(mouth_hull)
    out["hand_share"] = round(float(hand_share), 4)
    out["mouth_visible"] = round(float((mouth_area & np.isin(labels, PARSE_MOUTH)).sum() / max(int(mouth_area.sum()), 1)), 4)

    flags = []
    if out["glasses_px"] >= GLASSES_MIN_PX:
        flags.append("glasses")
    if out["hand_share"] >= HAND_SHARE_MIN or out["mouth_visible"] < MOUTH_VISIBLE_MIN:
        flags.append("hand")
    eye_min = EYE_OPEN_MIN_GLASSES if "glasses" in flags else EYE_OPEN_MIN
    if min(e["openness"] for e in eyes.values()) < eye_min:
        flags.append("closed_eye")
    out["flags"] = flags
    out["landmarks_106"] = np.round(pts, 1).tolist()
    return out

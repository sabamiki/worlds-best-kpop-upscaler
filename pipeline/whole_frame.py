r"""Whole-frame consistency: does the restored face still sit in the same photo as its body, hair and background?

Charles, 2026-12-02 about 21:45: "Judge the whole picture, not just the crops. All the scoring happens on 100% crops
of single regions. The risk is a crisp face sitting on a softer body and background, which reads as a beauty filter
at phone size. look at the full photo at normal viewing size too."

Everything else in the pipeline scores 100% crops of one region at a time. This looks at the whole frame shrunk to
a viewing size (phone, long side 1300 px; desktop, 2560 px capped at the original's own size; configs/whole_frame.yml)
and measures, per region, on the same pixels of the original and the result:

- acut (gated): edge crispness. On the region's edge pixels (chosen on the original: its strongest 30% by the
  coarse band, and at least `edge_floor` levels), the fine band |Y - G(1)| over the coarse band |G(1) - G(3)|, in
  view pixels. It's a ratio of two bands of the same edges, so it doesn't move with contrast or exposure, only
  with how crisp the edges are, and flat skin's grain stays out of it.
- grain (gated for face skin against body skin): Immerkaer's noise sigma on the region's flattest 50% of pixels,
  chosen on the original (the finest texture there: sensor grain, JPEG noise, pores at that size).
- sharp, lap (reported): the mean gradient above the original's noise floor, and the mean absolute Laplacian.

Regions come from the qpick agent's saved masks (data\qpick-true\<name>_regions.npz) or a batch photo's compose
regions: face (face, face skin, eyes, mouth), hair, skin (body skin outside the face), clothing, background in
focus (the rest, minus bokeh and text) and bokeh. Each mask is eroded by a few view pixels so the edges between
regions count for neither side.

The test compares ratios, never raw numbers. For each surround X, d = ln(acut_face / acut_X) on the result minus
the same on the ORIGINAL at the same viewing size. A photo with shallow depth of field has a soft background on
purpose, and the original's ratio already holds that, so only a change in the ratio counts:
- d > crisp: the face got crisper relative to X than it was in the original: the beauty-filter look.
- d < -crunch: X got crisper relative to the face than it was: crunchy hair or body round a painted-looking face.
- g = the same log-ratio change on grain, face skin against body skin; g < -grain_drop: a clean face on grainy skin;
  g > grain_rise: a grainy face on smooth skin.
Bokeh is reported and never gated against the face (it stays faithful by its own rules).

`gate(...)` returns a Verdict: ok, the flags and what to do about each. On a face that's crisper or grainier than
its body, the fix is always to raise the lagging region (the v7b body pass with grain matched to the face, qpick's
sharper hair or base) and never to lower the face. Charles, 2026-12-02 about 22:00, on Delta's v7: "it fails my
eye test not cause the face is too sharp but cause her body is too soft." The one exception is face texture that is
a visible artifact (speckle or noise at 100%), and that's an eye call, so the action text says it.

Research and calibration: docs/whole-frame.md.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "whole_frame.yml"
REGIONS_DIR = ROOT / "data" / "qpick-true"
REFS_RUN = ROOT / "outputs" / "refs-run"
DRIVE = Path(r"./data/photos\results")
REQUEST_INPUT = DRIVE / "2026-12-01b" / "8-gamma-request" / "Gamma_request_input.png"

SURROUNDS = ("hair", "skin", "clothing", "background")      # gated against the face
REPORTED = SURROUNDS + ("bokeh",)                            # bokeh: never against the face; its own change is gated
GRAIN_GATED = ("skin",)                                      # grain is gated on face skin against body skin only


def config(path: Path | None = None) -> dict:
    return yaml.safe_load(Path(path or CONFIG).read_text(encoding="utf-8"))


# -- reading -------------------------------------------------------------------------------------------------------

def read_rgb01(src) -> np.ndarray:
    """HxWx3 float32 RGB 0 to 1 from a path (png, jpg, heic through imgio; .npy as stored) or an array."""
    if isinstance(src, np.ndarray):
        a = src
    else:
        p = Path(src)
        if p.suffix.lower() == ".npy":
            a = np.load(p)
        else:
            from . import imgio
            q = imgio.resolve(p)
            if q.suffix.lower() in (".jpg", ".jpeg", ".heic"):
                # a phone photo: images.read_image applies the EXIF rotation, which cv2's IMREAD_UNCHANGED skips
                from .images import read_image
                return read_image(q)[0]
            a = imgio.imread(q, cv2.IMREAD_UNCHANGED)
            if a is None:
                raise FileNotFoundError(p)
            a = np.ascontiguousarray(a[..., 2::-1][..., :3])
    if a.dtype == np.uint16:
        return a.astype(np.float32) / 65535.0
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    return np.clip(a.astype(np.float32), 0.0, 1.0)


def original_path(name: str) -> Path:
    """The input every v7 sheet calls the original: the refs run's input.npy, else its stage1.npy (the Christmas
    stills: the temporal denoise of the video crop is the photo), the Gamma request's own input png, and for a
    batch photo the start file its v7 prep recorded (data/request/<name>/v7/prep.json)."""
    if name == "Gamma_request":
        return REQUEST_INPUT
    d = REFS_RUN / name
    if (d / "input.npy").exists():
        return d / "input.npy"
    if (d / "stage1.npy").exists():
        return d / "stage1.npy"
    prep = ROOT / "data" / "request" / name / "v7" / "prep.json"
    if prep.exists():
        start = json.loads(prep.read_text(encoding="utf-8")).get("start")
        if start:
            return Path(start)
    return d / "stage1.npy"


def regions_path(name: str) -> Path:
    return REGIONS_DIR / f"{name}_regions.npz"


def view_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    s = long_side / float(max(h, w))
    return max(1, int(round(h * s))), max(1, int(round(w * s)))


def to_view(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Resized to (h, w): INTER_AREA when shrinking (what a display does), cubic when the original is smaller
    than the view (it is shown blown up, soft)."""
    h, w = hw
    shrink = img.shape[0] >= h and img.shape[1] >= w
    out = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
    return np.clip(out, 0.0, 1.0) if out.dtype != np.uint8 else out


def luma(rgb01: np.ndarray) -> np.ndarray:
    """Rec. 709 luma on the stored (gamma) values, 0 to 255."""
    return (rgb01[..., 0] * 0.2126 + rgb01[..., 1] * 0.7152 + rgb01[..., 2] * 0.0722).astype(np.float32) * 255.0


# -- masks ---------------------------------------------------------------------------------------------------------

def load_regions(src) -> dict:
    """name -> float mask at its stored size, from the npz path or a dict of arrays."""
    if isinstance(src, dict):
        return {k: np.asarray(v, np.float32) for k, v in src.items()}
    z = np.load(Path(src))
    return {k: z[k].astype(np.float32) for k in z.files}


def view_masks(regions: dict, hw: tuple[int, int], erode_px: int = 3) -> dict:
    """Boolean masks at the view size for the face and each surround, disjoint, each eroded by erode_px."""
    h, w = hw

    def m(k):
        if k not in regions:
            return np.zeros((h, w), bool)
        return cv2.resize(regions[k], (w, h), interpolation=cv2.INTER_LINEAR) > 0.5

    eyes, mouth = m("eyes"), m("mouth")
    face = m("face") | m("face_skin") | eyes | mouth
    hair = m("hair") & ~face
    skin = m("body_skin") & ~face & ~hair
    cloth = m("clothing") & ~face & ~hair & ~skin
    person = face | hair | skin | cloth | m("face_covered")
    text = m("text")
    bokeh = m("bokeh") & ~person & ~text
    bg = ~person & ~bokeh & ~text
    # ParseNet's skin inside the face, for grain; without it, the face less the eyes and mouth
    face_skin = (m("face_skin") if "face_skin" in regions else face) & ~eyes & ~mouth
    out = {"face": face, "face_skin": face_skin, "hair": hair, "skin": skin, "clothing": cloth, "background": bg,
           "bokeh": bokeh}
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        out = {n: cv2.erode(v.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
               for n, v in out.items()}
    return out


# -- measures ------------------------------------------------------------------------------------------------------

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def immerkaer_map(Y: np.ndarray) -> np.ndarray:
    """|Y * M| scaled so its mean over white Gaussian noise is that noise's sigma (Immerkaer 1996)."""
    return np.abs(cv2.filter2D(Y, cv2.CV_32F, _IMMERKAER, borderType=cv2.BORDER_REFLECT)) * (math.sqrt(math.pi / 2.0) / 6.0)


def maps(Y: np.ndarray, cfg: dict) -> dict:
    """Per pixel maps of one view: gradient, Laplacian, Immerkaer, and the fine and coarse bands for acut."""
    ss = cfg.get("smooth_sigma", 0.6)
    s = cv2.GaussianBlur(Y, (0, 0), ss) if ss > 0 else Y
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    s1, s2 = cfg.get("band_sigmas", [1.0, 3.0])
    g1 = cv2.GaussianBlur(Y, (0, 0), s1)
    g2 = cv2.GaussianBlur(Y, (0, 0), s2)
    return {"grad": np.sqrt(gx * gx + gy * gy), "lap": np.abs(cv2.Laplacian(Y, cv2.CV_32F, ksize=1)),
            "imm": immerkaer_map(Y),
            "fine": cv2.GaussianBlur(np.abs(Y - g1), (0, 0), 1.0),   # spread so an edge's two sides both count
            "coarse": np.abs(g1 - g2)}


def frame_sigma(mp: dict) -> float:
    """The frame's noise sigma: Immerkaer on its flattest 30% of pixels (by smoothed gradient), so edges and
    texture don't count as noise."""
    g = mp["grad"]
    flat = g <= np.percentile(g, 30)
    return float(mp["imm"][flat].mean()) if flat.any() else float(mp["imm"].mean())


def pick_pixels(mo: dict, mask: np.ndarray, cfg: dict) -> dict:
    """The region's edge pixels and flat pixels, chosen on the ORIGINAL's maps so both images are read on the same
    pixels: edges are its strongest edge_pct% by the coarse band and at least edge_floor levels; flat pixels are
    its flattest flat_pct% by gradient."""
    out = {"edge": None, "flat": None}
    if not mask.any():
        return out
    c = mo["coarse"][mask]
    out["edge"] = (c >= np.percentile(c, 100 - cfg.get("edge_pct", 30))) & (c >= cfg.get("edge_floor", 3.0))
    g = mo["grad"][mask]
    out["flat"] = g <= np.percentile(g, cfg.get("flat_pct", 50))
    return out


def region_stats(mp: dict, mask: np.ndarray, px: dict, floor: float, min_edge: int) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    g = mp["grad"][mask]
    imm = mp["imm"][mask]
    e, f = px["edge"], px["flat"]
    ne = int(e.sum()) if e is not None else 0
    acut = None
    if ne >= min_edge:
        acut = float(mp["fine"][mask][e].mean() / (mp["coarse"][mask][e].mean() + 1e-3))
    return {"n": n, "edge_px": ne, "acut": acut,
            "sharp": float(np.maximum(g - floor, 0.0).mean()),
            "lap": float(mp["lap"][mask].mean()),
            "grain": float(imm[f].mean()) if f is not None and f.any() else float(imm.mean())}


def measure_pair(o_view: np.ndarray, r_view: np.ndarray, masks: dict, cfg: dict, o_maps: dict | None = None) -> tuple:
    """Per region stats for the original and the result, both already at the view size, read on the same pixels
    (edges and flat pixels picked on the original) with one noise floor (the original's) for the reported `sharp`."""
    mo = o_maps or maps(luma(o_view), cfg)
    mr = maps(luma(r_view), cfg)
    sig_o, sig_r = frame_sigma(mo), frame_sigma(mr)
    floor = cfg.get("floor_k", 2.0) * sig_o
    min_edge = cfg.get("min_edge_px", 300)
    out_o, out_r = {"floor_sigma": round(sig_o, 4)}, {"floor_sigma": round(sig_r, 4)}
    for name, m in masks.items():
        px = pick_pixels(mo, m, cfg)
        out_o[name] = region_stats(mo, m, px, floor, min_edge)
        out_r[name] = region_stats(mr, m, px, floor, min_edge)
    return out_o, out_r


def measure(rgb01: np.ndarray, masks: dict, cfg: dict) -> dict:
    """Per region stats of one image at one view size, for reports."""
    return measure_pair(rgb01, rgb01, masks, cfg)[0]


# -- the comparison ------------------------------------------------------------------------------------------------

def _lr(a: float, b: float, eps: float) -> float:
    return math.log((a + eps) / (b + eps))


def compare(orig: dict, res: dict, cfg: dict) -> dict:
    """Per surround: the face-to-surround crispness ratio (acut) on the original and the result and d, the change
    in its log; g, the same for grain with face skin against the surround's flat pixels. A surround without enough
    edge pixels gets no d (its grain still counts); one under min_px pixels is left out."""
    eps_g = cfg.get("eps_grain", 0.1)
    min_px = cfg.get("min_px", 1500)
    fo, fr = orig.get("face", {}), res.get("face", {})
    out = {"face_gain": None, "surrounds": {}}
    if fo.get("n", 0) < min_px or fo.get("acut") is None or fr.get("acut") is None:
        return out
    out["face_gain"] = round(math.log(fr["acut"] / fo["acut"]), 4)
    gso, gsr = orig.get("face_skin", {}), res.get("face_skin", {})
    grain_face = gso.get("n", 0) >= min_px // 3   # face skin is a smaller region; a third of min_px is enough
    for x in REPORTED:
        xo, xr = orig.get(x, {}), res.get(x, {})
        if xo.get("n", 0) < min_px:
            continue
        row = {}
        if xo.get("acut") is not None and xr.get("acut") is not None:
            ro = math.log(fo["acut"] / xo["acut"])
            rr = math.log(fr["acut"] / xr["acut"])
            row.update({"ratio_orig": round(math.exp(ro), 3), "ratio_res": round(math.exp(rr), 3),
                        "d": round(rr - ro, 4), "gain": round(math.log(xr["acut"] / xo["acut"]), 4)})
        if grain_face:
            go = _lr(gso["grain"], xo["grain"], eps_g)
            gr = _lr(gsr["grain"], xr["grain"], eps_g)
            row.update({"grain_orig": round(math.exp(go), 3), "grain_res": round(math.exp(gr), 3),
                        "g": round(gr - go, 4)})
        if x == "bokeh":   # the bokeh's own change: it should stay as soft and as clean as the original's
            row["own_grain"] = round(_lr(xr["grain"], xo["grain"], eps_g), 4)
        if row:
            out["surrounds"][x] = row
    return out


@dataclass
class Verdict:
    status: str                                        # "pass", "warn", "fail" or "not checked" (no regions, no face)
    flags: list = field(default_factory=list)          # [{kind, view, surround, value, limit, needs, fix}]
    actions: list = field(default_factory=list)        # what to do, most useful first, no repeats
    views: dict = field(default_factory=dict)          # view -> compare() output, plus "px" (the long side used)
    stats: dict = field(default_factory=dict)          # view -> {"orig": stats, "res": stats}
    note: str = ""

    @property
    def ok(self) -> bool:
        """False only on a blocking failure. A warning or a frame that couldn't be checked ships; read .status."""
        return self.status != "fail"

    @property
    def checked(self) -> bool:
        return self.status != "not checked"

    def summary(self) -> str:
        if self.status == "not checked":
            return f"not checked ({self.note})"
        if self.status == "pass":
            worst = self.worst()
            return "pass" + (f" (worst {worst})" if worst else "")
        return f"{self.status.upper()}: " + "; ".join(
            f"{f['level']} {f['view']} {f['kind']} vs {f['surround']} {f['value']:+.2f} (limit {f['limit']:+.2f})"
            for f in self.flags)

    def worst(self) -> str:
        best = None
        for v, c in self.views.items():
            for x, s in c.get("surrounds", {}).items():
                if x == "bokeh" or "d" not in s:
                    continue
                if best is None or abs(s["d"]) > abs(best[2]):
                    best = (v, x, s["d"])
        return f"{best[0]} face/{best[1]} {best[2]:+.2f}" if best else ""

    def to_json(self) -> dict:
        return {"status": self.status, "ok": self.ok, "summary": self.summary(), "flags": self.flags,
                "actions": self.actions, "action_text": [ACTION_TEXT[a] for a in self.actions], "views": self.views,
                "stats": self.stats, "note": self.note}


FIX = {
    # face too crisp for the surround: raise the surround, never lower the face (Charles: "her body is too soft")
    ("crisp", "skin"): ["raise_body"],
    ("crisp", "clothing"): ["raise_body"],
    ("crisp", "hair"): ["raise_hair"],
    ("crisp", "background"): ["raise_background"],
    ("crunch", "skin"): ["lower_body", "raise_face_detail"],
    ("crunch", "clothing"): ["lower_body", "raise_face_detail"],
    ("crunch", "hair"): ["lower_hair", "raise_face_detail"],
    ("crunch", "background"): ["lower_background", "raise_face_detail"],
    ("clean_face", "skin"): ["grain_match_face"],
    ("grainy_face", "skin"): ["grain_match_body"],
    **{("off_bar", x): ["match_bar"] for x in SURROUNDS},
    ("bokeh_grain", "bokeh"): ["keep_bokeh"],
    ("bokeh_crisp", "bokeh"): ["keep_bokeh"],
}

ACTION_TEXT = {
    "raise_body": "raise the body: run the v7b body pass on this photo, or raise its strength",
    "raise_hair": "raise the hair: qpick takes the sharper passing hair candidate (true's strands)",
    "raise_background": "raise the base outside the person: the sharper passing base (true-sharp, SeedVR2)",
    "lower_body": "lower the body pass (v7b strength) or take the softer passing body candidate",
    "lower_hair": "take the softer passing hair candidate",
    "lower_background": "take the softer passing base outside the person",
    "raise_face_detail": "raise the face pass's detail (the v7.1 skin pass or a higher strength)",
    "grain_match_face": "put the body skin's grain back over the pasted face (match its Immerkaer sigma)",
    "match_bar": "further from the original's balance than the bar (results\\bar, Delta 2026-12-02): raise "
                 "whichever side is behind, as v7b and the blend face do there",
    "keep_bokeh": "keep the bokeh as the original has it: the faithful base there, blurred back to the input's "
                  "resolution (keep_bokeh), never a redraw or a sharpened base",
    "grain_match_body": "add grain matched to the face to the body skin (the v7b body_tex pass); only if the face's "
                        "texture is a visible artifact at 100% (speckle, noise, wrinkles or crepey lines) fix it at the face instead",
}


def _flags(views: dict, view_names: list, th: dict, level: str) -> list:
    out = []
    for v in view_names:
        c = views.get(v)
        if not c:
            continue
        for x, s in c["surrounds"].items():
            if x == "bokeh":
                if "own_grain" in s and s["own_grain"] > th.get("bokeh_grain", 9e9):
                    out.append({"level": level, "kind": "bokeh_grain", "view": v, "surround": x, "value": s["own_grain"],
                                "limit": th["bokeh_grain"], "needs": round(math.exp(s["own_grain"] - th["bokeh_grain"]), 3)})
                if "gain" in s and s["gain"] > th.get("bokeh_crisp", 9e9):
                    out.append({"level": level, "kind": "bokeh_crisp", "view": v, "surround": x, "value": s["gain"],
                                "limit": th["bokeh_crisp"], "needs": round(math.exp(s["gain"] - th["bokeh_crisp"]), 3)})
                continue
            if x not in SURROUNDS:
                continue
            crunch = th.get("crunch") if x in th.get("crunch_vs", SURROUNDS) else None
            if "d" not in s:
                pass
            elif s["d"] > th["crisp"]:
                out.append({"level": level, "kind": "crisp", "view": v, "surround": x, "value": s["d"],
                            "limit": th["crisp"], "needs": round(math.exp(s["d"] - th["crisp"]), 3)})
            elif crunch is not None and s["d"] < -crunch:
                out.append({"level": level, "kind": "crunch", "view": v, "surround": x, "value": s["d"],
                            "limit": -crunch, "needs": round(math.exp(-s["d"] - crunch), 3)})
            if x in GRAIN_GATED and "g" in s and s["g"] < -th["grain_drop"]:
                out.append({"level": level, "kind": "clean_face", "view": v, "surround": x, "value": s["g"],
                            "limit": -th["grain_drop"], "needs": round(math.exp(-s["g"] - th["grain_drop"]), 3)})
            elif x in GRAIN_GATED and "g" in s and "grain_rise" in th and s["g"] > th["grain_rise"]:
                out.append({"level": level, "kind": "grainy_face", "view": v, "surround": x, "value": s["g"],
                            "limit": th["grain_rise"], "needs": round(math.exp(s["g"] - th["grain_rise"]), 3)})
    return out


def bar_flags(views: dict, bar: dict | None, seen: set) -> list:
    """Warns for a result much further from its own original's ratios than the bar was from its original (Charles,
    2026-12-02, on Delta's full-body v7b: "if the material were fixed, is perfect, and now the bar"). The bar's
    |d| for each surround and |g| on skin, at each view, plus a margin; every number is a change against the photo's
    own original, so the band carries to any photo."""
    if not bar:
        return []
    out = []
    for v, c in views.items():
        bd, bg = bar["d"].get(v, {}), bar["g"].get(v)
        for x, sv in c.get("surrounds", {}).items():
            if (v, x) in seen:
                continue
            if x in bd and "d" in sv and abs(sv["d"]) > bd[x] + bar["margin_d"]:
                lim = bd[x] + bar["margin_d"]
                out.append({"level": "warn", "kind": "off_bar", "view": v, "surround": x, "value": sv["d"],
                            "limit": round(math.copysign(lim, sv["d"]), 3), "needs": round(math.exp(abs(sv["d"]) - lim), 3)})
            elif x in GRAIN_GATED and bg is not None and "g" in sv and abs(sv["g"]) > bg + bar["margin_g"]:
                lim = bg + bar["margin_g"]
                out.append({"level": "warn", "kind": "off_bar", "view": v, "surround": x, "value": sv["g"],
                            "limit": round(math.copysign(lim, sv["g"]), 3), "needs": round(math.exp(abs(sv["g"]) - lim), 3)})
    return out


def judge(views: dict, cfg: dict, has_body_pass: bool | None = None) -> tuple[list, list]:
    """Flags and actions from compare()'s numbers, at two levels:
    - block (cfg block, block_views: phone): plain to see at phone size; the frame fails and doesn't ship.
    - warn (cfg warn, warn_views: phone and desktop): measurable, shown on the sheet, ships.
    Crispness is checked against every surround (crunch only against those in crunch_vs); grain only face skin
    against body skin: against hair and the background new strands and base detail read as grain too.
    has_body_pass is kept for the callers' records; the fixes are the same either way."""
    block = _flags(views, cfg.get("block_views", ["phone"]), cfg["block"], "block")
    seen = {(f["kind"], f["view"], f["surround"]) for f in block}
    warn = [f for f in _flags(views, cfg.get("warn_views", list(views)), cfg["warn"], "warn")
            if (f["kind"], f["view"], f["surround"]) not in seen]
    flags = block + warn + bar_flags(views, cfg.get("bar"), {(f["view"], f["surround"]) for f in block + warn})
    actions = []
    for f in flags:
        f["fix"] = list(FIX[(f["kind"], f["surround"])])
        for act in f["fix"]:
            if act not in actions:
                actions.append(act)
    # blocking fixes first, then surround fixes before face-side ones
    first = {a for f in block for a in f["fix"]}
    actions.sort(key=lambda act: (act not in first, act == "raise_face_detail"))
    return flags, actions


def view_px(vname: str, long_side: int, orig_long: int, cfg: dict) -> int:
    """The long side a view is measured at: capped at the original's own long side for the views in
    cap_to_original, so a small original isn't judged blown up (its cubic blow-up has no detail left to compare)."""
    if vname in cfg.get("cap_to_original", []):
        return min(long_side, orig_long)
    return long_side


def gate(original, result, regions, cfg: dict | None = None, has_body_pass: bool | None = None,
         keep_stats: bool = True) -> Verdict:
    """The whole-frame check of one result against its original.

    original, result: paths or RGB arrays (any size; the result is usually 4x). regions: the npz path or a dict
    of masks (any size, same aspect: data/qpick-true/<name>_regions.npz or the compositor's regions). Both images
    are shrunk to each view size in cfg["views"], measured on the same pixels and compared as ratios."""
    cfg = cfg or config()
    return gate_arrays(read_rgb01(original), read_rgb01(result), load_regions(regions), cfg, has_body_pass, keep_stats)


def gate_arrays(o: np.ndarray, r: np.ndarray, rg: dict, cfg: dict, has_body_pass: bool | None = None,
                keep_stats: bool = True, cache: dict | None = None) -> Verdict:
    """gate() on arrays already read; cache (optional dict) keeps the original's view and maps between calls."""
    ao, ar = o.shape[1] / o.shape[0], r.shape[1] / r.shape[0]
    if abs(ao / ar - 1) > cfg.get("max_aspect_diff", 0.01):
        return Verdict("not checked", note=f"the result's shape {r.shape[1]}x{r.shape[0]} doesn't match the original's "
                                           f"{o.shape[1]}x{o.shape[0]} (cropped or rotated), so the pixels can't be compared")
    views, stats = {}, {}
    for vname, long_side in cfg["views"].items():
        px = view_px(vname, long_side, max(o.shape[:2]), cfg)
        hw = view_size(o.shape[0], o.shape[1], px)
        key = (vname, px, id(o))
        if cache is not None and key in cache:
            masks, ov, om = cache[key]
        else:
            masks = view_masks(rg, hw, cfg.get("erode_px", 3))
            ov = to_view(o, hw)
            om = maps(luma(ov), cfg)
            if cache is not None:
                cache[key] = (masks, ov, om)
        so, sr = measure_pair(ov, to_view(r, hw), masks, cfg, om)
        views[vname] = compare(so, sr, cfg)
        views[vname]["px"] = px
        if keep_stats:
            stats[vname] = {"orig": so, "res": sr}
    if not any(c.get("surrounds") for c in views.values()):
        return Verdict("not checked", views=views, stats=stats,
                       note="no face region big enough, or no surround region, at the view sizes")
    flags, actions = judge(views, cfg, has_body_pass)
    status = "fail" if any(f["level"] == "block" for f in flags) else ("warn" if flags else "pass")
    return Verdict(status, flags=flags, actions=actions, views=views, stats=stats)


def find_regions(name: str) -> Path | None:
    """The saved regions for a photo: the qpick agent's (data/qpick-true), else the request compose's
    (data/request/<name>/compose, run_compositor.stage_compose), else the batch's v7 prep masks
    (data/request/<name>/v7/masks.npz, tools/request_v7.py: the same keys)."""
    for p in (regions_path(name), ROOT / "data" / "request" / name / "compose" / f"{name}_regions.npz",
              ROOT / "data" / "request" / name / "v7" / "masks.npz"):
        if p.exists():
            return p
    return None


def gate_name(name: str, result, original=None, regions=None, cfg: dict | None = None,
              has_body_pass: bool | None = None) -> Verdict:
    """gate() with the original and regions found by photo name when not given (the hook for v7, qpick and
    run_batch). A batch photo passes its own start file as `original` (run_request's Request.made_from()).
    Missing regions or a missing original give status "not checked", never "pass"."""
    rp = regions if regions is not None else find_regions(name)
    op = original if original is not None else original_path(name)
    if rp is None:
        return Verdict("not checked", note=f"no regions file for {name}")
    if not isinstance(op, np.ndarray):
        from . import imgio
        if not imgio.exists(op):
            return Verdict("not checked", note=f"no original for {name} ({op})")
    return gate(op, result, rp, cfg, has_body_pass)


def gate_request(name: str, cfg: dict | None = None) -> Verdict:
    """The batch hook: a finished batch photo's natural frame (data/request/<name>/v7/natural.png, written by
    request_v7's finish before the OLED grade) against its start file, with its v7 prep masks."""
    nat = ROOT / "data" / "request" / name / "v7" / "natural.png"
    if not nat.exists():
        return Verdict("not checked", note=f"no natural frame for {name}")
    return gate_name(name, nat, cfg=cfg)


def keep_bokeh(out: np.ndarray, base: np.ndarray, bokeh: np.ndarray | None, scale: float,
               person: np.ndarray | None = None) -> np.ndarray:
    """The bokeh as the original has it (coordinator 22:55, from Charles: bokeh is respected). The faithful 4x adds grain
    and crisp edges to out-of-focus light that the input never had (Delta: bokeh grain x2.6 at phone size), so on
    the bokeh mask the frame takes the base blurred back to the input's own resolution (sigma 0.45 x the frame pixels per
    input pixel; set on Delta between 0.3, 0.4 and 0.5 so its own grain lands at the original's, +0.2 at phone size
    and -0.1 at desktop): the same colours and shapes, nothing finer than the input could hold. bokeh and person are 0 to 1 at
    frame size; the person is kept out with a feather."""
    if bokeh is None or not bokeh.any():
        return out
    H, W = out.shape[:2]
    b = cv2.resize(bokeh.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    if person is not None:
        pr = cv2.resize(person.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        r = max(3, int(2 * scale))
        b = b * (1 - np.clip(cv2.dilate(pr, np.ones((2 * r + 1, 2 * r + 1), np.uint8)), 0, 1))
    b = np.clip(cv2.GaussianBlur(b, (0, 0), max(1.0, scale)), 0, 1)[..., None]
    soft = cv2.GaussianBlur(np.ascontiguousarray(base, np.float32), (0, 0), 0.45 * max(scale, 1.0))
    return out * (1 - b) + soft * b


def write_verdict(path: Path, verdict: Verdict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(verdict.to_json(), indent=1), encoding="utf-8")

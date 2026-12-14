"""Quality-driven pick for the compositor (recipe key `pick: quality`), after 4KAgent's Q-MoE.

4KAgent scores every tool's output for a step with no-reference IQA and keeps the best
(the4kagent_pipeline.py:914-961, evaluate_tool_result_onetime: HPSv2 plus expert_IQA_eval.py:72-124,
compute_iqa_metric_score, the mean of CLIPIQA+, MANIQA, MUSIQ/100 and 1 - NIQE/10). For faces it adds a face
IQA and subtracts the identity distance (the4kagent_pipeline.py:1114-1119, evaluate_tool_result_face).
Ours scores per region instead of per frame, and the mix changes with context (configs/qpick.yml):

- the region type (face, eyes, mouth, skin, hair, clothing, background, bokeh, text),
- the photo's measured state (pipeline/measure.py: damage class A/B/C/D and the processed flag; the face's
  width in the pixels the pipeline started from),
- whether the region is in focus (the defocus masker's maps: blurry and far behind the face).

Terms, each measured on the region's trial (the composite with that candidate blended in) and turned into
units against the faithful frame's trial on the same pixels (so the faithful frame always scores 0):
- topiq: TOPIQ-NR (KonIQ), perceptual quality, on native-pixel patches inside the region.
- musiq: MUSIQ (KonIQ), multi-scale perceptual quality, same patches.
- niqe: NIQE, natural scene statistics (lower is better). Stands in for CLIP-IQA, whose CLIP checkpoint is
  TorchScript and waits for Charles's yes (pipeline/score.py's SKIPPED_METRICS).
- face_iqa: TOPIQ-NR-face (CGFIQA) on the aligned 512 face, face regions only.
- detail: mid-band luma detail (sigma 1 to 3 frame px, above the grain that add_grain bakes into the detail
  profiles), log ratio against the faithful frame. A negative factor rewards smoothness (bokeh).
- overshoot: how far the luma at the faithful frame's strong edges goes past the faithful frame's own local
  range, in 0-255 levels. Oversharpening's rims; lower is better.
- shrink: the trial shrunk to the size the pipeline started from (further for grainy and blown-up photos)
  against the input shrunk the same way, luma RMSE in 0-255 levels; lower is better.
- identity: AdaFace against the input, read from the region's identity check when it ran.
- strokes (eyes): thin dark strokes in the lid band (round each eye, brows left out) where ft has none nearby,
  per thousand pixels. Invented lashes; lower is better.

A candidate whose pixels in the region equal an earlier one's reuses its numbers. The best total wins only
when it beats the first candidate that passes (the recipe's own pick) by the table's margin; ties and small
wins stay with the recipe order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

TABLE_FILE = Path(__file__).resolve().parent.parent / "configs" / "qpick.yml"
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

# recipe region name -> region type in the table
REGION_TYPE = {"base": "background", "bokeh": "bokeh", "clothing": "clothing", "body_skin": "skin", "hair": "hair",
               "face": "face", "face_skin": "skin", "face_covered": "face", "eyes": "eyes", "mouth": "mouth",
               "text": "text"}
FACE_REGIONS = {"face", "face_skin", "eyes", "mouth"}
TERMS = ("topiq", "musiq", "niqe", "face_iqa", "detail", "overshoot", "shrink", "identity", "strokes")
LOWER_BETTER = {"niqe", "overshoot", "shrink", "strokes"}
STROKE_R = 3            # black-hat radius, frame px: lashes and fine dark lines
STROKE_ON, STROKE_FT = 12.0, 6.0   # a stroke in the trial (0-255), and "nothing there" in ft (dilated)
VIEW_EDGE = 2048        # strokes are counted with the frame at this long edge (normal viewing size), when the row asks
PATCH = 384             # IQA patch side, frame pixels (native: no resize)
PATCH_MIN = 128
PATCHES = 4             # patches a region is scored on
SAME_TOL = 1.0 / 1024   # max abs difference in the region core that counts as the same pixels
EDGE_SHARE = 0.10       # overshoot: the strongest tenth of the faithful frame's edges in the core
CROP = 400              # sheet crop side, frame pixels


def load_table(path: Path = TABLE_FILE) -> dict:
    t = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for rtype, row in t["regions"].items():
        for k in row.get("factors", {}):
            if k not in TERMS:
                raise ValueError(f"qpick table: {rtype} names unknown term {k}")
    return t


# -- context -----------------------------------------------------------------------------------------

@dataclass
class Context:
    region: str                      # recipe region name
    rtype: str                       # table region type
    damage: str | None = None        # measure.route: A, B, C or D
    processed: bool = False          # measure's "processed" flag
    face_px_input: float | None = None
    in_focus: bool | None = None     # None: no blur map
    face_region: bool = False

    def as_dict(self) -> dict:
        return {"region": self.region, "type": self.rtype, "damage": self.damage, "processed": self.processed,
                "face_px_input": None if self.face_px_input is None else round(self.face_px_input, 1),
                "in_focus": self.in_focus}


def region_context(rname: str, photo_ctx: dict, in_focus: bool | None) -> Context:
    return Context(rname, REGION_TYPE.get(rname, "background"), photo_ctx.get("damage"),
                   bool(photo_ctx.get("processed")), photo_ctx.get("face_px_input"), in_focus,
                   rname in FACE_REGIONS)


def _matches(when: dict, ctx: Context) -> bool:
    for k, v in when.items():
        if k == "type_in" and ctx.rtype not in v:
            return False
        if k == "type_not_in" and ctx.rtype in v:
            return False
        if k == "face_region" and ctx.face_region != v:
            return False
        if k == "damage_in" and ctx.damage not in v:
            return False
        if k == "processed" and ctx.processed != v:
            return False
        if k == "in_focus" and ctx.in_focus != v:     # None (no blur map) never matches
            return False
        if k == "face_px_under" and not (ctx.face_px_input is not None and ctx.face_px_input < v):
            return False
        if k == "face_px_at_least" and not (ctx.face_px_input is not None and ctx.face_px_input >= v):
            return False
    return True


def factors_for(table: dict, ctx: Context) -> tuple[dict, list, bool]:
    """(factor per term, the table rows that applied with their reasons, gate_only)."""
    row = table["regions"].get(ctx.rtype) or table["regions"]["background"]
    f = {k: float(row.get("factors", {}).get(k, 0.0)) for k in TERMS}
    applied = [{"row": f"region {ctx.rtype}", "why": row.get("why", "")}]
    if row.get("gate_only"):
        return f, applied, True
    for c in table.get("context", []):
        if not _matches(c.get("when", {}), ctx):
            continue
        for k, v in c.get("set", {}).items():
            f[k] = float(v)
        for k, v in c.get("times", {}).items():
            f[k] *= float(v)
        applied.append({"row": c["name"], "why": c.get("why", "")})
    return f, applied, False


# -- measurements ----------------------------------------------------------------------------------

def _luma(img: np.ndarray) -> np.ndarray:
    return img @ LUMA * 255.0


def detail_band(y: np.ndarray, core: np.ndarray) -> float:
    """Mean |G(1) - G(3)| of luma (0-255) over the core: detail above the grain's pixel level."""
    if core.sum() == 0:
        return 0.0
    b = cv2.GaussianBlur(y, (0, 0), 1.0) - cv2.GaussianBlur(y, (0, 0), 3.0)
    return float(np.abs(b)[core].mean())


def edge_pixels(y_faithful: np.ndarray, core: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(y_faithful, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_faithful, cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy)
    if core.sum() < 16:
        return np.zeros_like(core)
    t = np.percentile(g[core], 100 * (1 - EDGE_SHARE))
    strong = (core & (g >= max(t, 8.0))).astype(np.uint8)
    # the band a few px either side of each strong edge, where unsharp-mask rims sit
    return core & cv2.dilate(strong, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)


def overshoot(y: np.ndarray, y_faithful: np.ndarray, edges: np.ndarray) -> float:
    """Mean distance (0-255) the trial's luma goes past the faithful frame's 5x5 range beside its strong edges."""
    if edges.sum() == 0:
        return 0.0
    k = np.ones((5, 5), np.uint8)
    hi, lo = cv2.dilate(y_faithful, k), cv2.erode(y_faithful, k)
    over = np.maximum(y - hi, 0) + np.maximum(lo - y, 0)
    return float(over[edges].mean())


def shrink_rmse(trial: np.ndarray, inp: np.ndarray, mask: np.ndarray, factor: float) -> float | None:
    """Luma RMSE (0-255) of trial and input, both shrunk by factor (INTER_AREA), inside mask > 0.5."""
    h, w = mask.shape
    sw, sh = max(1, round(w * factor)), max(1, round(h * factor))
    if sw < 4 or sh < 4:
        return None
    a = cv2.resize(_luma(trial), (sw, sh), interpolation=cv2.INTER_AREA)
    b = cv2.resize(_luma(inp), (sw, sh), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.5
    if m.sum() < 4:
        return None
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def patch_boxes(core: np.ndarray, y_faithful: np.ndarray, n: int = PATCHES, side: int = PATCH) -> list:
    """Up to n patch boxes (y0, y1, x0, x1) in the core's array: well covered by the core, most textured first."""
    H, W = core.shape
    ph, pw = min(side, H), min(side, W)
    if ph < 32 or pw < 32:
        return []
    ys, xs = np.nonzero(core)
    if len(ys) == 0:
        return []
    by0, by1, bx0, bx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1

    def starts(lo, hi, n, p):
        a, b = max(0, min(lo, n - p)), max(0, min(hi - p, n - p))
        return sorted(set(list(range(a, b + 1, max(16, p // 2))) + [b]))

    ii = cv2.integral(core.astype(np.uint8))
    cands = []
    for y0 in starts(by0, by1, H, ph):
        for x0 in starts(bx0, bx1, W, pw):
            cov = (ii[y0 + ph, x0 + pw] - ii[y0, x0 + pw] - ii[y0 + ph, x0] + ii[y0, x0]) / (ph * pw)
            cands.append((cov, y0, x0))
    if not cands:
        return []
    best = max(c[0] for c in cands)
    keep = [c for c in cands if c[0] >= min(0.6, best)]
    scored = [(float(y_faithful[y0:y0 + ph, x0:x0 + pw].std()), y0, x0) for _, y0, x0 in keep]
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    out = []
    for _, y0, x0 in scored:
        b = (y0, y0 + ph, x0, x0 + pw)
        if all(abs(b[0] - o[0]) >= ph // 2 or abs(b[2] - o[2]) >= pw // 2 for o in out):   # not the same spot twice
            out.append(b)
        if len(out) == n:
            break
    return out


class IQA:
    """pyiqa's no-reference models on the CPU, loaded on first use, every checkpoint from models\\eval."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._m: dict = {}
        self.errors: dict = {}

    def _model(self, name: str):
        if name in self._m:
            return self._m[name]
        from . import offline, paths
        # Cached 2026-11-30 23:17 from pyiqa's official release, after score.py's list was written.
        paths.PYIQA_FILES.setdefault("cfanet_nr_koniq_res50-9a73138b.pth", paths.EVAL / "cfanet_nr_koniq_res50-9a73138b.pth")
        offline.patch_pyiqa()
        import pyiqa
        try:
            kw = {"align_crop_face": False} if name == "topiq_nr-face" else {}
            self._m[name] = pyiqa.create_metric(name, device=self.device, **kw)
        except Exception as e:  # noqa: BLE001  (a metric that can't load is skipped and logged, never guessed)
            self.errors[name] = f"{type(e).__name__}: {e}"
            self._m[name] = None
        return self._m[name]

    def score(self, name: str, rgb01: np.ndarray) -> float | None:
        m = self._model(name)
        if m is None:
            return None
        import torch
        t = torch.from_numpy(np.ascontiguousarray(np.clip(rgb01, 0, 1).transpose(2, 0, 1)))[None].float()
        with torch.inference_mode():
            return float(m(t.to(self.device)))


@dataclass
class Measured:
    raw: dict = field(default_factory=dict)
    same_as: str | None = None


def new_strokes(y: np.ndarray, y_faithful: np.ndarray, zone: np.ndarray, view: float = 1.0) -> float:
    """Share (per thousand) of the zone's pixels that are thin dark strokes in the trial where ft has none nearby:
    lashes drawn round an eye that ft doesn't show (flux-detail's spiky lashes). Black-hat at STROKE_R.

    view < 1 measures at that scale first (the photo at its normal viewing size), so only strokes big enough to
    see there count; fine lash texture that shows only at close zoom averages away (Charles, 2026-12-02 17:35)."""
    if zone is None or zone.sum() < 64:
        return 0.0
    if view < 1.0:
        h, w = y.shape
        sz = (max(8, round(w * view)), max(8, round(h * view)))
        y = cv2.resize(y, sz, interpolation=cv2.INTER_AREA)
        y_faithful = cv2.resize(y_faithful, sz, interpolation=cv2.INTER_AREA)
        zone = cv2.resize(zone.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST).astype(bool)
        if zone.sum() < 16:
            return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * STROKE_R + 1, 2 * STROKE_R + 1))
    bt = cv2.morphologyEx(y, cv2.MORPH_BLACKHAT, k)
    bf = cv2.dilate(cv2.morphologyEx(y_faithful, cv2.MORPH_BLACKHAT, k), np.ones((5, 5), np.uint8))
    return float(((bt > STROKE_ON) & (bf < STROKE_FT))[zone].mean() * 1000)


def measure(trial: np.ndarray, faithful_trial: np.ndarray, inp: np.ndarray, core: np.ndarray, mask: np.ndarray,
            patches: list, iqa: IQA, ctx: Context, shrink_factor: float | None, face512: np.ndarray | None,
            identity: float | None, edges: np.ndarray, lids: np.ndarray | None = None, view: float = 1.0) -> dict:
    """Raw numbers for one trial (the terms in TERMS). Terms the context doesn't need are skipped to save time."""
    y, yf = _luma(trial), _luma(faithful_trial)
    raw: dict = {}
    if ctx.rtype != "text":
        for name, key in (("topiq_nr", "topiq"), ("musiq", "musiq"), ("niqe", "niqe")):
            vals = [iqa.score(name, trial[y0:y1, x0:x1]) for y0, y1, x0, x1 in patches]
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            raw[key] = round(float(np.mean(vals)), 4) if vals else None
        if face512 is not None:
            v = iqa.score("topiq_nr-face", face512)
            raw["face_iqa"] = None if v is None else round(v, 4)
    raw["detail"] = round(detail_band(y, core), 4)
    raw["overshoot"] = round(overshoot(y, yf, edges), 4)
    if shrink_factor:
        s = shrink_rmse(trial, inp, mask, shrink_factor)
        raw["shrink"] = None if s is None else round(s, 4)
    if identity is not None:
        raw["identity"] = identity
    if lids is not None:
        raw["strokes"] = round(new_strokes(y, yf, lids, view), 3)
    return raw


def for_faithful(table: dict, kind: str) -> dict:
    """The table with its level thresholds moved to the faithful frame `kind`'s levels. The thresholds are written
    against ft; `faithful_levels: {kind: {overshoot: f, colour: f}}` (tools/calibrate_faithful.py, the median
    ratio over every photo and candidate) scales the overshoot unit, each row's bar_overshoot_max and
    local_fill's rim by the overshoot factor, and edge_colour's excess by the colour factor. The same factor on
    every photo; a kind without an entry (ft) gets the table unchanged."""
    f = (table.get("faithful_levels") or {}).get(kind)
    if not f:
        return table
    import copy
    t = copy.deepcopy(table)
    ko, kc = float(f.get("overshoot", 1.0)), float(f.get("colour", 1.0))
    if "overshoot" in t.get("scales", {}):
        t["scales"]["overshoot"] *= ko
    for row in t.get("regions", {}).values():
        if isinstance(row, dict):
            if "overshoot" in (row.get("scales") or {}):
                row["scales"]["overshoot"] *= ko
            if row.get("bar_overshoot_max") is not None:
                row["bar_overshoot_max"] *= ko
    if t.get("local_fill") and "rim" in t["local_fill"]:
        t["local_fill"]["rim"] = float(t["local_fill"]["rim"]) * ko
    if t.get("edge_colour") and "excess" in t["edge_colour"]:
        t["edge_colour"]["excess"] = float(t["edge_colour"]["excess"]) * kc
    t["faithful_kind"] = kind
    return t


# The whole-frame check's surround names (pipeline/whole_frame.py) and the region each one re-picks.
WHOLE_FRAME_REGION = {"hair": "hair", "background": "base"}


def whole_frame_step(actions: list, chain: dict) -> dict:
    """{region: candidate} for the whole-frame check's raise_/lower_ actions on hair and background: the passing
    candidate one step sharper (raise) or softer (lower) by raw detail than the region's pick, so a face that
    reads crisper or softer than its surround at phone size gets a matching surround. The same rule for every
    photo; a region with no such candidate is left as it is."""
    out = {}
    for a in actions:
        verb, _, surround = a.partition("_")
        region = WHOLE_FRAME_REGION.get(surround)
        if verb not in ("raise", "lower") or region is None or region in out:
            continue
        e = chain.get("regions", {}).get(region, {})
        q, picked = e.get("quality") or {}, e.get("picked")
        raw = q.get("raw") or {}
        d0 = (raw.get(picked) or {}).get("detail")
        if d0 is None:
            continue
        pool = [c for c in (q.get("passing") or list(q.get("totals") or {})) if c != picked
                and (raw.get(c) or {}).get("detail") is not None]
        if verb == "raise":
            pool = sorted((c for c in pool if raw[c]["detail"] > d0), key=lambda c: raw[c]["detail"])
        else:
            pool = sorted((c for c in pool if raw[c]["detail"] < d0), key=lambda c: -raw[c]["detail"])
        if pool:
            out[region] = pool[0]
    return out


def never_softer_share(table: dict, ctx: Context) -> float | None:
    """The region row's `never_softer` share, else the table's; None (or 0) switches the rule off."""
    row = table["regions"].get(ctx.rtype) or table["regions"]["background"]
    return row.get("never_softer", table.get("never_softer"))


def bar_overshoot_max(table: dict, ctx: Context) -> float | None:
    """The region row's `bar_overshoot_max`: raw overshoot levels up to which a candidate may set the
    never-softer bar (None: the default, overshoot units at least -1.5)."""
    row = table["regions"].get(ctx.rtype) or table["regions"]["background"]
    return row.get("bar_overshoot_max")


def scales_for(table: dict, ctx: Context) -> tuple[dict, dict]:
    """(one unit of each term, the free allowance per term) for this region: the table's scales with the
    region row's own `scales` on top, and its `free` (how much worse than ft a lower-is-better term may get
    before it counts at all)."""
    row = table["regions"].get(ctx.rtype) or table["regions"]["background"]
    return {**table["scales"], **row.get("scales", {})}, dict(row.get("free", {}))


def units(raw: dict, ref: dict, scales: dict, clip: float, free: dict | None = None) -> dict:
    """Each term against the faithful frame's, in the table's units, higher is better, clipped at +-clip.
    free: per term, how far worse than the faithful frame's raw value counts as 0 (lower-is-better terms)."""
    z = {}
    for k in TERMS:
        a, b = raw.get(k), ref.get(k)
        if a is None or b is None:
            continue
        if k == "detail":
            d = math.log(max(a, 1e-6) / max(b, 1e-6))
        else:
            d = (b - a) if k in LOWER_BETTER else (a - b)
            if free and k in free and d < 0:
                d = min(0.0, d + float(free[k]))
        z[k] = round(float(np.clip(d / scales[k], -clip, clip)), 3)
    return z


def total(z: dict, factors: dict) -> float:
    return round(sum(factors.get(k, 0.0) * v for k, v in z.items()), 3)


def clean(raw: dict, units: dict, cands: list, over_min: float = -1.5, over_max_raw: float | None = None) -> list:
    """The candidates without heavy rims: overshoot units at least over_min, or, when over_max_raw is given, raw
    overshoot at most that many levels. Only these set the never-softer bar or fill tiles (local_fill)."""
    def ok(c):
        if over_max_raw is not None:
            return (raw.get(c, {}).get("overshoot") or 0) <= over_max_raw
        return units.get(c, {}).get("overshoot", 0) >= over_min
    return [c for c in cands if ok(c)]


def never_softer(raw: dict, units: dict, passing: list, share: float | None, over_min: float = -1.5,
                 over_max_raw: float | None = None) -> tuple[list, dict]:
    """The candidates that stay in the running: none whose detail is under `share` of the sharpest passing
    candidate's. The bar is set only by candidates without heavy rims (overshoot units at least over_min, or,
    when over_max_raw is given, raw overshoot at most that many levels), so a crunchy one can't push the clean
    ones out. Returns (kept, {dropped: why})."""
    if not share or not passing:
        return list(passing), {}

    setters = [c for c in clean(raw, units, passing, over_min, over_max_raw) if raw.get(c, {}).get("detail") is not None]
    if not setters:
        return list(passing), {}
    best = max(setters, key=lambda c: raw[c]["detail"])
    bar = share * raw[best]["detail"]
    kept, dropped = [], {}
    for c in passing:
        d = raw.get(c, {}).get("detail")
        if d is not None and d < bar:
            dropped[c] = f"detail {d:.3f} under {share:g} of {best}'s {raw[best]['detail']:.3f}"
        else:
            kept.append(c)
    return kept, dropped


def choose(totals: dict, first: str | None, order: list, margin: float) -> tuple[str | None, str]:
    """The quality pick among passing candidates (totals: name -> total, recipe order in `order`).

    The best total wins when it beats the recipe's own pick (`first`, the first that passes) by `margin`;
    otherwise the recipe's pick stays."""
    if not totals:
        return first, "no candidate scored"
    best = max(totals, key=lambda c: (totals[c], -order.index(c) if c in order else 0))
    if first is None:
        return best, f"best total {totals[best]:+.2f}"
    if best == first:
        return first, f"the recipe's pick also has the best total ({totals[first]:+.2f})"
    gap = totals[best] - totals[first]
    if gap < margin:
        return first, (f"{best} totals {totals[best]:+.2f} against {first}'s {totals[first]:+.2f}: under the "
                       f"{margin} margin, so the recipe order decides")
    return best, f"best total {totals[best]:+.2f}, {gap:.2f} over the recipe's pick {first} ({totals[first]:+.2f})"


def same_pixels(a: np.ndarray, b: np.ndarray, core: np.ndarray) -> bool:
    if core.sum() == 0:
        return True
    return float(np.abs(a - b)[core].max()) <= SAME_TOL


def in_focus_share(blurry_small: np.ndarray, mask: np.ndarray, box, hw) -> float | None:
    """Share of the region core (mask > 0.5) that a small out-of-focus map (True: out of focus) covers."""
    if blurry_small is None:
        return None
    H, W = hw
    sh, sw = blurry_small.shape
    y0, y1, x0, x1 = box
    ys, xs = np.nonzero(mask > 0.5)
    if len(ys) == 0:
        return None
    step = max(1, int(math.sqrt(len(ys) / 20000)))
    yy = np.clip(((ys[::step] + y0) * sh / H).astype(int), 0, sh - 1)
    xx = np.clip(((xs[::step] + x0) * sw / W).astype(int), 0, sw - 1)
    return float(blurry_small[yy, xx].mean())


def crop_at(img: np.ndarray, cy: int, cx: int, side: int = CROP) -> np.ndarray:
    H, W = img.shape[:2]
    s = min(side, H, W)
    y0 = int(np.clip(cy - s // 2, 0, H - s))
    x0 = int(np.clip(cx - s // 2, 0, W - s))
    return img[y0:y0 + s, x0:x0 + s].copy()


# -- local fill: the winner's soft or rimmed spots from another passing candidate ------------------------

def _tile_mean(a: np.ndarray, w: np.ndarray, t: int) -> np.ndarray:
    """Weighted mean of a over t x t tiles (w: weights, 0 where not counted); NaN where a tile has no weight."""
    H, W = a.shape
    th, tw = -(-H // t), -(-W // t)
    pad = ((0, th * t - H), (0, tw * t - W))
    A, Wt = np.pad(a * w, pad), np.pad(w, pad)
    s = A.reshape(th, t, tw, t).sum(axis=(1, 3))
    n = Wt.reshape(th, t, tw, t).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > t * t * 0.05, s / np.maximum(n, 1e-6), np.nan)


def tile_maps(img: np.ndarray, y_faithful: np.ndarray, core: np.ndarray, edges: np.ndarray, t: int):
    """(fine detail per tile, rim per tile): mean |Laplacian| after a 0.8 px blur over the core (the finest strands;
    the region-wide mid-band term rated SeedVR2's smooth patch under Epsilon's hat brim as sharp as glam's strands),
    and overshoot past ft's 5x5 range beside ft's strong edges (0-255 levels)."""
    y = _luma(img)
    b = np.abs(cv2.Laplacian(cv2.GaussianBlur(y, (0, 0), 0.8), cv2.CV_32F))
    k = np.ones((5, 5), np.uint8)
    over = np.maximum(y - cv2.dilate(y_faithful, k), 0) + np.maximum(cv2.erode(y_faithful, k) - y, 0)
    return _tile_mean(b, core.astype(np.float32), t), _tile_mean(over, edges.astype(np.float32), t)


def local_fill(trials: dict, picked: str, others: list, core: np.ndarray, y_faithful: np.ndarray, edges: np.ndarray,
               cfg: dict) -> tuple[np.ndarray | None, dict]:
    """Where the region's winner is soft or rimmed in a tile, take that tile from another passing candidate.

    A tile switches to the sharpest other candidate when the winner's detail there is under cfg soft of it and
    that candidate's rims are under cfg rim levels, or when the winner's own rims pass cfg rim and the other's
    stay under its middle while keeping 0.8 of the winner's detail (Christmas Epsilon: SeedVR2 won her hair but left
    the shadowed hair under the hat brim smooth). `others` should be the clean passing candidates (qpick.clean):
    the tile rims only look beside ft's strong edges, so they miss SeedVR2's white speckle inside reddit's dark
    hair, which the region-wide overshoot catches. The switch maps are blurred over
    a tile, so the joins don't show. Returns (the new trial or None, {candidate: tiles})."""
    t, soft, rim = int(cfg.get("tile", 64)), float(cfg.get("soft", 0.7)), float(cfg.get("rim", 8.0))
    others = [c for c in others if c != picked and c in trials]
    if not others or core.sum() < t * t:
        return None, {}
    dp, rp = tile_maps(trials[picked], y_faithful, core, edges, t)
    maps = {c: tile_maps(trials[c], y_faithful, core, edges, t) for c in others}
    choice = np.full(dp.shape, -1, int)
    best_d = np.full(dp.shape, -np.inf)
    for i, c in enumerate(others):
        dc, rc = maps[c]
        rc0 = np.nan_to_num(rc, nan=0.0)
        rp0 = np.nan_to_num(rp, nan=0.0)
        ok_soft = (dc > 0) & (dp < soft * dc) & (rc0 < rim)
        ok_rim = (rp0 > rim) & (rc0 < rim / 2) & (dc >= 0.8 * dp)
        take = np.nan_to_num(ok_soft | ok_rim, nan=False).astype(bool) & np.isfinite(dp) & (dc > best_d)
        choice[take], best_d[take] = i, dc[take]
    if (choice >= 0).sum() == 0:
        return None, {}
    H, W = core.shape
    out = trials[picked].astype(np.float32).copy()
    used = {}
    for i, c in enumerate(others):
        m = (choice == i).astype(np.float32)
        if m.sum() == 0:
            continue
        used[c] = int(m.sum())
        w = cv2.resize(m, (m.shape[1] * t, m.shape[0] * t), interpolation=cv2.INTER_NEAREST)[:H, :W]
        w = np.clip(cv2.GaussianBlur(w, (0, 0), t / 2), 0, 1) * core.astype(np.float32)
        out = out * (1 - w[..., None]) + trials[c] * w[..., None]
    return np.clip(out, 0, 1), used


def edge_colour(out: np.ndarray, faithful: np.ndarray, excess: float) -> tuple[np.ndarray, float]:
    """The finished composite with the faithful frame's colour (ft, DAT2) back on edges where it drew a coloured
    line the faithful frame doesn't have.

    Beside the faithful frame's strong edges, where the composite's saturation (Cb/Cr distance from grey, 0-255
    levels) passes the faithful frame's own 5x5 maximum by more than `excess`, its Cb/Cr blend toward the faithful
    frame's and its luma stays (Charles, 20:55: the faithful frame's greyer edge, as a general rule). Edges that
    are coloured in the faithful frame too (lips, trim, neon) stay under the bar. The same on every photo and
    region. Returns (image, share of pixels changed)."""
    def ycc(a):
        y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        return y, (a[..., 2] - y) * 0.564, (a[..., 0] - y) * 0.713
    y, cb, cr = ycc(out.astype(np.float32))
    _, fb, fr = ycc(faithful.astype(np.float32))
    sat, fsat = np.hypot(cb, cr) * 255.0, cv2.dilate(np.hypot(fb, fr) * 255.0, np.ones((5, 5), np.uint8))
    band = edge_pixels(_luma(faithful), np.ones(y.shape, bool))
    w = np.clip((sat - fsat - excess) / excess, 0, 1) * band
    w = np.clip(cv2.GaussianBlur(w.astype(np.float32), (0, 0), 1.5) * 2.0, 0, 1)
    changed = float((w > 0.05).mean())
    if changed == 0:
        return out, 0.0
    cb, cr = cb + (fb - cb) * w, cr + (fr - cr) * w
    r, b = y + cr / 0.713, y + cb / 0.564
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return np.clip(np.stack([r, g, b], axis=-1), 0, 1).astype(np.float32), changed


# -- the VLM judge as a term (pipeline/vlm_iqa.py), off unless the table says `vlm: {enabled: true}` -------------

def vlm_adjust(table: dict, rtype: str, totals: dict, crops: dict, ref, faithful: str, record: dict) -> dict:
    """The totals with the VLM judge's term added, or the same totals when the table's `vlm` block is missing or
    not enabled (then vlm_iqa isn't even imported). record gets a "vlm" entry when it runs."""
    cfg = table.get("vlm") or {}
    if not cfg.get("enabled") or not totals:
        return totals
    from . import vlm_iqa
    return vlm_iqa.adjust_totals(cfg, rtype, totals, crops, ref, faithful, record)

"""One-canvas drawing ("joint drawing"): every tile of a person is drawn in one shared noise canvas, fused after each
step, then joined and pasted once. This is the library; tools/onepass.py is the command line and the card part.
docs/onepass.md says how it works and why. Everything here runs on the CPU with no model unless a function says it
takes the network (tile_step, cond_tokens_for).

The pieces, in the order a job uses them:

    Settings            configs/onepass.yml: the knobs, one comment per key there
    tile_spec()         THE one place that decides what prompt, guidance (CFG) and reference picture a tile gets
    plan_tiles()        the 16 px grid, the tiles that hold enough to draw, then tiles added until every pixel is covered
    text_context()      a prompt string to its text tensor, cached on disk by a hash of the string
    run_canvas()        the loop: one noise canvas, per-tile prediction, ramp fusion, checkpoint and resume
    join_tiles() / paste()   LAB match, the two-band join, coverage, and the paste by mask
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "tools"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import flux_lora_common as C  # noqa: E402
import flux_lora_v5 as V  # noqa: E402
import flux_v7 as F  # noqa: E402
from pipeline import prompt_form as PF  # noqa: E402

CONFIG = ROOT / "configs" / "onepass.yml"
COMFY_PYTHON = ROOT / r"ComfyUI\ComfyUI_windows_portable\python_embeded\python.exe"
# the body part a skin-only tile names in its prompt, in the order a tie is decided, and the kind each stands in for when
# the masks carry no body-part map (an .npz bundle): the labels of plan_region.py, which the bar was drawn with
PART_NAMES = ("shoulder", "upper arm", "forearm", "midriff", "neck and chest")
PART_OF_KIND = {"chest": "neck and chest", "arm_up": "upper arm", "arm_fore": "forearm", "mid": "midriff"}
SKIN_KINDS = ("chest", "arm_up", "arm_fore", "mid", "skin")   # the kinds of tile that are bare skin (stage 1's four, stage 2's one)
GRID = 16   # one latent cell is 16 px, so every tile starts on a multiple of 16 and the tiles share one latent grid


# -- settings ----------------------------------------------------------------------------------------------

@dataclass
class Settings:
    """configs/onepass.yml, key for key. Unknown keys are an error so a typo in the file shows up at once."""
    tile: int = 1024
    stride: int = 640
    overlap: float = 0.375
    steps: int = 10
    strength: float = 0.999
    seed: int = 11
    lora: str = "stock"
    work_gb: float = 4.6
    card_cap_gb: float = 12.0
    oom_tries: int = 3
    min_tile_px: int = 1500
    covered_at: float = 0.5
    low_match_sigma: float = 0.03
    join_low_sigma: float = 16.0
    join_detail_sigma: float = 7.0
    cfg: dict = field(default_factory=lambda: {"chest": 3.2})
    ref_areas: dict = field(default_factory=dict)
    part_refs: dict = field(default_factory=dict)
    person_mask: dict = field(default_factory=dict)
    seconds_per_tile: float = 38.8
    draw_scale: float = 1.0
    ref_follow_scale: bool = False
    draw_scale_rule: dict = field(default_factory=dict)
    skin_by_scale: dict = field(default_factory=dict)
    shoulder_cap: float = 0.35
    quiet_from: str = "03:00"
    quiet_to: str = "03:50"
    quiet_stop_margin_s: float = 20.0
    quiet_start_margin_s: float = 90.0
    quiet_decode_margin_s: float = 150.0
    work_dir: str = "data/onepass"

    @classmethod
    def load(cls, path: Path | str | None = None, **over) -> "Settings":
        d = yaml.safe_load(Path(path or CONFIG).read_text(encoding="utf-8")) or {}
        d.update({k: v for k, v in over.items() if v is not None})
        known = {f.name for f in fields(cls)}
        bad = sorted(set(d) - known)
        if bad:
            raise KeyError(f"unknown onepass settings {bad}; known: {sorted(known)}")
        return cls(**d)

    def apply_scale_rows(self, cfg_given: bool = False, follow: bool | None = None) -> None:
        """Put the skin strength that was approved at this draw scale on the skin kinds (skin_by_scale in the config), unless a
        CFG was given on the command line, and decide ref_follow_scale: the flag when given, else the row's, else true for any
        scale but 1.0 (the 0.5 test that was liked shrank the reference with the tile)."""
        row = self.skin_by_scale.get(self.draw_scale)
        if row and not cfg_given:
            for k in SKIN_KINDS:
                self.cfg[k] = float(row["cfg"])
        if follow is not None:
            self.ref_follow_scale = follow
        elif row and "ref_follow_scale" in row:
            self.ref_follow_scale = bool(row["ref_follow_scale"])
        elif self.draw_scale != 1.0:
            self.ref_follow_scale = True

    def drawing(self) -> dict:
        """The keys that change the picture. They go into the plan file, so a drawing stays tied to what made it."""
        d = {k: getattr(self, k) for k in ("tile", "stride", "overlap", "steps", "strength", "seed", "lora")}
        if self.draw_scale != 1.0:      # absent at full size, so a plan made before draw_scale existed keeps its fingerprint
            d["draw_scale"] = self.draw_scale
            d["ref_follow_scale"] = self.ref_follow_scale
        return d


# -- reference crops, tiles, and the one decision -----------------------------------------------------------

@dataclass(frozen=True)
class RefCrop:
    """A crop of one of the girl's own pictures, shown to the model as reference tokens. path is relative to the repo."""
    area: str
    path: str
    x: int
    y: int
    w: int
    h: int

    def file(self) -> Path:
        p = Path(self.path)
        return p if p.is_absolute() else ROOT / p

    def read(self, scale: float = 1.0) -> np.ndarray:
        """The crop at its native size, or (scale not 1) resized with the tile to scale, each side kept a multiple of 16."""
        a = V.read01(self.file())[self.y:self.y + self.h, self.x:self.x + self.w, :3]
        if scale != 1.0:
            a = cv2.resize(a, (max(GRID, round(self.w * scale / GRID) * GRID), max(GRID, round(self.h * scale / GRID) * GRID)),
                           interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(a)

    def check(self) -> None:
        """Fails at plan time, not on the card: the file is there, the box lies inside it, and the sides fit the 16 px grid."""
        from PIL import Image
        if not self.file().exists():
            raise FileNotFoundError(f"reference crop {self.area!r}: {self.file()} is missing")
        with Image.open(self.file()) as im:
            w, h = im.size
        if self.x < 0 or self.y < 0 or self.x + self.w > w or self.y + self.h > h or self.w % GRID or self.h % GRID:
            raise ValueError(f"reference crop {self.area!r}: box {self.x},{self.y} {self.w}x{self.h} does not fit {self.file().name} ({w}x{h}) on the 16 px grid")


class RefLibrary:
    """The reference crops by (girl, area name), from a json list of {girl, area, ref, box: {x, y, w, h}}."""

    def __init__(self, entries: list[dict]):
        self.by = {}
        for e in entries:
            b = e["box"]
            self.by[(e["girl"], e["area"])] = RefCrop(e["area"], e["ref"], b["x"], b["y"], b["w"], b["h"])

    @classmethod
    def load(cls, path) -> "RefLibrary":
        """One json file, or a list of them: later files add areas and replace an area of the same girl and name."""
        paths = [path] if isinstance(path, (str, Path)) else list(path)
        return cls([e for q in paths for e in json.loads(Path(q).read_text(encoding="utf-8"))])

    def get(self, girl: str, area: str) -> RefCrop:
        return self.by[(girl, area)]

    def has(self, girl: str, area: str) -> bool:
        return (girl, area) in self.by


@dataclass(frozen=True)
class Tile:
    """A tile's box and what is in it: counts maps a class name to the pixels of that class inside the box.
    "drawn" is every pixel the plan wants drawn there; the other keys are whatever classes the masks supplied."""
    x: int
    y: int
    size: int
    counts: dict


@dataclass(frozen=True)
class TileSpec:
    kind: str            # a label for the plan and the logs
    prompt_text: str
    cfg: float           # how hard the prompt pulls
    ref_crop: RefCrop | None
    holds: dict | None = None   # what the tile holds, as the spec's author saw it (stage 2); only reported in the plan
    part: str | None = None     # the body part a skin-only tile names in its prompt (stage 1); only reported in the plan


@dataclass
class SpecContext:
    girl: str | None
    refs: RefLibrary | None
    settings: Settings
    form: object = None  # handed through untouched for whoever replaces tile_spec's inside


class NoRule(ValueError):
    """tile_spec has no rule for this tile. Raised at plan time so it never surfaces on the card."""


def ref_areas_of(ctx: SpecContext) -> dict:
    """kind -> the girl's own area name for that kind: the first name from settings.ref_areas[kind] she has crops for."""
    out = {}
    for kind, names in ctx.settings.ref_areas.items():
        for n in ([names] if isinstance(names, str) else names):
            if ctx.refs is not None and ctx.girl is not None and ctx.refs.has(ctx.girl, n):
                out[kind] = n
                break
    return out


def tile_spec(tile: Tile, ctx: SpecContext) -> TileSpec:
    """What prompt, guidance and reference picture this tile gets. Today's rules (stage 1), all for bare skin:
    the Christmas region rule of plan_xmas.py. A tile is an arm tile when more than half of its drawn pixels lie in
    the arm mask (a forearm tile when the forearm mask holds more of them than the upper-arm mask, when the girl has
    a forearm crop), a midriff tile when more than half lie in the midriff, a neck-and-chest tile otherwise.
    The kind decides the guidance and the reference crop. The prompt names the body part that holds most of the
    tile's skin (prompt_form.skin_prompt, the bar's wording since 2026-12-09), and a shoulder tile takes the girl's
    own shoulder crop when settings.ref_areas has a "shoulder" entry she has a crop for.
    The prompt scheme that replaces this function reads the same inputs: the box, the pixels per class, the girl
    and the form."""
    c = tile.counts
    drawn = max(int(c.get("drawn", 0)), 1)
    if int(c.get("skin", 0)) * 2 < drawn:
        raise NoRule(f"tile {tile.x},{tile.y}: skin is under half of its drawn pixels ({c}); no prompt rule for other classes yet")
    areas = ref_areas_of(ctx)
    kind = "chest"
    if "arm_up" in areas and c.get("arm", 0) / drawn > 0.5:
        kind = "arm_fore" if ("arm_fore" in areas and c.get("forearm", 0) > c.get("upper_arm", 0)) else "arm_up"
    elif "mid" in areas and c.get("belly", 0) / drawn > 0.5:
        kind = "mid"
    if kind not in areas:
        raise NoRule(f"tile {tile.x},{tile.y}: {ctx.girl!r} has no reference crop for {kind!r} (areas she has: {areas})")
    cfg = ctx.settings.cfg.get(kind, ctx.settings.cfg.get("default"))
    if cfg is None:
        raise NoRule(f"no cfg for kind {kind!r} in the settings")
    part = tile_part(c, kind)
    area = areas["shoulder"] if part == "shoulder" and "shoulder" in areas else areas[kind]
    return TileSpec(kind, PF.skin_prompt(part), float(cfg), ctx.refs.get(ctx.girl, area), part=part)


def tile_part(counts: dict, kind: str) -> str:
    """The body part a skin-only tile names: the one of PART_NAMES holding the most of its skin (the "part:" counts
    load_masks makes from the Christmas layout; the first in PART_NAMES wins a tie, as plan_region.py's did). Masks
    with no body-part map give the part its kind stands for."""
    held = {n: int(counts.get(f"part:{n}", 0)) for n in PART_NAMES}
    if not any(f"part:{n}" in counts for n in PART_NAMES):
        return PART_OF_KIND[kind]
    return max(PART_NAMES, key=lambda n: held[n])


# -- the grid and the plan ---------------------------------------------------------------------------------

def padded_size(w: int, h: int) -> tuple[int, int]:
    """The frame rounded up to a multiple of 16 on the right and bottom (the base is padded by reflection)."""
    return -(-w // GRID) * GRID, -(-h // GRID) * GRID


def grid_starts(n: int, tile: int, stride: int) -> list[int]:
    if n < tile:
        raise ValueError(f"the frame side {n} is shorter than a tile ({tile})")
    if n == tile:
        return [0]
    return sorted(set(list(range(0, n - tile, stride)) + [n - tile]))


def px_weight(x: int, y: int, hull: tuple[int, int, int, int], tile: int, ov: int) -> np.ndarray:
    """A tile's raised-cosine weight in pixels, flat on the hull's outer edge so the outer edge is never faded."""
    x0, y0, x1, y1 = hull
    return np.outer(F._ramp1(tile, ov, y > y0, y + tile < y1), F._ramp1(tile, ov, x > x0, x + tile < x1)).astype(np.float32)


def hull_of(tiles: list[tuple[int, int]], tile: int) -> tuple[int, int, int, int]:
    return (min(t[0] for t in tiles), min(t[1] for t in tiles), max(t[0] for t in tiles) + tile, max(t[1] for t in tiles) + tile)


def weight_sum(tiles: list[tuple[int, int]], shape: tuple[int, int], tile: int, ov: int) -> np.ndarray:
    hull = hull_of(tiles, tile)
    ws = np.zeros(shape, np.float32)
    for x, y in tiles:
        ws[y:y + tile, x:x + tile] += px_weight(x, y, hull, tile, ov)
    return ws


def plan_tiles(draw: np.ndarray, classes: dict, s: Settings, count_fn=None) -> tuple[list[Tile], int]:
    """Tile starts on the 16 px grid over the padded frame (stride s.stride, the last one flush with the edge), the
    tiles with at least s.min_tile_px drawn pixels, then tiles added one at a time (the one with the most uncovered
    drawn pixels first) until every drawn pixel sits under summed ramp weight s.covered_at or more.
    draw: bool (Hp, Wp). classes: name -> bool (Hp, Wp). Returns the tiles (top to bottom, left to right) and the
    number of drawn pixels still uncovered (0 unless no tile could add coverage).
    count_fn(x, y, size) -> dict, when given, adds more class counts to every tile (for classes kept at another size)."""
    T = s.tile
    ov = int(T * s.overlap / 2)
    Hp, Wp = draw.shape
    I = {k: cv2.integral(np.ascontiguousarray(v).astype(np.uint8)) for k, v in {"drawn": draw, **classes}.items()}

    def box(k, x, y):
        i = I[k]
        return int(i[y + T, x + T] - i[y, x + T] - i[y + T, x] + i[y, x])

    grid = [(x, y) for y in grid_starts(Hp, T, s.stride) for x in grid_starts(Wp, T, s.stride)]
    sel = [(x, y) for x, y in grid if box("drawn", x, y) >= s.min_tile_px]
    unc = np.zeros(1, bool)
    if sel:
        unc = draw & (weight_sum(sel, draw.shape, T, ov) < s.covered_at)
    while unc.any():
        rest = [g for g in grid if g not in sel]
        if not rest:
            break
        best = max(rest, key=lambda g: int(unc[g[1]:g[1] + T, g[0]:g[0] + T].sum()))
        if int(unc[best[1]:best[1] + T, best[0]:best[0] + T].sum()) == 0:
            break
        sel.append(best)
        unc = draw & (weight_sum(sel, draw.shape, T, ov) < s.covered_at)
    tiles = [Tile(x, y, T, {**{k: box(k, x, y) for k in I}, **(count_fn(x, y, T) if count_fn else {})})
             for x, y in sorted(sel, key=lambda g: (g[1], g[0]))]
    return tiles, int(unc.sum()) if sel else int(draw.sum())


def make_plan(draw: np.ndarray, classes: dict, frame: tuple[int, int], ctx: SpecContext, extra: dict | None = None,
              spec_fn=None, count_fn=None) -> dict:
    """The plan file's content: the frame, the settings that matter, and per tile its box, counts and spec. Draw and
    assemble read only this, so a plan can be read, edited and compared before the card is touched."""
    s = ctx.settings
    W, H = frame
    sc = s.draw_scale
    if sc != 1.0:
        # the plan, the tiles and the canvas live at the draw scale: the base is resized the way stage_body makes its
        # half-size base (INTER_AREA to int(side x scale)), the masks follow it, and every box below is in those pixels
        ws, hs = int(W * sc), int(H * sc)
        Wp_, Hp_ = padded_size(ws, hs)
        rs = lambda m: np.pad(cv2.resize(np.ascontiguousarray(m[:H, :W]).astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA) > 0.5,  # noqa: E731
                              ((0, Hp_ - hs), (0, Wp_ - ws)))
        draw, classes = rs(draw), {k: rs(v) for k, v in classes.items()}
        inner = count_fn
        count_fn = (lambda x, y, size: inner(round(x / sc), round(y / sc), round(size / sc))) if inner else None
    tiles, uncovered = plan_tiles(draw, classes, s, count_fn)
    rows = []
    checked = set()
    for t in tiles:
        sp = (spec_fn or tile_spec)(t, ctx)
        if sp.ref_crop is not None and sp.ref_crop not in checked:
            sp.ref_crop.check()
            checked.add(sp.ref_crop)
        rows.append({"x": t.x, "y": t.y, "kind": sp.kind, "prompt": sp.prompt_text, "cfg": sp.cfg,
                     "ref": asdict(sp.ref_crop) if sp.ref_crop else None, "counts": t.counts,
                     **({"holds": sp.holds} if sp.holds is not None else {}),
                     **({"part": sp.part} if sp.part is not None else {})})
    scaled = {} if sc == 1.0 else {"draw_scale": sc, "scaled": [ws, hs],
                                   "join_padded": [-(-int(round(Wp_ / sc)) // GRID) * GRID, -(-int(round(Hp_ / sc)) // GRID) * GRID]}
    return {"frame": [W, H], "padded": list(padded_size(W, H)) if sc == 1.0 else [Wp_, Hp_], "girl": ctx.girl,
            "settings": s.drawing(), **scaled, "uncovered_px": uncovered, "tiles": rows, **(extra or {})}


def frame_tile(t: dict, sc: float) -> tuple[int, int]:
    """A planned tile's corner in frame pixels (the plan's boxes are in draw-scale pixels)."""
    return (t["x"], t["y"]) if sc == 1.0 else (round(t["x"] / sc), round(t["y"] / sc))


def plan_key(plan: dict) -> str:
    """A fingerprint of everything in a plan that changes the picture, for the checkpoint."""
    body = {"padded": plan["padded"], "settings": plan["settings"],
            "tiles": [{k: t[k] for k in ("x", "y", "prompt", "cfg", "ref")} for t in plan["tiles"]]}
    return hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


# -- masks (stage 1: the Christmas layout) -----------------------------------------------------------------

def load_masks(path: Path | str, frame: tuple[int, int], shoulder_cap: float = 0.35) -> tuple[np.ndarray, np.ndarray, dict]:
    """(draw, paste, classes) at the padded frame size (paste at the frame size, float 0..1).
    A .npz bundle holds `draw` (bool), `paste` (float) and one bool array per class name, all at the frame size.
    A folder in the Christmas layout holds skin_core.npy (draw), skin_mask.npy (paste) and sam.npz (SAM 3 masks at
    quarter size: arm, forearm, upper_arm, stomach, midriff, and shoulder when it was asked for), which become the
    classes of plan_xmas.py plus one "part:<name>" class per body part (plan_region.py's labels: every drawn skin pixel
    is in exactly one). A shoulder is SAM 3's shoulder mask cut to the top shoulder_cap of each shoulder-and-upper-arm
    piece, because SAM 3 marks the whole upper arm as "shoulder" on some photos (Gamma, Beta)."""
    W, H = frame
    Wp, Hp = padded_size(W, H)
    pad = lambda a: np.pad(a, ((0, Hp - H), (0, Wp - W)))  # noqa: E731
    p = Path(path)
    if p.suffix == ".npz":
        z = np.load(p)
        draw = pad(z["draw"].astype(bool))
        classes = {k: pad(z[k].astype(bool)) for k in z.files if k not in ("draw", "paste", "keepout")}
        return draw, z["paste"].astype(np.float32), classes
    core = pad(np.load(p / "skin_core.npy").astype(bool))
    paste = np.load(p / "skin_mask.npy").astype(np.float32)
    sam = np.load(p / "sam.npz")

    def up(k):
        return pad(cv2.resize(sam[k].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5)
    arm, fore, upper, stom, mid = up("arm"), up("forearm"), up("upper_arm"), up("stomach"), up("midriff")
    belly = (stom | mid) & ~arm
    n, lab, st, _ = cv2.connectedComponentsWithStats(belly.astype(np.uint8), connectivity=8)
    if n > 1:   # one midriff: SAM also marks a patch on a shoulder in Alpha's photo, so only the largest piece counts
        belly = lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    classes = {"skin": core, "arm": core & arm, "forearm": core & fore & arm, "upper_arm": core & upper & arm,
               "belly": core & belly & ~arm}
    cap = np.zeros_like(core)
    if "shoulder" in sam.files:
        s0, u0 = sam["shoulder"].astype(bool), sam["upper_arm"].astype(bool)
        nc, lc, sc, _ = cv2.connectedComponentsWithStats((s0 | u0).astype(np.uint8), connectivity=8)
        top = np.zeros_like(s0)
        rows = np.arange(s0.shape[0])[:, None]
        for i in range(1, nc):
            top |= (lc == i) & s0 & (rows < sc[i, cv2.CC_STAT_TOP] + shoulder_cap * sc[i, cv2.CC_STAT_HEIGHT])
        cap = pad(cv2.resize(top.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5)
    limb = arm | upper | fore
    lab = np.full(core.shape, 4, np.int8)                # 4: neck and chest, whatever no other part claims
    lab[limb] = 1
    lab[fore & limb] = 2
    lab[cap] = 0
    lab[belly & ~limb] = 3
    for i, name in enumerate(PART_NAMES):
        classes[f"part:{name}"] = core & (lab == i)
    return core, paste, classes


# -- text contexts -----------------------------------------------------------------------------------------

def text_path(text: str, cache: Path) -> Path:
    return Path(cache) / (hashlib.sha1(text.encode("utf-8")).hexdigest()[:20] + ".safetensors")


def text_context(text: str, cache: Path, encode: bool = True) -> torch.Tensor | None:
    """The prompt's text tensor (1, 512, 7680) float32, as ComfyUI's FLUX2 text encoder makes it. Cached on disk by a
    hash of the string. A miss runs `tools/onepass.py encode` in ComfyUI's own Python (the venv lacks comfy_aimdo),
    on the CPU, about a minute and 8 GB of RAM. With encode=False a miss returns None."""
    from safetensors.torch import load_file
    f = text_path(text, cache)
    if not f.exists():
        if not encode:
            return None
        Path(cache).mkdir(parents=True, exist_ok=True)
        r = subprocess.run([str(COMFY_PYTHON), "-I", str(ROOT / "tools" / "onepass.py"), "encode", "--out", str(f), "--text", text],
                           capture_output=True, text=True)
        if r.returncode != 0 or not f.exists():
            raise RuntimeError(f"text encode failed ({r.returncode}): {r.stderr[-800:]}")
    return load_file(str(f))["ctx"]


def text_contexts(texts: list[str], cache: Path, log=print) -> dict:
    """text_context for several prompts: every miss is encoded in ONE run of ComfyUI's Python (loading the text encoder
    takes most of the time), then all of them are loaded. Returns {prompt: tensor}."""
    from safetensors.torch import load_file
    todo = sorted({t for t in texts if not text_path(t, cache).exists()})
    if todo:
        Path(cache).mkdir(parents=True, exist_ok=True)
        batch = Path(cache) / "batch.json"
        batch.write_text(json.dumps([{"out": str(text_path(t, cache)), "text": t} for t in todo]), encoding="utf-8")
        log(f"encoding {len(todo)} prompts on the CPU")
        r = subprocess.run([str(COMFY_PYTHON), "-I", str(ROOT / "tools" / "onepass.py"), "encode", "--batch", str(batch)],
                           capture_output=True, text=True)
        batch.unlink(missing_ok=True)
        if r.returncode != 0:
            raise RuntimeError(f"text encode failed ({r.returncode}): {r.stderr[-800:]}")
    return {t: load_file(str(text_path(t, cache)))["ctx"] for t in set(texts)}


# -- the model's side of one tile --------------------------------------------------------------------------

def cond_tokens_for(lat: torch.Tensor, ref_lat: torch.Tensor | None, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """A tile's condition tokens and ids: its own base crop's latent at time index 2, then the reference's latent at
    time index 10 when there is one. Returned on lat's device (the caller moves them to the CPU to wait)."""
    _, _, utils, _ = C.vendor()
    cnd, ids = C.cond_tokens(lat)
    if ref_lat is None:
        return cnd.to(dt), ids
    r, r_ids = utils.build_image_condition_ids(ref_lat.to(dt), time_offset=10)
    return torch.cat((cnd, r), dim=1).to(dt), torch.cat((ids, r_ids.float().to(ids.device)), dim=1)


def tile_step(net, win, cnd, ids, t_cur: float, t_next: float, cfg: float, ctxs) -> torch.Tensor:
    """One Euler step on one tile's window, the body of flux_v7.sample_ref: two single passes (empty text, the tile's
    text), p = pu + cfg * (pc - pu), new = window + (t_next - t_cur) * p. ctxs = [(empty, ids), (prompt, ids)]."""
    dev, dt = win.device, win.dtype
    x, x_ids = C.target_tokens(win)
    n = x.shape[1]
    xin = torch.cat((x, cnd.to(x.dtype)), dim=1)
    idsx = torch.cat((x_ids.to(dev), ids.to(dev)), dim=1)
    tt = torch.full((1,), t_cur, device=dev, dtype=dt)
    pu = C.forward(net, xin, idsx, tt, ctxs[0][0], ctxs[0][1])[:, :n]
    pc = C.forward(net, xin, idsx, tt, ctxs[1][0], ctxs[1][1])[:, :n]
    p = (pu + cfg * (pc - pu)).transpose(1, 2).reshape(win.shape)
    out = win + (t_next - t_cur) * p
    del pu, pc, p
    return out


# -- the canvas loop ---------------------------------------------------------------------------------------

@dataclass
class Layout:
    """Where each tile's window sits in the shared canvas (latent cells) and how it is weighted."""
    tile: int
    L: int                # cells per tile side
    Hc: int
    Wc: int
    pos: list             # (row, col) of each tile's window
    weights: list         # (L, L) float32 arrays

    @classmethod
    def of(cls, xy: list[tuple[int, int]], tile: int, overlap: float) -> "Layout":
        L = tile // GRID
        x0, y0, x1, y1 = hull_of(xy, tile)
        ov = int(L * overlap / 2)
        w = [np.outer(F._ramp1(L, ov, y > y0, y + tile < y1), F._ramp1(L, ov, x > x0, x + tile < x1)).astype(np.float32) for x, y in xy]
        return cls(tile, L, (y1 - y0) // GRID, (x1 - x0) // GRID, [((y - y0) // GRID, (x - x0) // GRID) for x, y in xy], w)


def make_noise(seed: int, channels: int, lay: Layout, device, dtype) -> torch.Tensor:
    """One randn call for the whole canvas, in the model's dtype on the card, then float: overlapping tiles start from
    the same noise. Any other route to the same numbers gives a different picture."""
    g = torch.Generator(device=device).manual_seed(int(seed))
    return torch.randn((1, channels, lay.Hc, lay.Wc), device=device, dtype=dtype, generator=g).float()


class CheckpointMismatch(RuntimeError):
    pass


def retry_oom(fn, tries: int, wait: float = 2.0, log=print):
    """Run fn; on an out-of-memory error empty the cache, wait and try again, raising on the last try."""
    for attempt in range(tries):
        try:
            return fn()
        except torch.cuda.OutOfMemoryError:
            if attempt == tries - 1:
                raise
            log("  out of memory on a tile, retrying")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            time.sleep(wait)


class Paused(Exception):
    """A draw stopped on purpose at a tile boundary (the quiet window); its checkpoint holds everything to resume from."""


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def clock_state(s: Settings, now=None) -> dict:
    """Where the clock is against the quiet window (nothing runs on the card from quiet_from to quiet_to, Charles 2026-12-03):
    {in_window, seconds_to_start, seconds_to_end}. seconds_to_start counts to the next start (today's or tomorrow's)."""
    import datetime as dt
    now = now or dt.datetime.now()
    sec = now.hour * 3600 + now.minute * 60 + now.second + now.microsecond / 1e6
    a, b = _minutes(s.quiet_from) * 60, _minutes(s.quiet_to) * 60
    in_window = a <= sec < b
    return {"in_window": in_window, "seconds_to_start": (a - sec) % 86400 if not in_window else 0.0, "seconds_to_end": (b - sec) if in_window else 0.0}


def quiet_stop(s: Settings, margin: float | None = None, clock=None):
    """A function for run_canvas and enlarge_tiles: true when the quiet window is closer than margin seconds (default
    quiet_stop_margin_s) or has begun. clock() gives the datetime now (a test passes its own)."""
    m = s.quiet_stop_margin_s if margin is None else margin

    def stop() -> bool:
        st = clock_state(s, clock() if clock else None)
        return st["in_window"] or st["seconds_to_start"] <= m
    return stop


def expected_end(plan: dict, s: Settings, done_steps: int = 0, now=None) -> float:
    """When a draw of this plan will be finished, in unix seconds, for gpu_lock.promise: a minute to load the model, then the
    tiles' time (seconds_per_tile for all steps of a tile) for the steps still to do. A draw cannot give the card up in the
    middle of a canvas, so this is also when it next lets a request in. It stops at the quiet window, so the promise is never
    later than that."""
    import datetime as dt
    now = now or dt.datetime.now()
    steps = plan["settings"]["steps"]
    end = now.timestamp() + 60 + len(plan["tiles"]) * s.seconds_per_tile * max(0, steps - done_steps) / steps
    st = clock_state(s, now)
    return end if st["in_window"] else min(end, now.timestamp() + st["seconds_to_start"])


def run_canvas(latents: list, lay: Layout, noise: torch.Tensor, step_fn, *, steps: int, strength: float, dtype,
               key: str = "", ckpt: Path | None = None, tries: int = 3, after_tile=None, log=print, stop=None) -> torch.Tensor:
    """The loop. latents: each tile's own base-crop latent (1, C, L, L), kept wherever the caller keeps them.
    step_fn(i, window, t_cur, t_next) -> the tile's new window. The canvas starts as
    (1 - strength) * (weighted mean of the tiles' own latents) + strength * noise, walks the schedule
    linspace(strength, 0, steps + 1) as Euler steps, every tile stepping on its own window of the canvas, the new
    windows fused with the ramp weights (canvas = sum(new * w) / sum(w)). After every step the canvas goes to ckpt
    (with key, the plan's fingerprint); a ckpt that exists is resumed from, and refused when its key differs.
    stop() is asked before every tile step: when it says yes the loop saves a partial checkpoint (the canvas, the half-fused
    accumulators and the next tile's number), raises Paused, and a later call carries on from that exact tile."""
    dev = noise.device
    ch = noise.shape[1]
    W = [torch.from_numpy(w).to(dev)[None, None] for w in lay.weights]
    acc = torch.zeros((1, ch, lay.Hc, lay.Wc), device=dev)
    ws = torch.zeros((1, 1, lay.Hc, lay.Wc), device=dev)
    L = lay.L
    for (ly, lx), w, lat in zip(lay.pos, W, latents):
        acc[:, :, ly:ly + L, lx:lx + L] += lat.float().to(dev) * w
        ws[:, :, ly:ly + L, lx:lx + L] += w
    sched = torch.linspace(strength, 0.0, steps + 1).tolist()
    canvas = (1 - sched[0]) * (acc / ws.clamp_min(1e-6)) + sched[0] * noise
    start = 0
    resume_tile = 0
    if ckpt is not None and Path(ckpt).exists():
        d = torch.load(ckpt)
        if d.get("key") != key:
            raise CheckpointMismatch(f"{ckpt} was made for plan {d.get('key')}, this plan is {key}; delete it to start over")
        canvas, start = d["canvas"].to(dev), d["step"]
        if "next_tile" in d:
            acc.copy_(d["acc"].to(dev))
            ws.copy_(d["ws"].to(dev))
            resume_tile = d["next_tile"]
        log(f"resuming after step {start}" + (f", at tile {resume_tile}" if resume_tile else ""))
    with torch.no_grad():
        for si in range(start, steps):
            a, b = sched[si], sched[si + 1]
            first = resume_tile if si == start else 0
            if not first:
                acc.zero_()
                ws.zero_()
            for i, ((ly, lx), w) in enumerate(zip(lay.pos, W)):
                if i < first:
                    continue
                if stop is not None and stop():
                    if ckpt is not None:
                        tmp = Path(str(ckpt) + ".tmp")
                        torch.save({"canvas": canvas.cpu(), "step": si, "next_tile": i, "acc": acc.cpu(), "ws": ws.cpu(), "key": key}, tmp)
                        os.replace(tmp, ckpt)
                    raise Paused(f"stopped before tile {i} of step {si + 1}")
                win = canvas[:, :, ly:ly + L, lx:lx + L].to(dtype)
                new = retry_oom(lambda: step_fn(i, win, a, b), tries, log=log).float()
                acc[:, :, ly:ly + L, lx:lx + L] += new * w
                ws[:, :, ly:ly + L, lx:lx + L] += w
                del new
                if after_tile is not None:
                    after_tile()
            canvas = acc / ws.clamp_min(1e-6)
            if ckpt is not None:
                tmp = Path(str(ckpt) + ".tmp")
                torch.save({"canvas": canvas.cpu(), "step": si + 1, "key": key}, tmp)
                os.replace(tmp, ckpt)
            log(f"step {si + 1} {time.strftime('%H:%M:%S')}")
    return canvas


def draw_job(plan: dict, s: Settings, jd: Path, texts: dict, key: str, net, ae, ctx_e, device, dtype, log=print, stop=None,
             decode_stop=None) -> dict:
    """Draw every tile of a plan in one canvas and write the tiles and log.json into the job folder jd.
    texts: prompt string -> its text tensor (float32). net, ae, ctx_e: the loaded transformer, the picture codec and the
    empty text context. Per tile, once at the start, its base crop's latent and condition tokens are made (the reference
    crop's latent once per crop) and kept in CPU memory until the tile is stepped; after every tile step the card's
    cache is emptied. The checkpoint (jd/canvas.pt) is saved after every step and resumed from."""
    ds = plan["settings"]
    Path(jd).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cuda = torch.device(device).type == "cuda"
    seen = {"encode": {}, "decode": {}}

    def lat_of(img, what):
        lat, how = F.encode_any(ae, np.ascontiguousarray(img))
        seen[what][how] = seen[what].get(how, 0) + 1   # a tiled fallback is a real difference; the log counts them
        return lat.to(dtype)
    CT = {}
    e = ctx_e.to(device=device, dtype=dtype)
    for p, ctx in texts.items():
        c = ctx.to(device=device, dtype=dtype)
        CT[p] = [(e, C.text_ids(e).to(device)), (c, C.text_ids(c).to(device))]
    Wp, Hp = plan["padded"]
    sc = ds.get("draw_scale", 1.0)
    W, H = plan.get("scaled", plan["frame"])
    T = ds["tile"]
    base = V.read01(Path(plan["inputs"]["base"]))[..., :3]
    if sc != 1.0:
        base = cv2.resize(base, (W, H), interpolation=cv2.INTER_AREA)
    base = np.pad(base, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="reflect")
    tl = plan["tiles"]
    ref_lat = {}
    for t in tl:
        r = t["ref"]
        if r is not None and (r["path"], r["x"], r["y"]) not in ref_lat:
            ref_lat[(r["path"], r["x"], r["y"])] = lat_of(RefCrop(**r).read(sc if ds.get("ref_follow_scale") else 1.0), "encode")
    lats, cnds, idss = [], [], []
    for t in tl:
        lat = lat_of(base[t["y"]:t["y"] + T, t["x"]:t["x"] + T], "encode")
        r = t["ref"]
        cnd, ids = cond_tokens_for(lat, ref_lat[(r["path"], r["x"], r["y"])] if r else None, dtype)
        lats.append(lat.cpu())
        cnds.append(cnd.cpu())
        idss.append(ids.cpu())
    lay = Layout.of([(t["x"], t["y"]) for t in tl], T, ds["overlap"])
    noise = make_noise(ds["seed"], lats[0].shape[1], lay, device, dtype)

    def step(i, win, a, b):
        return tile_step(net, win, cnds[i].to(device), idss[i].to(device), a, b, tl[i]["cfg"], CT[tl[i]["prompt"]])
    canvas = run_canvas(lats, lay, noise, step, steps=ds["steps"], strength=ds["strength"], dtype=dtype, key=key,
                        ckpt=Path(jd) / "canvas.pt", tries=s.oom_tries, after_tile=torch.cuda.empty_cache if cuda else None, log=log, stop=stop)
    if decode_stop is not None and decode_stop():     # the canvas is finished and saved: decoding it waits for the quiet window to end
        raise Paused("the canvas is finished; decoding the tiles waits")
    td = Path(jd) / ("tiles" if sc == 1.0 else "tiles_drawn")    # at another scale these are not frame-size tiles yet
    td.mkdir(parents=True, exist_ok=True)
    L = lay.L
    for t, (ly, lx) in zip(tl, lay.pos):
        o, how = F.decode_any(ae, canvas[:, :, ly:ly + L, lx:lx + L].to(dtype))
        seen["decode"][how] = seen["decode"].get(how, 0) + 1
        V.save16(td / f"t_{t['x']}_{t['y']}.png", o.astype(np.float32))
    rec = {"key": key, "tiles": len(tl), "seconds": round(time.time() - t0, 1), "vae": seen,
           "torch_peak_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2) if cuda else None}
    (Path(jd) / "log.json").write_text(json.dumps(rec), encoding="utf-8")
    return rec


def enlarge_tiles(plan: dict, jd: Path, sr_fn, log=print, stop=None) -> int:
    """After a draw at another scale: each drawn tile is enlarged to frame pixels the way stage_body assembles its half-size
    tiles: the 4x upscaler (sr_fn: float RGB in, float RGB out, 4x the size), then an area resize to tile / draw_scale
    pixels. Reads tiles_drawn\\t_<x>_<y>.png, writes tiles\\t_<frame x>_<frame y>.png. Returns how many it wrote."""
    sc = plan["settings"].get("draw_scale", 1.0)
    T = plan["settings"]["tile"]
    fs = int(round(T / sc))
    out = Path(jd) / "tiles"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for t in plan["tiles"]:
        fx, fy = frame_tile(t, sc)
        dst = out / f"t_{fx}_{fy}.png"
        if dst.exists():
            continue
        if stop is not None and stop():
            raise Paused("the quiet window is near; the tiles still to enlarge wait")
        up = sr_fn(V.read01(Path(jd) / "tiles_drawn" / f"t_{t['x']}_{t['y']}.png")[..., :3])
        V.save16(dst, cv2.resize(up, (fs, fs), interpolation=cv2.INTER_AREA).astype(np.float32))
        n += 1
        log(f"enlarged {dst.name}")
    return n


def final_tile_names(plan: dict) -> list[str]:
    """The file names tiles\\ holds when a draw is finished: frame pixel corners."""
    sc = plan["settings"].get("draw_scale", 1.0)
    return [f"t_{fx}_{fy}.png" for fx, fy in (frame_tile(t, sc) for t in plan["tiles"])]


def join_inputs(plan: dict, s: Settings) -> tuple[dict, Settings, tuple[int, int]]:
    """What join_tiles needs for a plan at any draw scale: a plan whose boxes are in frame pixels, settings with the
    frame-size tile, and the padded frame size to join in."""
    sc = plan["settings"].get("draw_scale", 1.0)
    cs = Settings(**{**s.__dict__, **plan["settings"]})
    if sc == 1.0:
        return plan, cs, tuple(plan["padded"])
    cs.tile = int(round(cs.tile / sc))
    fplan = {"tiles": [dict(zip(("x", "y"), frame_tile(t, sc))) for t in plan["tiles"]]}
    return fplan, cs, tuple(plan["join_padded"])


# -- the join and the paste --------------------------------------------------------------------------------

def join_tiles(plan: dict, base: np.ndarray, read_tile, s: Settings) -> tuple[np.ndarray, np.ndarray]:
    """The drawn tiles joined into one image the size of the padded frame, and the coverage map (0..1).
    Each tile is matched to the base's low frequencies in LAB (blur of the base-minus-tile difference at
    s.low_match_sigma x tile), then split into a low band (blur at s.join_low_sigma) and the detail left over.
    The low bands blend over the whole overlap with the ramp weights. The detail comes from one tile at a time: each
    pixel belongs to the tile with the highest ramp there (the first one on a tie), that ownership map is smoothed
    with s.join_detail_sigma, and the owners' detail is blended by it. The base shows through only where no tile
    ran (coverage = clip(summed weight / 0.5, 0, 1)). read_tile(x, y) gives the tile's image, float 0..1."""
    T = s.tile
    ov = int(T * s.overlap / 2)
    Hp, Wp = base.shape[:2]
    xy = [(t["x"], t["y"]) for t in plan["tiles"]]
    hull = hull_of(xy, T)
    wmap = lambda x, y: px_weight(x, y, hull, T, ov)  # noqa: E731
    best = np.zeros((Hp, Wp), np.float32)
    own = np.full((Hp, Wp), -1, np.int16)
    for i, (x, y) in enumerate(xy):
        w = wmap(x, y)
        b, o = best[y:y + T, x:x + T], own[y:y + T, x:x + T]
        m = w > b
        b[m] = w[m]
        o[m] = i
    acc = np.zeros((Hp, Wp, 3), np.float32)
    ws = np.zeros((Hp, Wp, 1), np.float32)
    accd = np.zeros((Hp, Wp, 3), np.float32)
    wd = np.zeros((Hp, Wp, 1), np.float32)
    for i, (x, y) in enumerate(xy):
        up = read_tile(x, y)
        lu, lt = F.lab(base[y:y + T, x:x + T]), F.lab(up)
        up = F.rgb_of(lt + cv2.GaussianBlur(lu - lt, (0, 0), s.low_match_sigma * T, borderType=cv2.BORDER_REFLECT))
        low = cv2.GaussianBlur(up, (0, 0), s.join_low_sigma, borderType=cv2.BORDER_REFLECT)
        det = up - low
        w = wmap(x, y)[..., None]
        acc[y:y + T, x:x + T] += low * w
        ws[y:y + T, x:x + T] += w
        ind = cv2.GaussianBlur((own[y:y + T, x:x + T] == i).astype(np.float32), (0, 0), s.join_detail_sigma,
                               borderType=cv2.BORDER_CONSTANT)[..., None]
        accd[y:y + T, x:x + T] += det * ind
        wd[y:y + T, x:x + T] += ind
    cov = np.clip(ws / 0.5, 0, 1)
    low_f = np.where(ws > 1e-6, acc / np.maximum(ws, 1e-6), base)
    det_f = np.where(wd > 1e-3, accd / np.maximum(wd, 1e-3), 0)
    new = np.clip(low_f + det_f, 0, 1)
    return base * (1 - cov) + new * cov, cov[..., 0], ws[..., 0]


def paste(under: np.ndarray, new: np.ndarray, mask: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """out = under * (1 - m) + new * m with m = mask x coverage. Returns (out float32, m). Nothing outside m changes."""
    m = (mask.astype(np.float32) * cov)[..., None]
    return np.clip(under * (1 - m) + new * m, 0, 1).astype(np.float32), m[..., 0]

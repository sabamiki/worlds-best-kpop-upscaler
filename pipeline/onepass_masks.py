"""Masks and tile rules for drawing the whole person in one canvas (stage 2 of docs/onepass.md). CPU only.

Two kinds of mask come out of a photo's body parse (data\\v7\\<name>\\body\\parse.npz, tools/body_parse.py):

    paste mask   one mask at frame size, the person minus the approved face area, minus accessories, jewelry, labels and
                 text. Nothing inside it separates skin from hair from clothes. `draw` is its hard core (what the plan
                 must cover) and `paste` its feathered edge (what the paste uses). person_paste() builds both the way
                 tools/xmas_mask.py built the skin mask, with every grow, island and erode amount a fraction of the
                 frame or of its long side (configs/onepass.yml, person_mask), so no pixel was picked for one photo.
    label masks  one boolean mask per thing at the parse's size: skin by body part, hand, hair, each clothing item and
                 accessory, each background zone, plus "scale". They come from tools/prompt_form.py's build_masks (the
                 same SAM 3 text prompts and the same per-pixel priority between body parts), so the labels a tile's
                 prompt is built from and the labels the plan counts are one set. holds_of() turns them into the
                 prompt form's Holds for one tile.

tile_spec_person() is the stage 2 inside for the tile decision: prompt from pipeline.prompt_form.tile_prompt, CFG by the
tile's main kind, reference crop by the main body part through the fallback chains in the config.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from pipeline import onepass as O
from pipeline import prompt_form as PF

C = O.C

ROOT = O.ROOT
F = O.F


def mask_dir(name: str, s: O.Settings) -> Path:
    return ROOT / s.work_dir / "masks" / name


def person_file(name: str, s: O.Settings) -> Path:
    """The paste mask bundle: person.npz, or person_hg<growth>.npz when the area is grown around the hair (a block test's variant)."""
    g = s.person_mask.get("hair_grow", 0.0)
    return mask_dir(name, s) / ("person.npz" if not g else f"person_hg{g:g}.npz")


# -- the paste mask ----------------------------------------------------------------------------------------

def odd(n: float) -> int:
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def person_paste(parse: dict, base: np.ndarray, s: O.Settings, ears: np.ndarray | None = None,
                 keep: np.ndarray | None = None, info: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(draw bool (H, W), paste float32 (H, W)) at the size of base (the DAT2 frame, float RGB 0..1).
    parse: the parse's masks at its own size (bool arrays: person, accessories, labels, text, face). ears: an optional
    bool mask (any size) of ears and earrings that stay as they are. keep: an optional bool mask at the parse's size of
    accessory pixels that are hardware on a garment (garment_hardware): they are not kept out, so they are drawn with the garment.
    Steps, as xmas_mask.py: every mask is refined to half the frame with the guided filter on the grey photo, the
    exclusions are grown, the person minus the exclusions is thresholded at 0.5 at frame size, opened, loses small islands,
    is eroded and feathered. Every amount comes from s.person_mask as a fraction of the frame's long side, or of its area."""
    p = s.person_mask
    H, W = base.shape[:2]
    h2, w2 = H // 2, W // 2
    long_side = max(H, W)
    gray = cv2.cvtColor(cv2.resize(base, (w2, h2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

    def refine(k):
        if k not in parse:
            return np.zeros((h2, w2), np.float32)
        q = cv2.resize(parse[k].astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
        return np.clip(F.guided(gray, q, max(2, round(p["guided_radius"] * long_side / 2)), p["guided_eps"]), 0, 1)

    grow = np.ones((odd(p["keep_out_grow"] * long_side / 2),) * 2, np.uint8)       # at half size
    out = np.zeros((h2, w2), np.float32)
    for k in ("accessories", "labels", "text"):
        if k == "accessories" and keep is not None:
            parse = dict(parse, accessories=parse["accessories"].astype(bool) & ~keep.astype(bool))
        x = refine(k)
        out = np.maximum(out, cv2.dilate(x, grow) if k == "accessories" else x)
    g = max(3, int(p["face_grow"] * long_side / 2))
    face = cv2.resize(parse["face"].astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
    face = cv2.dilate((face > 0.3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))).astype(np.float32)
    out = np.maximum(out, face)
    if ears is not None:
        ears = ear_keepout(ears, parse["face"], p)
        e = cv2.resize(ears.astype(np.float32), (w2, h2), interpolation=cv2.INTER_NEAREST)
        out = np.maximum(out, cv2.dilate(e, np.ones((odd(p["ear_grow"] * long_side / 2),) * 2, np.uint8)))
    if info is not None:
        info["keepout"] = out > 0.3          # at half the frame's size: what was cut on purpose (face, accessories, labels, text, ears)
    m = cv2.resize(np.clip(refine("person") * (1 - out), 0, 1), (W, H), interpolation=cv2.INTER_LINEAR)
    core = (m > 0.5).astype(np.uint8)
    k = odd(p["open"] * long_side)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= p["island_area"] * H * W
    core = keep[lab].astype(np.uint8)
    e = odd(p["erode"] * long_side)
    core = cv2.erode(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e)))
    paste = np.clip(cv2.GaussianBlur(core.astype(np.float32), (0, 0), max(0.5, p["feather"] * long_side)), 0, 1)
    if p.get("hair_grow", 0.0) > 0 and "hair" in parse:
        core, paste = grow_around_hair(core, paste, refine("hair") > 0.3, out > 0.3, p["hair_grow"] * long_side)
    return core.astype(bool), paste.astype(np.float32)


def grow_around_hair(core: np.ndarray, paste: np.ndarray, hair_h: np.ndarray, keepout_h: np.ndarray, g: float) -> tuple[np.ndarray, np.ndarray]:
    """The draw and paste area grown out of the hair label into the background by g frame pixels, so flyaways and the sea inside a
    loop are drawn in the same canvas as the strands, under the same "hair in front of the sea" prompt, and the paste's edge falls in
    open sky or sea and never along a strand. hair_h and keepout_h are at half the frame's size (bool). The grown region is the
    hair label dilated by g (a hard core for the plan's coverage) minus the deliberate keep-outs (face, accessories, ears); its paste
    weight is that region blurred by sigma g / 2, so it is about 1 beside the hair and fades to nothing about g past the region's
    edge. No colour or matte is used: only the label, grown."""
    H, W = core.shape
    r = max(1, int(round(g / 2)))
    grown = cv2.dilate(hair_h.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    region = cv2.resize(grown, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    ko = cv2.resize(keepout_h.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    halo = region & ~ko
    weight = cv2.GaussianBlur(halo.astype(np.float32), (0, 0), max(1.0, g / 2)) * (1 - cv2.GaussianBlur(ko.astype(np.float32), (0, 0), 1.0))
    return core | halo, np.maximum(paste, np.clip(weight, 0, 1))


def ear_keepout(ears: np.ndarray, face: np.ndarray, p: dict) -> np.ndarray:
    """Ears and earrings that stay as they are. SAM 3's text prompt "ear" is not always an ear: on photo 6 it also returned her whole
    upper arm, and the paste mask lost the arm (the 2026-12-04 grid test). A piece of that mask counts as an ear only when it is
    small next to the face (area at most p["ear_max_area"] of the face's area) and close to it (within p["ear_reach"] of the
    face's height of the face mask). Both masks are at the parse's size."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ears.astype(np.uint8), connectivity=8)
    face = face.astype(bool)
    if n <= 1 or not face.any():
        return np.zeros_like(ears, bool)
    ys = np.nonzero(face.any(1))[0]
    reach = int(round(p["ear_reach"] * (ys.max() + 1 - ys.min())))
    near = cv2.dilate(face.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))).astype(bool)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        comp = lab == i
        keep[i] = st[i, cv2.CC_STAT_AREA] <= p["ear_max_area"] * face.sum() and bool((comp & near).any())
    return keep[lab]


def garment_hardware(accessories: np.ndarray, garments: dict, p: dict) -> tuple[np.ndarray, dict, list]:
    """Which accessory pieces are hardware on a garment (studs, zips, buttons, eyelets) and so belong to it.
    A piece is one connected blob of the parse's accessories mask. The ring just outside it, p["hardware_ring"] of the
    long side wide and without other accessory pixels, is looked at: when more than p["hardware_on_garment"] of the ring
    lies inside one garment's mask, the piece is part of that garment and is drawn with it. Everything else (earrings, a
    mic, a necklace, anything over skin or in the air) stays excluded.
    accessories: bool mask at the parse's size. garments: name -> bool mask at the same size.
    Returns (keep mask, {garment name: its hardware mask}, report rows (piece centre, area, best garment, ring share, kept))."""
    acc = accessories.astype(bool)
    H, W = acc.shape
    ring_w = max(2, int(round(p["hardware_ring"] * max(H, W))))
    n, lab, st, cen = cv2.connectedComponentsWithStats(acc.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(acc)
    per = {k: np.zeros_like(acc) for k in garments}
    rows = []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_w + 1, 2 * ring_w + 1))
    for i in range(1, n):
        x, y, w, h, area = st[i]
        x0, y0, x1, y1 = max(0, x - ring_w - 1), max(0, y - ring_w - 1), min(W, x + w + ring_w + 1), min(H, y + h + ring_w + 1)
        piece = lab[y0:y1, x0:x1] == i
        ring = cv2.dilate(piece.astype(np.uint8), k).astype(bool) & ~piece & ~acc[y0:y1, x0:x1]
        tot = int(ring.sum())
        best, share = None, 0.0
        if tot:
            for name, g in garments.items():
                sh = float((ring & g[y0:y1, x0:x1]).sum()) / tot
                if sh > share:
                    best, share = name, sh
        ok = best is not None and share > p["hardware_on_garment"]
        if ok:
            keep[y0:y1, x0:x1] |= piece
            per[best][y0:y1, x0:x1] |= piece
        rows.append({"centre": [round(float(cen[i][0]), 1), round(float(cen[i][1]), 1)], "area": int(area), "garment": best,
                     "ring_share": round(share, 3), "kept": bool(ok)})
    return keep, {k_: v for k_, v in per.items() if v.any()}, rows


# -- the label masks ---------------------------------------------------------------------------------------

def load_seen(name: str, s: O.Settings):
    """tools/prompt_form.Seen for the photo with its SAM 3 cache moved into our own folder: a mask the prompt form
    already found is read from its cache (read only), a new one is saved under data/onepass/masks, and nothing is
    written into data/prompt_form while a tagger may be running there."""
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import prompt_form as T
    d = mask_dir(name, s)
    d.mkdir(parents=True, exist_ok=True)

    class MySeen(T.Seen):
        def mask_for(self, prompt: str) -> np.ndarray:
            if prompt not in self.masks:
                if self.sam is None:
                    from body_parse import Sam3
                    self.sam = Sam3()
                m, _ = self.sam(self.rgb8, prompt)
                self.masks[prompt] = m
                np.savez_compressed(self.cache, **{f"m:{k}": v for k, v in self.masks.items()})
            return self.masks[prompt]
    from unittest import mock
    from pipeline import photo_source
    src = photo_source.resolve(name)
    # tools/prompt_form.py finds a photo only under data\v7 and refs-run: for any other layout its three readers are pointed at
    # photo_source for the length of the construction (docs/onepass.md says what that file has to change so this goes away)
    with mock.patch.object(T, "read_photo", lambda n: src.input_rgb()), mock.patch.object(T, "read_parse", lambda n: src.parse()),             mock.patch.object(T, "frame_scale", lambda n, pw: src.frame[0] / pw):
        seen = MySeen(name)
    seen.src = src
    seen.cache = d / "sam.npz"
    if seen.cache.exists():
        with np.load(seen.cache) as z:
            seen.masks.update({k[2:]: z[k].astype(bool) for k in z.files if k.startswith("m:")})
    return seen, T


def form_of(name: str) -> PF.PhotoForm | None:
    f = PF.form_path(name)
    return PF.PhotoForm.load(f) if f.exists() else None


def build_person(name: str, s: O.Settings, redo: bool = False) -> dict:
    """Everything stage 2 needs for one photo, cached in data/onepass/masks/<name>/: person.npz (draw, paste: the
    bundle tools/onepass.py plan and assemble read) and labels.npz (the label masks). Runs SAM 3 on the CPU for the body
    parts, ears and the form's items (about 10 s a prompt); the form, when the tagger has made one, names the items
    and says which body parts show bare skin, and a photo without one gets the parts and no items."""
    d = mask_dir(name, s)
    pf = person_file(name, s)
    if pf.exists() and (d / "labels.npz").exists() and not redo:
        with np.load(d / "labels.npz") as z:
            labels = {k: z[k] for k in z.files}
        with np.load(pf) as z:
            return {"draw": z["draw"], "paste": z["paste"].astype(np.float32), "labels": labels, "form": form_of(name),
                    "keepout": z["keepout"] if "keepout" in z.files else None}
    seen, T = load_seen(name, s)
    form = form_of(name) or PF.PhotoForm(photo=name)
    from unittest import mock
    with mock.patch.object(T, "frame_scale", lambda n, pw: seen.src.frame[0] / pw):
        labels = T.build_masks(name, form, seen)
    parse = seen.parse
    if form_of(name) is None and "item:clothing" not in labels:
        # a photo not tagged yet: its clothing is one item, "clothing" (the parse's mask), so a tile of clothes has a main kind
        # for the dry plan. tile_prompt needs the form's own items, so no prompt is written until the tagger has run.
        m = parse["clothing"] & ~parse["hair"] & ~parse["face"]
        if m.any():
            labels["item:clothing"] = m
    base, stand_in = seen.src.base_or_standin()      # a stand-in (the input enlarged) only plans a dry run; see PhotoSource.missing
    ears = seen.mask_for("ear") | seen.mask_for("earring")
    garments = {k: v for k, v in labels.items() if k.startswith("item:") and PF.kind_of(k[5:]) not in PF.ACCESSORY_KINDS}
    garments = garments or {"item:clothing": parse["clothing"]}      # a photo without a form: the parse's one clothing mask
    keep, per, rows = garment_hardware(parse["accessories"], garments, s.person_mask)
    for k_, m_ in per.items():
        labels["kept:" + k_.split(":", 1)[1]] = m_
    json.dump(rows, open(d / "hardware.json", "w"), indent=1)
    info: dict = {}
    draw, paste = person_paste(parse, base, s, ears, keep, info)
    np.savez_compressed(d / "labels.npz", **labels)
    np.savez_compressed(pf, draw=draw, paste=paste.astype(np.float16), keepout=info["keepout"])
    return {"draw": draw, "paste": paste, "labels": labels, "form": form_of(name), "keepout": info["keepout"]}


# -- holds -------------------------------------------------------------------------------------------------

def drawn_quarter(draw: np.ndarray, labels: dict) -> np.ndarray:
    """The paste mask's core (frame size, any padding) at the label masks' size: what holds_from_masks calls `draw`."""
    hq, wq = next(v for k, v in labels.items() if k != "scale").shape[:2]
    return cv2.resize(draw.astype(np.float32), (wq, hq), interpolation=cv2.INTER_AREA) > 0.5


def holds_of(labels: dict, x: int, y: int, size: int, drawn_q: np.ndarray | None = None) -> PF.Holds:
    """The prompt form's Holds for the tile at frame pixels (x, y, size x size). With drawn_q (the paste mask's core at the
    label masks' size) the skin, hand, hair and item shares are shares of the tile's DRAWN pixels, so a tile that exists
    for a sliver of hair over the sea is "hair, 1.0"."""
    return PF.holds_from_masks(labels, x, y, size, draw=drawn_q)


def holds_from_dict(d: dict) -> PF.Holds:
    return PF.Holds(skin=d["skin"], hand=d["hand"], hair=d["hair"], items=d["items"], background=d["background"], behind=d["behind"],
                    hardware=d.get("hardware"))


def holds_dict(h: PF.Holds) -> dict:
    return {"skin": dict(h.skin), "hand": h.hand, "hair": h.hair, "items": dict(h.items), "background": h.background, "behind": h.behind,
            "hardware": dict(h.hardware) if h.hardware is not None else None}


def class_counts(labels: dict, x: int, y: int, size: int) -> dict:
    """Pixels per label inside the tile, in frame pixels (mask pixels x scale squared), for the plan's report."""
    sc = float(labels["scale"])
    x0, y0 = int(round(x / sc)), int(round(y / sc))
    x1, y1 = int(round((x + size) / sc)), int(round((y + size) / sc))
    return {k: int(np.count_nonzero(v[y0:y1, x0:x1]) * sc * sc) for k, v in labels.items()
            if k != "scale" and np.count_nonzero(v[y0:y1, x0:x1])}


# -- the stage 2 tile decision -------------------------------------------------------------------------------

@dataclass
class PersonForm:
    """What SpecContext.form carries in stage 2: the prompt form (None when the photo has not been tagged) and the label masks."""
    form: PF.PhotoForm | None
    labels: dict
    drawn_q: np.ndarray | None = None      # the paste mask's core at the label masks' size


def main_of(h: PF.Holds) -> tuple[str, str]:
    """(kind, detail) of a tile, by the same contest prompt_form.tile_prompt runs for what the prompt leads with, so the
    strength and the reference always belong to the thing the prompt describes: the hair, each clothing item or accessory
    by itself, and the two largest body parts together, each counted only from the form's minimum share. Hair leads only
    when it is larger than the rest, and an item wins a tie with skin. For skin the detail is the largest body part.
    (Until 2026-12-05 the items were added up and so was all the skin: a tile of 0.44 bikini bottoms, 0.08 shorts and
    0.46 skin got the garment's strength and no skin reference under a skin prompt.)
    A tile where nothing reaches the minimum share is a "background" tile (the person is only a sliver of it); its prompt
    is the form's background phrase."""
    skin = {p: v for p, v in h.skin.items() if p != "face" and v >= PF.MIN_SHARE}
    hand = h.hand + skin.pop("hand", 0.0)
    if hand >= PF.MIN_SHARE:
        skin["hand"] = hand
    top = sorted(skin.items(), key=lambda kv: (-kv[1], kv[0]))[:2]
    subs = [(v, "item", k) for k, v in h.items.items() if v >= PF.MIN_SHARE]
    if top:
        subs.append((sum(v for _, v in top), "skin", top[0][0]))
    subs.sort(key=lambda t: (-t[0], t[1] != "item", t[2]))
    hair = h.hair if h.hair >= PF.MIN_SHARE else 0.0
    if not subs and not hair:
        if h.background >= PF.MIN_SHARE:
            return "background", ""  # a few strands or a sliver of the person at the edge of a tile that is mostly what lies behind
        raise O.NoRule(f"the tile holds nothing above the minimum share ({holds_dict(h)})")
    if hair and (not subs or hair > subs[0][0]):
        return "hair", ""
    return subs[0][1], subs[0][2]


def reference_for(kind: str, detail: str, ctx: O.SpecContext) -> O.RefCrop | None:
    """The reference crop by the tile's main body part (skin), hair or item, through the fallback chains in the config
    (part_refs): the first area the girl has a crop for, in the order the config lists. A chain that ends in "none" ends
    with no reference on purpose; a chain without it that finds nothing is an error, never a silent no reference."""
    key = detail if kind == "skin" else kind
    chain = ctx.settings.part_refs.get(f"item:{detail}") if kind == "item" else None   # the slot for one item's own reference crop
    chain = chain or ctx.settings.part_refs.get(key, ctx.settings.part_refs.get("skin"))
    if chain is None:
        raise O.NoRule(f"part_refs has no chain for {key!r} and no 'skin' chain")
    for area in chain:
        if area == "none":
            return None
        if ctx.refs is not None and ctx.refs.has(ctx.girl, area):
            return ctx.refs.get(ctx.girl, area)
    raise O.NoRule(f"{ctx.girl!r} has no reference crop for {key!r}; tried {chain}")


def tile_spec_person(tile: O.Tile, ctx: O.SpecContext) -> O.TileSpec:
    """Stage 2's tile decision. ctx.form is a PersonForm. The holds come from the label masks, the prompt from
    prompt_form.tile_prompt (empty when the photo has no form yet; draw refuses an empty prompt), the CFG from the
    config by the tile's main kind (skin, hair, item, then default), the reference from reference_for."""
    pf = ctx.form
    sc = ctx.settings.draw_scale          # the tile's box is in draw-scale pixels; the labels are in frame pixels
    fx, fy, fsz = round(tile.x / sc), round(tile.y / sc), round(tile.size / sc)
    h = holds_of(pf.labels, fx, fy, fsz, pf.drawn_q)
    kind, detail = main_of(h)
    prompt = PF.tile_prompt(h, pf.form) if pf.form is not None else ""
    cfg = ctx.settings.cfg.get(kind, ctx.settings.cfg.get("default"))
    return O.TileSpec(f"{kind} {detail}".strip(), prompt, float(cfg), reference_for(kind, detail, ctx), holds_dict(h))


def named_share(labels: dict, drawn_q: np.ndarray, holds: PF.Holds, x: int, y: int, size: int) -> float:
    """How much of the tile's DRAWN pixels (inside the paste mask) its named main kind covers: the kind's labels
    (all bare skin and the hand, the hair, the item, or the background) inside the drawn region, over the drawn pixels.
    A low number means the prompt names something the drawn pixels mostly are not."""
    kind, detail = main_of(holds)
    keys = {"skin": [k for k in labels if k.startswith("part:") and k != "part:face"] + ["hand"], "hair": ["hair"],
            "item": [f"item:{detail}"], "background": ["background"]}[kind]
    sc = float(labels["scale"])
    x0, y0, x1, y1 = int(round(x / sc)), int(round(y / sc)), int(round((x + size) / sc)), int(round((y + size) / sc))
    d = drawn_q[y0:y1, x0:x1]
    if not d.any():
        return 0.0
    named = np.zeros_like(d)
    for k in keys:
        if k in labels:
            named |= labels[k][y0:y1, x0:x1]
    return round(float((named & d).sum()) / float(d.sum()), 3)


def plan_person(name: str, ctx_girl: str | None, refs, s: O.Settings, frame: tuple[int, int], masks: dict, extra: dict | None = None) -> dict:
    """The whole-person plan: tiles over the paste mask's core, each with its holds, prompt, CFG and reference."""
    W, H = frame
    Wp, Hp = O.padded_size(W, H)
    draw = np.pad(masks["draw"], ((0, Hp - H), (0, Wp - W)))
    drawn_q = drawn_quarter(draw, masks["labels"])
    ctx = O.SpecContext(ctx_girl, refs, s, PersonForm(masks["form"], masks["labels"], drawn_q))
    plan = O.make_plan(draw, {}, frame, ctx, extra, spec_fn=tile_spec_person,
                       count_fn=lambda x, y, size: class_counts(masks["labels"], x, y, size))
    for t in plan["tiles"]:
        sc = s.draw_scale
        t["named_share"] = named_share(masks["labels"], drawn_q, holds_from_dict(t["holds"]), *O.frame_tile(t, sc),
                                       round(plan["settings"]["tile"] / sc))
    plan["photo"] = name
    plan["card_minutes"] = round(len(plan["tiles"]) * s.seconds_per_tile / 60, 1)
    plan["form"] = bool(masks["form"])
    return plan


# -- comparing finished frames of one photo, patches chosen by class --------------------------------------------

def window_scores(mask: np.ndarray, w: int) -> np.ndarray:
    """Share of mask inside every w x w window (top-left on every mask pixel): shape (H - w + 1, W - w + 1)."""
    I = cv2.integral(mask.astype(np.uint8)).astype(np.float32)
    return (I[w:, w:] - I[:-w, w:] - I[w:, :-w] + I[:-w, :-w]) / float(w * w)


def pick_patches(labels: dict, draw: np.ndarray, size: int = 256, hardware_per_garment: int = 2, min_cover: float = 0.25) -> list[dict]:
    """Patches to compare, chosen by class from the label masks and never by hand: the two largest bare-skin body parts,
    hair over each clothing item and over the background, each clothing item, the largest pieces of each garment's hardware,
    and a hand. Each is a size x size window (frame pixels) that holds the most of its class inside the drawn region; no two
    overlap. A class with no window holding min_cover of it is left out. Returns [{name, x, y, size, cover}] in frame pixels."""
    sc = float(labels["scale"])
    hq, wq = next(v for k, v in labels.items() if k != "scale").shape[:2]
    drawn = cv2.resize(draw.astype(np.float32), (wq, hq), interpolation=cv2.INTER_AREA) > 0.5
    w = max(4, int(round(size / sc)))
    hair = labels.get("hair", np.zeros((hq, wq), bool))
    items = {k[5:]: v for k, v in labels.items() if k.startswith("item:") and PF.kind_of(k[5:]) not in PF.ACCESSORY_KINDS}
    cloth = np.zeros((hq, wq), bool)
    for v in items.values():
        cloth |= v
    parts = {k[5:]: v & drawn & ~hair & ~cloth for k, v in labels.items() if k.startswith("part:") and k != "part:face"}
    parts = dict(sorted(parts.items(), key=lambda kv: -int(kv[1].sum())))
    both_floor = 0.1     # a patch that shows two things (hair over a garment) needs this share of the window for each
    taken: list[tuple[int, int]] = []

    def free(S):
        S = S.copy()
        for ty, tx in taken:
            S[max(0, ty - w + 1):ty + w, max(0, tx - w + 1):tx + w] = -1
        return S

    out: list[dict] = []

    def take(name: str, S: np.ndarray, floor: float = min_cover):
        S = free(S)
        if not S.size or S.max() < floor:
            return
        ty, tx = np.unravel_index(int(np.argmax(S)), S.shape)
        taken.append((int(ty), int(tx)))
        out.append({"name": name, "x": int(round(tx * sc)), "y": int(round(ty * sc)), "size": size, "cover": round(float(S.max()), 3)})

    for part, m in list(parts.items())[:2]:
        take(f"skin: {part}", window_scores(m, w))
    Sh = window_scores(hair & drawn, w)
    for name, m in items.items():
        take(f"hair over {name}", np.minimum(Sh, window_scores(m & drawn, w)), both_floor)
    take("hair over the background", np.minimum(Sh, window_scores(labels["background"], w)) if "background" in labels else Sh * 0, both_floor)
    for name, m in items.items():
        take(f"clothing: {name}", window_scores(m & drawn & ~hair, w))
    hw_keys = [k for k in labels if k.startswith("hw:")] or [k for k in labels if k.startswith("kept:")]   # the form's hardware pieces, else the paste mask's
    for k in hw_keys:
        m = labels[k]
        n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        order = sorted(range(1, n), key=lambda i: -int(st[i, cv2.CC_STAT_AREA]))
        got = 0
        for i in order:
            if got >= hardware_per_garment:
                break
            ty = int(np.clip(round(cen[i][1] - w / 2), 0, hq - w))
            tx = int(np.clip(round(cen[i][0] - w / 2), 0, wq - w))
            if any(abs(ty - a) < w and abs(tx - b) < w for a, b in taken):
                continue
            taken.append((ty, tx))
            out.append({"name": f"hardware on {k.split(':', 1)[1]}", "x": int(round(tx * sc)), "y": int(round(ty * sc)), "size": size, "cover": 0.0})
            got += 1
    if "hand" in labels:
        take("hand", window_scores(labels["hand"] & drawn, w))
    return out


def comparison_sheet(frames: dict, patches: list[dict], out_dir: Path, title: str = "") -> Path:
    """frames: name -> 16-bit or 8-bit BGR image (cv2's layout), all the same size. For every patch, each frame's
    100% crop with its centre half at 200% beside it. Writes sheet.jpg, patches.json and the 100% crops as png into out_dir."""
    out_dir = Path(out_dir)
    (out_dir / "patches").mkdir(parents=True, exist_ok=True)
    to8 = lambda a: (a // 257).astype(np.uint8) if a.dtype == np.uint16 else a  # noqa: E731
    names = list(frames)
    size = patches[0]["size"] if patches else 256
    pad, lab_w, head = 8, 230, 34
    cell = size * 2 + pad
    sheet = np.full((head + len(patches) * (size + pad), lab_w + len(names) * (cell + pad), 3), 24, np.uint8)
    for j, n in enumerate(names):
        cv2.putText(sheet, n, (lab_w + j * (cell + pad) + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    for i, p in enumerate(patches):
        y0 = head + i * (size + pad)
        for k, line in enumerate((f"{i + 1}. {p['name']}", f"at {p['x']},{p['y']}")):
            cv2.putText(sheet, line, (6, y0 + 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for j, n in enumerate(names):
            img = frames[n]
            crop = to8(img[p["y"]:p["y"] + size, p["x"]:p["x"] + size])
            cv2.imwrite(str(out_dir / "patches" / f"{i + 1:02d}_{n}.png"), crop)
            c = size // 4
            mid = cv2.resize(crop[c:size - c, c:size - c], (size, size), interpolation=cv2.INTER_LINEAR)
            x0 = lab_w + j * (cell + pad)
            sheet[y0:y0 + size, x0:x0 + size] = crop
            sheet[y0:y0 + size, x0 + size + pad:x0 + 2 * size + pad] = mid
    (out_dir / "patches.json").write_text(json.dumps({"title": title, "frames": names, "patches": patches}, indent=1), encoding="utf-8")
    cv2.imwrite(str(out_dir / "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out_dir / "sheet.jpg"


# -- a reference crop of the garment itself (for a second draw of the item's tiles) ------------------------------

def fine_detail(image: np.ndarray) -> np.ndarray:
    """Fine detail per pixel, squared: (blur 1 px minus blur 3 px of the luma) squared. The same 1 to 3 px band the
    review sheets measure, so "highest fine detail" means the same thing here."""
    g = cv2.cvtColor(np.clip(image, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY)
    band = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 3.0)
    return band * band


def pick_item_reference(image: np.ndarray, item: np.ndarray, drawn: np.ndarray, hardware: np.ndarray | None, scale: float,
                        size: int = 384, grid: int = 16, hardware_tol: float = 0.8, min_size: int = 192) -> dict | None:
    """The window to use as one clothing item's own reference picture, picked from a first draw with no hand-picked box.
    A size x size window on the grid (frame pixels) that lies FULLY inside the item's drawn mask, holds the most of the
    item's hardware layer when it has one, and, among the windows holding at least hardware_tol of that most, has the
    highest fine detail. With no hardware layer (or none inside any window) the highest fine detail decides.
    image: the first draw, float RGB 0..1, frame size. item, drawn, hardware: bool masks at the label masks' size (scale =
    frame pixels per mask pixel); hardware may be None. Returns {x, y, size, hardware_px, detail, windows} in frame
    pixels. A thin item (a swimsuit's strap and waistband) may have no window of that size fully inside: the size then
    steps down by 64 px (384, 320, 256, 192), never under min_size, and the window's own size says which one fit. None when not even min_size
    fits (the caller then keeps "no reference")."""
    for sz in range(size, min_size - 1, -64):
        w = _item_window(image, item, drawn, hardware, scale, sz, grid, hardware_tol)
        if w is not None:
            return w
    return None


def _item_window(image, item, drawn, hardware, scale, size, grid, hardware_tol):
    H, W = image.shape[:2]
    gh, gw = H // grid, W // grid
    n = size // grid
    if gh < n or gw < n:
        return None
    area = lambda m: cv2.resize(m.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)  # noqa: E731
    inside = area(item & drawn) >= 1 - 1e-6                    # grid cells wholly inside the item's drawn mask
    win = lambda a: (lambda I: I[n:, n:] - I[:-n, n:] - I[n:, :-n] + I[:-n, :-n])(cv2.integral(a.astype(np.float64)))  # noqa: E731
    ok = win(inside) == n * n
    if not ok.any():
        return None
    hw = win(area(hardware & item & drawn) * grid * grid) if hardware is not None else np.zeros(ok.shape)
    det = cv2.resize(fine_detail(image), (gw, gh), interpolation=cv2.INTER_AREA)
    detail = win(det) / (n * n)
    best_hw = float(hw[ok].max())
    pool = ok & (hw >= hardware_tol * best_hw) if best_hw > 0 else ok
    score = np.where(pool, detail, -1.0)
    ty, tx = np.unravel_index(int(np.argmax(score)), score.shape)
    return {"x": int(tx * grid), "y": int(ty * grid), "size": size, "hardware_px": int(round(float(hw[ty, tx]))),
            "detail": float(detail[ty, tx]), "windows": int(ok.sum())}


def item_reference_crop(item_key: str, first_draw_path: str, window: dict) -> O.RefCrop:
    """The window as a reference crop of the first draw's file, named like the config's item slot ("item:<key>")."""
    return O.RefCrop(f"item:{item_key}", str(first_draw_path), window["x"], window["y"], window["size"], window["size"])


# -- how big she is in the frame, and the draw scale that follows from it ------------------------------------------

def person_size(name: str) -> dict:
    """Numbers every photo has that say how big the person is in the frame, in frame pixels (the base frame's size):
    person_height_px and person_height_frac (the parse's person mask, top to bottom), face_height_px (the parse's face
    mask) and iod_px (the eye distance from the input's landmarks, scaled to the frame). The photo is found by
    pipeline.photo_source, so a request job (rq-<short>) works the same as a v7 photo."""
    from pipeline import photo_source
    src = photo_source.resolve(name)
    W, H = src.frame
    parse = src.parse()
    person, face = parse["person"], parse["face"]
    k = H / person.shape[0]

    def height(m):
        ys = np.nonzero(m.any(1))[0]
        return float((ys.max() + 1 - ys.min()) * k) if len(ys) else 0.0
    out = {"frame": [W, H], "person_height_px": round(height(person)), "face_height_px": round(height(face))}
    out["person_height_frac"] = round(out["person_height_px"] / H, 3)
    iod = src.eye_distance()
    out["iod_px"] = None if iod is None else round(iod, 1)
    return out


def scale_from_rule(measures: dict, rule: dict) -> float | None:
    """The draw scale the config's rule gives for these measures, or None when the rule has no rows yet.
    rule = {metric: one of person_size's keys, table: [[at least, scale], ...]}: the scale of the last row whose
    "at least" the measured number reaches (a bigger person gets a bigger scale), and the first row's scale below it."""
    table = sorted(rule.get("table") or [])
    if not table:
        return None
    v = measures.get(rule["metric"])
    if v is None:
        raise ValueError(f"the rule reads {rule['metric']!r} and this photo has no such number ({measures})")
    got = table[0][1]
    for at_least, sc in table:
        if v >= at_least:
            got = sc
    return float(got)


# -- the garment reference, as a two-pass flow ----------------------------------------------------------------------
# Pass 1: each clothing item is drawn alone, in a job of its own (its tiles in their own canvas, the item's prompt on every
#         tile, no hair or skin kinds). The item jobs are ordinary jobs (`<job>--item-<slug>`): plan, draw and assemble as
#         usual, so a rerun skips what is on disk.
# Pick:   pick_item_reference takes a window from each item's finished draw (item_references).
# Pass 2: the whole-person plan gives every tile that holds the item that crop as its reference (apply_item_references).

def item_slug(key: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")


def item_job_name(job: str, key: str) -> str:
    return f"{job}--item-{item_slug(key)}"


def garment_keys(masks: dict) -> list[str]:
    """The clothing items (not accessories) of a photo that have a label mask, in the form's order."""
    form = masks.get("form")
    if form is None:
        return []
    return [i.key for i in form.clothing if f"item:{i.key}" in masks["labels"]]


def item_draw_mask(masks: dict, key: str, s: O.Settings) -> np.ndarray:
    """The pixels of one item that its own draw covers, at frame size: the item's label inside the whole-person draw mask,
    small islands dropped (the same share of the frame's area as the paste mask uses)."""
    draw = masks["draw"]
    H, W = draw.shape
    m = cv2.resize(masks["labels"][f"item:{key}"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool) & draw
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= s.person_mask["island_area"] * H * W
    return keep[lab]


def tile_spec_item(key: str):
    """The tile decision of an item's own draw: the item's prompt on every tile (the form's description of that item alone, no
    hair, no skin, no background), the item CFG, no reference."""
    def spec(tile: O.Tile, ctx: O.SpecContext) -> O.TileSpec:
        pf = ctx.form
        holds = PF.Holds(items={key: 1.0})
        prompt = PF.tile_prompt(holds, pf.form) if pf.form is not None else ""
        cfg = ctx.settings.cfg.get("item", ctx.settings.cfg.get("default"))
        return O.TileSpec(f"item {key}", prompt, float(cfg), None, holds_dict(holds))
    return spec


def plan_items(job: str, photo: str, girl: str | None, s: O.Settings, frame: tuple[int, int], masks: dict, inputs: dict) -> dict:
    """Pass 1 plans, one per clothing item: {key: {"job", "plan", "draw", "paste"}} where draw and paste are the item's own
    frame-size masks (written by write_item_jobs). inputs: the main plan's inputs (base, refs); each item job pastes onto the
    base itself, so its result is the item drawn over the plain upscale."""
    W, H = frame
    Wp, Hp = O.padded_size(W, H)
    out = {}
    for key in garment_keys(masks):
        draw = item_draw_mask(masks, key, s)
        if not draw.any():
            continue
        paste = cv2.GaussianBlur(draw.astype(np.float32), (0, 0), max(0.5, s.person_mask["feather"] * max(H, W)))
        ctx = O.SpecContext(girl, None, s, PersonForm(masks["form"], masks["labels"], drawn_quarter(masks["draw"], masks["labels"])))
        name = item_job_name(job, key)
        plan = O.make_plan(np.pad(draw, ((0, Hp - H), (0, Wp - W))), {}, frame, ctx,
                           {"inputs": {**inputs, "masks": str(mask_dir(photo, s) / "items" / f"{item_slug(key)}.npz"), "under": inputs["base"]},
                            "photo": photo, "item": key, "parent": job},
                           spec_fn=tile_spec_item(key))
        plan["card_minutes"] = round(len(plan["tiles"]) * s.seconds_per_tile / 60, 1)
        out[key] = {"job": name, "plan": plan, "draw": draw, "paste": paste}
    return out


def write_item_jobs(items: dict, photo: str, s: O.Settings) -> None:
    """Write each item job's plan and its mask bundle (draw, paste) where the plan says they are."""
    for key, it in items.items():
        d = ROOT / s.work_dir / it["job"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "plan.json").write_text(json.dumps(it["plan"], indent=1), encoding="utf-8")
        m = mask_dir(photo, s) / "items"
        m.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(m / f"{item_slug(key)}.npz", draw=it["draw"], paste=it["paste"].astype(np.float16))


def item_references(job: str, masks: dict, s: O.Settings, size: int = 384) -> dict:
    """Pick pass: for each item whose own draw is finished (its job's result.png exists), the window that makes the reference
    (pick_item_reference on that result). Returns {key: {"crop": RefCrop dict or None, "window": ..., "job": ..., "status"}}."""
    labels, sc = masks["labels"], float(masks["labels"]["scale"])
    drawn_q = drawn_quarter(masks["draw"], labels)
    out = {}
    for key in garment_keys(masks):
        jd = ROOT / s.work_dir / item_job_name(job, key)
        res = jd / "result.png"
        if not (jd / "plan.json").exists():
            continue
        if not res.exists():
            out[key] = {"job": jd.name, "status": "not drawn yet", "crop": None}
            continue
        img = O.V.read01(res)[..., :3]
        win = pick_item_reference(img, labels[f"item:{key}"], drawn_q, labels.get(f"hw:{key}"), sc, size=size)
        out[key] = {"job": jd.name, "status": "referenced" if win else "no window fits", "window": win,
                    "crop": asdict(item_reference_crop(key, str(res), win)) if win else None}
    return out


def apply_item_references(plan: dict, refs: dict, min_share: float = PF.MIN_SHARE) -> dict:
    """Pass 2: every tile whose holds name an item with a reference crop takes that crop as its reference (the item with the
    largest share when several are there). Returns a new plan; the old reference stays in `ref_before` on a changed tile."""
    new = json.loads(json.dumps(plan))
    n = 0
    for t in new["tiles"]:
        h = t.get("holds") or {}
        have = {k: v for k, v in (h.get("items") or {}).items() if v >= min_share and refs.get(k, {}).get("crop")}
        if not have:
            continue
        k = max(have, key=lambda q: (have[q], q))
        t["ref_before"] = t["ref"]
        t["ref"] = refs[k]["crop"]
        t["ref_item"] = k
        n += 1
    new["item_reference_tiles"] = n
    return new


# -- hardware check after a draw: pieces in the input against bright compact blobs in the result ------------------------

def _pieces(mask: np.ndarray, scale: float) -> list[dict]:
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [{"x": round(float(cen[i][0]) * scale), "y": round(float(cen[i][1]) * scale),
             "area": int(st[i, cv2.CC_STAT_AREA] * scale * scale)} for i in range(1, n)]


def check_hardware(result: np.ndarray, base: np.ndarray, labels: dict, item_masks: dict, keys: list[str],
                   contrast: float = 0.5, size_range: tuple[float, float] = (0.25, 4.0), reach: float = 1.0) -> dict:
    """Report-only. For each clothing item, the pieces of its hardware layer (hw:<key>, else the paste mask's kept:<key>; the
    input's own pieces, positions in frame pixels) against the bright compact blobs the result has inside the item.
    A blob is a patch of the luma that stands out from its surroundings (a white top-hat whose disc is 1.5 times the typical piece
    diameter) by at least `contrast` times the median stand-out the input's own pieces have in the base frame, with an area between
    size_range times the median piece area. A piece with no blob within `reach` piece diameters is MISSING; a blob no piece is
    near is EXTRA. result and base: float RGB frame size. labels: the quarter-size label masks (with "scale"); item_masks: key ->
    bool mask at the label size, restricted to what the draw covers. Returns {key: {pieces, blobs, matched, missing[], extra[],
    diameter, threshold}}."""
    sc = float(labels["scale"])
    luma = lambda im: cv2.cvtColor(np.clip(im, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY)   # noqa: E731
    Lr, Lb = luma(result), luma(base)
    out = {}
    for key in keys:
        hw = labels.get(f"hw:{key}", labels.get(f"kept:{key}"))
        if hw is None or not hw.any():
            out[key] = {"pieces": 0, "note": "no hardware layer for this item"}
            continue
        pieces = _pieces(hw, sc)
        d = float(np.median([np.sqrt(4 * p["area"] / np.pi) for p in pieces]))
        r = max(3, int(round(0.75 * d * 1.5)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        th_b = Lb - cv2.morphologyEx(Lb, cv2.MORPH_OPEN, k)
        th_r = Lr - cv2.morphologyEx(Lr, cv2.MORPH_OPEN, k)
        stand = [float(th_b[max(0, p["y"] - 2):p["y"] + 3, max(0, p["x"] - 2):p["x"] + 3].max()) for p in pieces]
        thr = contrast * float(np.median(stand))
        H, W = Lr.shape
        inside = cv2.resize(item_masks[key].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        inside = cv2.dilate(inside.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)  # studs sit on the edge
        med_a = float(np.median([p["area"] for p in pieces]))

        def blobs_of(th):
            n, lab, st, cen = cv2.connectedComponentsWithStats(((th > thr) & inside).astype(np.uint8), connectivity=8)
            return [{"x": round(float(cen[i][0])), "y": round(float(cen[i][1])), "area": int(st[i, cv2.CC_STAT_AREA])}
                    for i in range(1, n) if size_range[0] * med_a <= st[i, cv2.CC_STAT_AREA] <= size_range[1] * med_a]
        blobs, blobs_in = blobs_of(th_r), blobs_of(th_b)
        near = lambda a, b: np.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= reach * d   # noqa: E731
        missing = [p for p in pieces if not any(near(p, b) for b in blobs)]
        unlisted = [b for b in blobs if not any(near(p, b) for p in pieces)]
        # a bright blob that is not in the hardware layer but is in the input too is a real thing (a rivet on the shorts, a glint
        # on a strand); only one the input does not have anywhere near it is invented
        invented = [b for b in unlisted if not any(near(b, q) for q in blobs_in)]
        out[key] = {"pieces": len(pieces), "blobs": len(blobs), "matched": len(pieces) - len(missing), "missing": missing,
                    "extra": invented, "also_in_input": [b for b in unlisted if b not in invented],
                    "diameter": round(d, 1), "threshold": round(thr, 4)}
    return out


# -- does the paste mask cover what the labels say is person? --------------------------------------------------------------

def label_gaps(labels: dict, draw: np.ndarray, max_share: float, keepout: np.ndarray | None = None, rim_frac: float = 0.002) -> list[dict]:
    """For every body part, the hand, the hair and each clothing item: how much of the label's pixels lie outside the draw mask
    (the paste mask's core) and are NOT explained by a keep-out the paste mask made on purpose (the grown face, accessories,
    labels, text and ears; keepout is that mask, from person_paste). Gaps thinner than rim_frac of the long side are edge misfit between two masks and do not count. The face label itself, the hardware layers, zones and the
    background are left out. More than max_share unexplained means the paste mask lost a piece of the person (the "ear" prompt
    that took an arm, 2026-12-04). Rows: {name, px, outside_px, unexplained_px, share, bad}, largest share first; share is the
    unexplained part."""
    dq = drawn_quarter(draw, labels)
    hq, wq = dq.shape
    ko = np.zeros_like(dq) if keepout is None else cv2.resize(cv2.dilate(keepout.astype(np.uint8), np.ones((5, 5), np.uint8)), (wq, hq), interpolation=cv2.INTER_NEAREST).astype(bool)
    rows = []
    rk = max(3, int(round(rim_frac * max(hq, wq))) | 1)
    rim = np.ones((rk, rk), np.uint8)
    for k, m in labels.items():
        if k == "scale" or k == "part:face" or not (k.startswith(("part:", "item:")) or k in ("hand", "hair")):
            continue
        px = int(m.sum())
        if not px:
            continue
        out = m & ~dq
        un = int(cv2.morphologyEx((out & ~ko).astype(np.uint8), cv2.MORPH_OPEN, rim).sum())    # a rim a few pixels wide is edge misfit, not a lost piece
        rows.append({"name": k, "px": px, "outside_px": int(out.sum()), "unexplained_px": un, "share": round(un / px, 4), "bad": un / px > max_share})
    return sorted(rows, key=lambda r: -r["share"])


# -- blocks: a small part of a plan, with one change at a time -------------------------------------------------------------

def parse_box(text: str) -> tuple[int, int, int, int]:
    """'3200:4480,0:1280' -> (x0, x1, y0, y1): tiles whose top-left corner lies inside, ends included."""
    xs, ys = text.split(",")
    (x0, x1), (y0, y1) = (tuple(int(v) for v in part.split(":")) for part in (xs, ys))
    return x0, x1, y0, y1


def filter_tiles(plan: dict, box: tuple[int, int, int, int]) -> dict:
    """A copy of the plan holding only the tiles whose frame-pixel corner is inside box (x0, x1, y0, y1; ends included). The
    tiles keep their own boxes, prompts, CFGs and references, so a block is the same tiles as the full plan, drawn in a canvas
    of their own: the noise, the fusion and the join see only these tiles."""
    new = json.loads(json.dumps(plan))
    sc = plan["settings"].get("draw_scale", 1.0)
    x0, x1, y0, y1 = box
    keep = []
    for t in new["tiles"]:
        fx, fy = O.frame_tile(t, sc)
        if x0 <= fx <= x1 and y0 <= fy <= y1:
            keep.append(t)
    if not keep:
        raise ValueError(f"no tile of the plan has its corner inside {box}")
    new["block"] = {"box": list(box), "tiles_of_plan": len(new["tiles"])}
    new["tiles"] = keep
    if "card_minutes" in new:
        new["card_minutes"] = round(len(keep) * 38.8 / 60, 1)
    return new


def parse_override(text: str) -> dict:
    """'hair:cfg=2.5', 'hair:ref=hair', 'skin:ref=off', 'skin forearm:prompt=plain', 'hair:prompt=@crown.txt' -> {kind, key, value}."""
    left, _, value = text.partition("=")
    kind, _, key = left.rpartition(":")
    if key not in ("cfg", "ref", "prompt") or not kind or not value:
        raise ValueError(f"override {text!r}: want KIND:cfg=NUMBER, KIND:ref=off|AREA or KIND:prompt=plain|@FILE|TEXT")
    return {"kind": kind.strip(), "key": key, "value": value}


def apply_overrides(plan: dict, overrides: list[dict], refs: O.RefLibrary | None) -> dict:
    """One change at a time on a plan: for every tile whose kind matches (the kind's first word, "hair", "skin", "item",
    "background", or the whole kind string, or "*"), set its cfg, its reference (off, or the girl's area of that name) or its
    prompt (plain: the approved plain skin prompt; @file: the file's text; else the text itself). The old values stay on the tile
    under "was" and the changes are listed in plan["overrides"], so the plan says what differs from the one it was made from."""
    new = json.loads(json.dumps(plan))
    done = []
    for ov in overrides:
        n = 0
        for t in new["tiles"]:
            if ov["kind"] not in ("*", t["kind"], t["kind"].split()[0]):
                continue
            was = t.setdefault("was", {})
            if ov["key"] == "cfg":
                was.setdefault("cfg", t["cfg"])
                t["cfg"] = float(ov["value"])
            elif ov["key"] == "ref":
                was.setdefault("ref", t["ref"])
                if ov["value"] == "off":
                    t["ref"] = None
                else:
                    if refs is None or not refs.has(new.get("girl"), ov["value"]):
                        raise ValueError(f"override {ov}: {new.get('girl')!r} has no reference area {ov['value']!r} (pass the refs file that has it)")
                    c = refs.get(new["girl"], ov["value"])
                    c.check()
                    t["ref"] = asdict(c)
            else:
                was.setdefault("prompt", t["prompt"])
                v = ov["value"]
                t["prompt"] = C.BODY_PROMPT if v == "plain" else (Path(v[1:]).read_text(encoding="utf-8").strip() if v.startswith("@") else v)
            n += 1
        if not n:
            raise ValueError(f"override {ov}: no tile of kind {ov['kind']!r} in the plan (kinds: {sorted({t['kind'] for t in new['tiles']})})")
        done.append({**ov, "tiles": n})
    if done:
        new["overrides"] = (new.get("overrides") or []) + done
    return new


# -- the grid: a result cut into equal tiles, for the eye test ------------------------------------------------------------------

def tile_name(c: int, r: int) -> str:
    return f"{chr(65 + c)}{r + 1}"


def grid_sheets(image: np.ndarray, out_dir: Path, cols: int = 6, per: int = 2, under: np.ndarray | None = None,
                origin: tuple[int, int] = (0, 0), title: str = "") -> list[Path]:
    """Cut an 8-bit BGR picture into cols x rows equal tiles (rows from the tile's side, so the tiles are about square), name them
    A1, B1 ... (letter = column, number = row), and write: overview.jpg (the whole picture, the grid and the names drawn on it) and
    one sheet per per x per tiles at 100%, each tile labelled with its name and its corner in frame pixels (origin is where this
    picture's corner is in the frame, for a cropped block). With `under` (the same size) a second set, <name>_vs.jpg, shows each tile
    as the result on the left and the under-picture on the right. Returns the files written."""
    H, W = image.shape[:2]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tw = W // cols
    rows = max(1, round(H / tw))
    th = H // rows
    ox, oy = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    yellow = (0, 255, 255)
    written = []
    k = 1000 / max(H, W)
    ov = cv2.resize(image, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA)
    for r in range(rows):
        for c in range(cols):
            x0, y0, x1, y1 = round(c * tw * k), round(r * th * k), round((c + 1) * tw * k), round((r + 1) * th * k)
            cv2.rectangle(ov, (x0, y0), (x1, y1), yellow, 1)
            cv2.putText(ov, tile_name(c, r), (x0 + 4, y0 + 18), font, 0.6, yellow, 2)
    cv2.imwrite(str(out_dir / "overview.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
    written.append(out_dir / "overview.jpg")

    def tile(img, c, r, label):
        t = img[r * th:(r + 1) * th, c * tw:(c + 1) * tw].copy()
        cv2.putText(t, f"{label}{tile_name(c, r)}  x{ox + c * tw} y{oy + r * th}", (10, 30), font, 0.9, yellow, 2)
        return t
    gap = 6
    for R in range(0, rows, per):
        for C in range(0, cols, per):
            cs, rs = min(per, cols - C), min(per, rows - R)
            name = f"{tile_name(C, R)}-{tile_name(C + cs - 1, R + rs - 1)}"
            for suffix, pair in (("", False), ("_vs", True)):
                if pair and under is None:
                    continue
                cw = tw * (2 if pair else 1)
                sheet = np.full((rs * th + (rs - 1) * gap, cs * cw + (cs - 1) * gap + (gap * cs if pair else 0), 3), (0, 255, 255), np.uint8)
                for r in range(rs):
                    for c in range(cs):
                        x = c * (cw + gap + (gap if pair else 0))
                        sheet[r * (th + gap):r * (th + gap) + th, x:x + tw] = tile(image, C + c, R + r, "")
                        if pair:
                            sheet[r * (th + gap):r * (th + gap) + th, x + tw + gap:x + 2 * tw + gap] = tile(under, C + c, R + r, "under ")
                f = out_dir / f"{name}{suffix}.jpg"
                cv2.imwrite(str(f), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
                written.append(f)
    return written

"""The request runner's v7 decisions as plain functions (configs/request_v7.yml, docs/request-runner.md): who each face
is, how hard Flux redraws it, whether the whole person gets v7b, and what the batch still has to do. No models, no
files beyond the config, so tests/test_request_v7.py can run them anywhere.

Charles's rules behind them (2026-12-02):
- a member's face gets v7's whole-face redraw with our LoRA and her reference photo, gentler for tiny or damaged faces;
- a face that matches no member above the line gets the stock Flux restoration at a low strength, or stays faithful
  when its identity check fails. A member's LoRA or reference never goes on someone else (face_plan() and
  check_plan() make that the only way through);
- text, logos, signatures and the out-of-focus parts stay faithful; processed photos get no extra sharpening.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from .request_route import RESTORE, ZOOM

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "request_v7.yml"
MEMBERS = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon")

LORA = "lora"          # v7: our LoRA plus her reference photo
STOCK = "stock"        # the stock Flux restoration LoRA, no reference
FAITHFUL = "faithful"  # no redraw: the faithful frame's face


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def identify(sims: dict, width_px: float, cfg: dict) -> dict:
    """sims: member -> AdaFace cosine to her gallery centroid. Returns {member (or None), status, cos, margin, second}.

    status: member (hers), non-member (best under the floor), ambiguous (two members too close: treated as a
    non-member face), tiny (too small to tell)."""
    ic = cfg["identity"]
    ranked = sorted(((m, float(v)) for m, v in sims.items()), key=lambda kv: -kv[1])
    best_m, best = ranked[0] if ranked else (None, -1.0)
    second = ranked[1][1] if len(ranked) > 1 else -1.0
    out = {"best": best_m, "cos": round(best, 4), "second": round(second, 4), "margin": round(best - second, 4)}
    if width_px < ic["min_face_px"]:
        return {**out, "member": None, "status": "tiny"}
    if best < ic["floor"]:
        return {**out, "member": None, "status": "non-member"}
    if best - second < ic["margin"]:
        return {**out, "member": None, "status": "ambiguous"}
    return {**out, "member": best_m, "status": "member"}


def strength_for(width_px: float, damage_class: str | None, processed: bool, cfg: dict) -> tuple[float | None, str]:
    """A member face's redraw strength: the size row, plus the damage class and the processed flag, clipped to max.
    None (with why) when it lands under min: that face stays faithful."""
    sc = cfg["strength"]
    base = sc["by_face_px"][-1][1]
    for up_to, s in sc["by_face_px"]:
        if width_px <= up_to:
            base = s
            break
    dmg = sc["by_damage"].get(damage_class or "", sc["by_damage"].get("", 0.0))
    s = base + dmg + (sc["processed"] if processed else 0.0)
    s = round(min(sc["max"], s), 3)
    why = (f"{width_px:.0f} px face: {base:g}, class {damage_class or 'none'} {dmg:+g}"
           + (f", processed {sc['processed']:+g}" if processed else "") + f" = {s:g}")
    if s < sc["min"]:
        return None, why + f", under {sc['min']:g}: faithful"
    return s, why


def face_plan(ident: dict, width_px: float, damage_class: str | None, flags, bokeh_share: float, cfg: dict) -> dict:
    """What happens to one face: {mode, member, strength, lora, reference, why}."""
    flags = list(flags or [])
    nm = cfg["non_member"]
    if bokeh_share >= cfg["bokeh_face_share"]:
        return _plan(FAITHFUL, None, None, f"out of focus ({bokeh_share:.0%} of the box is bokeh): faithful")
    if ident["status"] == "member":
        s, why = strength_for(width_px, damage_class, "processed" in flags, cfg)
        if s is None:
            return _plan(FAITHFUL, ident["member"], None, why)
        return _plan(LORA, ident["member"], s, f"{ident['member']} (cos {ident['cos']:.3f}, margin "
                                                  f"{ident['margin']:.3f}): {why}")
    who = {"tiny": "too small to tell who it is", "ambiguous": f"ambiguous ({ident['best']} {ident['cos']:.3f}, "
           f"margin {ident['margin']:.3f})", "non-member": f"no member above the line (best {ident['best']} "
           f"{ident['cos']:.3f})"}[ident["status"]]
    if width_px < nm["min_face_px"]:
        return _plan(FAITHFUL, None, None, f"{who}, {width_px:.0f} px: faithful")
    return _plan(STOCK, None, nm["strength"], f"{who}: stock Flux at {nm['strength']:g}, no reference")


def _plan(mode: str, member, strength, why: str) -> dict:
    p = {"mode": mode, "member": member if mode == LORA else None, "strength": strength,
         "lora": {LORA: "ours", STOCK: "stock", FAITHFUL: None}[mode], "reference": mode == LORA, "why": why}
    check_plan(p)
    return p


def check_plan(p: dict) -> None:
    """The non-member rule as an assert the card code calls again before each Flux pass."""
    if p["mode"] == LORA and p.get("member") not in MEMBERS:
        raise ValueError(f"our LoRA on a face that isn't a member's: {p}")
    if p["mode"] != LORA and (p.get("reference") or p.get("lora") == "ours" or p.get("member")):
        raise ValueError(f"a member's reference or LoRA on a non-member face: {p}")


def after_locks(plan: dict, tries: list[dict], cfg: dict) -> dict:
    """The face's outcome from its tries ({strength, seed, fails}): the first passing try, else faithful.
    Returns {used: "flux" or "faithful", strength, seed, gates_passed, why}."""
    ok = [t for t in tries if not t["fails"]]
    if ok:
        t = ok[0]
        out = {"used": "flux", "strength": t["strength"], "seed": t["seed"], "gates_passed": True,
               "why": f"{plan['mode']} at {t['strength']:g}, seed {t['seed']} passed the locks"}
        if t.get("identity_flag") is not None:   # gallery identity dropped past the flag (Charles's eye test, 2026-12-03)
            out["identity_flag"] = t["identity_flag"]
        return out
    fails = sorted({f for t in tries for f in t["fails"]})
    return {"used": "faithful", "strength": None, "seed": None, "gates_passed": False if tries else None,
            "why": ("every try failed the locks (" + "; ".join(fails)[:200] + "): faithful face") if tries
            else plan["why"]}


def tries_for(plan: dict, cfg: dict) -> list[tuple[float, int]]:
    """(strength, seed) in the order the card runs them, stopping at the first pass."""
    if plan["mode"] == FAITHFUL:
        return []
    seeds = cfg["strength"]["seeds"]
    if plan["mode"] == STOCK:
        return [(plan["strength"], seeds[0])]
    out = [(plan["strength"], s) for s in seeds]
    low = round(plan["strength"] - cfg["strength"]["retry_drop"], 3)
    if low >= cfg["strength"]["min"]:
        out.append((low, seeds[0]))
    return out


def body_decision(body_area: float, face_area: float, person_h: float, face_h: float, processed: bool,
                  route: str, cfg: dict, damage_class: str | None = None) -> dict:
    """v7b for one photo: {run, strength, why}. body_area is the clothing plus bare skin (pixels), face_area the main
    face's box; person_h and face_h are heights in the same pixels.

    zoom-detail and restore (pipeline/request_route.py) run v7b over the whole person whatever its size, since adding
    texture or repairing it there is the point of the route: zoom detail at zoom_detail.body_strength, restore at
    restore.body_strength_by_damage for damage_class. The processed flag doesn't lower either."""
    bc = cfg["body"]
    if face_area <= 0:
        return {"run": False, "strength": None, "why": "no face to measure the body against"}
    a, h = body_area / face_area, (person_h / face_h if face_h > 0 else 0.0)
    why = (f"clothing and skin {a:.1f}x the face's box, person {h:.1f} face heights tall "
           f"(lines {bc['area_vs_face']:g}x, {bc['height_vs_face']:g})")
    if route == ZOOM:
        s = cfg["zoom_detail"]["body_strength"]
        return {"run": True, "strength": s, "why": why + f": zoom detail runs v7b on any size, at {s:g}"}
    if route == RESTORE:
        table = cfg["restore"]["body_strength_by_damage"]
        s = table.get(damage_class or "", table.get(""))
        return {"run": True, "strength": s,
                "why": why + f": restore runs v7b on any size, class {damage_class or 'none'} at {s:g}"}
    big = a >= bc["area_vs_face"] or h >= bc["height_vs_face"]
    s = bc["strength_processed"] if processed else bc["strength"]
    return {"run": bool(big), "strength": s if big else None, "why": why + (f": v7b at {s:g}" if big else ": face only")}


def done_key(verdict: str | None, start_sha: str | None) -> str:
    """What a finished request is keyed on: a new call from Charles or a new best copy reruns it."""
    return f"{verdict or 'no row'}|{start_sha or '-'}"


def verdict_line(req: dict) -> dict:
    """The one-line json Charles skims: route, members found, strengths, gates passed and failed."""
    faces = req.get("faces") or []
    return {"request": req.get("request"), "short": req.get("short"), "route": req.get("route"),
            "scale": req.get("scale"),
            "members": sorted({f["plan"]["member"] for f in faces if f["plan"].get("member")}),
            "faces": [f"{f['plan']['member'] or f['ident']['status']} {f['plan']['mode']}"
                      f"{' ' + format(f['outcome']['strength'], 'g') if (f.get('outcome') or {}).get('strength') else ''}"
                      f" -> {(f.get('outcome') or {}).get('used', 'not run')}" for f in faces],
            "body": req.get("body", {}).get("why") if (req.get("body") or {}).get("run") else "face only",
            "gates_passed": sum(1 for f in faces if (f.get("outcome") or {}).get("gates_passed") is True),
            "gates_failed": sum(1 for f in faces if (f.get("outcome") or {}).get("gates_passed") is False),
            "notes": req.get("notes") or []}


def batch_todo(rows: dict, done: dict, skip_verdicts=("upscale (from video)", "ask Charles")) -> list[dict]:
    """The batch's list from triage rows: {request, short, verdict, action}. done: request -> done_key on disk
    (the key is checked again with the start file's sha once it's read). already great is delivered (a copy), the
    video frames and ask Charles are skipped."""
    out = []
    for req, row in sorted(rows.items(), key=lambda kv: (kv[1].get("folder", ""), kv[0])):
        v = row.get("verdict")
        if v in skip_verdicts:
            continue
        action = "deliver" if v == "already great" else "run"
        out.append({"request": req, "short": row.get("short") or Path(req).stem, "verdict": v, "action": action,
                    "done_key": done.get(req)})
    return out


def eta_minutes(todo: int, minutes_each: float) -> float:
    return round(todo * minutes_each)

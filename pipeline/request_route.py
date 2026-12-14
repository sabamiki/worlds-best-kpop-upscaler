"""Which way one request goes through tools/run_request.py: the triage rules (docs/triage.md) and the
processed-photo rules (docs/processed-photos.md) as plain functions, so they can be tested without the models.

Charles's standing order (Discord, 2026-12-02), in the order the runner applies it:

1. Look the request up in _index\\triage.csv (triage.load_triage). No row: upscale the posted file, as before.
2. triage.upscale_source(row, posted) gives the start file. None means stop: already great (hand over the best
   copy), ask Charles (wait for his call) or a Christmas video frame (the Christmas runner's job).
3. triage.full_size(row) True (clean up at full size): restore the start file at 1x and never enlarge it.
   full_size() comes with PR #22; on a checkout without it, the verdict string is read the same way here.
4. Otherwise measure the start file (pipeline.measure with the processed checks). Flagged processed: a gentle
   2x (or the wanted size, when that's smaller), no extra sharpening, the face stage at a moderate strength.
5. Anything else: the usual 4x upscale (compositor v3's chain).

With the start file's measurements and the v7 config (tools/run_request.py --v7 passes both), two routes come
before steps 3 to 5 (Charles, Discord, 2026-12-02 21:30; damage_reading() has the lines, configs/request_v7.yml why):
- restore: a stored file bigger than a phone copy that measures blurry or grainy, flagged processed or not. Its size
  is what steps 3 to 5 would give; the processed flag turns the extra sharpening off (a member's face still takes
  configs/request_v7.yml's processed strength step).
- restore also takes a photo triage sends to clean up at full size whose class is in routes.soft_classes (C: real
  detail well below the stored size, a phone's noise reduction smear), even when it passes as high quality.
- zoom detail: clean up at full size with a truly clean photo (zoom_detail.classes, D; not processed, not blurry,
  not grainy):
  enlarged by zoom_detail.scale, and v7b adds detail above the input's own Nyquist.

start(), damage_reading() and decide() are pure. measure_start() reads the file and imports measure lazily.
"""

from pathlib import Path

from . import triage

STOP = "stop"
UPSCALE = "upscale"            # the usual chain: compositor v3 at the wanted scale (4x)
GENTLE = "gentle-2x"           # a processed photo: faithful 2x, face texture at a moderate strength, no sharpening
CLEANUP = "cleanup-1x"         # clean up at full size: faithful 1x pass, face stage, never enlarged
ZOOM = "zoom-detail"           # --v7: a big clean photo, enlarged, v7b's detail above the input's Nyquist only
RESTORE = "restore"            # --v7: measures blurry or grainy, DAT2 then v7b at a strength by damage class
ROUTES = (STOP, UPSCALE, GENTLE, CLEANUP, ZOOM, RESTORE)

WANTED_SCALE = 4               # what a request gets when nothing says otherwise
GENTLE_SCALE = 2               # docs/processed-photos.md: 2x, or the wanted size when that's smaller
FACE_STRENGTH_MODERATE = 0.5   # share of SeedVR2's fine detail laid over the faithful face (1.0 is seedvr2-detail)
CLEANUP_VERDICT = "clean up at full size"   # triage.CLEANUP once PR #22 is in; spelled out so this works before it

STOP_WHY = {
    triage.GREAT: "already great: hand over the best copy as it is, nothing to run",
    triage.ASK: "ask Charles: waiting for his call in triage\\check, nothing to run yet",
    triage.VIDEO: "upscale (from video): a Christmas frame, the Christmas runner works from the 4K video",
}


def start(row: dict | None, posted: Path, triage_mod=triage) -> dict:
    """Steps 1 to 3: the start file, whether it stays at full size, or why the request stops.

    triage_mod is pipeline.triage (a stand-in in the tests). Returns {start (Path or None), full_size (bool),
    verdict, why, notes (list of things to tell Charles)}."""
    notes = []
    verdict = (row or {}).get("verdict") if row else None
    src = triage_mod.upscale_source(row, Path(posted))
    if src is None:
        return {"start": None, "full_size": False, "verdict": verdict,
                "why": STOP_WHY.get(verdict, f"triage says {verdict!r}: upscale_source() gave nothing to run"),
                "notes": notes}
    fs = getattr(triage_mod, "full_size", None)
    if fs is None:
        # Before PR #22 the verdict string is read here instead, so a batch never enlarges a full-size photo:
        # PR #22's rule (start from the best copy, keep it at 1x) on build's triage.py.
        full = bool(row) and verdict == CLEANUP_VERDICT
        notes.append("this checkout's pipeline/triage.py has no full_size() (PR #22 isn't merged into build yet), "
                     "so request_route reads the clean up at full size verdict itself")
        if full:
            best = (row or {}).get("best_copy_path")
            if best and Path(best).is_file():
                src = Path(best)
    else:
        full = bool(fs(row))
    if not row:
        why = "no triage row (triage hasn't seen it): upscale the posted file"
    elif full:
        why = f"triage says {verdict}: restore the best copy at 1x, never enlarge"
    elif Path(src) != Path(posted):
        why = f"triage says {verdict}: start from the best copy"
    else:
        why = f"triage says {verdict}: start from the posted file"
    return {"start": Path(src), "full_size": full, "verdict": verdict, "why": why, "notes": notes}


def damage_reading(m: dict, cfg: dict) -> dict:
    """Is the start file blurry, grainy, and bigger than a phone copy? m is measure_start()'s dict, cfg the v7 config
    (its routes: section). Returns {blurry, grainy, big, restore, numbers, why}; restore is big and (blurry or
    grainy). The lines and the reasons for them are in configs/request_v7.yml."""
    r = cfg["routes"]
    mp = round((m.get("width") or 0) * (m.get("height") or 0) / 1e6, 3)
    loss = m.get("loss2_median") if m.get("loss2_median") is not None else m.get("loss2")
    face_px, skin, hair = m.get("face_px"), m.get("texture_skin"), m.get("texture_hair")
    noise = m.get("noise_route")
    blur_loss = loss is not None and loss < r["blur_loss2"]
    smeared = (face_px is not None and face_px >= r["smeared_face_px"] and skin is not None and hair is not None
               and skin < r["smeared_skin"] and hair < r["smeared_hair"])
    grainy = noise is not None and noise >= r["grain_noise"]
    big = mp > r["small_mp"]
    why = [f"loss2_median {loss} {'under' if blur_loss else 'at or over'} {r['blur_loss2']:g}"]
    if face_px is None or skin is None or hair is None:
        why.append("no face texture reading")
    else:
        why.append(f"face {face_px:g} px, skin {skin} and hair {hair} "
                   f"{'both under' if smeared else 'not both under'} {r['smeared_skin']:g} and {r['smeared_hair']:g}"
                   + ("" if face_px >= r["smeared_face_px"] else f" (face under {r['smeared_face_px']} px)"))
    why.append(f"noise {noise} {'at or over' if grainy else 'under'} {r['grain_noise']:g}")
    why.append(f"{mp:g} MP stored {'over' if big else 'at or under'} {r['small_mp']:g}")
    return {"blurry": bool(blur_loss or smeared), "grainy": bool(grainy), "big": bool(big),
            "restore": bool(big and (blur_loss or smeared or grainy)),
            "numbers": {"loss2_median": loss, "face_px": face_px, "texture_skin": skin, "texture_hair": hair,
                        "noise_route": noise, "stored_mp": mp, "true_mp": m.get("true_mp"),
                        "blown_up": m.get("blown_up"), "halo": m.get("halo")},
            "why": "; ".join(why)}


def decide(st: dict, measured_class: str | None, flags, wanted_scale: float = WANTED_SCALE,
           force: str = "auto", face_known: bool = True, measured: dict | None = None,
           cfg: dict | None = None) -> dict:
    """Steps 3 to 5: the route for a start() result and the start file's measured class and flags.

    force: auto (the rules), or upscale, gentle, cleanup to run that route whatever the rules say (the plan
    records both). face_known False: the start file was measured with no face, so the processed flag couldn't
    fire, and the why says that instead of "not processed". measured (measure_start()'s dict) and cfg (the v7
    config) together turn on restore and zoom detail (--v7 only), and the plan keeps their reading.
    Returns {route, scale, sharpen, face_strength, why, forced, rules_route} (plus reading with measured and cfg)."""
    flags = list(flags or [])
    processed = "processed" in flags
    reading = damage_reading(measured, cfg) if (measured and cfg and st.get("start") is not None) else None
    zc = (cfg or {}).get("zoom_detail") or {}
    # soft: a big photo triage sends to clean up at full size whose class is soft (measure.py's C, real detail well
    # below the stored size: a phone's noise reduction smear) restores too, even though it passes as high quality
    # (Charles, 2026-12-03, on d7a87d3e: zoom detail kept the phone's smear and shadow noise as they were). Only with
    # the shadow noise over routes.soft_noise_min: Epsilon's slides 1 and 2 are class C too, and taste.md keeps them as
    # Charles's own clean examples for zoom detail (noise 0.056 and 0.062 against d7a87d3e's 0.432)
    rc = (cfg or {}).get("routes") or {}
    soft = bool(reading and st.get("full_size") and reading["big"] and measured_class in rc.get("soft_classes", [])
                and float((measured or {}).get("noise_route") or 0.0) >= float(rc.get("soft_noise_min", 0.0)))
    if reading is not None:
        reading["soft"] = soft
    if st.get("start") is None:
        rules = {"route": STOP, "scale": None, "sharpen": False, "face_strength": None, "why": st["why"]}
    elif reading and (reading["restore"] or soft):
        scale = 1 if st.get("full_size") else (min(GENTLE_SCALE, wanted_scale) if processed else wanted_scale)
        size = ("1x (clean up at full size)" if st.get("full_size") else
                f"{scale:g}x (processed: the gentle size)" if processed else f"{scale:g}x (the wanted size)")
        what = " and ".join(w for w, on in (("blurry", reading["blurry"]), ("grainy", reading["grainy"]),
                                            (f"soft (class {measured_class}, a phone's noise reduction smear and shadow noise)", soft)) if on)
        rules = {"route": RESTORE, "scale": scale, "sharpen": not processed, "face_strength": None,
                 "why": f"class {measured_class}, measures {what} ({reading['why']}): restore at {size}, DAT2 then "
                        f"v7b by damage class" + (", no extra sharpening (processed)" if processed else "")}
    elif (reading and st.get("full_size") and not processed and measured_class in zc.get("classes", [])
          and not reading["blurry"] and not reading["grainy"]):
        scale = min(float(zc["scale"]), wanted_scale)
        rules = {"route": ZOOM, "scale": scale, "sharpen": bool(zc.get("sharpen", False)), "face_strength": None,
                 "why": f"clean up at full size, class {measured_class}, not processed, neither blurry nor grainy "
                        f"({reading['why']}): zoom detail at {scale:g}x, DAT2 with no denoise, v7b's detail above "
                        f"the input's Nyquist"}
    elif st.get("full_size"):
        rules = {"route": CLEANUP, "scale": 1, "sharpen": False, "face_strength": FACE_STRENGTH_MODERATE,
                 "why": "clean up at full size: a 1x pass of the faithful model (the un-Han cleaner once it ships), "
                        "then the face stage; never enlarged, no extra sharpening"}
    elif "processed" in flags:
        rules = {"route": GENTLE, "scale": min(GENTLE_SCALE, wanted_scale), "sharpen": False,
                 "face_strength": FACE_STRENGTH_MODERATE,
                 "why": f"flagged processed (class {measured_class}): gentle {min(GENTLE_SCALE, wanted_scale):g}x, "
                        f"no extra sharpening, face texture at a moderate strength (docs/processed-photos.md)"}
    else:
        flag_txt = ("not flagged processed" if face_known else
                    "no face to run the processed check on, so the flag couldn't fire")
        rules = {"route": UPSCALE, "scale": wanted_scale, "sharpen": True, "face_strength": 1.0,
                 "why": f"class {measured_class}, {flag_txt}: the usual {wanted_scale:g}x chain"}
    out = dict(rules, forced=False, rules_route=rules["route"])
    if reading:
        out["reading"] = reading
    if force and force != "auto":
        if rules["route"] == STOP:
            raise ValueError(f"--route {force}, but triage says stop: {rules['why']}")
        pick = {"upscale": UPSCALE, "gentle": GENTLE, "cleanup": CLEANUP}[force]
        if pick != rules["route"]:
            forced = {UPSCALE: {"scale": wanted_scale, "sharpen": True, "face_strength": 1.0},
                      GENTLE: {"scale": min(GENTLE_SCALE, wanted_scale), "sharpen": False,
                               "face_strength": FACE_STRENGTH_MODERATE},
                      CLEANUP: {"scale": 1, "sharpen": False, "face_strength": FACE_STRENGTH_MODERATE}}[pick]
            out.update(forced, route=pick, forced=True,
                       why=f"forced to {pick} by --route; the rules said {rules['route']}: {rules['why']}")
    return out


def measure_csv(drive: Path | None = None) -> Path | None:
    """_index\\measure.csv, or the newest measure*.csv there (Drive saves a clash as "measure (1).csv")."""
    d = Path(drive or triage.DRIVE) / triage.INDEX
    if (d / "measure.csv").is_file():
        return d / "measure.csv"
    found = sorted(d.glob("measure*.csv"), key=lambda p: p.stat().st_mtime) if d.is_dir() else []
    return found[-1] if found else None


def face_from_measure_csv(path: Path, drive: Path | None = None) -> dict | None:
    """The main face run_measure.py found for this file (its face_box column, EXIF-turned frame), or None.

    The sort's face caches live on the computer that ran the sort, so on the other one this is where the box is."""
    import csv
    f = measure_csv(drive)
    if f is None:
        return None
    path = Path(path)
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("path") == str(path) or (not r.get("path") and r.get("file_name") == path.name):
                box = [float(v) for v in (r.get("face_box") or "").split()]
                if len(box) != 4:
                    return None
                q = r.get("face_quality")
                return {"box": box, "width_px": float(r.get("face_px") or box[2] - box[0]),
                        "quality": float(q) if q else None}
    return None


def measure_start(path: Path, face: dict | None = None, face_source: str = "", detect: bool = True) -> dict:
    """pipeline.measure on the start file with the processed checks, the way tools/run_measure.py reads a photo
    (stored orientation, the EXIF turn passed in so the face box lands).

    face: the main face {box, width_px, quality} in the EXIF-turned frame. None: look in the sort's caches
    (processed.cached_face), then try processed.detect_main_face (needs the GPU). With no face the smeared-face
    rule and the processed flag can't fire, and the result says so ("rule not applied", never "not processed")."""
    import io
    import sys

    from . import measure, processed, refs
    root = Path(__file__).resolve().parent.parent
    if str(root / "tools") not in sys.path:
        sys.path.insert(1, str(root / "tools"))
    import run_measure as RM
    path = Path(path)
    data = path.read_bytes()
    rgb, _, _, _ = RM.load(data)
    orient = RM.exif_orientation(data)
    if face is None:
        face, known = processed.cached_face(str(path), processed.load_face_caches(refs.REFS_DIR))
        face_source = "cache" if face else face_source
    if face is None:
        face = face_from_measure_csv(path)
        face_source = "measure.csv face_box" if face else face_source
    if face is None and not detect:
        face_source = "no face yet: not in the caches or measure.csv, and detection wasn't asked for"
    elif face is None:
        try:
            from . import images
            turned, _ = images.read_image(path)
            face = processed.detect_main_face(turned)
            face_source = "detected" if face else "no face"
        except Exception as e:  # noqa: BLE001  (no GPU here: say so, don't guess)
            face_source = f"no face: detection failed ({type(e).__name__}: {str(e)[:80]})"
        finally:
            processed.release()
    m = measure.measure(rgb, io.BytesIO(data), nbytes=len(data), name=path.name, face=face,
                        orientation=orient, face_source=face_source)
    d = {k: v for k, v in m.to_dict().items() if k in (
        "width", "height", "file_format", "jpeg_quality", "bpp", "loss2", "loss2_median", "blown_up", "true_mp",
        "noise_route", "face_px", "face_quality", "face_source", "face_box", "texture_skin", "texture_hair", "halo",
        "halo_edges", "route_loss2", "flags", "route", "route_reason")}
    d["smeared_face_rule"] = "applied" if face else "not applied (no face): can't say whether it's processed"
    return d

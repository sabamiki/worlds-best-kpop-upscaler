"""Reading a results image when its PNG is not in the Drive results folder.

The Drive results folders hold a same-stem .jpg (q95) and .heic (q90) of each image. The 16-bit PNG lives in
data/lossless at the same relative path (tools/compact_results.py moves a stray results PNG there and writes its
exports; Charles, 2026-12-04: "move all the pngs to my b drive and add them there in the future"). Code that loads
a candidate, composite or input from those folders by a .png path goes through these helpers, so it keeps
working: the newest of the lossless PNG (else the Drive PNG), the .jpg and the .heic. The jpg and heic are
8-bit RGB, which every reader here already accepts (they divide by 65535 or 255 by dtype).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

FALLBACKS = (".jpg", ".heic")
_heif_ready = False

# Lossless working frames (the ft frames, the hair candidates) are not results: they live under data\lossless, in
# the same relative place as their results path, and the Drive PNG an earlier run left is the fallback
# (Charles, 2026-12-02: no more PNGs on Drive). data\lossless is a junction to B:\upscaler\lossless.
RESULTS = Path(r"./data/photos\results")
LOSSLESS = Path(__file__).resolve().parent.parent / "data" / "lossless"


def lossless_copy(path) -> Path | None:
    """Where the lossless copy of results file `path` lives (data/lossless/<its place under results>), None for a
    path outside the results folder."""
    try:
        return LOSSLESS / Path(path).relative_to(RESULTS)
    except ValueError:
        return None


def write_lossless(path, rgb01: np.ndarray, exif=None) -> Path:
    """16-bit PNG of RGB float 0 to 1 for the results path `path`, written to its lossless copy under data/lossless
    (the file itself for a path outside the results folder). Returns the file written."""
    from . import images
    dst = lossless_copy(path) or Path(path)
    images.write_png16(dst, rgb01, exif)
    return dst


def _heif() -> None:
    global _heif_ready
    if not _heif_ready:
        import pillow_heif
        pillow_heif.register_heif_opener()
        _heif_ready = True


def resolve(path) -> Path:
    """The file to read for `path`. The lossless copy is the picture and the .jpg and .heic on Drive are exports of
    it, so for a .png that has a lossless copy that copy is returned, whatever the exports' times are (Beta_v7b_tex:
    her heic is 332 s newer than her approved 16-bit PNG, and the 8-bit heic must never be read in its place).
    Only without a lossless copy does the newest of the Drive PNG, .jpg and .heic win, with a jpg or heic needing
    to be more than 60 s newer than the PNG: a rerun that writes only the .jpg leaves the old PNG behind
    (Epsilon_qpick, 2026-12-02: the 18:30 PNG shadowed the 19:43 brim fix). A tool that rewrites only the jpg of a
    picture whose PNG is in data/lossless must rewrite or remove that PNG too. Else `path` unchanged."""
    p = Path(path)
    if p.suffix.lower() != ".png":
        return p
    mirror = lossless_copy(p)
    if mirror is not None and mirror.exists():     # written by the tools that keep their PNGs off Drive
        return mirror
    best, best_t = (p, p.stat().st_mtime) if p.exists() else (p, None)
    for ext in FALLBACKS:
        q = p.with_suffix(ext)
        if q.exists():
            t = q.stat().st_mtime
            if best_t is None or t > best_t + 60.0:   # files written together (a PNG with its jpg and heic) land within a minute
                best, best_t = q, t
    return best


def exists(path) -> bool:
    return resolve(path).exists()


def open_result(path):
    """PIL image for `path` (use as a context manager, like Image.open)."""
    from PIL import Image
    q = resolve(path)
    if q.suffix.lower() == ".heic":
        _heif()
    return Image.open(q)


def imread(path, flags: int = cv2.IMREAD_COLOR):
    """cv2.imread with the fallback: BGR (or gray) uint8/uint16 array, None when nothing could be read."""
    q = resolve(path)
    if q.suffix.lower() != ".heic":
        return cv2.imread(str(q), flags)
    if not q.exists():
        return None
    with open_result(q) as im:
        gray = flags == cv2.IMREAD_GRAYSCALE
        a = np.asarray(im.convert("L" if gray else "RGB"))
    return a if gray else np.ascontiguousarray(a[..., ::-1])


def read_rgb16(path) -> np.ndarray:
    """HxWx3 RGB uint16 for a 16-bit PNG as stored; an 8-bit fallback (jpg or heic) is scaled by 257 to the same range."""
    a = imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    a = np.ascontiguousarray(a[..., 2::-1][..., :3])
    return a.astype(np.uint16) * 257 if a.dtype == np.uint8 else a


def glob(folder, pattern: str) -> list[Path]:
    """Path.glob that also finds an image whose PNG is not on Drive (pattern ends in .png): the PNG when there is
    one, else its .jpg or .heic. A PNG that only exists in the lossless copy of `folder` counts, and a stem with a
    lossless PNG gives that file (what resolve() returns). Sorted, one path per stem."""
    folder = Path(folder)
    found = {p.relative_to(folder).with_suffix(""): p for p in folder.glob(pattern)}
    if pattern.lower().endswith(".png"):
        for ext in FALLBACKS:
            for p in folder.glob(pattern[:-4] + ext):
                found.setdefault(p.relative_to(folder).with_suffix(""), p)
        mirror = lossless_copy(folder)
        if mirror is not None and mirror.is_dir():
            for p in mirror.glob(pattern):
                rel = p.relative_to(mirror)
                found[rel.with_suffix("")] = p      # the lossless PNG is what resolve() returns for it
    return sorted(found.values(), key=lambda p: p.name)


# -- moving results PNGs off Drive ------------------------------------------------------------------------

class Stash(NamedTuple):
    """Where stash_lossless put a PNG, and which of the three things happened."""
    path: Path
    outcome: str    # "moved", "duplicate" (the lossless copy had the same bytes) or "superseded" (it had different bytes)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def same_bytes(a: Path, b: Path) -> bool:
    return a.stat().st_size == b.stat().st_size and _sha256(a) == _sha256(b)


def _move_verified(src: Path, dst: Path) -> None:
    """Moves src to dst (which must not exist), keeping its mtime. A plain rename first; across volumes a copy to
    dst.part, a sha256 check, the rename of the .part and the mtime, and only then the unlink of src."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    real = dst.parent.resolve() / dst.name      # the target on its own volume, past the data/lossless junction
    try:
        os.replace(src, real)
        return
    except OSError:
        pass
    part = real.with_name(real.name + ".part")
    try:
        shutil.copyfile(src, part)
        if _sha256(src) != _sha256(part):
            raise OSError(f"{src}: the copy at {part} does not match, source kept")
        os.replace(part, real)
        st = src.stat()
        os.utime(real, ns=(st.st_atime_ns, st.st_mtime_ns))
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    src.unlink()


def stash_lossless(png_path) -> Stash:
    """Moves one results PNG off Drive into its lossless copy (data/lossless/<place under results>) and returns
    where it ended up and what happened. The lossless path is never overwritten:

    - no copy there: the PNG is moved ("moved");
    - a copy with the same bytes: the Drive PNG is deleted ("duplicate");
    - a copy with different bytes: the Drive PNG is an older render that was superseded, so it goes to
      data/lossless/_superseded/<place under results> (a numeric suffix when that exists too) ("superseded").

    The source is deleted only once its bytes are confirmed at the destination. A path outside the results
    folder raises ValueError."""
    src = Path(png_path)
    dst = lossless_copy(src)
    if dst is None:
        raise ValueError(f"{src} is not under the results folder {RESULTS}")
    if not src.is_file():
        raise FileNotFoundError(src)
    if not dst.exists():
        _move_verified(src, dst)
        return Stash(dst, "moved")
    if same_bytes(src, dst):
        src.unlink()
        return Stash(dst, "duplicate")
    sup = LOSSLESS / "_superseded" / src.relative_to(RESULTS)
    n = 1
    while sup.exists():
        if same_bytes(src, sup):        # a rerun after an interrupted move: already kept here
            src.unlink()
            return Stash(sup, "superseded")
        n += 1
        sup = sup.with_name(f"{src.stem}_{n}{src.suffix}")
    _move_verified(src, sup)
    return Stash(sup, "superseded")


# -- writing finals ---------------------------------------------------------------------------------------
# Charles, 2026-12-02: the OLED grade goes out as .jpg (q95, 4:4:4) + .heic (q90) and the OLED+HDR as the
# Ultra HDR .jpg; PNGs were eating the Drive. A PNG is written only with --png (or TT_KEEP_PNG=1), for
# debugging. Temp PNGs under ./upscaler/data are not results and are not covered by this.

JPEG_QUALITY = 95
HEIC_QUALITY = 90
KEEP_PNG = os.environ.get("TT_KEEP_PNG") == "1"


class _KeepPng(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        global KEEP_PNG
        KEEP_PNG = True
        setattr(namespace, self.dest, True)


def add_png_flag(ap: argparse.ArgumentParser) -> None:
    """--png on a tool's parser: also write the 16-bit PNG next to the jpg/heic, for debugging."""
    ap.add_argument("--png", nargs=0, action=_KeepPng, default=False,
                    help="also write the 16-bit PNGs to the results folder (debugging; they are off by default)")


def to8(a: np.ndarray) -> np.ndarray:
    """RGB uint8 from uint16 (rounded), uint8 or float 0 to 1."""
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.uint16:
        return ((a.astype(np.uint32) + 128) // 257).astype(np.uint8)
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


APPROVED = "approved.json"


class FinalLocked(RuntimeError):
    """A write that would replace a final Charles approved."""


def locked_names(folder) -> set[str]:
    """The file names in `folder` that approved.json locks (Charles approved them as the final, coordinator
    2026-12-04, after a re-finish could have put gingham's v1 back over the v2 he approved); empty when there's none."""
    import json
    f = Path(folder) / APPROVED
    if not f.is_file():
        return set()
    return set(json.loads(f.read_text(encoding="utf-8")).get("files", {}))


def lock_final(folder, names: list[str], approval: str, provenance: dict | None = None) -> Path:
    """Writes folder/approved.json: each named final's sha256, the date and who approved it and where, plus how
    the file was shown to come from its run (provenance). write_final then refuses to replace those files, and the
    request runner writes a re-finish beside them as a proposal."""
    import hashlib
    import json
    import time
    folder = Path(folder)
    files = {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in names}
    rec = {"files": files, "approval": approval, "locked": time.strftime("%Y-%m-%d %H:%M:%S")}
    if provenance:
        rec["provenance"] = provenance
    dst = folder / APPROVED
    dst.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return dst


def write_final(stem, rgb, exif=None, heic: bool | None = None, png: bool | None = None) -> list[str]:
    """Write RGB (uint16, uint8 or float 0 to 1) as <stem>.jpg (q95, 4:4:4), plus <stem>.heic (q90) when `heic`
    (default: when the stem says oled), plus <stem>.png (16-bit) only when `png` (default: --png / TT_KEEP_PNG).
    Returns the file names written. Raises FinalLocked, writing nothing, when one of them is an approved final
    (locked_names)."""
    from PIL import Image
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    if heic is None:
        heic = "oled" in stem.name.lower()
    if png is None:
        png = KEEP_PNG
    def ext(e: str) -> Path:   # appended, so a dot inside the stem ("v5.1-lora-0.55") survives
        return stem.with_name(stem.name + e)

    want = [ext(".jpg")] + ([ext(".heic")] if heic else []) + ([ext(".png")] if png else [])
    hit = sorted(p.name for p in want if p.name in locked_names(stem.parent))
    if hit:
        raise FinalLocked(f"{stem.parent}: {', '.join(hit)} is an approved final ({APPROVED}); not overwritten")
    names = []
    if png:
        from . import images
        f = rgb.astype(np.float32) / 65535.0 if rgb.dtype == np.uint16 else (rgb.astype(np.float32) / 255.0 if rgb.dtype == np.uint8 else rgb)
        images.write_png16(ext(".png"), f, exif)
        names.append(ext(".png").name)
    im = Image.fromarray(np.ascontiguousarray(to8(rgb)))
    im.save(ext(".jpg"), quality=JPEG_QUALITY, subsampling=0)
    names.append(ext(".jpg").name)
    if heic:
        _heif()
        im.save(ext(".heic"), quality=HEIC_QUALITY)
        names.append(ext(".heic").name)
    return names

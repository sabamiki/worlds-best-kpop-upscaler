"""Phone-sized sheets for the 9 shipped photos of 2026-12-01 (issue #7 item 5). Pillow only, runs anywhere.

    python -I tools/make_phone_sheets.py                 every photo, plus index.html
    python -I tools/make_phone_sheets.py --drive DIR     the upscaler Drive folder (default: TT_DRIVE, else B:)
    python -I tools/make_phone_sheets.py Epsilon            one photo (by its results name), no index

Writes results\\2026-12-01\\phone\\<shipped name>.jpg, one per photo, about 1800 px wide and under
3 MB, so they flick through on a phone straight from Drive:

- top: original, Upscayl and the shipped best (0-BEST\\<name>.jpg, OLED), each fitted to a column
- then face, mouth, hair and background: the same spot in each. Upscayl and best at 100% of their
  own pixels, the original zoomed by plain bicubic to cover the same spot.

Face and mouth boxes are the ones the big contact sheets used (Christmas:
data\\christmas\\sheet\\<M>_boxes.json on GPU-HOST; Epsilon: the regions run_epsilon logged). The hair and
background spots are picked here, as the busiest spot in the original among a few candidates: just
outside the face box on either side for hair, the frame's top corners and side edges for background. The big sheets' own hair box
sits on the hat in the Christmas frames, and their background box on plain sky.
"""

import argparse
import html
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import imgio  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

DRIVE = Path(os.environ.get("TT_DRIVE") or r"./data/photos")
DAY = "2026-12-01"
UPSCALE_POST = ("inbox", "discord", "discord-server", "upscaler", "thread-images-to-upscale")

TILE = 592
GAP = 8
LABEL_H = 34
HEAD_H = 44
WIDTH = 3 * TILE + 4 * GAP
LIMIT = 3_000_000           # issue #7: each sheet under 3 MB
QUALITIES = (92, 88, 82, 76, 70, 64)
BG = (24, 24, 24)
FG = (235, 235, 235)
DIM = (170, 170, 170)
FONT_PATHS = ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
              r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
DETAIL_EDGE = 1024          # the original is shrunk to this long side to score how busy a spot is
FACE_CLEAR = 1.5            # a background spot must stay clear of the face box grown by this factor

# Boxes in the ORIGINAL's pixels: [x0, y0, x1, y1].
CHRISTMAS = {
    # The busiest side edge here is her hand, so background comes from the top corners only.
    "Alpha": dict(face=[685.4, 640.8, 1241.7, 1443.4], mouth=[718.758, 1143.9225, 1019.862, 1361.2675], bg_top=True),
    "Beta": dict(face=[992.8, 702.7, 1596.4, 1455.2], mouth=[1033.7825, 1195.951, 1428.9475, 1348.849]),
    "Gamma": dict(face=[1055.2, 666.2, 1873.7, 1889.2], mouth=[1286.3055, 1419.9825, 1827.0245, 1777.7475]),
    "Delta": dict(face=[954.3, 763.6, 1574.7, 1630.6], mouth=[1045.114, 1387.198, 1471.406, 1515.922]),
    "Epsilon": dict(face=[1008.2, 716.8, 1573.4, 1573.7], mouth=[1217.8345, 1248.852, 1537.6555, 1463.188]),
}
EPSILON = {
    "epsilon-DgXklaTktjD-slide1": dict(face=[1474.5, 1759.3, 1734.7, 2065.9], mouth=[1515.0, 1991.4, 1661.6, 2047.3]),
    "epsilon-DgXklaTktjD-slide2": dict(face=[1264.1, 1541.0, 1494.2, 1914.0], mouth=[1324.2, 1807.7, 1465.4, 1870.3]),
    "epsilon-DgXklaTktjD-slide3": dict(face=[1408.3, 902.3, 1631.5, 1178.9], mouth=[1516.8, 1085.3, 1607.4, 1129.7]),
    # The left of this face box still shows an eye, so hair is fixed to the right side.
    "reddit-i1bsrbpcbr4i1": dict(face=[938.3, 439.1, 1123.1, 695.1], mouth=[927.6, 654.7, 1082.8, 726.5], hair_side="right"),
}
BEST_NAME = {"Alpha": "Alpha_Christmas", "Beta": "Beta_Christmas", "Gamma": "Gamma_Christmas",
             "Delta": "Delta_Christmas", "Epsilon": "Epsilon_Christmas",
             "epsilon-DgXklaTktjD-slide1": "Epsilon_instagram_1", "epsilon-DgXklaTktjD-slide2": "Epsilon_instagram_2",
             "epsilon-DgXklaTktjD-slide3": "Epsilon_instagram_3", "reddit-i1bsrbpcbr4i1": "Epsilon_reddit"}
REGIONS = ("face", "mouth", "hair", "background")


def font(size):
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


F_LABEL, F_HEAD, F_TITLE = font(20), font(24), font(30)


# -- picking the hair and background spots ------------------------------------------------------

def detail_map(orig: Image.Image) -> tuple[np.ndarray, float]:
    """Absolute Laplacian of the original shrunk to DETAIL_EDGE, and the shrink factor."""
    f = min(1.0, DETAIL_EDGE / max(orig.size))
    small = orig.convert("L").resize((max(1, round(orig.width * f)), max(1, round(orig.height * f))), Image.BILINEAR)
    lap = small.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128))
    return np.abs(np.asarray(lap, dtype=np.float32) - 128.0), f


def clamp_center(c, side, W, H):
    """Move a spot's center so a square of side stays inside a W x H frame."""
    x = min(max(c[0], side / 2), W - side / 2)
    y = min(max(c[1], side / 2), H - side / 2)
    return x, y


def busyness(det: np.ndarray, f: float, center, side) -> float:
    x0, y0 = int((center[0] - side / 2) * f), int((center[1] - side / 2) * f)
    x1, y1 = int((center[0] + side / 2) * f), int((center[1] + side / 2) * f)
    patch = det[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
    return float(patch.mean()) if patch.size else 0.0


def overlaps(center, side, box) -> bool:
    x0, y0, x1, y1 = center[0] - side / 2, center[1] - side / 2, center[0] + side / 2, center[1] + side / 2
    return not (x1 <= box[0] or x0 >= box[2] or y1 <= box[1] or y0 >= box[3])


def grow(box, factor):
    cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]
    return [cx - w * factor / 2, cy - h * factor / 2, cx + w * factor / 2, cy + h * factor / 2]


def pick_spots(orig: Image.Image, face, side, hair_side=None, bg_top=False) -> dict:
    """Centers for hair (beside the face, left or right, whichever is busier) and background (the busiest
    corner or side edge clear of the face), each a square of side original pixels."""
    W, H = orig.size
    det, f = detail_map(orig)
    cy = (face[1] + face[3]) / 2
    # Hair: the spot's inner edge on the face box's edge, so no eye or cheek gets in.
    hair_c = [clamp_center((face[0] - side / 2, cy), side, W, H), clamp_center((face[2] + side / 2, cy), side, W, H)]
    if hair_side:
        hair_c = hair_c[1:] if hair_side == "right" else hair_c[:1]
    clear = grow(face, FACE_CLEAR)
    # Background: the top corners and the side edges. The bottom corners are usually the body.
    spots = ((0, 0), (W, 0)) if bg_top else ((0, 0), (W, 0), (0, H / 3), (W, H / 3), (0, H / 2), (W, H / 2))
    bg_c = [clamp_center(c, side, W, H) for c in spots]
    bg_c = [c for c in bg_c if not overlaps(c, side, clear)] or bg_c
    return {"hair": max(hair_c, key=lambda c: busyness(det, f, c, side)),
            "background": max(bg_c, key=lambda c: busyness(det, f, c, side))}


# -- the sheet ----------------------------------------------------------------------------------

def photo_files(drive: Path, name: str):
    res = drive / "results" / DAY
    post = drive.joinpath(*UPSCALE_POST)
    if name in CHRISTMAS:
        orig = next((post / "2026-11").glob(f"*-{name}_Christmas_4K.jpg"))
        folder, boxes = res / "1-christmas", CHRISTMAS[name]
    else:
        orig = next(p for p in (post / "manual").iterdir() if p.stem == name and p.suffix != ".json")
        folder, boxes = res / "2-epsilon", EPSILON[name]
    ups = next((imgio.resolve(u) for u in (folder / f"{name}_upscayl.jpg", folder / f"{name}_upscayl.png") if imgio.exists(u)), None)
    best = res / "0-BEST" / f"{BEST_NAME[name]}.jpg"
    return orig, ups, best, boxes


def load(p: Path) -> Image.Image:
    im = Image.open(p)
    im.load()
    return im if im.mode == "RGB" else im.convert("RGB")


def fit(im: Image.Image, w: int) -> Image.Image:
    return im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)


def label_bar(text, w, f=F_LABEL, color=FG, h=LABEL_H):
    bar = Image.new("RGB", (w, h), BG)
    ImageDraw.Draw(bar).text((6, (h - f.size) // 2 - 1), text, font=f, fill=color)
    return bar


def crop_box(center, scale, W, H, side_out=TILE):
    """A square spot of side_out whole pixels in the best file, kept inside the frame, as a box in the
    original's pixels (so every version maps it by its own scale)."""
    bw, bh = round(W * scale), round(H * scale)
    x0 = int(round(min(max(center[0] * scale - side_out / 2, 0), bw - side_out)))
    y0 = int(round(min(max(center[1] * scale - side_out / 2, 0), bh - side_out)))
    return (x0 / scale, y0 / scale, (x0 + side_out) / scale, (y0 + side_out) / scale)


def build(drive: Path, out: Path, name: str) -> dict:
    orig_p, ups_p, best_p, boxes = photo_files(drive, name)
    orig, best = load(orig_p), load(best_p)
    ups = load(ups_p) if ups_p else None
    W, H = orig.size
    scale = best.width / W
    cols = [("original", orig), ("Upscayl", ups), ("best (OLED, shipped)", best)]
    centers = {r: ((boxes[r][0] + boxes[r][2]) / 2, (boxes[r][1] + boxes[r][3]) / 2) for r in ("face", "mouth")}
    centers.update(pick_spots(orig, boxes["face"], TILE / scale, boxes.get("hair_side"), boxes.get("bg_top", False)))

    blocks = [label_bar(f"{name}  ->  0-BEST/{best_p.name}", WIDTH, F_TITLE, FG, 48),
              label_bar(f"original {W}x{H}, best {best.width}x{best.height} (x{scale:.4g}). Top: whole picture. "
                        "Below: the same spot in each, best and Upscayl at 100%.", WIDTH, F_LABEL, DIM, 30)]

    fulls = [(lab, fit(im, TILE) if im is not None else label_bar("no Upscayl file for this photo", TILE, F_LABEL, DIM, TILE))
             for lab, im in cols]
    row = Image.new("RGB", (WIDTH, LABEL_H + max(t.height for _, t in fulls)), BG)
    for i, (lab, t) in enumerate(fulls):
        x = GAP + i * (TILE + GAP)
        row.paste(label_bar(lab, TILE), (x, 0))
        row.paste(t, (x, LABEL_H))
    blocks.append(row)

    for reg in REGIONS:
        ob = crop_box(centers[reg], scale, W, H)
        blocks.append(label_bar(f"{reg}  (spot {ob[2] - ob[0]:.0f} px wide in the original)", WIDTH, F_HEAD, FG, HEAD_H))
        row = Image.new("RGB", (WIDTH, LABEL_H + TILE), BG)
        for i, (lab, im) in enumerate(cols):
            x = GAP + i * (TILE + GAP)
            if im is None:
                tile, tl = label_bar("none", TILE, F_LABEL, DIM, TILE), "Upscayl"
            else:
                vb = tuple(v * im.width / W for v in ob)
                if i == 0:
                    tile, tl = im.resize((TILE, TILE), Image.BICUBIC, box=vb), f"original, zoomed x{TILE / (ob[2] - ob[0]):.2g}"
                elif im.size == best.size:
                    tile, tl = im.crop(tuple(int(round(v)) for v in vb)), f"{lab.split(' (')[0]}, 100%"
                else:
                    tile, tl = im.resize((TILE, TILE), Image.BICUBIC, box=vb), f"{lab.split(' (')[0]}, resized to match"
            row.paste(label_bar(tl, TILE), (x, 0))
            row.paste(tile, (x, LABEL_H))
        blocks.append(row)

    sheet = Image.new("RGB", (WIDTH, sum(b.height for b in blocks) + GAP * (len(blocks) + 1)), BG)
    y = GAP
    for b in blocks:
        sheet.paste(b, (0, y))
        y += b.height + GAP

    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{BEST_NAME[name]}.jpg"
    tmp = out / f".{target.stem}.tmp.jpg"
    for q in QUALITIES:
        sheet.save(tmp, "JPEG", quality=q, optimize=True, progressive=True)
        if tmp.stat().st_size <= LIMIT:
            break
    tmp.replace(target)
    return {"name": name, "file": target.name, "size": sheet.size, "bytes": target.stat().st_size, "quality": q,
            "scale": scale, "upscayl": ups_p.name if ups_p else None,
            "upscayl_100": bool(ups is not None and ups.size == best.size),
            "spots": {k: [round(v) for v in centers[k]] for k in ("hair", "background")}}


def write_index(out: Path, rows: list[dict]) -> None:
    items = "\n".join(
        f'<li><a href="{html.escape(r["file"])}"><img src="{html.escape(r["file"])}" alt="" loading="lazy"></a>'
        f'<div><a href="{html.escape(r["file"])}">{html.escape(r["file"][:-4])}</a>'
        f'<br><small>{html.escape(r["name"])}, x{r["scale"]:.4g}, {r["bytes"] / 1e6:.1f} MB</small></div></li>'
        for r in rows)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phone sheets {DAY}</title>
<style>
body {{ background:#181818; color:#eee; font-family:-apple-system, system-ui, sans-serif; margin:0; padding:16px; }}
h1 {{ font-size:1.3em; margin:0 0 8px; }}
p {{ color:#aaa; margin:0 0 16px; line-height:1.4; }}
ul {{ list-style:none; padding:0; margin:0; }}
li {{ display:flex; gap:12px; align-items:center; padding:10px 0; border-bottom:1px solid #333; }}
li img {{ width:96px; height:96px; object-fit:cover; object-position:top; border-radius:6px; flex:none; }}
a {{ color:#8cf; font-size:1.1em; }}
small {{ color:#999; }}
</style></head><body>
<h1>Phone sheets, {DAY}</h1>
<p>One sheet per shipped photo. Top row: original, Upscayl, best (OLED, the file in 0-BEST). Then face, mouth, hair and
background: the same spot in each, Upscayl and best at 100%, the original zoomed to match. Tap a sheet and zoom in.</p>
<p><a href="identity.md">identity.md</a> (AdaFace numbers for the shipped files) and <a href="png-error.md">png-error.md</a>.</p>
<ul>
{items}
</ul>
</body></html>
"""
    (out / "index.html").write_text(page, encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", help="results names (Epsilon, epsilon-DgXklaTktjD-slide1, ...); default all")
    p.add_argument("--drive", type=Path, default=DRIVE, help="the upscaler Drive folder")
    args = p.parse_args()
    out = args.drive / "results" / DAY / "phone"
    rows = []
    for n in args.names or list(BEST_NAME):
        r = build(args.drive, out, n)
        print(r, flush=True)
        rows.append(r)
    if not args.names:
        write_index(out, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

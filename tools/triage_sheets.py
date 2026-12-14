"""Phone sheets for the triage check (tools/triage.py calls this). Pillow only, built on tools/make_phone_sheets.py.

One tall JPEG per photo in triage\\check\\sheets\\<short>.jpg, about 1800 px wide and under 3 MB:

- top: the friend's posted copy next to the best copy, each fitted to a column
- then face, hair and background from the best copy at 100% of its pixels
- and, when the best copy isn't the posted one, the same three spots in the posted copy zoomed to match

triage\\check\\index.html lists them with each verdict, the reason, and whether Charles has called it yet.
"""

import html
from pathlib import Path

from PIL import Image

import make_phone_sheets as P

COL = (P.WIDTH - 3 * P.GAP) // 2
REGIONS = ("face", "hair", "background")


def guess_face(w: int, h: int) -> list[float]:
    """No face box from the sort: the usual spot for a portrait's face, the upper middle."""
    return [w * 0.35, h * 0.15, w * 0.65, h * 0.42]


def build(posted_p: Path, best_p: Path, face: list[float] | None, out: Path, title: str, lines: list[str]) -> dict:
    """One sheet. face: the biggest face box in the best copy's pixels, or None. Returns what was written."""
    posted, best = P.load(posted_p), P.load(best_p)
    W, H = best.size
    same = Path(posted_p) == Path(best_p)
    face = face or guess_face(W, H)
    side = min(P.TILE, W, H)
    centers = {"face": ((face[0] + face[2]) / 2, (face[1] + face[3]) / 2)}
    centers.update(P.pick_spots(best, face, side))

    blocks = [P.label_bar(title, P.WIDTH, P.F_TITLE, P.FG, 48)]
    blocks += [P.label_bar(t, P.WIDTH, P.F_LABEL, P.DIM, 30) for t in lines]

    cols = [(f"posted {posted.width}x{posted.height}", posted),
            (f"best copy {W}x{H}" + (" (the posted file)" if same else ""), best)]
    fitted = [(lab, P.fit(im, COL)) for lab, im in cols]
    row = Image.new("RGB", (P.WIDTH, P.LABEL_H + max(t.height for _, t in fitted)), P.BG)
    for i, (lab, t) in enumerate(fitted):
        x = P.GAP + i * (COL + P.GAP)
        row.paste(P.label_bar(lab, COL), (x, 0))
        row.paste(t, (x, P.LABEL_H))
    blocks.append(row)

    def spot_row(label: str, im: Image.Image, scale: float) -> Image.Image:
        r = Image.new("RGB", (P.WIDTH, P.LABEL_H + P.TILE), P.BG)
        for i, reg in enumerate(REGIONS):
            cx, cy = centers[reg]
            x0 = int(round(min(max(cx - side / 2, 0), W - side)))
            y0 = int(round(min(max(cy - side / 2, 0), H - side)))
            box = (x0, y0, x0 + side, y0 + side)
            if scale == 1.0:
                tile = im.crop(box)
            else:
                tile = im.resize((side, side), Image.BICUBIC, box=tuple(v * scale for v in box))
            if side < P.TILE:
                tile = tile.resize((P.TILE, P.TILE), Image.BICUBIC)
            x = P.GAP + i * (P.TILE + P.GAP)
            r.paste(P.label_bar(f"{reg}, {label}", P.TILE), (x, 0))
            r.paste(tile, (x, P.LABEL_H))
        return r

    blocks.append(P.label_bar("best copy at 100%", P.WIDTH, P.F_HEAD, P.FG, P.HEAD_H))
    blocks.append(spot_row("best 100%", best, 1.0))
    if not same:
        blocks.append(P.label_bar("the same spots in the posted copy, zoomed to match", P.WIDTH, P.F_HEAD, P.FG, P.HEAD_H))
        blocks.append(spot_row(f"posted x{W / posted.width:.2g}", posted, posted.width / W))

    sheet = Image.new("RGB", (P.WIDTH, sum(b.height for b in blocks) + P.GAP * (len(blocks) + 1)), P.BG)
    y = P.GAP
    for b in blocks:
        sheet.paste(b, (0, y))
        y += b.height + P.GAP
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.tmp.jpg")
    for q in P.QUALITIES:
        sheet.save(tmp, "JPEG", quality=q, optimize=True, progressive=True)
        if tmp.stat().st_size <= P.LIMIT:
            break
    tmp.replace(out)
    return {"file": out.name, "bytes": out.stat().st_size, "size": sheet.size}


def write_index(check_dir: Path, rows: list[dict]) -> None:
    """rows: {short, sheet, verdict, why, status}. Waiting ones first."""
    rows = sorted(rows, key=lambda r: (not r["status"].startswith("waiting"), r["short"]))
    items = "\n".join(
        f'<li><a href="sheets/{html.escape(r["sheet"])}"><img src="sheets/{html.escape(r["sheet"])}" alt="" '
        f'loading="lazy"></a><div><a href="sheets/{html.escape(r["sheet"])}">{html.escape(r["short"])}</a> '
        f'<b>{html.escape(r["verdict"])}</b><br><small>{html.escape(r["why"])}</small><br>'
        f'<em>{html.escape(r["status"])}</em></div></li>'
        for r in rows)
    waiting = sum(r["status"].startswith("waiting") for r in rows)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Triage check</title>
<style>
body {{ background:#181818; color:#eee; font-family:-apple-system, system-ui, sans-serif; margin:0; padding:16px; }}
h1 {{ font-size:1.3em; margin:0 0 8px; }}
p {{ color:#aaa; margin:0 0 16px; line-height:1.4; }}
ul {{ list-style:none; padding:0; margin:0; }}
li {{ display:flex; gap:12px; align-items:center; padding:10px 0; border-bottom:1px solid #333; }}
li img {{ width:96px; height:96px; object-fit:cover; object-position:top; border-radius:6px; flex:none; }}
a {{ color:#8cf; font-size:1.1em; }}
small {{ color:#999; }}
em {{ color:#fc8; font-style:normal; }}
</style></head><body>
<h1>Triage check: {waiting} waiting for you</h1>
<p>These requests look big and clean enough to hand over without upscaling, or sit just under the line.
Each photo in this folder is the best copy we have. Drag it into <b>great</b> (hand it over as it is) or
<b>upscale</b> (it still needs work). The hourly run picks up your call, and your call always beats the line.</p>
<p>Each sheet: the posted copy next to the best copy, then face, hair and background from the best copy at 100%.</p>
<ul>
{items}
</ul>
</body></html>
"""
    tmp = Path(check_dir) / ".index.html.tmp"
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(Path(check_dir) / "index.html")

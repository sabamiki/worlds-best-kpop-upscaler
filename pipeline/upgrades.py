"""Better copies of inbox photos: X originals found by their media ID (inbox-upgraded\\x-orig\\,
tools/fetch_x_originals.py) and originals found by reverse image search (inbox-upgraded\\web\\,
tools/find_web_originals.py).

Each download job saves the better file with a sidecar `<saved name>.json` whose `inbox_file` is
the inbox copy's path relative to the Drive root. community archive copies were squashed to JPEG q60,
and the originals carry up to 14x the data, often more pixels. A web original can be a crop of
the inbox copy or show more around it (the sidecar's `crop_box`). When both folders have one for
the same photo, the one with more pixels wins, then the one with more bytes.

Wherever an upgrade exists, the sort reads the original instead of the inbox copy: face
extraction, the reference gates and ranking, and the copy that goes into a member folder.
Each squashed copy and its original also make a real before-and-after pair, which
write_real_pairs() lists in _index\\real_pairs.csv.

Pure file reading, no GPU.
"""

import csv
import json
import os
from pathlib import Path

X_ORIG = ("inbox-upgraded", "x-orig")
WEB = ("inbox-upgraded", "web")
FOLDERS = (X_ORIG, WEB)
REPORT = "report.csv"
PAIR_COLUMNS = ["squashed", "original", "media_id", "post", "old_px", "new_px", "old_bytes", "new_bytes",
                "data_ratio", "verdict", "similarity", "source", "crop_box"]


def x_orig_dir(drive: Path) -> Path:
    return Path(drive).joinpath(*X_ORIG)


def report_ready(drive: Path) -> bool:
    """True once the download job has written report.csv, which it does when it finishes."""
    return (x_orig_dir(drive) / REPORT).is_file()


def is_upgrade(meta: dict) -> bool:
    """The sidecar says the saved file is better than the inbox copy (more pixels or more data)."""
    return str(meta.get("verdict") or "").lower().startswith("upgrade")


def _rank(u: dict) -> tuple[int, int]:
    """(pixels, bytes) of a saved upgrade, for picking the best one when two folders have the same photo."""
    m = u["meta"]
    try:
        w, h = (int(v) for v in str(m.get("new_px") or "").lower().split("x"))
        px = w * h
    except ValueError:
        px = 0
    try:
        nbytes = int(m.get("new_bytes") or 0)
    except (TypeError, ValueError):
        nbytes = 0
    return px, nbytes


def load_upgrades(drive: Path) -> dict[str, dict]:
    """Inbox path (as str, the key the extraction caches use) -> {"path", "meta", "source"} for every saved upgrade.

    Reads every folder in FOLDERS. A sidecar whose saved file is missing, or whose verdict isn't an
    upgrade, is skipped. When more than one folder has an upgrade for a photo, the best one wins.
    """
    out = {}
    for parts in FOLDERS:
        folder = Path(drive).joinpath(*parts)
        if not folder.is_dir():
            continue
        for side in sorted(folder.glob("*.json")):
            try:
                meta = json.loads(side.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(meta, dict) or not meta.get("inbox_file") or not meta.get("saved"):
                continue
            saved = folder / meta["saved"]
            if not is_upgrade(meta) or not saved.is_file():
                continue
            inbox = str(Path(drive).joinpath(*Path(str(meta["inbox_file"]).replace("\\", "/")).parts))
            cand = {"path": str(saved), "meta": meta, "source": parts[-1]}
            if inbox not in out or _rank(cand) > _rank(out[inbox]):
                out[inbox] = cand
    return out


def _ratio(meta: dict) -> str:
    try:
        return f"{int(meta['new_bytes']) / int(meta['old_bytes']):.2f}"
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return ""


def write_real_pairs(upgrades: dict[str, dict], path: Path) -> int:
    """_index\\real_pairs.csv: one row per upgrade (the squashed inbox copy, the original). Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=PAIR_COLUMNS)
        w.writeheader()
        for inbox in sorted(upgrades):
            u = upgrades[inbox]
            m = u["meta"]
            w.writerow({"squashed": inbox, "original": u["path"], "media_id": m.get("media_id", ""),
                        "post": m.get("post", ""), "old_px": m.get("old_px", ""), "new_px": m.get("new_px", ""),
                        "old_bytes": m.get("old_bytes", ""), "new_bytes": m.get("new_bytes", ""),
                        "data_ratio": _ratio(m), "verdict": m.get("verdict", ""),
                        "similarity": m.get("similarity", m.get("score", "")), "source": u.get("source", ""),
                        "crop_box": " ".join(str(v) for v in m.get("crop_box") or [])})
    os.replace(tmp, path)
    return len(upgrades)

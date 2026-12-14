r"""Regression check against the bar (Charles, 2026-12-02, on Delta's full-body v7b: "if the material were fixed,
is perfect, and now the bar"). A new result for the bar's photo must match the bar everywhere except the clothing (and
the fur trim the parse puts in hair next to it), which the material fix is allowed to change and which must pass the
repeating-pattern check instead, the bokeh, which is kept as the original has it since (whole_frame.keep_bokeh), and the face, which moved to the
0.35 local mix after the bar.

    python -I tools/bar_check.py [RESULT]

With no RESULT it first composes the bar's photo with the code as it is now (flux_v7's body_compose, body_tex, CPU,
a minute or two) into data/bar/check/, so the default always checks the current code, not a file left over from an
older build (the 2026-12-02 <name>_v7b_tex.png predates the 2026-12-03 option B bar and failed it). Nothing goes to
the results folder.

Prints the mean and 99th percentile absolute difference outside the clothing, and passes under the recipe's
bar.tolerance. Writes <result stem>_bar.json next to the result.
"""
import json
import os
import shutil
import sys
import types
from pathlib import Path

import cv2
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # a CPU check: the compose never touches the card
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import flux_v7 as F  # noqa: E402


def compose_now(name: str) -> Path:
    """The bar photo's v7b (body_tex) composed by the current code into data/bar/check/: flux_v7 writes its results
    into F.OUT, so its saves to F.OUT go to that folder instead and its copy to the final folder is skipped."""
    out = ROOT / "data" / "bar" / "check"
    out.mkdir(parents=True, exist_ok=True)
    real = Path(F.OUT)

    def redir(p):
        return out / Path(p).name if Path(p).parent == real else Path(p)
    s16, jd = F.V.save16, F.V.jdump
    F.V.save16 = lambda p, a: s16(redir(p), a)
    F.V.jdump = lambda p, d, *a, **k: jd(redir(p), d, *a, **k)
    F.shutil = types.SimpleNamespace(copy2=lambda *a, **k: None)
    F.BODY_PROFILE, F.BODY_ONLY = "body_tex", [name]
    try:
        F.stage_body_compose()
    finally:
        F.V.save16, F.V.jdump, F.shutil = s16, jd, shutil
    return out / f"{name}_v7b_tex.png"


def main() -> int:
    rc = F.recipe()
    bar = rc["bar"]
    name = bar["name"]
    res = F.V.local(Path(sys.argv[1])) if len(sys.argv) > 1 else compose_now(name)
    a, b = F.V.read01(res), F.V.read01(Path(bar["path"]))
    H, W = b.shape[:2]
    rg = F.body_regions(name, W // 4, H // 4, keys=("clothing", "hair"))
    cl = (rg["clothing"] > 0.3).astype(np.uint8)
    near = cv2.dilate(cl, np.ones((15, 15), np.uint8))
    free = np.maximum(cl, (rg.get("hair", 0 * rg["clothing"]) > 0.3).astype(np.uint8) * near)
    free = cv2.dilate(free, np.ones((9, 9), np.uint8))   # a margin for the clothing's own blend edge
    rp = Path(rc["crop"]["regions"].format(name=name))
    if rp.exists():   # the bokeh may differ too: it's kept from the base at the input's resolution since the bar
        with np.load(rp) as z:
            if "bokeh" in z.files:
                bk = cv2.resize((z["bokeh"] > 0.05).astype(np.uint8), (free.shape[1], free.shape[0]), interpolation=cv2.INTER_NEAREST)
                free = np.maximum(free, cv2.dilate(bk, np.ones((9, 9), np.uint8)))
    keep = cv2.resize(1 - free, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    # the face may differ too: Charles moved every face to the 0.35 local mix after the bar (about 23:00); the bar
    # keeps the body, the skin and the hair. The face is v7's paste region, grown by its feather.
    rec7 = json.loads((F.WORK / name / "redraw.json").read_text(encoding="utf-8"))
    g = {**rec7["geometry"], "lm5": F.frame_geometry(name, W, H, rc)["lm5"]}
    x, y, s = g["xys"]
    fm = np.zeros((H, W), np.uint8)
    fm[y:y + s, x:x + s] = (F.ellipse_mask(g, rc) > 0.01).astype(np.uint8)
    keep &= cv2.dilate(fm, np.ones((25, 25), np.uint8)) == 0
    d = np.abs(a - b).max(-1)[keep]
    rec = {"result": str(res), "bar": bar["path"], "mean": round(float(d.mean()), 5),
           "p99": round(float(np.percentile(d, 99)), 5), "tolerance": bar["tolerance"]}
    rec["ok"] = rec["mean"] <= bar["tolerance"]["mean"] and rec["p99"] <= bar["tolerance"]["p99"]
    res.with_name(res.stem + "_bar.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"bar check {res.name}: outside the clothing mean {rec['mean']:.4f}, p99 {rec['p99']:.4f} "
          f"({'PASS' if rec['ok'] else 'FAIL'}; tolerance {bar['tolerance']})")
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

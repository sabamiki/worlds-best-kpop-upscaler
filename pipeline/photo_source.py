"""One answer to "where is this photo's stuff" for both layouts the tools meet, without editing flux_lora_v5.py or the request code.

    v7 layout       data\\v7\\<name>\\ (base_dat2.png, body\\parse.npz) plus outputs\\refs-run\\<name>\\prep.json, read through
                    flux_lora_v5.photo(): the nine priority photos, the Christmas five and photo 6.
    request layout  data\\request\\<name>\\v7\\ (prep.json from the request runner, masks.npz, base.png once the card stage ran)
                    and the body parse in the job's own body\\ folder or in data\\judge\\parse\\<name>\\body\\ (tools/judge.py parse).
                    The 15 held-out test photos (configs/evalset.json) are named rq-<short>.

resolve(name) returns a PhotoSource with what the one-canvas tools and the prompt form need: the base frame (its path and size,
even before it exists), the input photo, the body parse, the faces and the five landmarks of the main face (input pixels), the
girl's name when she was identified, and `missing`, the plain list of what a real draw still lacks. CPU only; nothing is written.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V7 = ROOT / "data" / "v7"
REQUEST = ROOT / "data" / "request"
JUDGE_PARSE = ROOT / "data" / "judge" / "parse"
FORMS = ROOT / "data" / "prompt_form"


@dataclass
class PhotoSource:
    name: str
    layout: str                       # "v7" or "request"
    frame: tuple[int, int]            # the base frame's size (W, H), measured from the file when it exists, else input x scale
    scale: float                      # frame pixels per input pixel
    base_path: Path                   # the 4x base frame (may not exist yet)
    input_path: Path | None           # the photo as given (jpg/png/npy)
    input_size: tuple[int, int]       # (W, H) of the input
    parse_path: Path | None           # body parse npz, None when none was made
    landmarks: np.ndarray | None      # (5, 2) of the main face, input pixels
    faces: list = field(default_factory=list)
    girl: str | None = None
    missing: list = field(default_factory=list)

    @property
    def base_exists(self) -> bool:
        return self.base_path.exists()

    def parse(self) -> dict:
        """The body parse's masks as bool arrays (at a quarter of the frame)."""
        if self.parse_path is None:
            raise FileNotFoundError(f"{self.name}: no body parse (tools/judge.py parse, or tools/body_parse.py)")
        with np.load(self.parse_path) as z:
            return {k: z[k].astype(bool) for k in z.files}

    def input_rgb(self) -> np.ndarray:
        """The input photo as float32 RGB 0..1."""
        if self.layout == "v7":
            import flux_lora_v5 as V
            return np.ascontiguousarray(V.read_input(V.photo(self.name, V.recipe()))[..., :3], np.float32)
        import cv2
        from pipeline import imgio
        a = imgio.imread(self.input_path, cv2.IMREAD_UNCHANGED)
        if a is None:
            raise FileNotFoundError(self.input_path)
        return np.ascontiguousarray(a[..., 2::-1][..., :3]).astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)

    def base_or_standin(self) -> tuple[np.ndarray, bool]:
        """(the base frame, False) when it exists. Otherwise the input enlarged to the frame's size by bicubic resize, and
        True: good enough to plan a dry run (the grey guide of the mask filter and the frame's shape) and nothing else."""
        import cv2
        if self.base_exists:
            import flux_lora_v5 as V
            return V.read01(self.base_path)[..., :3], False
        img = self.input_rgb()
        return np.clip(cv2.resize(img, self.frame, interpolation=cv2.INTER_CUBIC), 0, 1), True

    def eye_distance(self) -> float | None:
        """The eye distance in frame pixels from the landmarks (the number the draw-scale rule reads)."""
        if self.landmarks is None:
            return None
        lm = np.asarray(self.landmarks, float)
        return float(np.hypot(*(lm[1] - lm[0]))) * self.scale

    def form_path(self) -> Path:
        return FORMS / self.name / "form.json"


def _png_size(p: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(p) as im:
        return im.size


def resolve(name: str) -> PhotoSource:
    """The photo's source, from whichever layout holds it. Raises FileNotFoundError naming both places when neither does."""
    prep_v7 = ROOT / "outputs" / "refs-run" / name / "prep.json"
    if (V7 / name).exists() and (prep_v7.exists() or name == "Gamma_request"):
        return _from_v7(name)
    if (REQUEST / name / "v7" / "prep.json").exists():
        return _from_request(name)
    raise FileNotFoundError(f"{name}: not a v7 photo (data\\v7\\{name} with outputs\\refs-run\\{name}\\prep.json) and not a request job "
                            f"(data\\request\\{name}\\v7\\prep.json)")


def _from_v7(name: str) -> PhotoSource:
    import flux_lora_v5 as V
    p = V.photo(name, V.recipe())
    base = V7 / name / "base_dat2.png"
    parse = V7 / name / "body" / "parse.npz"
    w1, h1 = p["stage1_size"]
    frame = _png_size(base) if base.exists() else (w1 * 4, h1 * 4)
    src = PhotoSource(name, "v7", frame, frame[0] / float(w1), base, Path(p["input"]), (int(w1), int(h1)), parse if parse.exists() else None,
                      np.asarray(p["landmarks"], float), [], p["member"])
    src.missing = [m for m, ok in (("the DAT2 base (base_dat2.png)", base.exists()), ("the body parse", parse.exists()),
                                   ("the prompt form (tools/prompt_form.py tag)", src.form_path().exists())) if not ok]
    return src


def _from_request(name: str) -> PhotoSource:
    work = REQUEST / name / "v7"
    prep = json.loads((work / "prep.json").read_text(encoding="utf-8"))
    w1, h1 = prep["size"]
    scale = float(prep.get("scale", 1))
    base = work / "base.png"
    frame = _png_size(base) if base.exists() else (int(round(w1 * scale)), int(round(h1 * scale)))
    parse = next((q for q in (work / "body" / "parse.npz", JUDGE_PARSE / name / "body" / "parse.npz") if q.exists()), None)
    faces = prep.get("faces", [])
    main = max(faces, key=lambda f: f.get("width_px", 0)) if faces else None
    girl = main["ident"]["member"] if main and main.get("ident", {}).get("status") == "member" else None
    start = Path(prep["start"])
    src = PhotoSource(name, "request", frame, frame[0] / float(w1), base, start if start.exists() else None, (int(w1), int(h1)), parse,
                      np.asarray(main["lm5"], float) if main else None, faces, girl)
    body = prep.get("body", {})
    src.missing = [m for m, ok in (("the DAT2 base (base.png: the card stage of tools/request_v7.py)", base.exists()),
                                   ("the input file (the start file is not on disk)", start.exists()),
                                   ("the body parse (tools/judge.py parse)", parse is not None),
                                   ("the material tags (tools/request_v7.py prep)", (work / "body" / "materials.json").exists()),
                                   ("the prompt form (tools/prompt_form.py tag)", src.form_path().exists()),
                                   ("a named girl (the face was not identified as a member)", girl is not None),
                                   ("a body pass (the router says the body does not run)", body.get("run", True))) if not ok]
    return src

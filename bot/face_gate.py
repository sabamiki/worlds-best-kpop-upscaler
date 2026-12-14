"""The finder bot's free check before a search: is there a face, and is it one of the five? (issue #18)

Charles's call (2026-12-01): no face means no search (memes, food, cars, games, anime, text screenshots
never reach Google). A face that isn't one of the five gets an off_gallery roast; it first cost two searches,
then Charles brought it back to one the same evening.

It runs on the CPU, because the overnight jobs hold the GPU for hours (pipeline/gpu_lock.py): insightface's
SCRFD-10G finds faces and ArcFace (w600k_r50) embeds them, the same two ONNX files the sort uses, and each
face is compared with the sort's ArcFace centroid for each member (data/refs/centroids.npz,
"<member>.centroid_arc"). A face at GALLERY_FLOOR or above against its closest member counts as her. On the
sort's 567 cached faces (nearly all GROUP), 440 score 0.6 or more and only a handful fall between 0.25 and 0.4.

Where the models or centroids aren't there (the Mac), the gate is off: every picture goes through at the
normal cost, and the log says so once.
"""

import io
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MEMBERS = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon")
MODELS = Path(os.environ.get("TT_MODELS") or r"./upscaler\models")
CENTROIDS = Path(os.environ.get("TT_CENTROIDS") or r"./upscaler\data\refs\centroids.npz")
GALLERY_FLOOR = 0.40       # ArcFace cosine against the closest member's centroid
DET_SCORE = 0.5         # SCRFD confidence for a face to count
MIN_FACE_PX = 24        # narrower faces (a crowd in the background) don't count
DETECT_EDGE = 1280      # detection runs on a copy no bigger than this


@dataclass
class GateResult:
    on: bool                  # False when the gate is off (no models here)
    faces: int = 0
    member: str | None = None # the five's closest member, when the best face clears GALLERY_FLOOR
    score: float = 0.0        # the best face's cosine against its closest member
    person: bool | None = None  # with no face: True when bot/person_gate.py found a person (a back view, a side profile), False when it found none, None when it couldn't say

    @property
    def no_face(self) -> bool:
        return self.on and self.faces == 0

    @property
    def no_person(self) -> bool:
        """No face and the person check found no person either: refused, nothing spent (when it couldn't say, it searches)."""
        return self.no_face and self.person is False

    @property
    def strayed(self) -> bool:
        """A face that isn't one of the five: an off_gallery roast, at the normal cost (Charles, 2026-12-01)."""
        return self.on and self.faces > 0 and not self.member


class FaceGate:
    def __init__(self, models: Path = MODELS, centroids: Path = CENTROIDS, floor: float = GALLERY_FLOOR, log=print):
        self.det_file = Path(models) / "faces" / "insightface" / "models" / "buffalo_l" / "det_10g.onnx"
        self.arc_file = Path(models) / "faces" / "insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"
        self.centroids_file = Path(centroids)
        self.floor = floor
        self.log = log
        self._det = self._arc = None
        self._cent: dict[str, np.ndarray] = {}
        self.on = all(p.is_file() for p in (self.det_file, self.arc_file, self.centroids_file))
        if not self.on:
            log("face gate: off (no face models or centroids here), so every picture costs one search")

    def _load(self):
        if self._det is not None:
            return
        import onnxruntime as ort
        from insightface.model_zoo.scrfd import SCRFD
        cpu = ["CPUExecutionProvider"]
        det_sess = ort.InferenceSession(str(self.det_file), providers=cpu)
        self._det = SCRFD(model_file=str(self.det_file), session=det_sess)
        self._det.prepare(-1, input_size=(640, 640), det_thresh=DET_SCORE)
        self._arc = ort.InferenceSession(str(self.arc_file), providers=cpu)
        z = np.load(self.centroids_file)
        for m in MEMBERS:
            v = np.asarray(z[f"{m}.centroid_arc"], dtype=np.float64)
            self._cent[m] = v / (np.linalg.norm(v) or 1.0)

    def check(self, data: bytes) -> GateResult:
        if not self.on:
            return GateResult(False)
        try:
            self._load()
        except Exception as e:  # noqa: BLE001  (a broken install shouldn't stop the bot: gate off)
            self.on = False
            self.log(f"face gate: off, the models didn't load: {type(e).__name__}: {e}")
            return GateResult(False)
        from insightface.utils.face_align import norm_crop
        with Image.open(io.BytesIO(data)) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        h, w = rgb.shape[:2]
        f = min(1.0, DETECT_EDGE / max(h, w))
        small = rgb if f == 1.0 else np.asarray(Image.fromarray(rgb).resize((round(w * f), round(h * f)), Image.LANCZOS))
        bboxes, kpss = self._det.detect(np.ascontiguousarray(small[..., ::-1]), input_size=(640, 640))
        best_m, best_s, n = None, -1.0, 0
        for box, kps in zip(bboxes if bboxes is not None else [], kpss if kpss is not None else []):
            if box[4] < DET_SCORE or (box[2] - box[0]) / f < MIN_FACE_PX:
                continue
            n += 1
            face = norm_crop(rgb, np.asarray(kps, dtype=np.float32) / f, image_size=112)   # RGB, like the sort's
            x = ((face.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
            v = self._arc.run(None, {self._arc.get_inputs()[0].name: x})[0][0].astype(np.float64)
            v /= np.linalg.norm(v) or 1.0
            m, s = max(((m, float(v @ c)) for m, c in self._cent.items()), key=lambda kv: kv[1])
            if s > best_s:
                best_m, best_s = m, s
        return GateResult(True, n, best_m if best_s >= self.floor else None, round(max(best_s, 0.0), 3))

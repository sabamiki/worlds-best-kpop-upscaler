"""Stage 3: find, align and restore faces (research.md section 1, stage 3).

- Detection: facexlib RetinaFace ResNet50 and insightface SCRFD-10G, both on
  the stage 1 image, unioned. Boxes that overlap enough are one face.
- Alignment: the 512 FFHQ 5-point template from facexlib, cropped from the
  stage 1 image. Never from the upscaled frame, so the restorer sees real
  pixels and not invented texture.
- Size gate on the face box width in stage 1 pixels.
- restore_face() is the only place the restorer is chosen.
"""

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
import torch

from . import gpu, loaders, measure, paths

DET_SCORE_MIN = 0.6           # research.md 3.2: keep detections scoring 0.6 or higher
SAME_FACE_IOU = 0.4           # starting value, tune on real photos. Boxes overlapping this much are one face
MIN_FACE_PX = 16              # starting value, tune on real photos. Narrower boxes are ignored
DETECT_MAX_EDGE = 1600        # RetinaFace runs on a copy no bigger than this (it runs at full size otherwise)
SCRFD_INPUT = (640, 640)

RESTORE_FULL_BELOW = 256      # starting value, tune in the sweep. Face box narrower than this: full restore
RESTORE_BLEND_BELOW = 512     # fixed by the 512 restorers. 256 to 512: restore, then blend
BLEND_OPACITY = 0.5           # starting value, tune in the sweep. Opacity for the 256 to 512 band

CODEFORMER_FIDELITY = 0.7     # research.md: CodeFormer with fidelity 0.7 and up

# facexlib's 5 landmarks for FFHQ faces at 512 x 512: left eye, right eye, nose, mouth left, mouth right.
FFHQ_TEMPLATE_512 = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                              [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float32)
BORDER_GRAY = (132 / 255, 133 / 255, 135 / 255)  # facexlib's padding gray, in RGB


@dataclass
class Face:
    index: int
    box: list                      # x1, y1, x2, y2 in stage 1 pixels
    score: float
    landmarks: list                # 5 x [x, y] in stage 1 pixels
    landmark_source: str
    detectors: dict = field(default_factory=dict)  # detector name -> score
    width_px: float = 0.0          # box width in stage 1 pixels, what the size gate reads
    gate: str = ""                 # "restore", "restore_blend" or "skip"
    opacity: float = 1.0
    affine: list | None = None     # 2x3, stage 1 pixels -> aligned 512 pixels
    sharpness_aligned: float | None = None  # Laplacian variance of the aligned crop

    def to_dict(self) -> dict:
        return asdict(self)


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _to_bgr8(rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1])


def detect(rgb: np.ndarray, rec=None) -> tuple[list[Face], dict]:
    """Both detectors on the stage 1 image, unioned. rgb: HxWx3 float32 in [0, 1]."""
    bgr = _to_bgr8(rgb)
    h, w = bgr.shape[:2]
    shrink = min(1.0, DETECT_MAX_EDGE / max(h, w))
    small = cv2.resize(bgr, (round(w * shrink), round(h * shrink)), interpolation=cv2.INTER_AREA) if shrink < 1 else bgr

    found = []  # (detector, score, box, landmarks)
    retina = loaders.load_retinaface("cuda")
    with torch.inference_mode():
        dets = retina.detect_faces(small, conf_threshold=DET_SCORE_MIN)
    del retina
    for d in dets:
        found.append(("retinaface", float(d[4]), d[:4] / shrink, d[5:15].reshape(5, 2) / shrink))
    gpu.free_gpu()

    scrfd = loaders.load_scrfd(DET_SCORE_MIN, SCRFD_INPUT)
    boxes, kps = scrfd.detect(bgr, input_size=SCRFD_INPUT)
    if rec is not None:
        rec.read_smi()
    del scrfd
    for i, b in enumerate(boxes):
        found.append(("scrfd", float(b[4]), b[:4], kps[i] if kps is not None else None))

    # Union with an IoU merge. RetinaFace's landmarks win when both found a face,
    # because the FFHQ template and CodeFormer were built around them.
    faces: list[dict] = []
    for name, score, box, lm in sorted(found, key=lambda f: (f[0] != "retinaface", -f[1])):
        if score < DET_SCORE_MIN or lm is None or box[2] - box[0] < MIN_FACE_PX:
            continue
        match = next((f for f in faces if _iou(f["box"], box) >= SAME_FACE_IOU), None)
        if match is None:
            faces.append({"box": box, "score": score, "landmarks": lm, "landmark_source": name, "detectors": {name: score}})
        else:
            match["detectors"][name] = max(score, match["detectors"].get(name, 0.0))
            match["score"] = max(match["score"], score)

    out = []
    for i, f in enumerate(sorted(faces, key=lambda f: f["box"][0])):
        width = float(f["box"][2] - f["box"][0])
        if width < RESTORE_FULL_BELOW:
            gate, opacity = "restore", 1.0
        elif width < RESTORE_BLEND_BELOW:
            gate, opacity = "restore_blend", BLEND_OPACITY
        else:
            gate, opacity = "skip", 0.0
        out.append(Face(index=i, box=[round(float(v), 2) for v in f["box"]], score=round(f["score"], 4),
                        landmarks=np.round(f["landmarks"], 2).tolist(), landmark_source=f["landmark_source"],
                        detectors={k: round(v, 4) for k, v in f["detectors"].items()},
                        width_px=round(width, 1), gate=gate, opacity=opacity))
    info = {"retinaface": int(sum(1 for f in found if f[0] == "retinaface")),
            "scrfd": int(sum(1 for f in found if f[0] == "scrfd")),
            "merged": len(out), "det_score_min": DET_SCORE_MIN, "same_face_iou": SAME_FACE_IOU,
            "retinaface_ran_at_scale": round(shrink, 4)}
    return out, info


def align(rgb: np.ndarray, face: Face) -> np.ndarray:
    """Crop the face from the stage 1 image onto the 512 FFHQ template. Stores the affine on face."""
    lm = np.asarray(face.landmarks, dtype=np.float32)
    affine = cv2.estimateAffinePartial2D(lm, FFHQ_TEMPLATE_512, method=cv2.LMEDS)[0]
    face.affine = affine.tolist()
    crop = cv2.warpAffine(np.ascontiguousarray(rgb, dtype=np.float32), affine, (512, 512),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=BORDER_GRAY)
    face.sharpness_aligned = measure.sharpness(measure.gray255(crop))
    return crop


# -- the restorer ------------------------------------------------------------------

_restorer: dict = {}


FLUX_STEPS, FLUX_CFG, FLUX_SEED = 20, 4.0, 1183178576   # issue 6 settings (Charles, 2026-12-01)


def restorer_info(restorer: str = "codeformer") -> dict:
    if restorer == "flux":
        return {"restorer": "flux-restoration (ComfyUI-Flux-FaceIR)", "steps": FLUX_STEPS, "cfg": FLUX_CFG,
                "seed": FLUX_SEED, "references_used": True}
    return {"restorer": "CodeFormer", "file": str(paths.CODEFORMER), "fidelity": CODEFORMER_FIDELITY,
            "runner": "spandrel_extra_arches", "dtype": "float32", "references_used": False}


def restore_face(aligned_512_rgb: np.ndarray, references=None, restorer: str = "codeformer", **flux_args) -> np.ndarray:
    """The ONLY place the face restorer is chosen. 512x512x3 float32 RGB in [0, 1] in and out.

    restorer="codeformer" (the default, blind, fidelity 0.7) ignores references.
    restorer="flux" runs flux-restoration through a ComfyUI that must already be
    running (face_flux.restore_face_flux), with references as a list of up to 3
    aligned 512 RGB faces. flux_args go to restore_face_flux (steps, cfg, seed,
    client, info). The default stays CodeFormer until the issue 6 comparison is
    decided; tools\\run_refs.py uses "flux".
    """
    if restorer == "flux":
        from . import face_flux
        args = {"steps": FLUX_STEPS, "cfg": FLUX_CFG, "seed": FLUX_SEED, **flux_args}
        return face_flux.restore_face_flux(aligned_512_rgb, list(references or []), **args)
    if restorer != "codeformer":
        raise ValueError(f"unknown restorer {restorer!r}")
    model = _restorer.get("codeformer")
    if model is None:
        model = loaders.load_spandrel(paths.CODEFORMER).to("cuda", dtype=torch.float32)
        _restorer["codeformer"] = model
    x = loaders.to_nchw(aligned_512_rgb).to("cuda") * 2.0 - 1.0  # CodeFormer works in [-1, 1]
    with torch.inference_mode():
        y = model.model(x, weight=CODEFORMER_FIDELITY)[0]
    return loaders.to_hwc((y.clamp(-1, 1) + 1.0) / 2.0)


def release_restorer() -> None:
    _restorer.clear()
    gpu.free_gpu()

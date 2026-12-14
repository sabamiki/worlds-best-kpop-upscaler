"""Stage 5: identity and no-reference quality scores (research.md section 1, stage 5, and section 5.2).

Identity: AdaFace IR101 (CVLFace upload), read from model.safetensors only,
with the loader from docs/review/adaface.md section 5. Input: a 112 px face
aligned with insightface's 5-point ArcFace template, RGB, scaled to [-1, 1].
Output: a 512-number vector, L2-normalized before the cosine.

This is plumbing only. There is NO identity gate here yet. Two things have to
be settled on real faces of the members first:
- channel order: the CVLFace folder says RGB, the original AdaFace release
  says BGR, and the wrong one quietly lowers every score;
- alignment: nothing in the AdaFace folder aligns faces, so the ArcFace
  template used here is our choice, not theirs.
Until then the cosine numbers are recorded, never acted on.

No-reference scores come from pyiqa with every checkpoint read from
models\\eval (offline.patch_pyiqa maps pyiqa's URLs to our files).
"""

import cv2
import numpy as np
import torch
from torch import nn

from . import gpu, loaders, offline, paths

# Metrics pyiqa can't run here, and why. Checked against pyiqa 0.1.17's source.
SKIPPED_METRICS = {
    "topiq_nr": "its checkpoint cfanet_nr_koniq_res50-9a73138b.pth isn't in models\\eval (never on the download list)",
    "afine": "loads CLIP ViT-B-32.pt with torch.jit.load (archs/afineclip_model.py:159); TorchScript waits for Charles's yes",
    "clipiqa": "loads CLIP RN50.pt with torch.jit.load (archs/clip_model.py:132); TorchScript waits for Charles's yes",
    "clipiqa+": "same CLIP RN50.pt TorchScript loader as clipiqa",
}
# Others in pyiqa 0.1.17 that also go through torch.jit.load: arniqa (its regressor, archs/arniqa_arch.py:100),
# and every metric that builds on archs/clip_model.py (clipscore, laion_aes, liqe, maclip, qualiclip, fgresq,
# and TOPIQ with a clip_ backbone). None of them are in the panel.
FRAME_METRICS = ["musiq", "maniqa"]
FACE_METRICS = ["topiq_nr-face"]
IQA_MAX_EDGE = 2048  # frames bigger than this are shrunk (area filter) before scoring, so MUSIQ fits on the card


# -- AdaFace IR101 (network layout copied from CVLFace models/iresnet/model.py, MIT) --

class _BlockIR(nn.Module):
    def __init__(self, cin, depth, stride):
        super().__init__()
        if cin == depth:
            self.shortcut_layer = nn.MaxPool2d(1, stride)
        else:
            self.shortcut_layer = nn.Sequential(nn.Conv2d(cin, depth, (1, 1), stride, bias=False), nn.BatchNorm2d(depth))
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(cin), nn.Conv2d(cin, depth, (3, 3), (1, 1), 1, bias=False), nn.BatchNorm2d(depth),
            nn.PReLU(depth), nn.Conv2d(depth, depth, (3, 3), stride, 1, bias=False), nn.BatchNorm2d(depth))

    def forward(self, x):
        return self.res_layer(x) + self.shortcut_layer(x)


class _IR101(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Conv2d(3, 64, (3, 3), 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64))
        units = []
        for cin, depth, n in [(64, 64, 3), (64, 128, 13), (128, 256, 30), (256, 512, 3)]:
            units.append(_BlockIR(cin, depth, 2))
            units += [_BlockIR(depth, depth, 1) for _ in range(n - 1)]
        self.body = nn.Sequential(*units)
        self.output_layer = nn.Sequential(nn.BatchNorm2d(512), nn.Dropout(0.4), nn.Flatten(),
                                          nn.Linear(512 * 7 * 7, 512), nn.BatchNorm1d(512, affine=False))

    def forward(self, x):
        return self.output_layer(self.body(self.input_layer(x)))


def load_adaface(device: str = "cuda") -> nn.Module:
    net = _IR101()
    state = {k.removeprefix("model.net."): v for k, v in loaders.read_tensors(paths.ADAFACE).items()}
    net.load_state_dict(state, strict=True)
    return net.eval().to(device)


def _prefiltered(rgb: np.ndarray, lm: np.ndarray, estimate) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """When the crop shrinks the face a lot, shrink the frame first with an area filter
    (warpAffine has none, so it would skip pixels). Returns image, landmarks and the 2x3 map."""
    m = estimate(lm)
    scale = abs(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]) ** 0.5
    if scale < 0.5:
        f = scale * 1.25
        rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        lm = (lm + 0.5) * f - 0.5
        m = estimate(lm)
    return rgb, lm, m


def align_112(rgb: np.ndarray, landmarks) -> np.ndarray:
    """112x112 uint8 RGB face on insightface's ArcFace 5-point template (norm_crop's transform)."""
    from insightface.utils.face_align import estimate_norm

    lm = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    img, lm, m = _prefiltered(np.clip(rgb, 0, 1).astype(np.float32), lm, lambda p: estimate_norm(p, 112))
    face = cv2.warpAffine(img, m, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0.0)
    return (np.clip(face, 0, 1) * 255 + 0.5).astype(np.uint8)


def scale_landmarks(landmarks, sx: float, sy: float) -> np.ndarray:
    """Landmarks from stage 1 pixels into a frame sx, sy times bigger (pixel-centre mapping)."""
    lm = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    return np.stack([(lm[:, 0] + 0.5) * sx - 0.5, (lm[:, 1] + 0.5) * sy - 0.5], axis=1)


def identity(pairs: list[tuple[np.ndarray, np.ndarray]], rec=None) -> list[dict]:
    """Cosine similarity for each (face_a_112, face_b_112) pair, plus each embedding's raw length."""
    net = load_adaface("cuda")

    def embed(face):
        x = torch.from_numpy(face).permute(2, 0, 1).float().div(255)
        x = ((x - 0.5) / 0.5).unsqueeze(0).cuda()
        with torch.inference_mode():
            raw = net(x)
        norm = raw.norm(dim=1, keepdim=True)
        return raw / norm.clamp_min(1e-6), float(norm)

    out = []
    for a, b in pairs:
        ea, la = embed(a)
        eb, lb = embed(b)
        out.append({"cosine": round(float((ea * eb).sum()), 4), "length_a": round(la, 2), "length_b": round(lb, 2)})
    if rec is not None:
        rec.read_smi()
    del net
    gpu.free_gpu()
    return out


# -- no-reference scores ---------------------------------------------------------

def _to_batch(rgb: np.ndarray) -> torch.Tensor:
    return loaders.to_nchw(np.clip(rgb, 0, 1).astype(np.float32))


def iqa(frames: dict[str, np.ndarray], faces: dict[str, list[np.ndarray]], rec=None) -> dict:
    """pyiqa scores. frames: name -> HxWx3 RGB [0, 1]. faces: name -> list of aligned 512 faces.

    rec (a gpu.stage record) gets the highest nvidia-smi reading taken after each metric ran."""
    offline.patch_pyiqa()
    import pyiqa

    results = {"skipped": dict(SKIPPED_METRICS), "errors": {}, "frames_scored_at": {}}
    shrunk = {}
    for name, img in frames.items():
        h, w = img.shape[:2]
        f = min(1.0, IQA_MAX_EDGE / max(h, w))
        shrunk[name] = img if f == 1.0 else cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
        results["frames_scored_at"][name] = [shrunk[name].shape[1], shrunk[name].shape[0]]
    for metric in FRAME_METRICS + FACE_METRICS:
        try:
            kwargs = {"align_crop_face": False} if metric in FACE_METRICS else {}
            model = pyiqa.create_metric(metric, device="cuda", **kwargs)
            scores = {}
            if metric in FACE_METRICS:
                for name, crops in faces.items():
                    with torch.inference_mode():
                        scores[name] = [round(float(model(_to_batch(c).cuda())), 4) for c in crops]
            else:
                for name, img in shrunk.items():
                    with torch.inference_mode():
                        scores[name] = round(float(model(_to_batch(img).cuda())), 4)
            results[metric] = {"scores": scores, "lower_better": bool(model.lower_better),
                               "score_range": model.score_range, "smi_mib": gpu.smi_mib()}
            if rec is not None:
                rec["smi_mib"] = max(rec.get("smi_mib") or 0, results[metric]["smi_mib"] or 0)
            del model
        except Exception as e:  # noqa: BLE001  (one metric failing mustn't stop the rest)
            results["errors"][metric] = f"{type(e).__name__}: {e}"
        gpu.free_gpu()
    return results


def face_crop_512(rgb: np.ndarray, landmarks) -> np.ndarray:
    """The 512 FFHQ crop of a face in any frame, for the face quality score."""
    from .faces import FFHQ_TEMPLATE_512, BORDER_GRAY

    lm = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    img, lm, m = _prefiltered(np.ascontiguousarray(rgb, dtype=np.float32), lm,
                              lambda p: cv2.estimateAffinePartial2D(p, FFHQ_TEMPLATE_512, method=cv2.LMEDS)[0])
    return cv2.warpAffine(img, m, (512, 512), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=BORDER_GRAY).clip(0, 1)

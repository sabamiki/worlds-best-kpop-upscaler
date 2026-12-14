"""FGResQ v2 (AAAI 2026, github.com/sxfly99/FGResQ, Apache-2.0): a restoration IQA that also compares two images.

Runs the authors' own model code (third_party/FGResQ/model/FGResQ.py, pinned commit) in the main venv, with
three things swapped so nothing is unpickled and nothing is fetched:
- CLIPVisionModel.from_pretrained builds an empty CLIP ViT-B/16 from its config only
  (models/eval/clip-vit-base-patch16/config.json); FGResQ_v2's own state dict fills both CLIP branches.
- torch.load and hf_hub_download inside that module read the .safetensors that tools/sr_h2h_setup.py converted
  from Degradation.pth and FGResQ_v2.pth in torch.load's tensor-only safe mode.
- coverage() says which model tensors the two checkpoints leave at their random start, so a gap is reported
  instead of filled from somewhere else (Charles, 2026-12-02: report it rather than pull the CLIP model).

compare(a, b) gives FGResQ's three-way answer for two RGB images: P(a better), P(b better), P(about the same).
Its preprocessing is the authors': resize to 256, centre crop 224, CLIP's mean and std.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "third_party" / "FGResQ"
CKPT = ROOT / "models" / "eval" / "fgresq" / "weights" / "FGResQ_v2.safetensors"
DEGRADATION = ROOT / "models" / "eval" / "fgresq" / "weights" / "Degradation.safetensors"
CLIP_CONFIG = ROOT / "models" / "eval" / "clip-vit-base-patch16"

_model = None
_report: dict = {}


def _load_converted(path) -> dict:
    sys.path.insert(0, str(ROOT / "tools"))
    from sr_h2h_shim import load_converted
    return load_converted(path)


def load(device: str = "cpu"):
    """The authors' FGResQ wrapper, built offline from the converted files. Cached."""
    global _model
    if _model is not None:
        return _model
    import torch
    from transformers import CLIPVisionConfig, CLIPVisionModel
    sys.path.insert(0, str(CODE))
    import model.FGResQ as fg   # noqa: PLC0415  the authors' module

    cfg = CLIPVisionConfig.from_pretrained(str(CLIP_CONFIG))

    class _Clip(torch.nn.Module):
        """CLIP ViT-B/16 from its config only; the checkpoint fills it. transformers 5 dropped the vision_model level
        that the authors' code (layers[10:12]) and FGResQ_v2's keys (clip_model.vision_model.*) expect, so it's put
        back here."""

        def __init__(self):
            super().__init__()
            self.vision_model = CLIPVisionModel(cfg)

        def forward(self, x):
            return self.vision_model(pixel_values=x)

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    fg.CLIPVisionModel = _Clip
    fg.hf_hub_download = lambda **kw: str(DEGRADATION)
    fg.torch = _TorchProxy(torch)
    _model = fg.FGResQ(model_path=str(CKPT), device=device)
    _report.update(coverage(_model.model))
    return _model


class _TorchProxy:
    """The torch module, except torch.load reads the converted .safetensors twin."""

    def __init__(self, torch):
        self._t = torch

    def __getattr__(self, name):
        return getattr(self._t, name)

    def load(self, f, *args, **kwargs):
        p = Path(f)
        if p.name == "Degradation.pth" or p == DEGRADATION:
            p = DEGRADATION
        return _load_converted(p)


def coverage(net) -> dict:
    """Tensors of the built model that neither checkpoint set (non-persistent buffers like position_ids are skipped)."""
    v2 = _load_converted(CKPT)
    sd = v2.get("model", v2.get("state_dict", v2)) if isinstance(v2, dict) else v2
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    deg = {k.replace("clip_model.", "task_cls_clip.", 1) for k in _load_converted(DEGRADATION) if k.startswith("clip_model.")}
    persistent = set(net.state_dict())
    missing = sorted(k for k in persistent if k not in sd and k not in deg and not k.endswith("position_ids"))
    return {"tensors": len(persistent), "from_v2": len(persistent & set(sd)), "from_degradation_only": len((persistent & deg) - set(sd)),
            "missing": missing}


def report() -> dict:
    return dict(_report)


def _tensor(model, rgb_u8: np.ndarray):
    import cv2
    from PIL import Image
    img = cv2.resize(np.ascontiguousarray(rgb_u8), (256, 256), interpolation=cv2.INTER_LINEAR)
    return model.transform(Image.fromarray(img)).unsqueeze(0).to(model.device)


def compare(a: np.ndarray, b: np.ndarray, device: str = "cpu") -> dict:
    """FGResQ's three-way answer for RGB uint8 images a and b (class 1: a better, 0: b better, 2: about the same)."""
    import torch
    m = load(device)
    with torch.no_grad():
        qa, qb, c = m.model(_tensor(m, a), _tensor(m, b))
        p = torch.softmax(c, dim=-1).squeeze(0).cpu().numpy()
    return {"a_better": round(float(p[1]), 4), "b_better": round(float(p[0]), 4), "same": round(float(p[2]), 4),
            "quality_a": round(float(qa.squeeze()), 4), "quality_b": round(float(qb.squeeze()), 4)}


def prefer(a: np.ndarray, b: np.ndarray, device: str = "cpu") -> dict:
    """Both orders, as pipeline/vlm_iqa.py does: p = P(a better than b), the mean over the two orders."""
    r1, r2 = compare(a, b, device), compare(b, a, device)
    p1 = r1["a_better"] / max(1e-6, r1["a_better"] + r1["b_better"])
    p2 = r2["b_better"] / max(1e-6, r2["a_better"] + r2["b_better"])
    return {"p": round((p1 + p2) / 2, 4), "a_first": round(p1, 4), "b_first": round(p2, 4),
            "consistent": bool((p1 - 0.5) * (p2 - 0.5) > 0), "same": round((r1["same"] + r2["same"]) / 2, 4),
            "quality_a": r1["quality_a"], "quality_b": r1["quality_b"]}


class Judge:
    """FGResQ with the same face as pipeline/vlm_iqa.Judge (p_first, prefer), for tools/vlm_iqa_eval.py --judge fgresq.
    FGResQ is no-reference, so ref and rtype are ignored. p_first: P(a better), from its three-way answer with
    "about the same" left out."""

    model_id = "fgresq-v2"
    prompt = "none (no-reference pairwise head)"

    def __init__(self, device: str = "cpu"):
        self.device, self.calls, self.seconds, self.load_seconds = device, 0, 0.0, 0.0

    def p_first(self, ref, a, b, rtype=None) -> float:
        import time
        if _model is None:
            t0 = time.time()
            load(self.device)
            self.load_seconds = time.time() - t0
        t0 = time.time()
        r = compare(_u8(a), _u8(b), self.device)
        self.calls += 1
        self.seconds += time.time() - t0
        return round(r["a_better"] / max(1e-6, r["a_better"] + r["b_better"]), 5)

    def prefer(self, ref, x, y, rtype=None) -> dict:
        from .vlm_iqa import Judge as _J
        return _J.prefer(self, ref, x, y, rtype)


def _u8(x: np.ndarray) -> np.ndarray:
    return x if x.dtype == np.uint8 else (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)

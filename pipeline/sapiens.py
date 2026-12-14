"""Sapiens v1 body-part segmentation (0.3B, bfloat16 .pt2), for the compositor's body regions.

The file is Meta's torch.export archive (schema 5.1, made with PyTorch 2.3). torch.export.load in
our torch 2.14 refuses it ("Serialized version ['5', '1'] does not match our current schema version"),
so load() reads it itself, with nothing downloaded and no pickle code run:

1. The graph JSON from the zip, with its schema version set to ours. The 933 nodes are plain ATen
   ops (view, addmm, layer norm, convolution, gelu, attention), which the current deserializer
   still reads.
2. The parameters with torch.load in its tensors-only mode, mapped onto the CPU (they were saved on
   CUDA, and torch's own path would fall back to full unpickling).
3. The 24 attention nodes call aten._scaled_dot_product_flash_attention, which only has a CUDA
   kernel. They're pointed at F.scaled_dot_product_attention, which gives the same output on any
   device (the other eight outputs of the flash op are never read).

Preprocessing follows Sapiens' lite demo as remembered (lite/demo/vis_seg.py; the repo isn't on disk):
RGB, resized (stretched) to 1024 x 768, minus the mean, over the std below. The output is 28 logits at
512 x 384, in GOLIATH_CLASSES order (lite/demo/classes_and_palettes.py). Checked by eye on label maps
(data/compositor-v2/sapiens-maps/): Face_Neck, Hair, the lips and teeth on the test astronaut;
Torso, Upper_Clothing, Lower_Clothing, the arms and hands on slide 2 and reddit.

How well it reads our photos depends on two things. Scale: it reads people at full-body scale, and in a
close-up (a face filling a third of the picture) it finds almost nobody; padding the photo with gray
until the face is 1/5 to 1/7 of the canvas fixes most of that (reddit: 4% person unpadded, 41% at 1/7).
Light: under the Christmas stage lighting a gray copy reads better than colour (Beta, Gamma). probs()
can average copies; the compositor's masker tries each zoom in colour, then gray, behind a trust gate
(pipeline/compositor.SapiensMasker).
"""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from . import paths

SAPIENS_SEG = paths.BIG_MODELS / "sapiens" / "sapiens_0.3b_seg_bfloat16.pt2"
INPUT_HW = (1024, 768)
MEAN = np.array([123.5, 116.5, 103.5], np.float32)
STD = np.array([58.5, 57.0, 57.5], np.float32)

GOLIATH_CLASSES = ("Background", "Apparel", "Face_Neck", "Hair", "Left_Foot", "Left_Hand",
                   "Left_Lower_Arm", "Left_Lower_Leg", "Left_Shoe", "Left_Sock", "Left_Upper_Arm",
                   "Left_Upper_Leg", "Lower_Clothing", "Right_Foot", "Right_Hand", "Right_Lower_Arm",
                   "Right_Lower_Leg", "Right_Shoe", "Right_Sock", "Right_Upper_Arm", "Right_Upper_Leg",
                   "Torso", "Upper_Clothing", "Lower_Lip", "Upper_Lip", "Lower_Teeth", "Upper_Teeth",
                   "Tongue")
CLS = {n: i for i, n in enumerate(GOLIATH_CLASSES)}

# Our regions, as groups of Goliath classes.
GROUPS = {
    "hair": ["Hair"],
    "face_neck": ["Face_Neck"],
    "lips": ["Upper_Lip", "Lower_Lip"],
    "teeth": ["Upper_Teeth", "Lower_Teeth", "Tongue"],
    "clothing": ["Upper_Clothing", "Lower_Clothing", "Apparel", "Left_Shoe", "Right_Shoe", "Left_Sock", "Right_Sock"],
    "body_skin": ["Torso", "Left_Upper_Arm", "Right_Upper_Arm", "Left_Lower_Arm", "Right_Lower_Arm",
                  "Left_Hand", "Right_Hand", "Left_Upper_Leg", "Right_Upper_Leg", "Left_Lower_Leg",
                  "Right_Lower_Leg", "Left_Foot", "Right_Foot"],
    "person": [n for n in GOLIATH_CLASSES if n != "Background"],
}

# Colours for the label-map picture (RGB), one per class.
_rng = np.random.default_rng(3)
PALETTE = np.vstack([[0, 0, 0], _rng.integers(40, 255, (len(GOLIATH_CLASSES) - 1, 3))]).astype(np.uint8)


def _sdpa(q, k, v, dropout_p=0.0, is_causal=False, return_debug_mask=False, scale=None):
    """Stand-in for aten._scaled_dot_product_flash_attention (CUDA only). Only output 0 is read."""
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale)
    return (o, None, None, None, 0, 0, None, None, None)


def load(path: Path = SAPIENS_SEG, device: str = "cpu"):
    """The segmentation network as a torch.fx GraphModule in bfloat16. See the module docstring."""
    from torch._export.serde.schema import SCHEMA_VERSION
    from torch._export.serde.serialize import SerializedArtifact, deserialize

    with zipfile.ZipFile(path) as z:
        ep_json = json.loads(z.read("serialized_exported_program.json"))
        state = torch.load(io.BytesIO(z.read("serialized_state_dict.pt")), map_location="cpu", weights_only=True)
        consts = torch.load(io.BytesIO(z.read("serialized_constants.pt")), map_location="cpu", weights_only=True)
    ep_json["schema_version"] = {"major": SCHEMA_VERSION[0], "minor": SCHEMA_VERSION[1]}
    ep = deserialize(SerializedArtifact(json.dumps(ep_json).encode(), state, consts, None))
    m = ep.module()
    swapped = 0
    for node in m.graph.nodes:
        if node.op == "call_function" and node.target is torch.ops.aten._scaled_dot_product_flash_attention.default:
            node.target = _sdpa
            swapped += 1
    if swapped != 24:
        raise RuntimeError(f"expected 24 attention nodes in the Sapiens 0.3B graph, found {swapped}")
    m.recompile()
    return m.to(device)


def logits(model, rgb01: np.ndarray, device: str = "cpu") -> np.ndarray:
    """28 x 512 x 384 float32 logits for one RGB image in [0, 1] (any size; it's stretched like the demo)."""
    h, w = INPUT_HW
    x = cv2.resize(np.clip(rgb01, 0, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA
                   if rgb01.shape[0] > h else cv2.INTER_LINEAR) * 255.0
    x = (x - MEAN) / STD
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        y = model(t)
    return y[0].float().cpu().numpy()


def softmax(lg: np.ndarray) -> np.ndarray:
    z = lg - lg.max(axis=0, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=0, keepdims=True)


def balanced(rgb01: np.ndarray) -> np.ndarray:
    """Gray-world white balance plus a 1-99 percentile stretch per channel: a copy for the masker only."""
    small = cv2.resize(rgb01, (max(8, rgb01.shape[1] // 8), max(8, rgb01.shape[0] // 8)), interpolation=cv2.INTER_AREA)
    out = np.empty_like(rgb01, dtype=np.float32)
    gray_mean = float(small.mean())
    for c in range(3):
        lo, hi = np.percentile(small[..., c], [1, 99])
        ch = (rgb01[..., c] - lo) / max(1e-3, hi - lo)
        out[..., c] = ch * (gray_mean / max(1e-3, float(((small[..., c] - lo) / max(1e-3, hi - lo)).mean())))
    return np.clip(out, 0, 1)


def gray(rgb01: np.ndarray) -> np.ndarray:
    return np.repeat(rgb01.mean(axis=2, keepdims=True), 3, axis=2).astype(np.float32)


VARIANTS = {"colour": lambda x: x, "balanced": balanced, "gray": gray}


def probs(model, rgb01: np.ndarray, variants=("colour", "balanced", "gray"), device: str = "cpu") -> np.ndarray:
    """28 x 512 x 384 class probabilities, averaged over the named copies of the image (see VARIANTS).
    Averaging colour, balanced and gray didn't rescue the stage photos (the colour vote drowns the gray
    one), so the masker runs one copy at a time and keeps the first its trust gate accepts."""
    p = None
    for v in variants:
        q = softmax(logits(model, VARIANTS[v](rgb01), device))
        p = q if p is None else p + q
    return p / len(variants)


def group_probs(p: np.ndarray) -> dict:
    """Class probabilities summed into GROUPS. {group: HxW float32 at logit size}, plus "labels"."""
    out = {g: p[[CLS[n] for n in names]].sum(axis=0).astype(np.float32) for g, names in GROUPS.items()}
    out["labels"] = p.argmax(axis=0).astype(np.uint8)
    return out


def label_picture(labels: np.ndarray, rgb01: np.ndarray | None = None) -> np.ndarray:
    """uint8 RGB picture of a label map (blended over the image when given) with a legend of the classes present."""
    col = PALETTE[labels]
    if rgb01 is not None:
        img = cv2.resize((np.clip(rgb01, 0, 1) * 255).astype(np.uint8), (labels.shape[1], labels.shape[0]),
                         interpolation=cv2.INTER_AREA)
        col = (0.45 * img + 0.55 * col).astype(np.uint8)
    present = [i for i in np.unique(labels) if i != 0]
    legend = np.full((col.shape[0], 220, 3), 20, np.uint8)
    for j, i in enumerate(present):
        y = 10 + 18 * j
        cv2.rectangle(legend, (6, y), (20, y + 12), tuple(int(c) for c in PALETTE[i]), -1)
        cv2.putText(legend, f"{i} {GOLIATH_CLASSES[i]}", (26, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1,
                    cv2.LINE_AA)
    return np.hstack([col, legend])


def timed_logits(model, rgb01, device="cpu"):
    t = time.perf_counter()
    lg = logits(model, rgb01, device)
    return lg, round(time.perf_counter() - t, 2)

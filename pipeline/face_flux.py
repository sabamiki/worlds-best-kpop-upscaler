"""Reference-guided face restore with flux-restoration, through ComfyUI (issue 6, research.md stage 3).

The restorer is the patched two-node ComfyUI-Flux-FaceIR node
(docs\\review\\flux-faceir-patched.md): FLUX.2 klein base 4B, the Qwen3-4B
text encoder, the FLUX.2 VAE and the face restoration LoRA. The graph is
tools\\comfy\\flux_faceir_api.json, the API-format copy of the node's own
workflows\\aligned_face_restore.json.

restore_face_flux() needs a ComfyUI already running (tools\\start-comfy.cmd,
or upscale.ComfyServer). It uploads the face and the references as 8-bit
PNGs, runs the graph and reads the restored face back. Every image goes to
the local server on 127.0.0.1 only.

faces.restore_face(..., restorer="flux") calls this (issue 6 step 2). The
default restorer there is still CodeFormer.
"""

import copy
import json
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np

from . import paths

WORKFLOW = paths.TOOLS / "comfy" / "flux_faceir_api.json"
PROMPT = "restore a high quality portrait photo of a person, natural skin, detailed face"  # the node's default
RESOLUTION = 512
MAX_REFERENCES = 3
UPLOAD_SUBFOLDER = "flux_faceir"

# (node id, class_type) for every node this file fills.
_NODES = {
    "face": ("5", "LoadImage"),
    "ref1": ("6", "LoadImage"),
    "ref2": ("7", "LoadImage"),
    "ref3": ("10", "LoadImage"),
    "restore": ("8", "FluxFaceIRRestoreFace"),
    "save": ("9", "SaveImage"),
}


def _comfy_client():
    # Straight from tools\, not through upscale.py, so this file never imports torch
    # and the caller's process holds no GPU memory while ComfyUI runs.
    import sys
    if str(paths.TOOLS) not in sys.path:
        sys.path.insert(0, str(paths.TOOLS))
    import comfy_client
    return comfy_client


def load_workflow() -> dict:
    return json.loads(WORKFLOW.read_text(encoding="utf-8"))


def fill_prompt(template: dict, *, face: str, references: list[str], steps: int, cfg: float, seed: int,
                filename_prefix: str = "flux_faceir/restored_face") -> dict:
    """A copy of flux_faceir_api.json with our images and settings. Unused reference slots are dropped."""
    if not 0 <= len(references) <= MAX_REFERENCES:
        raise ValueError(f"up to {MAX_REFERENCES} references, got {len(references)}")
    prompt = copy.deepcopy(template)

    def inputs_of(key: str) -> dict:
        node_id, class_type = _NODES[key]
        node = prompt.get(node_id)
        if node is None or node.get("class_type") != class_type:
            raise ValueError(f"workflow node {node_id} should be {class_type}, found {node and node.get('class_type')}")
        return node["inputs"]

    inputs_of("face")["image"] = face
    restore = inputs_of("restore")
    for slot in range(1, MAX_REFERENCES + 1):
        key = f"ref{slot}"
        if slot <= len(references):
            inputs_of(key)["image"] = references[slot - 1]
        else:
            del prompt[_NODES[key][0]]
            restore.pop(f"reference_image_{slot}", None)
    restore.update({"prompt": PROMPT, "resolution": RESOLUTION, "num_steps": int(steps),
                    "guidance_scale": float(cfg), "seed": int(seed)})
    inputs_of("save")["filename_prefix"] = filename_prefix
    return prompt


def _write_png8(path: Path, rgb: np.ndarray) -> None:
    if rgb.shape != (RESOLUTION, RESOLUTION, 3):
        raise ValueError(f"expected a {RESOLUTION}x{RESOLUTION}x3 aligned face, got {rgb.shape}")
    cv2.imwrite(str(path), (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1])


def restore_face_flux(aligned_512_rgb: np.ndarray, reference_512_rgbs: list[np.ndarray], steps: int = 20,
                      cfg: float = 4.0, seed: int = 0, *, client=None, info: dict | None = None,
                      timeout: float = 300.0) -> np.ndarray:
    """Restore one aligned face with up to 3 aligned references. 512x512x3 float32 RGB in [0, 1] in and out.

    client: a comfy_client.ComfyClient, or None for the default local server.
    info: when given, gets the prompt id, the server's seconds and the cached node ids.
    """
    cc = _comfy_client()
    client = client or cc.ComfyClient()
    run = uuid.uuid4().hex[:12]
    with tempfile.TemporaryDirectory(prefix="flux_faceir_") as tmp:
        tmp = Path(tmp)
        face_png = tmp / f"{run}_face.png"
        _write_png8(face_png, aligned_512_rgb)
        face_name = client.upload_image(face_png, subfolder=UPLOAD_SUBFOLDER)
        ref_names = []
        for i, ref in enumerate(reference_512_rgbs[:MAX_REFERENCES], 1):
            p = tmp / f"{run}_ref{i}.png"
            _write_png8(p, ref)
            ref_names.append(client.upload_image(p, subfolder=UPLOAD_SUBFOLDER))

        prompt = fill_prompt(load_workflow(), face=face_name, references=ref_names, steps=steps, cfg=cfg,
                             seed=seed, filename_prefix=f"flux_faceir/{run}")
        prompt_id = client.queue_prompt(prompt)
        if info is not None:
            info["prompt_id"] = prompt_id  # set now, so a caller can interrupt this prompt if the wait fails
        entry = client.wait_for_history(prompt_id, timeout=timeout)
        outs = cc.output_images(entry)
        if len(outs) != 1:
            raise RuntimeError(f"expected one restored face from prompt {prompt_id}, got {len(outs)}")
        got = client.download(outs[0], tmp / f"{run}_out.png")
        bgr = cv2.imread(str(got), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != (RESOLUTION, RESOLUTION):
        raise RuntimeError(f"restored face from prompt {prompt_id} is unreadable or not {RESOLUTION} px")
    if info is not None:
        info.update({"prompt_id": prompt_id, "server_seconds": cc.server_seconds(entry),
                     "cached_nodes": cc.cached_nodes(entry), "references": len(ref_names),
                     "steps": int(steps), "cfg": float(cfg), "seed": int(seed)})
    return bgr[..., ::-1].astype(np.float32) / 255.0

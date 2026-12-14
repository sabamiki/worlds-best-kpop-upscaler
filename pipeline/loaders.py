"""Safe loaders for every model file the pipeline uses.

- Model files are read here, with safetensors or with torch.load and the
  weights_only flag on. Libraries only ever get the tensors, so their own
  file and download code never runs.
- ONNX models run in onnxruntime with the CUDA provider. torch is imported
  first so onnxruntime finds the CUDA and cuDNN libraries in torch's folder.
"""

from pathlib import Path

import numpy as np
import torch  # before onnxruntime, so its CUDA libraries are found
from safetensors.torch import load_file

from . import paths


def read_tensors(path: Path) -> dict:
    """The tensors in a .safetensors or .pth/.pt file, unwrapped from params_ema/params/state_dict."""
    path = Path(path)
    if path.suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("params_ema", "params", "state_dict"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            return state[key]
    return state


# -- spandrel -----------------------------------------------------------------

def load_spandrel(path: Path):
    """A spandrel ImageModelDescriptor built from our tensors, on the CPU, in eval mode."""
    import spandrel_extra_arches
    from spandrel import ModelLoader

    spandrel_extra_arches.install(ignore_duplicates=True)
    model = ModelLoader().load_from_state_dict(read_tensors(path))
    return model.eval()


def pick_dtype(model, wanted: str = "fp16") -> torch.dtype:
    """fp16 when spandrel marks the arch fp16-safe, else bf16 when it marks bf16-safe, else fp32.

    DAT (the default upscaler) is marked bf16-safe only, so it runs in bf16.
    """
    if wanted == "fp32":
        return torch.float32
    if wanted == "fp16" and model.supports_half:
        return torch.float16
    if model.supports_bfloat16:
        return torch.bfloat16
    if model.supports_half:
        return torch.float16
    return torch.float32


# -- onnxruntime ---------------------------------------------------------------

def fix_fp16_casts(model) -> int:
    """Make Cast nodes agree with the fp16 graph around them. Returns how many changed.

    The GaterV3 fp16 files (onnxslim, op17) have 52 Cast nodes that cast to
    fp32 while the graph's own type notes, and the Mul nodes they feed, are
    fp16, so onnxruntime refuses to load them. Casting to fp16 is what the
    PyTorch fp16 model computed anyway, because the Mul runs in fp16 either
    way. Only the in-memory copy changes, never the downloaded file.
    """
    import onnx

    notes = {v.name: v.type.tensor_type.elem_type for v in model.graph.value_info}
    changed = 0
    for node in model.graph.node:
        if node.op_type != "Cast" or notes.get(node.output[0]) != onnx.TensorProto.FLOAT16:
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT:
                attr.i = onnx.TensorProto.FLOAT16
                changed += 1
    return changed


def onnx_session(path: Path, fix_casts: bool = False):
    """An onnxruntime session on the CUDA provider. Raises if CUDA isn't the provider in use."""
    import onnx
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3  # GaterV3's shape casts run on the CPU and warn on every run
    if fix_casts:
        model = onnx.load(str(path))
        fix_fp16_casts(model)
        source = model.SerializeToString()
    else:
        source = str(path)
    session = ort.InferenceSession(source, options, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"onnxruntime didn't pick CUDA for {path.name}: {session.get_providers()}")
    return session


# -- faces ---------------------------------------------------------------------

def load_retinaface(device="cuda"):
    """facexlib RetinaFace ResNet50 with our file, loaded safely."""
    import warnings

    from facexlib.detection.retinaface import RetinaFace

    with warnings.catch_warnings():
        # facexlib builds its backbone with torchvision's old pretrained=False argument.
        warnings.simplefilter("ignore", UserWarning)
        model = RetinaFace(network_name="resnet50", half=False, device=device)
    state = torch.load(paths.RETINAFACE, map_location="cpu", weights_only=True)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def load_parsenet(device="cuda"):
    """facexlib ParseNet (19 CelebAMask-HQ classes) with our file, loaded safely."""
    from facexlib.parsing.parsenet import ParseNet

    model = ParseNet(in_size=512, out_size=512, parsing_ch=19)
    state = torch.load(paths.PARSENET, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def load_scrfd(det_thresh: float, input_size=(640, 640)):
    """insightface SCRFD-10G (buffalo_l det_10g.onnx) on our own CUDA session."""
    from insightface.model_zoo.scrfd import SCRFD

    session = onnx_session(paths.SCRFD)
    # static_shape_sessions=False: insightface would otherwise build a second
    # session per input size, with its own provider lookup. Ours is already on CUDA.
    detector = SCRFD(model_file=str(paths.SCRFD), session=session, static_shape_sessions=False)
    detector.prepare(0, input_size=input_size, det_thresh=det_thresh)
    return detector


def to_nchw(rgb: np.ndarray) -> torch.Tensor:
    """HxWx3 float32 RGB in [0, 1] -> 1x3xHxW float32 tensor on the CPU."""
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)


def to_hwc(t: torch.Tensor) -> np.ndarray:
    """1x3xHxW tensor -> HxWx3 float32 numpy, clipped to [0, 1]."""
    return t.squeeze(0).permute(1, 2, 0).float().clamp(0, 1).cpu().numpy()

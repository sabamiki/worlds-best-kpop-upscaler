"""Every file and folder the pipeline reads or writes, in one place.

Model files all live under ./upscaler\\models (see docs\\downloads.md for
where each came from). Nothing here downloads anything. If a path is wrong,
the loader fails with "file not found" instead of fetching a copy.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# A second worktree (./upscaler-sync) sets TT_MODELS to the main copy's models folder, read only,
# and TT_CACHE to a cache folder of its own, so it never writes into the main copy.
MODELS = Path(os.environ.get("TT_MODELS") or ROOT / "models")
OUTPUTS = ROOT / "outputs"
LOGS = ROOT / "logs"
TOOLS = ROOT / "tools"

TEST_IMAGE = ROOT / "data" / "test" / "astronaut.png"
DEFAULT_OUT = OUTPUTS / "e2e"

# Caches that libraries would otherwise create in the user folder.
# offline.py points TORCH_HOME, HF_HOME and the rest here.
CACHE = Path(os.environ.get("TT_CACHE") or MODELS / "cache")

# Big model files that came after C: ran short on space (Sapiens, the OCR pair; docs\\compositor-downloads.md).
BIG_MODELS = Path(os.environ.get("TT_BIG_MODELS") or r"./workspace\models")

# Stage 1: native-size cleanup (spandrel unless noted).
FBCNN = MODELS / "restore_1x" / "fbcnn_color.pth"
DEJPG = MODELS / "restore_1x" / "1xDeJPG_realplksr_otf.safetensors"
DEJPG_60 = MODELS / "restore_1x" / "1xDeJPG_realplksr_otf_60.safetensors"
DENOISE = MODELS / "restore_1x" / "1xDeNoise_realplksr_otf.safetensors"
DEH264 = MODELS / "restore_1x" / "1xDeH264_realplksr.safetensors"
SCUNET = MODELS / "restore_1x" / "scunet_color_real_psnr.pth"
GATER_RESTORE = MODELS / "restore_1x" / "1xgaterv3_r_restore_fp16_op17_onnxslim.onnx"  # onnxruntime
GATER_SHARPEN = MODELS / "restore_1x" / "1xgaterv3_r_sharpen_fp16_op17_onnxslim.onnx"  # onnxruntime

# Stage 2: full-image upscale, faithful branch (spandrel).
UPSCALE = {
    "4xRealWebPhoto_v4_dat2": MODELS / "upscale" / "4xRealWebPhoto_v4_dat2.safetensors",
    "4xBHI_dat2_real": MODELS / "upscale" / "4xBHI_dat2_real.safetensors",
    "4xBHI_dat2_otf": MODELS / "upscale" / "4xBHI_dat2_otf.safetensors",
    "4xBHI_dat2_multiblurjpg": MODELS / "upscale" / "4xBHI_dat2_multiblurjpg.safetensors",
    "4xNomos2_hq_dat2": MODELS / "upscale" / "4xNomos2_hq_dat2.safetensors",
    "4xNomos2_hq_drct-l": MODELS / "upscale" / "4xNomos2_hq_drct-l.safetensors",
    "4xNomosWebPhoto_RealPLKSR": MODELS / "upscale" / "4xNomosWebPhoto_RealPLKSR.safetensors",
    "4x-UltraSharpV2": MODELS / "upscale" / "4x-UltraSharpV2.safetensors",
    "RealESRGAN_x4plus": MODELS / "baselines" / "RealESRGAN_x4plus.pth",
}
DEFAULT_UPSCALER = "4xRealWebPhoto_v4_dat2"

# Stage 2: generative branch. ComfyUI finds these through
# tools\comfy\extra_model_paths.yaml, so only the file names are passed.
COMFY_START = TOOLS / "start-comfy.cmd"
COMFY_LOG = LOGS / "comfy.log"
SEEDVR2_7B = MODELS / "comfy" / "diffusion_models" / "seedvr2_7b_int8_convrot.safetensors"
SEEDVR2_3B = MODELS / "comfy" / "diffusion_models" / "seedvr2_3b_int8_convrot.safetensors"
SEEDVR2_VAE = MODELS / "comfy" / "vae" / "seedvr2_ema_vae_fp16.safetensors"

# Stage 3: faces.
RETINAFACE = MODELS / "faces" / "facexlib" / "detection_Resnet50_Final.pth"
PARSENET = MODELS / "faces" / "facexlib" / "parsing_parsenet.pth"
SCRFD = MODELS / "faces" / "insightface" / "models" / "buffalo_l" / "det_10g.onnx"
CODEFORMER = MODELS / "baselines" / "codeformer.pth"

# Stage 5: scores.
ADAFACE = MODELS / "faces" / "adaface_ir101_webface12m" / "model.safetensors"
EVAL = MODELS / "eval"
TIMM_RESNET50 = EVAL / "timm_resnet50_a1" / "model.safetensors"         # timm resnet50.a1_in1k
TIMM_VIT_B8 = EVAL / "timm_vit_base_patch8_224" / "model.safetensors"  # timm vit_base_patch8_224.augreg2_in21k_ft_in1k

# pyiqa asks for its checkpoints by URL. offline.py maps the file name at the
# end of each URL to the local copy below, so pyiqa never fetches anything.
PYIQA_FILES = {
    "musiq_koniq_ckpt-e95806b9.pth": EVAL / "musiq_koniq_ckpt-e95806b9.pth",
    "ckpt_koniq10k.pt": EVAL / "ckpt_koniq10k.pt",
    "topiq_nr_cgfiqa_res50-0a8b8e4f.pth": EVAL / "topiq_nr_cgfiqa_res50-0a8b8e4f.pth",
    "afine.pth": EVAL / "afine.pth",
    "LPIPS_v0.1_alex-df73285e.pth": EVAL / "LPIPS_v0.1_alex-df73285e.pth",
    "DISTS_weights-f5e65c96.pth": EVAL / "DISTS_weights-f5e65c96.pth",
    "niqe_modelparameters.mat": EVAL / "niqe_modelparameters.mat",
    "alexnet-owt-7be5be79.pth": EVAL / "alexnet-owt-7be5be79.pth",
    "vgg16-397923af.pth": EVAL / "vgg16-397923af.pth",
    # facexlib files, for pyiqa's TOPIQ face helper.
    "detection_Resnet50_Final.pth": RETINAFACE,
    "parsing_parsenet.pth": PARSENET,
}

# timm model names mapped to the local file that replaces their download.
TIMM_FILES = {
    "resnet50": TIMM_RESNET50,
    "vit_base_patch8_224": TIMM_VIT_B8,
}

# TorchScript files. They wait for Charles's yes, so nothing may load them.
TORCHSCRIPT_BLOCKED = [
    MODELS / "dataset" / "sscd_disc_mixup.torchscript.pt",
    EVAL / "RN50.pt",
    EVAL / "ViT-B-32.pt",
]

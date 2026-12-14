"""Region compositor, version 2 (issue 12). No training.

Takes the finished versions of one photo (the candidates: noface or ft, seedvr2, the detail
profiles, refs, flux-detail, later Kandinsky), finds regions in it (face, eyes, mouth, hair,
bokeh, text, later body parts), and for each region picks one candidate, 4KAgent style:

1. Every candidate on disk is blended into the current composite inside the region and scored
   with the region's checks (identity and face quality for the face, the teeth check for the
   mouth, specks and plastic look for skin and hair, softness for the bokeh, edge match for text).
2. The recipe (configs/compositor_recipe.yml) gives the order of preference. The first candidate
   that passes every gating check wins; scores only override the recipe when a candidate fails.
   "probe" candidates are scored too but never picked, so the log shows each check can fail.
3. Regions are laid down in the recipe's order with a Laplacian-pyramid blend (no seams or
   halos at the mask edges). Each candidate's LAB mean is matched to the faithful frame inside
   its region first (clamped), so different models' colour casts don't show. Grain goes on last,
   at the noise level around the face (pipeline/detail.add_grain).

Region maskers share one small interface (RegionMasker.masks(photo, models) -> {name: Region}),
so the ones waiting for downloads plug in later without touching the recipe:
- parsenet: ParseNet face parsing in the face's 512 crop (face, eyes, hair, face_covered).
- mouth: the mouth interior (ParseNet's inner mouth, which holds the teeth); the lips stay with
  the face. The 106-point mouth box is what the teeth check reads.
- defocus: a local blur map on the faithful frame, limited to far depth (Depth Anything V2 Small)
  and kept away from the subject. "Bokeh".
- sapiens (v2): Sapiens 0.3B body parts (pipeline/sapiens.py): clothing, body skin, hair over the
  whole frame, and teeth and lips for the mouth region. Behind a trust gate per photo; a photo it
  can't read keeps v1's regions.
- ocr (v2): PP-OCRv5 text lines and logos (pipeline/ocr.py), with the text_string check.
- strokes: v1's stand-in text finder (high-contrast stroke-sized parts grouped into lines; a copy
  of run_generative.text_mask). Kept for comparison; the recipe uses ocr.

The faithful frame is whichever candidate the recipe's `faithful` key names (v2: noface, the
4xNomos2 frame, the default; v3: ft, the RealPLKSR fine-tune). It's the fallback, the compromise
when nothing passes, the rollback target, the tone-match anchor and the yardstick of the relative
checks. The region finders read `masks_from` (default: the faithful frame; v3 keeps noface, so v2
and v3 cut the same regions).

After every region is laid, Compositor.recheck reruns each region's gating checks on the finished
composite and rolls a region that now fails back to the faithful frame (4KAgent's rollback), and
the toolchain record gets a one-line region@candidate summary (4KAgent's toolchain format).

Everything runs on whatever device the caller passes (the runner uses the CPU while training has
the card). Face geometry (the 512 alignment, 5 landmarks, mouth box) comes from the caller; the
runner reads it from the refs run (outputs/refs-run/<name>/prep.json), so nothing is detected here.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy
import torch
import yaml

from . import detail, facemask, mouthcheck, paste, paths, qpick, score, skin, speck

RECIPE_FILE = Path(__file__).resolve().parent.parent / "configs" / "compositor_recipe.yml"
DEPTH_CODE = (
    paths.MODELS
    / "depth"
    / "code"
    / "Depth-Anything-V2-a561b849ebae10a6f5ef49e26c83cbbcd36c71bf"
)
DEPTH_FILE = paths.MODELS / "depth" / "depth_anything_v2_vits.pth"
EDIFFIQA_FILE = paths.MODELS / "faces" / "ediffiqa_tiny_jun2024.onnx"

# ParseNet classes (paste.py's table): 1 skin, 2 nose, 4-5 eyes, 6-7 brows,
# 10 inner mouth, 11-12 lips, 13 hair.
EYES, BROWS, INNER_MOUTH, HAIR = [4, 5], [6, 7], 10, 13
# Skin and neck (CelebAMask-HQ order: 16 necklace, 17 neck).
PARSE_SKIN_NECK = [1, 17]
# Fewer inner-mouth pixels than this: a closed mouth, no mouth region.
INNER_MOUTH_MIN_512 = 30
# Starting value. Eyes grow this much (crop pixels) to take in the lashes and the lower lid,
# where SeedVR2 draws extra lower lashes (Gamma's dark spot sat 24 frame px, about 7 crop px,
# outside a 7 px growth, so neither the eye nor the skin check saw it).
EYE_GROW_512 = 12
BROW_GROW_512 = 3
# The inner mouth grows this much (crop pixels) to take in the inner lip edge.
MOUTH_GROW_512 = 4
# Feather of the eye, mouth and hair masks in crop pixels.
REGION_BLUR_512 = 2.0
# The crop's border cuts across hair: the hair mask fades out this close to it.
HAIR_EDGE_CLEAR_512 = 12

DEFOCUS_EDGE = 1024       # the blur map and depth run on a copy this big
# Starting value. Fine detail under this share of the subject's in-focus level reads as blurry.
DEFOCUS_BLURRY = 0.30
# Starting value. Far: normalised inverse depth at least this far behind the face.
DEPTH_FAR_GAP = 0.25
# Bokeh stays this share of the long edge away from the subject (flyaway hair).
SUBJECT_MARGIN = 0.03
# Bokeh pieces smaller than this share of the frame are dropped.
BOKEH_MIN_SHARE = 0.005
BOKEH_FEATHER = 0.004     # feather sigma, share of the long edge
STRAND_EDGE = 2048        # flyaway-hair finder runs on a copy this big
STRAND_RADIUS = 3         # black-hat / top-hat disk: lines thinner than this
STRAND_CONTRAST = 5.0     # starting value. Line contrast (0-255 luma) that counts
STRAND_MIN_LEN = 25       # px at STRAND_EDGE: shorter is texture, not a strand
STRAND_FILL = 0.25        # a strand fills little of its bounding box (waves and blobs fill more)
STRAND_REACH = 0.15       # only this share of the long edge around the subject
STRAND_GROW = 6           # px at STRAND_EDGE around each strand stay out of the bokeh

# Sapiens' group maps are combined on a copy this big (the model itself reads 1024 x 768).
SAPIENS_WORK_EDGE = 2048
SAPIENS_FULL_EDGE = 1536  # the whole-frame pass reads a copy this big
# The head pass: a 3:4 crop this many face-box heights tall (at 2.4 the model
# found no person at all: it reads people at full-body scale).
SAPIENS_HEAD_TALL = 4.0
# Tried in turn: the image padded so the face is 1/zoom of the canvas height.
# Close-ups fail unpadded (reddit: 4% person at zoom 0, 41% at zoom 7).
SAPIENS_ZOOMS = (0, 5, 7)
SAPIENS_HEAD_EDGE = 1536  # the head crop is shrunk to this long edge before padding
# Starting value. Share of ParseNet's face skin that Sapiens must call head (face, neck,
# hair, lips, teeth) before its masks are used; otherwise that pass is dropped.
SAPIENS_TRUST = 0.6
SAPIENS_RAMP = (0.35, 0.65)   # group probability mapped to mask 0..1
# Sapiens teeth/tongue pixels (512 crop scale) that count as an open mouth.
SAPIENS_TEETH_MIN_512 = 15
HEAD_CLASSES = (
    "Face_Neck", "Hair", "Upper_Lip", "Lower_Lip", "Upper_Teeth", "Lower_Teeth", "Tongue",
)

# The stand-in text finder (run_generative.text_mask, same values).
TEXT_EDGE = 1600
TEXT_CONTRAST = 35
TEXT_MIN_PARTS = 5
TEXT_MAX_SHARE = 0.03

LUMA = numpy.array([0.2126, 0.7152, 0.0722], numpy.float32)

# v4: a region's fallback can be the composite as it was before the region went on.
AS_LAID = "as-laid"


# -- recipe ----------------------------------------------------------------------------------------

def load_recipe(path: Path = RECIPE_FILE) -> dict:
    """Load the compositor recipe YAML and check its region order."""
    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    recipe.setdefault("faithful", "noface")      # v2's recipe has no key: the 4xNomos2 frame
    recipe.setdefault("masks_from", recipe["faithful"])
    for name in recipe["order"]:
        if name not in recipe["regions"]:
            raise ValueError(f"recipe order names {name}, which has no region entry")
    return recipe


# -- regions and geometry --------------------------------------------------------------------------

@dataclass
class Region:
    """Hold a soft mask (0 to 1) in a frame box: rows y0:y1, columns x0:x1."""

    name: str
    box: tuple[int, int, int, int]        # y0, y1, x0, x1
    mask: numpy.ndarray
    masker: str
    info: dict = field(default_factory=dict)
    # Extra bool masks in the same box (skin core, iris core).
    cores: dict = field(default_factory=dict)

    def full_bbox_of(self, thresh: float = 0.02):
        """Return the tight frame bounding box where mask exceeds thresh, or None."""
        rows, cols = numpy.nonzero(self.mask > thresh)
        if len(rows) == 0:
            return None
        top, _, left, _ = self.box
        return top + rows.min(), top + rows.max() + 1, left + cols.min(), left + cols.max() + 1


class FaceGeometry:
    """Map the refs run's face record (stage 1 pixels) into the frame."""

    def __init__(self, prep: dict, frame_hw, pad: int):
        """Scale stage-1 landmarks, boxes, and affine transform to frame pixels."""
        frame_h, frame_w = frame_hw
        stage_w, stage_h = prep["stage1_size"]
        self.sx, self.sy = frame_w / stage_w, frame_h / stage_h
        affine = numpy.asarray(prep["face"]["affine"], numpy.float64)
        self.m512 = paste._map_to_frame(affine, self.sx, self.sy)
        # Frame pixels per crop pixel.
        self.k = math.sqrt(abs(numpy.linalg.det(self.m512[:, :2])))
        self.lm = score.scale_landmarks(prep["face"]["landmarks"], self.sx, self.sy)
        box_x0, box_y0, box_x1, box_y1 = prep["face"]["box"]
        self.face_box = [box_x0 * self.sx, box_y0 * self.sy, box_x1 * self.sx, box_y1 * self.sy]
        mouth = prep.get("mouth_box")
        self.mouth_box = (
            [mouth[0] * self.sx, mouth[1] * self.sy, mouth[2] * self.sx, mouth[3] * self.sy]
            if mouth else None
        )
        corners = paste.map_points(self.m512, [[0, 0], [512, 0], [0, 512], [512, 512]])
        left = int(max(0, math.floor(corners[:, 0].min()) - pad))
        top = int(max(0, math.floor(corners[:, 1].min()) - pad))
        right = int(min(frame_w, math.ceil(corners[:, 0].max()) + pad))
        bottom = int(min(frame_h, math.ceil(corners[:, 1].max()) + pad))
        self.box = (top, bottom, left, right)

    def _m_roi(self) -> numpy.ndarray:
        """Shift the 512 affine transform into the padded ROI coordinate space."""
        matrix = self.m512.copy()
        matrix[:, 2] -= [self.box[2], self.box[0]]
        return matrix

    def aligned_512(self, roi_img: numpy.ndarray) -> numpy.ndarray:
        """Warp an ROI crop into the aligned 512x512 face space."""
        source_img = cv2.GaussianBlur(roi_img, (0, 0), 0.5 * self.k) if self.k > 1.2 else roi_img
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        return cv2.warpAffine(
            source_img, self._m_roi(), (512, 512), flags=flags, borderMode=cv2.BORDER_REPLICATE
        ).clip(0, 1)

    def to_roi(self, a512: numpy.ndarray, interp=cv2.INTER_LINEAR) -> numpy.ndarray:
        """Warp a 512x512 aligned array back into the padded ROI box."""
        top, bottom, left, right = self.box
        return cv2.warpAffine(
            a512.astype(numpy.float32), self._m_roi(), (right - left, bottom - top),
            flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

    def lm_in_box(self) -> numpy.ndarray:
        """Return face landmarks shifted into the padded ROI box."""
        return self.lm - numpy.array([self.box[2], self.box[0]], numpy.float64)


@dataclass
class Photo:
    """Hold everything the compositor needs for one photo (HxWx3 float32 RGB in [0, 1]).

    `faithful` is the recipe's faithful candidate (v2: noface, the 4xNomos2 frame; v3: ft, the
    fine-tune): the fallback, the compromise, the rollback target, the tone-match anchor and the
    yardstick of the relative checks. `mask_frame` is the frame the region finders read; None means
    the faithful frame. v3 keeps v2's (the noface frame), so both versions cut the same regions.
    """

    name: str
    member: str
    faithful: numpy.ndarray
    input_up: numpy.ndarray                 # the input resized to the frame (for checks only)
    candidates: dict                        # name -> Path (16-bit PNGs, frame size)
    geometry: FaceGeometry | None
    face_width: float
    e_input: numpy.ndarray | None           # AdaFace embedding of the input face (refs-run scale)
    centroid: numpy.ndarray | None          # the member's gallery centroid
    notes: dict = field(default_factory=dict)
    mask_frame: numpy.ndarray | None = None

    @property
    def frame_size(self) -> tuple[int, int]:
        """Return the faithful frame's height and width in pixels."""
        return self.faithful.shape[:2]

    def __getattr__(self, name: str) -> tuple[int, int]:
        """Provide the legacy `hw` alias for `frame_size`."""
        if name == "hw":
            return self.faithful.shape[:2]
        raise AttributeError(name)

    @property
    def for_masks(self) -> numpy.ndarray:
        """Return the frame that region maskers should read."""
        return self.faithful if self.mask_frame is None else self.mask_frame


# -- models (loaded once, on the caller's device) --------------------------------------------------

class Models:
    """Load and cache neural models lazily on the target device."""

    def __init__(self, device: str = "cpu"):
        """Initialize empty model cache for the requested device."""
        self.device = device
        self._m: dict = {}

    def parsenet(self):
        """Load and cache the ParseNet face-parsing model."""
        if "parse" not in self._m:
            from . import loaders
            self._m["parse"] = loaders.load_parsenet(self.device)
        return self._m["parse"]

    def parse(self, crop512: numpy.ndarray) -> numpy.ndarray:
        """Run ParseNet on a 512x512 RGB crop and return uint8 class labels."""
        from . import loaders
        tensor = loaders.to_nchw(numpy.clip(crop512, 0, 1).astype(numpy.float32))
        tensor = tensor.to(self.device) * 2.0 - 1.0
        with torch.inference_mode():
            return self.parsenet()(tensor)[0].argmax(dim=1).squeeze(0).cpu().numpy().astype(
                numpy.uint8
            )

    def embed(self, face112: numpy.ndarray) -> numpy.ndarray:
        """Compute a unit-norm AdaFace embedding from a 112x112 face crop."""
        if "ada" not in self._m:
            self._m["ada"] = score.load_adaface(self.device)
        tensor = torch.from_numpy(numpy.ascontiguousarray(face112)).permute(2, 0, 1).float()
        tensor = ((tensor.div(255) - 0.5) / 0.5).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            vec = self._m["ada"](tensor)[0].cpu().numpy().astype(numpy.float64)
        return vec / numpy.linalg.norm(vec)

    def face_quality(self, face112: numpy.ndarray) -> float | None:
        """Run eDifFIQA tiny on the 112 crop (higher is better). Recorded, never gating."""
        if "fiqa" not in self._m:
            if not EDIFFIQA_FILE.exists():
                self._m["fiqa"] = None
            else:
                import onnxruntime
                providers = (
                    ["CPUExecutionProvider"]
                    if self.device == "cpu"
                    else ["CUDAExecutionProvider", "CPUExecutionProvider"]
                )
                self._m["fiqa"] = onnxruntime.InferenceSession(
                    str(EDIFFIQA_FILE), providers=providers
                )
        sess = self._m["fiqa"]
        if sess is None:
            return None
        inp = ((face112.astype(numpy.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        return float(numpy.ravel(sess.run(None, {sess.get_inputs()[0].name: inp})[0])[0])

    def sapiens(self):
        """Load the Sapiens segmentation network, or raise with the reason."""
        if "sapiens" not in self._m:
            from . import sapiens
            try:
                self._m["sapiens"] = sapiens.load(sapiens.SAPIENS_SEG, self.device)
            except Exception as err:  # noqa: BLE001 (broken file: masker logs and steps aside)
                self._m["sapiens"] = err
        loaded = self._m["sapiens"]
        if isinstance(loaded, Exception):
            raise RuntimeError(f"Sapiens didn't load: {loaded!r}")
        return loaded

    def ocr(self):
        """Load and cache the PP-OCRv5 text reader."""
        if "ocr" not in self._m:
            from . import ocr
            self._m["ocr"] = ocr.Ocr()
        return self._m["ocr"]

    def depth(self, rgb01: numpy.ndarray) -> numpy.ndarray:
        """Run Depth Anything V2 Small and return relative inverse depth at rgb01's size."""
        if "depth" not in self._m:
            if str(DEPTH_CODE) not in sys.path:
                sys.path.insert(0, str(DEPTH_CODE))
            from depth_anything_v2.dpt import DepthAnythingV2
            net = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
            net.load_state_dict(torch.load(DEPTH_FILE, map_location="cpu", weights_only=True))
            self._m["depth"] = net.eval().to(self.device)
        bgr8 = (numpy.clip(rgb01[..., ::-1], 0, 1) * 255 + 0.5).astype(numpy.uint8)
        net = self._m["depth"]
        with torch.inference_mode():
            # infer_image picks "cuda" whenever torch sees a card; this keeps it on our device.
            tensor, (h, w) = net.image2tensor(bgr8, 518)
            depth_map = net.forward(tensor.to(self.device))
            depth_map = torch.nn.functional.interpolate(
                depth_map[:, None], (h, w), mode="bilinear", align_corners=True
            )[0, 0]
        return depth_map.cpu().numpy().astype(numpy.float32)


# -- maskers ---------------------------------------------------------------------------------------

class RegionMasker:
    """Define the interface for finding named regions in a photo."""

    # Set from the recipe's masker_options by Compositor; empty keeps v2 to v4's behaviour.
    options: dict = {}
    name = "?"

    def available(self) -> tuple[bool, str]:
        """Return whether this masker is available and a reason when not."""
        return True, ""

    def masks(self, photo: Photo, models: Models) -> dict:
        """Return `{region_name: Region}` for the regions found in photo."""
        raise NotImplementedError


def _disk(r: int) -> numpy.ndarray:
    """Build an elliptical morphological structuring element of radius `r`."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


class WholeFrameMasker(RegionMasker):
    """Produce a single whole-frame `base` region."""

    name = "whole_frame"

    def masks(self, photo, models):
        """Return a whole-frame mask covering the entire image."""
        height, width = photo.frame_size
        mask = numpy.ones((height, width), numpy.float32)
        return {"base": Region("base", (0, height, 0, width), mask, self.name)}


class ParseNetMasker(RegionMasker):
    """Build face, eyes, hair, and covered-face regions from ParseNet in the 512 crop.

    Emits `face_covered` instead of `face` and `eyes` when facemask.visible_share falls
    below the covered threshold.
    """

    name = "parsenet"

    def __init__(self):
        """Initialize cached ParseNet labels and emitted regions."""
        self.labels = None
        self.last: dict = {}

    def available(self):
        """Check whether the ParseNet checkpoint file exists on disk."""
        exists = paths.PARSENET.exists()
        return exists, "" if exists else "ParseNet file missing"

    def _face_and_eyes(self, geometry: FaceGeometry, labels: numpy.ndarray, info: dict) -> dict:
        """Build the uncovered `face` and `eyes` regions with skin, band, iris, and lid cores."""
        soft_masks = facemask.soft_masks_512(labels)
        face = Region(
            "face", geometry.box, numpy.clip(geometry.to_roi(soft_masks["blend"]), 0, 1),
            self.name, dict(info),
        )
        face.cores["skin"] = geometry.to_roi(soft_masks["skin"], cv2.INTER_NEAREST) > 0.5
        face.cores["band"] = numpy.clip(geometry.to_roi(soft_masks["band"]), 0, 1)
        eyes_mask = (
            cv2.dilate(numpy.isin(labels, EYES).astype(numpy.uint8), _disk(EYE_GROW_512))
            | cv2.dilate(numpy.isin(labels, BROWS).astype(numpy.uint8), _disk(BROW_GROW_512))
        )
        eyes_blur = cv2.GaussianBlur(eyes_mask.astype(numpy.float32), (0, 0), REGION_BLUR_512)
        eyes_reg = Region(
            "eyes", geometry.box, numpy.clip(geometry.to_roi(eyes_blur), 0, 1),
            self.name, {"eye_pixels_512": int(numpy.isin(labels, EYES).sum())},
        )
        eye_uint8 = numpy.isin(labels, EYES).astype(numpy.uint8)
        iris_512 = cv2.erode(eye_uint8, _disk(1)).astype(numpy.float32)
        eyes_reg.cores["iris"] = geometry.to_roi(iris_512, cv2.INTER_NEAREST) > 0.5
        # The lid band round each eye, brows left out: counts invented lashes (qpick.new_strokes).
        lids = (
            cv2.dilate(eye_uint8, _disk(EYE_GROW_512)).astype(bool)
            & ~cv2.erode(eye_uint8, _disk(2)).astype(bool)
        )
        eyes_reg.cores["lids"] = geometry.to_roi(
            lids.astype(numpy.float32), cv2.INTER_NEAREST
        ) > 0.5
        return {"face": face, "eyes": eyes_reg}

    def masks(self, photo, models):
        """Parse the aligned 512 face crop and build ParseNet regions."""
        geometry = photo.geometry
        self.labels, self.last = None, {}
        if geometry is None:
            return {}
        top, bottom, left, right = geometry.box
        crop = geometry.aligned_512(photo.for_masks[top:bottom, left:right])
        labels = models.parse(crop)
        self.labels, self.crop = labels, crop
        share = facemask.visible_share(labels)
        out = {}
        info = {"visible_share": round(share, 4), "covered_below": facemask.COVERED_BELOW}
        if share < facemask.COVERED_BELOW:
            oval = cv2.GaussianBlur(facemask.oval_512().astype(numpy.float32), (0, 0), 8.0)
            why = f"mostly covered: {share:.2f} of the face oval reads as face"
            out["face_covered"] = Region(
                "face_covered", geometry.box, numpy.clip(geometry.to_roi(oval), 0, 1),
                self.name, {**info, "why": why},
            )
        else:
            out.update(self._face_and_eyes(geometry, labels, info))
        hair = (labels == HAIR).astype(numpy.float32)
        margin = HAIR_EDGE_CLEAR_512
        edge = numpy.zeros((512, 512), numpy.float32)
        edge[margin:-margin, margin:-margin] = 1.0
        hair = (
            cv2.GaussianBlur(hair, (0, 0), REGION_BLUR_512)
            * cv2.GaussianBlur(edge, (0, 0), margin / 2)
        )
        hair_reg = Region(
            "hair", geometry.box, numpy.clip(geometry.to_roi(hair), 0, 1),
            self.name, {"hair_pixels_512": int((labels == HAIR).sum())},
        )
        hair_core = cv2.erode((labels == HAIR).astype(numpy.uint8), _disk(3)).astype(numpy.float32)
        hair_reg.cores["hair"] = geometry.to_roi(hair_core, cv2.INTER_NEAREST) > 0.5
        out["hair"] = hair_reg
        self.last = out
        return out


class MouthMasker(RegionMasker):
    """Build the mouth interior mask (inner mouth and teeth), grown slightly into the inner lip.

    Needs ParseNetMasker to have run; skipped on a covered face. The lips stay with the face
    region because keeping them in mouth left blurry lips on soft photos and blurred microphones
    across a sharper face. The house rule targets teeth and the mouth interior, while the
    106-point box remains what the teeth check reads.
    """

    name = "mouth"

    def __init__(self, parse: ParseNetMasker, sapiens_masker=None):
        """Store references to ParseNetMasker and an optional SapiensMasker."""
        self.parse = parse
        self.sapiens = sapiens_masker

    def masks(self, photo, models):
        """Combine ParseNet inner-mouth pixels with Sapiens teeth and lip-gap pixels."""
        geometry = photo.geometry
        labels = self.parse.labels
        if (
            geometry is None
            or labels is None
            or facemask.visible_share(labels) < facemask.COVERED_BELOW
        ):
            return {}
        inner = (labels == INNER_MOUTH).astype(numpy.uint8)
        info = {"inner_mouth_pixels_512": int(inner.sum())}
        if geometry.mouth_box:
            info["mouth_box_frame"] = [round(val, 1) for val in geometry.mouth_box]
        extra = numpy.zeros((512, 512), numpy.uint8)
        sap_maps = self.sapiens.head_maps_512(geometry) if self.sapiens is not None else None
        if sap_maps is not None:
            teeth = (sap_maps["teeth"] > 0.5).astype(numpy.uint8)
            lips = (sap_maps["lips"] > 0.5).astype(numpy.uint8)
            closed = cv2.morphologyEx(lips, cv2.MORPH_CLOSE, _disk(10))
            filled = closed.copy()
            cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(filled, cnts, -1, 1, -1)
            gap = filled & (1 - cv2.dilate(lips, _disk(1)))
            extra = teeth | gap
            info["sapiens_teeth_pixels_512"] = int(teeth.sum())
            info["sapiens_lip_gap_pixels_512"] = int(gap.sum())
            if teeth.sum() < SAPIENS_TEETH_MIN_512:
                extra = gap if inner.sum() >= INNER_MOUTH_MIN_512 else numpy.zeros_like(gap)
        if inner.sum() < INNER_MOUTH_MIN_512 and extra.sum() < SAPIENS_TEETH_MIN_512:
            info["why"] = "mouth closed: no inner mouth to keep faithful"
            return {}
        both = inner | extra
        info["mouth_pixels_512"] = int(both.sum())
        grown = cv2.dilate(both, _disk(MOUTH_GROW_512)).astype(numpy.float32)
        mask_512 = cv2.GaussianBlur(grown, (0, 0), REGION_BLUR_512)
        return {
            "mouth": Region(
                "mouth", geometry.box, numpy.clip(geometry.to_roi(mask_512), 0, 1), self.name, info
            )
        }


class FaceSkinMasker(RegionMasker):
    """Build v4's `face_skin` region for plain face skin where flux detail may go.

    Reads the refs frame aligned onto the faithful frame (`refs-warped`), flux's own 512 output
    (`refs-512`), and ParseNet's labels from ParseNetMasker. Skipped on a covered face or when
    either candidate file is missing.
    """

    name = "face_skin"

    def __init__(self, parse: ParseNetMasker):
        """Store reference to ParseNetMasker and initialize state."""
        self.parse = parse
        self.state: dict = {}

    @staticmethod
    def _skin_mask_512(
        photo: Photo, geometry: FaceGeometry, models: Models, files: dict, parse_crop: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray, dict] | None:
        """Align refs-warped and extract soft/hard face-skin masks."""
        top, bottom, left, right = geometry.box
        warped = _read_rgb01(files["refs-warped"])
        if warped.shape[:2] != photo.frame_size:
            raise RuntimeError(
                f"refs-warped {warped.shape[:2]} and the frame {photo.frame_size} differ"
            )
        crop_r = geometry.aligned_512(warped[top:bottom, left:right])
        del warped
        lab_r = models.parse(crop_r)
        flux = _read_rgb01(files["refs-512"])
        core = skin.paste_core_512(models.parse(flux)) if flux.shape[:2] == (512, 512) else None
        return lab_r, crop_r, core

    def masks(self, photo, models):
        """Compute the plain face-skin region mask from ParseNet and aligned refs crops."""
        self.state = {}
        geometry, lab_f = photo.geometry, self.parse.labels
        if geometry is None or lab_f is None or "face" not in self.parse.last:
            self.state["why"] = "no uncovered face"
            return {}
        files = {key: photo.candidates.get(key) for key in ("refs-warped", "refs-512")}
        missing = [
            key
            for key, path_val in files.items()
            if path_val is None or not Path(path_val).exists()
        ]
        if missing:
            self.state["why"] = f"not on disk: {', '.join(missing)}"
            return {}
        lab_r, crop_r, core = self._skin_mask_512(photo, geometry, models, files, self.parse.crop)
        soft, hard, info = skin.skin_mask_512(
            lab_f, lab_r, self.parse.crop, skin.luma(crop_r), core
        )
        if hard.sum() < 256:
            self.state["why"] = "no plain skin left after the margins"
            return {}
        reg_info = {
            **info,
            "k": round(geometry.k, 4),
            "detail_sigma_px": round(skin.frame_sigma(geometry.k), 3),
            "tone_sigma_px": round(skin.tone_sigma(geometry.k), 3),
        }
        reg = Region(
            "face_skin", geometry.box, numpy.clip(geometry.to_roi(soft), 0, 1), self.name, reg_info
        )
        skin_roi = geometry.to_roi((soft > 0.9).astype(numpy.float32), cv2.INTER_NEAREST)
        reg.cores["skin"] = skin_roi > 0.5
        return {"face_skin": reg}


def _read_rgb01(path) -> numpy.ndarray:
    """Read an image file as a contiguous float32 RGB array in [0, 1]."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    image = numpy.ascontiguousarray(image[..., 2::-1][..., :3])
    return image.astype(numpy.float32) / (65535.0 if image.dtype == numpy.uint16 else 255.0)


def _window_ramp(h: int, w: int, edge: float = 0.12) -> numpy.ndarray:
    """Build a 2D border-feathered window mask fading to 0 at edges."""
    def ramp(length: int) -> numpy.ndarray:
        """Build a 1D ramp of the given length."""
        margin = max(1, int(length * edge))
        values = numpy.ones(length, numpy.float32)
        values[:margin] = numpy.linspace(0, 1, margin, dtype=numpy.float32)
        values[-margin:] = numpy.linspace(1, 0, margin, dtype=numpy.float32)
        return values

    return numpy.outer(ramp(h), ramp(w))


@dataclass
class _SapiensPassSpec:
    """Bundle window, face points, and face box metadata for one Sapiens trust check."""

    window: tuple[int, int, int, int]
    core_pts: numpy.ndarray
    face_box: list[float] | None
    face_h: float


class SapiensMasker(RegionMasker):
    """Segment clothing, body skin, hair, teeth, and lips with Sapiens 0.3B.

    Runs two passes: the whole frame, and a 3:4 crop around the head for fine parts. Each pass is
    tried zoomed out (padded with gray so the face is 1/5, then 1/7, of the canvas) in colour
    and gray, and is only accepted when Sapiens calls at least SAPIENS_TRUST of ParseNet's face
    skin head. Photos where neither pass is trusted fall back to ParseNet's hair only.
    """

    name = "sapiens"
    GROUPS = ("hair", "face_neck", "lips", "teeth", "clothing", "body_skin", "person")

    def __init__(self, parse: ParseNetMasker):
        """Store reference to ParseNetMasker and initialize pass state."""
        self.parse = parse
        self.state: dict = {}

    def available(self):
        """Report always available because masks() falls back to v1 regions on load errors."""
        return True, ""

    # -- passes ------------------------------------------------------------------------------------

    @staticmethod
    def _zoomed_out(img, face_h: float, zoom: float):
        """Center img on a gray 3:4 canvas tall enough for the target zoom.

        Returns `(canvas, (top, left))`.
        """
        h, w = img.shape[:2]
        canvas_h = int(max(h, w * 4 / 3, zoom * face_h))
        canvas_w = max(w, int(canvas_h * 0.75))
        top, left = (canvas_h - h) // 2, (canvas_w - w) // 2
        canvas = numpy.full((canvas_h, canvas_w, 3), 0.5, numpy.float32)
        canvas[top:top + h, left:left + w] = img
        return canvas, (top, left)

    @staticmethod
    def _score_trust(
        lab: numpy.ndarray, spec: _SapiensPassSpec, head_idx: list[int]
    ) -> tuple[float, dict]:
        """Compute Sapiens head-trust share and log fields for one label map."""
        wy0, wy1, wx0, wx1 = spec.window
        lab_h, lab_w = lab.shape
        record = {"person_share": round(float((lab > 0).mean()), 3)}
        if len(spec.core_pts):
            lab_y = numpy.clip(
                ((spec.core_pts[:, 0] - wy0) * lab_h / (wy1 - wy0)).astype(int), 0, lab_h - 1
            )
            lab_x = numpy.clip(
                ((spec.core_pts[:, 1] - wx0) * lab_w / (wx1 - wx0)).astype(int), 0, lab_w - 1
            )
            share = float(numpy.isin(lab[lab_y, lab_x], head_idx).mean())
            record["face_skin_called_head"] = round(share, 3)
            return share, record
        if spec.face_box is not None:
            fx0, fy0, fx1, fy1 = spec.face_box
            box_y = numpy.clip(
                ((numpy.array([fy0, fy1]) - wy0) * lab_h / (wy1 - wy0)).astype(int), 0, lab_h - 1
            )
            box_x = numpy.clip(
                ((numpy.array([fx0, fx1]) - wx0) * lab_w / (wx1 - wx0)).astype(int), 0, lab_w - 1
            )
            inside = lab[box_y[0]:box_y[1] + 1, box_x[0]:box_x[1] + 1]
            share = float((inside > 0).mean()) if inside.size else 0.0
            record["face_box_called_person"] = round(share, 3)
            return share, record
        return 0.0, record

    def _trusted_pass(self, model, img, spec: _SapiensPassSpec):
        """Run colour and gray copies across SAPIENS_ZOOMS and return the first trusted result.

        Returns `(probabilities over img, copy label, log)` or `(None, None, log)`.
        """
        from . import sapiens
        head_idx = [sapiens.CLS[cls_name] for cls_name in HEAD_CLASSES]
        tried = []
        h, w = img.shape[:2]
        zooms = SAPIENS_ZOOMS if spec.face_h > 0 else (0,)
        attempts = [(zoom, variant) for zoom in zooms for variant in ("colour", "gray")]
        plain = self._zoomed_out(img, spec.face_h, 0)[0].shape
        for zoom, variant in attempts:
            canvas, (top, left) = self._zoomed_out(img, spec.face_h, zoom)
            if zoom and canvas.shape == plain:
                continue                     # the face is already that small: same as zoom 0
            probs_canvas = sapiens.probs(model, canvas, (variant,))
            canvas_h, canvas_w = canvas.shape[:2]
            lab_h, lab_w = probs_canvas.shape[1:]
            y_start = int(top * lab_h / canvas_h)
            y_end = max(y_start + 1, int((top + h) * lab_h / canvas_h))
            x_start = int(left * lab_w / canvas_w)
            x_end = max(x_start + 1, int((left + w) * lab_w / canvas_w))
            probs = probs_canvas[:, y_start:y_end, x_start:x_end]
            share, trust_info = self._score_trust(probs.argmax(axis=0), spec, head_idx)
            rec = {"copy": variant, "zoom": zoom, **trust_info, "trusted": share >= SAPIENS_TRUST}
            tried.append(rec)
            if rec["trusted"]:
                return probs, f"{variant}, zoom {zoom}" if zoom else variant, tried
        return None, None, tried

    def _sample_core_points(self) -> numpy.ndarray:
        """Sample up to ~4000 face skin coordinates in frame pixels for the trust gate."""
        face = self.parse.last.get("face")
        if face is None:
            return numpy.zeros((0, 2), numpy.int64)
        rows, cols = numpy.nonzero(face.cores["skin"])
        if not len(rows):
            return numpy.zeros((0, 2), numpy.int64)
        step = max(1, len(rows) // 4000)
        return numpy.stack([rows[::step] + face.box[0], cols[::step] + face.box[2]], axis=1)

    def _run_head_pass(self, model, photo: Photo, core_pts: numpy.ndarray, face_h: float):
        """Run Sapiens on a 3:4 crop around the head if the crop is large enough."""
        geometry = photo.geometry
        if geometry is None:
            return None, None, None
        height, width = photo.frame_size
        fx0, fy0, fx1, fy1 = geometry.face_box
        crop_h = (fy1 - fy0) * SAPIENS_HEAD_TALL
        crop_w = crop_h * 0.75
        center_x, center_y = (fx0 + fx1) / 2, (fy0 + fy1) / 2
        hy0, hy1 = int(max(0, center_y - 0.4 * crop_h)), int(min(height, center_y + 0.6 * crop_h))
        hx0, hx1 = int(max(0, center_x - crop_w / 2)), int(min(width, center_x + crop_w / 2))
        if hy1 - hy0 < 64 or hx1 - hx0 < 48:
            return None, None, None
        crop = photo.for_masks[hy0:hy1, hx0:hx1]
        scale_h = min(1.0, SAPIENS_HEAD_EDGE / max(crop.shape[:2]))
        if scale_h < 1.0:
            new_size = (
                max(8, round(crop.shape[1] * scale_h)),
                max(8, round(crop.shape[0] * scale_h)),
            )
            crop = cv2.resize(crop, new_size, interpolation=cv2.INTER_AREA)
        spec = _SapiensPassSpec((hy0, hy1, hx0, hx1), core_pts, geometry.face_box, face_h * scale_h)
        p_head, v_head, head_log = self._trusted_pass(model, crop, spec)
        head_data = (p_head, (hy0, hy1, hx0, hx1)) if p_head is not None else None
        return head_data, v_head, head_log

    def _merge_work_maps(self, p_full, head_data, frame_hw: tuple[int, int]) -> tuple[dict, float]:
        """Combine whole-frame and head-crop group probability maps on the work grid."""
        from . import sapiens
        height, width = frame_hw
        scale = SAPIENS_WORK_EDGE / max(height, width)
        grid_w, grid_h = max(8, round(width * scale)), max(8, round(height * scale))
        work = {group: numpy.zeros((grid_h, grid_w), numpy.float32) for group in self.GROUPS}
        if p_full is not None:
            group_probs = sapiens.group_probs(p_full)
            for group in self.GROUPS:
                work[group] = cv2.resize(
                    group_probs[group], (grid_w, grid_h), interpolation=cv2.INTER_LINEAR
                )
            self.state["labels_full"] = group_probs["labels"]
        if head_data is not None:
            self._paste_head_into_work(
                sapiens, work, head_data, (grid_h, grid_w, scale), p_full is not None
            )
        return work, scale

    def _paste_head_into_work(
        self, sapiens_mod, work: dict, head_data, grid_info, has_full: bool
    ) -> None:
        """Blend head-pass group probabilities into the shared work grid."""
        grid_h, grid_w, scale = grid_info
        p_head, (hy0, hy1, hx0, hx1) = head_data
        group_probs = sapiens_mod.group_probs(p_head)
        row0 = int(round(hy0 * scale))
        row1 = min(grid_h, max(row0 + 2, int(round(hy1 * scale))))
        col0 = int(round(hx0 * scale))
        col1 = min(grid_w, max(col0 + 2, int(round(hx1 * scale))))
        ramp = (
            _window_ramp(row1 - row0, col1 - col0)
            if has_full
            else numpy.ones((row1 - row0, col1 - col0), numpy.float32)
        )
        for group in self.GROUPS:
            head_map = cv2.resize(
                group_probs[group], (col1 - col0, row1 - row0), interpolation=cv2.INTER_LINEAR
            )
            blended = ramp * head_map + (1 - ramp) * work[group][row0:row1, col0:col1]
            if group == "hair" and self.options.get("hair") == "max":
                # Keep whichever pass found hair when head pass misses hat-covered strands.
                blended = numpy.maximum(blended, work[group][row0:row1, col0:col1])
            work[group][row0:row1, col0:col1] = blended
        self.state["labels_head"] = group_probs["labels"]
        self.state["head_window"] = [hy0, hy1, hx0, hx1]
        self.state["head_probs"] = {
            key: cv2.resize(
                group_probs[key], (hx1 - hx0, hy1 - hy0), interpolation=cv2.INTER_LINEAR
            )
            for key in ("teeth", "lips")
        }

    def masks(self, photo, models):
        """Run trusted Sapiens passes and build clothing, body_skin, and hair regions."""
        self.state = {}
        height, width = photo.frame_size
        geometry = photo.geometry
        try:
            model = models.sapiens()
        except RuntimeError as err:
            self.state["why"] = str(err)
            return self._fallback(photo)
        core_pts = self._sample_core_points()
        face_box = geometry.face_box if geometry is not None else None
        face_h = (geometry.face_box[3] - geometry.face_box[1]) if geometry is not None else 0.0
        s_full = SAPIENS_FULL_EDGE / max(height, width)
        small = cv2.resize(
            photo.for_masks, (max(8, round(width * s_full)), max(8, round(height * s_full))),
            interpolation=cv2.INTER_AREA,
        )
        full_spec = _SapiensPassSpec((0, height, 0, width), core_pts, face_box, face_h * s_full)
        p_full, v_full, full_log = self._trusted_pass(model, small, full_spec)
        log = {"full": full_log}
        head_data, v_head, head_log = self._run_head_pass(model, photo, core_pts, face_h)
        if head_log is not None:
            log["head"] = head_log
        self.state["passes"] = log
        if p_full is None and head_data is None:
            self.state["why"] = (
                "neither the colour nor the gray copy passed the trust gate; v1's regions kept"
            )
            return self._fallback(photo)
        work, scale = self._merge_work_maps(p_full, head_data, photo.frame_size)
        self.state.update(work=work, scale=scale, used={"full": v_full, "head": v_head})
        out = self._collect_regions(work, photo, scale, p_full is not None)
        for reg in out.values():
            reg.info.update({"passes": log, "used": self.state["used"]})
        return out

    def _collect_regions(self, work: dict, photo: Photo, scale: float, has_full: bool) -> dict:
        """Convert Sapiens work maps into frame-sized Region objects."""
        out = {}
        ramp_lo, ramp_hi = SAPIENS_RAMP
        if has_full:
            group_specs = (("clothing", ["clothing"]), ("body_skin", ["body_skin", "face_neck"]))
            for rname, groups in group_specs:
                summed = sum(work[group] for group in groups)
                mask = numpy.clip((summed - ramp_lo) / (ramp_hi - ramp_lo), 0, 1)
                reg = self._to_frame(rname, mask, photo.frame_size, scale)
                if reg is not None and rname == "body_skin":
                    reg = self._skin_only(reg, photo)
                if reg is not None:
                    out[rname] = reg
        hair_mask = numpy.clip((work["hair"] - ramp_lo) / (ramp_hi - ramp_lo), 0, 1)
        hair = self._to_frame("hair", hair_mask, photo.frame_size, scale)
        merged_hair = self._hair_union(hair)
        if merged_hair is not None:
            out["hair"] = merged_hair
        return out

    # -- region building ---------------------------------------------------------------------------

    def _to_frame(self, name, m_work, frame_hw, scale):
        """Crop and resize a non-zero work-grid mask back to frame coordinates."""
        height, width = frame_hw
        rows, cols = numpy.nonzero(m_work > 0.01)
        if len(rows) == 0:
            return None
        top = int(max(0, (rows.min() - 1) / scale))
        bottom = int(min(height, (rows.max() + 2) / scale))
        left = int(max(0, (cols.min() - 1) / scale))
        right = int(min(width, (cols.max() + 2) / scale))
        sub = m_work[max(0, rows.min() - 1):rows.max() + 2, max(0, cols.min() - 1):cols.max() + 2]
        full = cv2.resize(sub, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
        return Region(
            name, (top, bottom, left, right),
            numpy.clip(full, 0, 1).astype(numpy.float32), self.name, {},
        )

    def _skin_only(self, reg, photo):
        """Narrow body skin to skin-coloured pixels, leaving the face to face regions."""
        top, bottom, left, right = reg.box
        mask = reg.mask
        face = self.parse.last.get("face")
        if face is not None:
            fy0, fy1, fx0, fx1 = face.box
            iy0, iy1, ix0, ix1 = max(top, fy0), min(bottom, fy1), max(left, fx0), min(right, fx1)
            if iy1 > iy0 and ix1 > ix0:
                face_mask = face.mask[iy0 - fy0:iy1 - fy0, ix0 - fx0:ix1 - fx0]
                fade = 1 - numpy.clip(face_mask * 1.5, 0, 1)
                mask[iy0 - top:iy1 - top, ix0 - left:ix1 - left] *= fade
        # Inside the face's 512 crop, ParseNet knows better: only its skin and neck stay body skin.
        geometry, labels = photo.geometry, self.parse.labels
        if geometry is not None and labels is not None:
            gy0, gy1, gx0, gx1 = geometry.box
            iy0, iy1, ix0, ix1 = max(top, gy0), min(bottom, gy1), max(left, gx0), min(right, gx1)
            if iy1 > iy0 and ix1 > ix0:
                ones = numpy.ones((512, 512), numpy.float32)
                inside = geometry.to_roi(ones, cv2.INTER_NEAREST) > 0.5
                ok_labels = numpy.isin(labels, PARSE_SKIN_NECK).astype(numpy.float32)
                ok_mask = geometry.to_roi(ok_labels, cv2.INTER_NEAREST) > 0.5
                keep = numpy.where(inside, ok_mask, True)[iy0 - gy0:iy1 - gy0, ix0 - gx0:ix1 - gx0]
                mask[iy0 - top:iy1 - top, ix0 - left:ix1 - left] *= keep
        skin_mask = speck.skin_colour(photo.for_masks[top:bottom, left:right], mask > 0.3)
        if skin_mask.sum() < 256:
            return None
        soft = cv2.GaussianBlur(skin_mask.astype(numpy.float32), (0, 0), 2.0)
        reg.mask = numpy.clip(mask * numpy.clip(soft * 1.5, 0, 1), 0, 1).astype(numpy.float32)
        eroded = cv2.erode((skin_mask & (mask > 0.9)).astype(numpy.uint8), _disk(3))
        reg.cores["skin"] = eroded.astype(bool)
        reg.info["skin_pixels"] = int(skin_mask.sum())
        return reg

    def _hair_union(self, hair):
        """Merge Sapiens' hair over the whole frame with ParseNet's hair in the face crop."""
        parse_hair = self.parse.last.get("hair")
        if hair is None:
            return self._relabel(parse_hair, "ParseNet hair only: Sapiens found none")
        if parse_hair is None:
            eroded = cv2.erode((hair.mask > 0.9).astype(numpy.uint8), _disk(3))
            hair.cores["hair"] = eroded.astype(bool)
            return hair
        main_box, parse_box = hair.box, parse_hair.box
        box = (
            min(main_box[0], parse_box[0]), max(main_box[1], parse_box[1]),
            min(main_box[2], parse_box[2]), max(main_box[3], parse_box[3]),
        )
        hgt, wid = box[1] - box[0], box[3] - box[2]
        merged = numpy.zeros((hgt, wid), numpy.float32)
        core = numpy.zeros((hgt, wid), bool)
        for region in (hair, parse_hair):
            region_slice = (
                slice(region.box[0] - box[0], region.box[1] - box[0]),
                slice(region.box[2] - box[2], region.box[3] - box[2]),
            )
            merged[region_slice] = numpy.maximum(merged[region_slice], region.mask)
        parse_slice = (
            slice(parse_hair.box[0] - box[0], parse_hair.box[1] - box[0]),
            slice(parse_hair.box[2] - box[2], parse_hair.box[3] - box[2]),
        )
        core[parse_slice] = parse_hair.cores["hair"]
        core |= cv2.erode((merged > 0.95).astype(numpy.uint8), _disk(3)).astype(bool)
        info = {**parse_hair.info, "sources": "Sapiens hair + ParseNet hair"}
        reg = Region("hair", box, merged, self.name, info)
        reg.cores["hair"] = core
        return reg

    def _relabel(self, reg, why):
        """Clone a region under the Sapiens masker name with an explanatory note."""
        if reg is None:
            return None
        info = {**reg.info, "sapiens": why}
        return Region(reg.name, reg.box, reg.mask, self.name, info, dict(reg.cores))

    def _fallback(self, photo):
        """Return v1's regions for this photo: ParseNet's hair, nothing else."""
        del photo
        hair_reg = self._relabel(self.parse.last.get("hair"), self.state.get("why", ""))
        return {"hair": hair_reg} if hair_reg is not None else {}

    def head_maps_512(self, g):
        """Return teeth and lips probabilities from the head pass in the 512 crop, or None."""
        head_probs = self.state.get("head_probs")
        if head_probs is None or g is None:
            return None
        hy0, hy1, hx0, hx1 = self.state["head_window"]
        top, bottom, left, right = g.box
        roi = numpy.zeros((bottom - top, right - left, 3), numpy.float32)
        iy0, iy1, ix0, ix1 = max(top, hy0), min(bottom, hy1), max(left, hx0), min(right, hx1)
        if iy1 <= iy0 or ix1 <= ix0:
            return None
        for channel, key in enumerate(("teeth", "lips")):
            roi[iy0 - top:iy1 - top, ix0 - left:ix1 - left, channel] = (
                head_probs[key][iy0 - hy0:iy1 - hy0, ix0 - hx0:ix1 - hx0]
            )
        aligned = g.aligned_512(roi)
        return {"teeth": aligned[..., 0], "lips": aligned[..., 1]}


class DefocusMasker(RegionMasker):
    """Build the bokeh region: blurry, far in depth, and away from the subject."""

    name = "defocus"

    @staticmethod
    def _clean_bokeh_mask(
        bok: numpy.ndarray, keep_out: numpy.ndarray, work_size: tuple[int, int]
    ) -> numpy.ndarray:
        """Drop tiny bokeh islands and feather without bleeding into the subject."""
        work_w, work_h = work_size
        bok = cv2.morphologyEx(bok, cv2.MORPH_OPEN, _disk(2))
        # No pinholes: LED rows came out patchy.
        bok = (cv2.morphologyEx(bok, cv2.MORPH_CLOSE, _disk(6)) & ~keep_out).astype(numpy.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bok, connectivity=8)
        keep = numpy.zeros_like(bok)
        for idx in range(1, num_labels):
            if stats[idx, cv2.CC_STAT_AREA] >= BOKEH_MIN_SHARE * work_w * work_h:
                keep[labels == idx] = 1
        sigma = max(1.0, BOKEH_FEATHER * max(work_w, work_h))
        soft = cv2.GaussianBlur(keep.astype(numpy.float32), (0, 0), sigma)
        # Never feathers into the subject.
        return soft * (1 - cv2.GaussianBlur(keep_out.astype(numpy.float32), (0, 0), 2.0))

    def _blur_and_depth(
        self, photo: Photo, models: Models, work_size: tuple[int, int], scale: float
    ) -> tuple[numpy.ndarray, numpy.ndarray, float]:
        """Compute high-frequency map, normalized depth, and subject depth at work size."""
        small = cv2.resize(photo.for_masks, work_size, interpolation=cv2.INTER_AREA)
        blur_source = (
            cv2.resize(photo.input_up, work_size, interpolation=cv2.INTER_AREA)
            if self.options.get("source") == "input"
            else small
        )
        luma = blur_source @ LUMA * 255.0
        detail_diff = numpy.abs(luma - cv2.GaussianBlur(luma, (0, 0), 1.0))
        high_freq = cv2.GaussianBlur(detail_diff, (0, 0), 4.0)
        depth = models.depth(small)
        pct_lo, pct_hi = numpy.percentile(depth, [2, 98])
        depth_norm = numpy.clip((depth - pct_lo) / max(1e-6, pct_hi - pct_lo), 0, 1)
        if photo.geometry is not None:
            fx0, fy0, fx1, fy1 = [val * scale for val in photo.geometry.face_box]
            face_depth = depth_norm[int(fy0):int(fy1) + 1, int(fx0):int(fx1) + 1]
            subject_d = float(numpy.median(face_depth))
        else:
            subject_d = float(numpy.percentile(depth_norm, 90))
        return high_freq, depth_norm, subject_d

    def masks(self, photo, models):
        """Combine local high-frequency blur and inverse depth into a soft bokeh mask."""
        height, width = photo.frame_size
        scale = DEFOCUS_EDGE / max(height, width)
        work_w, work_h = max(8, round(width * scale)), max(8, round(height * scale))
        high_freq, depth_norm, subject_d = self._blur_and_depth(
            photo, models, (work_w, work_h), scale
        )
        near = depth_norm >= subject_d - DEPTH_FAR_GAP
        subject = near.astype(numpy.uint8)
        ref_vals = high_freq[near] if near.any() else high_freq
        focus_ref = float(numpy.percentile(ref_vals, 90))
        blurry = high_freq < self.options.get("blurry", DEFOCUS_BLURRY) * focus_ref
        far = depth_norm < subject_d - DEPTH_FAR_GAP
        margin = max(2, int(round(SUBJECT_MARGIN * max(work_w, work_h))))
        strands_mask = self.strands(photo.for_masks, subject, (work_w, work_h))
        keep_out = cv2.dilate(subject, _disk(margin)).astype(bool) | strands_mask
        raw_bokeh = (blurry & far & ~keep_out).astype(numpy.uint8)
        soft = self._clean_bokeh_mask(raw_bokeh, keep_out, (work_w, work_h))
        full = cv2.resize(soft, (width, height), interpolation=cv2.INTER_LINEAR)
        info = {
            "work_size": [work_w, work_h],
            "subject_depth": round(subject_d, 3),
            "focus_ref_hf": round(focus_ref, 3),
            "share_blurry": round(float(blurry.mean()), 4),
            "share_far": round(float(far.mean()), 4),
            "share_bokeh": round(float((full > 0.5).mean()), 4),
        }
        reg = Region(
            "bokeh", (0, height, 0, width),
            numpy.clip(full, 0, 1).astype(numpy.float32), self.name, info,
        )
        reg.info["_debug"] = {
            "hf": high_freq, "depth": depth_norm,
            "blurry": blurry, "far": far, "keep_out": keep_out,
        }
        return {"bokeh": reg}

    @staticmethod
    def strands(noface: numpy.ndarray, subject: numpy.ndarray, work_wh) -> numpy.ndarray:
        """Detect flyaway hair over the background as a keep-out mask at work size.

        Depth misses single strands, so thin dark or bright lines near the subject are kept out
        using black-hat and top-hat morphology at STRAND_EDGE.
        """
        work_w, work_h = work_wh
        height, width = noface.shape[:2]
        scale = STRAND_EDGE / max(height, width)
        target_w, target_h = max(8, round(width * scale)), max(8, round(height * scale))
        gray = cv2.resize(noface, (target_w, target_h), interpolation=cv2.INTER_AREA) @ LUMA * 255.0
        kern = _disk(STRAND_RADIUS)
        resp = numpy.maximum(
            cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kern),
            cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kern),
        )
        lines = (resp >= STRAND_CONTRAST).astype(numpy.uint8)
        reach = cv2.dilate(subject, _disk(max(2, int(STRAND_REACH * max(work_w, work_h)))))
        near = cv2.resize(reach, (target_w, target_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            lines & near.astype(numpy.uint8), connectivity=8
        )
        keep = numpy.zeros((target_h, target_w), numpy.uint8)
        for idx in range(1, num_labels):
            _, _, w, h, area = (int(val) for val in stats[idx])
            length = max(w, h)
            if length >= STRAND_MIN_LEN and area <= STRAND_FILL * w * h + 2 * length:
                keep[labels == idx] = 1
        keep = cv2.dilate(keep, _disk(STRAND_GROW))
        return cv2.resize(keep, (work_w, work_h), interpolation=cv2.INTER_AREA) > 0


class StrokeTextMasker(RegionMasker):
    """Find text using run_generative.text_mask's stroke grouping, excluding the head box.

    Gives up above TEXT_MAX_SHARE of the frame so busy textures don't become text.
    """

    name = "strokes"

    def masks(self, photo, models):
        """Return a stroke-grouped `text` region if coverage is within TEXT_MAX_SHARE."""
        height, width = photo.frame_size
        hard_face = numpy.zeros((height, width), bool)
        if photo.geometry is not None:
            # Exclude the whole head box so hat fur and hair aren't misread as text.
            top, bottom, left, right = photo.geometry.box
            hard_face[top:bottom, left:right] = True
        mask, info = text_mask(photo.for_masks, hard_face)
        if info["share_of_frame"] > TEXT_MAX_SHARE:
            info["dropped"] = (
                f"over {TEXT_MAX_SHARE:.0%} of the frame reads as text, "
                "so it isn't letters; no text region"
            )
            return {}
        if info["share_of_frame"] == 0:
            return {}
        bbox = numpy.nonzero(mask > 0.02)
        top, bottom = bbox[0].min(), bbox[0].max() + 1
        left, right = bbox[1].min(), bbox[1].max() + 1
        return {
            "text": Region(
                "text", (top, bottom, left, right),
                mask[top:bottom, left:right].copy(), self.name, info,
            )
        }


def _to_bgr8(frame: numpy.ndarray) -> numpy.ndarray:
    """Convert a float32 RGB [0, 1] array to uint8 BGR."""
    return cv2.cvtColor(
        (numpy.clip(frame, 0, 1) * 255 + 0.5).astype(numpy.uint8), cv2.COLOR_RGB2BGR
    )


class OcrTextMasker(RegionMasker):
    """Detect readable text lines and logos using PP-OCRv5 (pipeline/ocr.py).

    Stores the detected lines and reference strings in `Region.info` for `text_string` checks.
    """

    name = "ocr"

    def __init__(self, parse: ParseNetMasker | None = None):
        """Store an optional ParseNetMasker to exclude face pixels from text masks."""
        self.parse = parse

    def available(self):
        """Return whether the PP-OCRv5 reader is available on disk."""
        from . import ocr
        return ocr.available()

    def masks(self, photo, models):
        """Detect OCR text lines and logos on the mask frame and input."""
        from . import ocr
        height, width = photo.frame_size
        nf8, in8 = _to_bgr8(photo.for_masks), _to_bgr8(photo.input_up)
        ncc = speck.registration_ncc(photo.for_masks, photo.input_up)
        found = ocr.find_text(models.ocr(), nf8, in8, ncc >= 0.9)
        mask = numpy.zeros((height, width), numpy.float32)
        for line in found["lines"]:
            quad = numpy.asarray(line["quad"], numpy.float32)
            center = quad.mean(axis=0)
            line_h = min(numpy.linalg.norm(quad[3] - quad[0]), numpy.linalg.norm(quad[1] - quad[0]))
            # About 0.3 of a line height.
            scale_grow = 1 + 0.6 * line_h / max(1.0, numpy.linalg.norm(quad[1] - quad[0]))
            grown = center + (quad - center) * scale_grow
            cv2.fillPoly(mask, [numpy.round(grown).astype(numpy.int32)], 1.0)
        for logo in found["logos"]:
            lx0, ly0, lx1, ly1 = logo["logo_box"]
            pad = int(0.1 * max(lx1 - lx0, ly1 - ly0))
            mask[max(0, ly0 - pad):ly1 + pad, max(0, lx0 - pad):lx1 + pad] = 1.0
        face = self.parse.last.get("face") if self.parse is not None else None
        if face is not None:                  # never text on a face
            fy0, fy1, fx0, fx1 = face.box
            mask[fy0:fy1, fx0:fx1] *= 1 - numpy.clip(face.mask * 2, 0, 1)
        info = {
            "input_lines_up_ncc": round(ncc, 4), "detections": found["detections"],
            "dropped": found["dropped"], "lines": found["lines"], "logos": found["logos"],
        }
        if not mask.any():
            return {}
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, 0.002 * max(height, width)))
        info["share_of_frame"] = round(float((mask > 0.5).mean()), 5)
        rows, cols = numpy.nonzero(mask > 0.02)
        top, bottom, left, right = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        return {
            "text": Region(
                "text", (int(top), int(bottom), int(left), int(right)),
                mask[top:bottom, left:right].copy(), self.name, info,
            )
        }


class WaitingMasker(RegionMasker):
    """Represent a masker whose model isn't on disk yet so its regions are skipped."""

    def __init__(self, name: str, why: str):
        """Record the masker name and missing-model reason."""
        self.name, self.why = name, why

    def available(self):
        """Report unavailable along with the stored reason."""
        return False, self.why

    def masks(self, photo, models):
        """Return an empty region dict because this masker is unavailable."""
        return {}


def _group_stroke_parts(parts: list[tuple[int, int, int, int]], h_max: float) -> dict:
    """Group stroke-sized boxes horizontally into candidate text lines."""
    parts.sort(key=lambda box: box[1] + box[3] / 2)
    parent = list(range(len(parts)))

    def find(node_idx: int) -> int:
        """Find the union-find root for a stroke component."""
        while parent[node_idx] != node_idx:
            parent[node_idx] = parent[parent[node_idx]]
            node_idx = parent[node_idx]
        return node_idx

    for idx, (left_a, top_a, wid_a, hgt_a) in enumerate(parts):
        center_a = top_a + hgt_a / 2
        for other_idx in range(idx + 1, len(parts)):
            left_b, top_b, wid_b, hgt_b = parts[other_idx]
            center_b = top_b + hgt_b / 2
            if center_b - center_a > 0.5 * hgt_a + h_max:
                break
            if abs(center_b - center_a) > 0.5 * min(hgt_a, hgt_b):
                continue
            gap_x = max(left_a, left_b) - min(left_a + wid_a, left_b + wid_b)
            if gap_x <= 1.5 * max(hgt_a, hgt_b):
                parent[find(other_idx)] = find(idx)
    groups: dict = {}
    for idx, part in enumerate(parts):
        groups.setdefault(find(idx), []).append(part)
    return groups


def _render_text_groups(
    groups: dict, work_size: tuple[int, int], scale: float
) -> tuple[numpy.ndarray, list]:
    """Rasterize valid grouped text lines into a small mask and frame bounding boxes."""
    work_h, work_w = work_size
    mask_small = numpy.zeros((work_h, work_w), numpy.uint8)
    regions = []
    for members in groups.values():
        if len(members) < TEXT_MIN_PARTS:
            continue
        left = min(box[0] for box in members)
        right = max(box[0] + box[2] for box in members)
        top = min(box[1] for box in members)
        bottom = max(box[1] + box[3] for box in members)
        line_h = bottom - top
        if right - left < 2 * line_h:
            continue
        pad = int(round(0.3 * line_h))
        mask_small[
            max(0, top - pad):min(work_h, bottom + pad),
            max(0, left - pad):min(work_w, right + pad),
        ] = 1
        regions.append(
            [round(left / scale), round(top / scale), round(right / scale), round(bottom / scale)]
        )
    return mask_small, regions


def text_mask(rgb01: numpy.ndarray, hard_face: numpy.ndarray):
    """Detect text-like regions as stroke-sized boxes grouped into lines.

    Matches tools/run_generative.text_mask without importing tools from pipeline code.
    """
    height, width = rgb01.shape[:2]
    scale = min(1.0, TEXT_EDGE / max(height, width))
    work_h, work_w = max(8, round(height * scale)), max(8, round(width * scale))
    small = cv2.resize(rgb01, (work_w, work_h), interpolation=cv2.INTER_AREA)
    gray = numpy.clip(small @ LUMA * 255.0 + 0.5, 0, 255).astype(numpy.uint8)
    kern = _disk(max(2, round(0.004 * max(work_h, work_w))))
    edge = numpy.maximum(
        cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kern),
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kern),
    )
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        (edge >= TEXT_CONTRAST).astype(numpy.uint8), connectivity=8
    )
    long_edge = max(work_h, work_w)
    h_min, h_max = 0.006 * long_edge, 0.08 * long_edge
    parts = []
    for idx in range(1, num_labels):
        x, y, w, h, area = (int(val) for val in stats[idx])
        if h >= h_min and h <= h_max and w <= 3 * h and 0.08 * w * h <= area <= 0.7 * w * h:
            parts.append((x, y, w, h))
    groups = _group_stroke_parts(parts, h_max)
    mask_small, regions = _render_text_groups(groups, (work_h, work_w), scale)
    mask = cv2.resize(
        mask_small.astype(numpy.float32), (width, height), interpolation=cv2.INTER_LINEAR
    )
    mask[hard_face] = 0.0
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, 0.004 * max(height, width)))
    info = {
        "stroke_parts": len(parts), "lines_found": len(regions),
        "share_of_frame": round(float((mask > 0.5).mean()), 5), "boxes": regions[:50],
    }
    return numpy.clip(mask, 0, 1), info


# Later maskers read earlier ones.
MASKER_ORDER = [
    "whole_frame", "parsenet", "sapiens", "mouth", "face_skin", "defocus", "ocr", "strokes",
]


def default_maskers() -> dict:
    """Create every masker without loading models (models load on first use via Models)."""
    parse = ParseNetMasker()
    sap = SapiensMasker(parse)
    return {
        "whole_frame": WholeFrameMasker(),
        "parsenet": parse,
        "sapiens": sap,
        "mouth": MouthMasker(parse, sap),
        "face_skin": FaceSkinMasker(parse),
        "defocus": DefocusMasker(),
        "ocr": OcrTextMasker(parse),
        "strokes": StrokeTextMasker(),
    }


# -- blending --------------------------------------------------------------------------------------

def lap_blend(
    base: numpy.ndarray, top: numpy.ndarray, w: numpy.ndarray, levels: int
) -> numpy.ndarray:
    """Blend top over base using a Laplacian pyramid and soft mask `w`."""
    h, width = w.shape
    levels = max(0, min(levels, int(math.log2(max(2, min(h, width)))) - 3))
    diff = (top - base).astype(numpy.float32)
    pyr_diff, pyr_weights = [diff], [w.astype(numpy.float32)]
    for _ in range(levels):
        pyr_diff.append(cv2.pyrDown(pyr_diff[-1]))
        pyr_weights.append(cv2.pyrDown(pyr_weights[-1]))
    acc = pyr_diff[-1] * pyr_weights[-1][..., None]
    for level in range(levels - 1, -1, -1):
        size = (pyr_diff[level].shape[1], pyr_diff[level].shape[0])
        lap = pyr_diff[level] - cv2.pyrUp(pyr_diff[level + 1], dstsize=size)
        acc = cv2.pyrUp(acc, dstsize=size) + lap * pyr_weights[level][..., None]
    return base + acc


def lab_mean_shift(
    cand: numpy.ndarray, anchor: numpy.ndarray, core: numpy.ndarray, max_dl: float, max_dab: float
):
    """Shift cand's LAB mean inside core toward anchor's (clamped). Return (image, shift)."""
    if core.sum() < 64:
        return cand, [0.0, 0.0, 0.0]
    lab_cand = cv2.cvtColor(numpy.clip(cand, 0, 1).astype(numpy.float32), cv2.COLOR_RGB2LAB)
    lab_anchor = cv2.cvtColor(numpy.clip(anchor, 0, 1).astype(numpy.float32), cv2.COLOR_RGB2LAB)
    delta = lab_anchor[core].mean(axis=0) - lab_cand[core].mean(axis=0)
    delta[0] = numpy.clip(delta[0], -max_dl, max_dl)
    delta[1:] = numpy.clip(delta[1:], -max_dab, max_dab)
    if numpy.abs(delta).max() < 0.05:
        return cand, [round(float(val), 3) for val in delta]
    out = cv2.cvtColor((lab_cand + delta).astype(numpy.float32), cv2.COLOR_LAB2RGB)
    return numpy.clip(out, 0, 1), [round(float(val), 3) for val in delta]


# -- checks ----------------------------------------------------------------------------------------

def _gray(img):
    """Compute 0-255 luminance from an RGB float32 frame."""
    return img @ LUMA * 255.0


def hf_energy(img: numpy.ndarray, core: numpy.ndarray) -> float:
    """Compute mean high-frequency luminance energy inside `core`."""
    if not core.any():
        return 0.0
    gray = _gray(img)
    return float(numpy.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.0))[core].mean())


def edge_ncc(first: numpy.ndarray, second: numpy.ndarray, core: numpy.ndarray) -> float:
    """Compute normalized cross-correlation of gradient magnitudes inside `core`."""
    def grad_mag(img):
        """Return Sobel gradient magnitude on lightly blurred luminance."""
        gray = cv2.GaussianBlur(_gray(img), (0, 0), 0.8)
        return numpy.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))

    vals_a, vals_b = grad_mag(first)[core], grad_mag(second)[core]
    if vals_a.size < 64:
        return float("nan")
    vals_a, vals_b = vals_a - vals_a.mean(), vals_b - vals_b.mean()
    denom = numpy.sqrt((vals_a * vals_a).sum() * (vals_b * vals_b).sum()) + 1e-9
    return float((vals_a * vals_b).sum() / denom)


def iris_lab(img: numpy.ndarray, core: numpy.ndarray):
    """Return mean LAB of the darker half of eye pixels (iris and pupil, excluding catchlights)."""
    if core.sum() < 32:
        return None
    lab = cv2.cvtColor(numpy.clip(img, 0, 1).astype(numpy.float32), cv2.COLOR_RGB2LAB)
    luma_vals = lab[..., 0][core]
    dark = core & (lab[..., 0] <= numpy.median(luma_vals))
    return lab[dark].mean(axis=0) if dark.sum() >= 16 else None


@dataclass
class _CheckCase:
    """Bundle region, trial image, input crop, and faithful reference for a check."""

    region: Region
    trial: numpy.ndarray
    inp: numpy.ndarray
    ref: dict | None


class Checker:
    """Run a region's checks on one trial composite.

    Face-type checks compare against the faithful candidate's trial.
    """

    def __init__(self, photo: Photo, models: Models, thresholds: dict):
        """Bind photo, models, and check thresholds."""
        self.photo, self.models, self.thresholds = photo, models, thresholds

    def face_numbers(self, trial: numpy.ndarray, region: Region) -> dict:
        """Compute AdaFace identity similarity and optional eDifFIQA score for a face ROI."""
        geometry = self.photo.geometry
        if (
            geometry is None
            or region.masker not in ("parsenet", "mouth", "face_skin")
            or self.photo.e_input is None
        ):
            return {"note": "no face geometry or input embedding"}
        top, _, left, _ = region.box
        face112 = score.align_112(trial, geometry.lm - numpy.array([left, top], numpy.float64))
        emb = self.models.embed(face112)
        out = {"vs_input": round(float(emb @ self.photo.e_input), 4)}
        if self.photo.centroid is not None:
            out["vs_gallery"] = round(float(emb @ self.photo.centroid), 4)
        qual = self.models.face_quality(face112)
        if qual is not None:
            out["face_quality"] = round(qual, 4)
        return out

    def _check_identity(self, case: _CheckCase) -> dict:
        """Verify face identity similarity and check for gallery-pulled hallucination."""
        thresholds = self.thresholds
        result = self.face_numbers(case.trial, case.region)
        if "vs_input" not in result:
            return {**result, "pass": True}
        result["pass"] = result["vs_input"] >= thresholds["identity_min"]
        if case.ref and "vs_input" in case.ref.get("identity", {}) and "vs_gallery" in result:
            ref_id = case.ref["identity"]
            gallery_up = result["vs_gallery"] - ref_id.get("vs_gallery", result["vs_gallery"])
            input_down = ref_id["vs_input"] - result["vs_input"]
            flagged = bool(
                gallery_up >= thresholds["hallucination_gallery_up"]
                and input_down >= thresholds["hallucination_input_down"]
            )
            result["hallucination_flag"] = flagged
            result["pass"] = result["pass"] and not flagged
        return result

    def _check_specks(self, name: str, case: _CheckCase) -> dict:
        """Count new speck artifacts inside skin, hair, or eye-lid cores."""
        _, _, left, _ = case.region.box
        top = case.region.box[0]
        if name == "eye_specks":
            # Lids and lash line around the eye: skin-coloured in the input only.
            iris = case.region.cores.get("iris")
            iris_dil = (
                cv2.dilate(iris.astype(numpy.uint8), _disk(3)).astype(bool)
                if iris is not None
                else False
            )
            core = speck.skin_colour(case.inp, (case.region.mask > 0.5) & ~iris_dil)
        else:
            core = case.region.cores.get("hair" if name == "hair_specks" else "skin")
            if core is None:
                core = case.region.mask > 0.9
            if name != "hair_specks":
                core = speck.skin_colour(case.inp, core)
        if core.sum() == 0:
            return {"pass": True, "note": "no pixels to search"}
        found = speck.find_specks(case.trial, case.inp, core, self.photo.face_width)
        top_specks = [
            {**item, "x": item["x"] + left, "y": item["y"] + top}
            for item in found["specks"][:5]
        ]
        base = (case.ref or {}).get(name, {}).get("count")
        allow = self.thresholds["hair_specks_extra"] if name == "hair_specks" else 0
        return {
            "count": found["count"], "top": top_specks, "radius_px": found["radius_px"],
            "faithful_count": base,
            "pass": found["count"] <= (base if base is not None else found["count"]) + allow,
        }

    def _check_skin_or_plastic(self, name: str, case: _CheckCase) -> dict:
        """Check skin texture preservation, tone fidelity, and specular shine."""
        core = case.region.cores.get("skin")
        if name == "plastic":
            if core is None or core.sum() < 256:
                return {"pass": True, "note": "no skin core"}
            tex = detail.skin_texture(_gray(case.trial), core)
            base = (case.ref or {}).get("plastic", {}).get("texture")
            return {
                "texture": tex, "faithful_texture": base,
                "input_texture": detail.skin_texture(_gray(case.inp), core),
                "pass": base is None or tex is None or tex >= self.thresholds["plastic_min"] * base,
            }
        scale_k = case.region.info.get("k")
        if core is None or core.sum() < 256 or not scale_k:
            return {"pass": True, "note": "no skin core"}
        if name == "skin_tone":
            top, bottom, left, right = case.region.box
            result = skin.tone_numbers(
                case.trial,
                self.photo.faithful[top:bottom, left:right],
                core,
                skin.tone_sigma(scale_k),
            )
            result["pass"] = bool(
                result["dl_p95"] <= self.thresholds["skin_tone_dl"]
                and result["dab_p95"] <= self.thresholds["skin_tone_dab"]
            )
            return result
        result = skin.detail_stats(case.trial, core, skin.frame_sigma(scale_k))
        result["pass"] = bool(result["bright_p999"] <= self.thresholds["skin_shine_max"])
        return result

    def _check_eye_colour(self, case: _CheckCase) -> dict:
        """Compare iris LAB shift against the faithful frame's shift."""
        core = case.region.cores.get("iris")
        trial_lab = iris_lab(case.trial, core) if core is not None else None
        inp_lab = iris_lab(case.inp, core) if core is not None else None
        if trial_lab is None or inp_lab is None:
            return {"pass": True, "note": "eye not readable (closed or too small)"}
        delta = trial_lab - inp_lab
        if case.ref is None:
            return {"delta_lab": [round(float(val), 2) for val in delta], "pass": True}
        ref_delta = case.ref.get("eye_colour", {}).get("delta_lab")
        rel = delta - numpy.asarray(ref_delta) if ref_delta is not None else delta
        passed = (
            abs(rel[0]) <= self.thresholds["eye_delta_l"]
            and max(abs(rel[1]), abs(rel[2])) <= self.thresholds["eye_delta_ab"]
        )
        return {
            "delta_lab": [round(float(val), 2) for val in delta],
            "vs_faithful": [round(float(val), 2) for val in rel],
            "pass": bool(passed),
        }

    def _check_text_string(self, case: _CheckCase) -> dict:
        """Verify every OCR-readable line matches the reference or faithful reading."""
        from . import ocr
        lines = case.region.info.get("lines") or []
        if not lines:
            return {"pass": True, "note": "no readable lines"}
        top, _, left, _ = case.region.box
        trial_bgr8 = _to_bgr8(case.trial)
        ref_lines = (case.ref or {}).get("text_string", {}).get("lines")
        rows, ok_all = [], True
        for idx, line in enumerate(lines):
            quad = numpy.asarray(line["quad"], numpy.float32) - numpy.array(
                [left, top], numpy.float32
            )
            got, conf = self.models.ocr().read(trial_bgr8, quad)
            row = {
                "reference": line["reference"], "from": line["reference_from"],
                "read": got, "conf": round(conf, 3),
            }
            if ref_lines is None:
                row["pass"] = True
            else:
                faith_read = ref_lines[idx]["read"]
                row["pass"] = ocr.same_text(got, line["reference"]) or (
                    not ocr.same_text(faith_read, line["reference"])
                    and ocr.same_text(got, faith_read)
                )
            ok_all &= row["pass"]
            rows.append(row)
        return {"lines": rows, "pass": bool(ok_all)}

    def run(self, name: str, region: Region, trial: numpy.ndarray, ref: dict | None) -> dict:
        """Run one named check on a trial composite and return its result dict."""
        top, bottom, left, right = region.box
        case = _CheckCase(region, trial, self.photo.input_up[top:bottom, left:right], ref)
        if name == "identity":
            return self._check_identity(case)
        if name in ("skin_specks", "specks", "hair_specks", "eye_specks"):
            return self._check_specks(name, case)
        if name in ("plastic", "skin_tone", "skin_shine"):
            return self._check_skin_or_plastic(name, case)
        if name == "eye_colour":
            return self._check_eye_colour(case)
        if name == "teeth":
            geometry = self.photo.geometry
            if geometry is None or not geometry.mouth_box:
                return {"pass": True, "note": "no mouth box"}
            mx0, my0, mx1, my1 = geometry.mouth_box
            mouth_box = [mx0 - left, my0 - top, mx1 - left, my1 - top]
            mouth_res = mouthcheck.check_mouth(case.inp, trial, mouth_box, 1.0)
            keys = ("flag", "teeth_share_in", "teeth_share_out", "blobs_in", "blobs_out")
            return {key: mouth_res[key] for key in keys} | {"pass": not mouth_res["flag"]}
        if name == "bokeh_soft":
            core = region.mask > 0.9
            step = max(1, int(math.sqrt(core.size / 4e6)))
            sub_core = core[::step, ::step]
            hf_trial = hf_energy(trial[::step, ::step], sub_core)
            hf_faith = hf_energy(self.photo.faithful[top:bottom:step, left:right:step], sub_core)
            ratio = hf_trial / hf_faith if hf_faith > 0 else 1.0
            return {
                "hf": round(hf_trial, 4), "faithful_hf": round(hf_faith, 4),
                "ratio": round(ratio, 3), "pass": ratio <= self.thresholds["bokeh_hf_max"],
            }
        if name == "text_string":
            return self._check_text_string(case)
        if name == "text_edges":
            ncc = edge_ncc(trial, case.inp, region.mask > 0.5)
            base = (ref or {}).get("text_edges", {}).get("ncc")
            passed = base is None or not (ncc < base - self.thresholds["text_ncc_drop"])
            return {"ncc": round(ncc, 4), "faithful_ncc": base, "pass": passed}
        return {"pass": True, "note": f"unknown check {name}"}


# -- the compositor --------------------------------------------------------------------------------

@dataclass
class _ComposeState:
    """Hold mutable state shared across regions while composing one photo."""

    photo: Photo
    regions: dict
    masker_log: dict
    chain: dict
    checker: Checker
    cache: dict
    laid: list
    out: numpy.ndarray | None
    quality: bool


class Compositor:
    """Composite regions from multiple upscale candidates using recipe gates or quality pick."""

    def __init__(
        self,
        recipe: dict | None = None,
        models: Models | None = None,
        maskers: dict | None = None,
        log=print,
    ):
        """Initialize the compositor with a recipe, model cache, maskers, and log callback."""
        self.recipe = recipe or load_recipe()
        self.models = models or Models("cpu")
        self.maskers = maskers or default_maskers()
        for mname, opts in (self.recipe.get("masker_options") or {}).items():
            if mname in self.maskers:
                self.maskers[mname].options = dict(opts)
        self.log = log
        self._crops: dict = {}

    @property
    def faithful(self) -> str:
        """Return the faithful candidate name (recipe key `faithful`, defaulting to `noface`)."""
        return self.recipe.get("faithful", "noface")

    def _read(self, photo: Photo, name: str, box=None, cache: dict | None = None):
        """Read a candidate frame or box as float32 RGB, or return None when missing."""
        cand_path = photo.candidates.get(name)
        if name == self.faithful:
            full = photo.faithful
            return full if box is None else full[box[0]:box[1], box[2]:box[3]].copy()
        if cand_path is None or not Path(cand_path).exists():
            return None
        key = (name, tuple(box)) if box is not None else None
        if key is not None and key in self._crops:
            return self._crops[key].copy()
        if cache is not None and name in cache:
            full = cache[name]
        else:
            img = cv2.imread(str(cand_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                return None
            img = numpy.ascontiguousarray(img[..., 2::-1][..., :3])
            full = img.astype(numpy.float32) / (65535.0 if img.dtype == numpy.uint16 else 255.0)
            if full.shape[:2] != photo.frame_size:
                target_wh = (photo.frame_size[1], photo.frame_size[0])
                photo.notes.setdefault("resampled", []).append(
                    f"{name} {full.shape[1]}x{full.shape[0]} -> {target_wh[0]}x{target_wh[1]}"
                )
                full = cv2.resize(full, target_wh, interpolation=cv2.INTER_CUBIC)
            if cache is not None:
                cache[name] = full
        if box is None:
            return full
        top, bottom, left, right = box
        crop = full[top:bottom, left:right].copy()
        if (bottom - top) * (right - left) <= 16_000_000:
            self._crops[key] = crop.copy()
        return crop

    def find_regions(self, photo: Photo) -> tuple[dict, dict]:
        """Run every needed masker in order and collect regions for this photo."""
        regions, masker_log = {}, {}
        needed = {self.recipe["regions"][rname]["masker"] for rname in self.recipe["order"]}
        if "mouth" in needed:
            needed.add("sapiens")            # mouth reads Sapiens' teeth and lips when available
        for mname in MASKER_ORDER:
            if mname not in needed or mname not in self.maskers:
                continue
            masker = self.maskers[mname]
            ok, why = masker.available()
            if not ok:
                masker_log[mname] = {"available": False, "why": why}
                continue
            found = masker.masks(photo, self.models)
            masker_log[mname] = {"available": True, "found": sorted(found)}
            state = getattr(masker, "state", None)
            if state:
                extra = {
                    key: val for key, val in state.items() if key in ("passes", "used", "why")
                }
                masker_log[mname].update(extra)
            for rname, reg in found.items():
                if self.recipe["regions"].get(rname, {}).get("masker") == mname:
                    regions[rname] = reg
        return regions, masker_log

    @staticmethod
    def _build_work_region(
        rname: str, reg: Region, frame_hw: tuple[int, int], pad: int
    ) -> tuple[Region, numpy.ndarray]:
        """Expand a region's box for pyramid blending and pad its mask and cores."""
        height, width = frame_hw
        top, bottom, left, right = reg.box
        work_box = (
            max(0, top - pad), min(height, bottom + pad),
            max(0, left - pad), min(width, right + pad),
        )
        wy0, wy1, wx0, wx1 = work_box
        weights = numpy.zeros((wy1 - wy0, wx1 - wx0), numpy.float32)
        weights[top - wy0:bottom - wy0, left - wx0:right - wx0] = reg.mask
        work = Region(rname, work_box, weights, reg.masker, reg.info)
        for key, core in reg.cores.items():
            full = numpy.zeros(weights.shape, core.dtype)
            full[top - wy0:bottom - wy0, left - wx0:right - wx0] = core
            work.cores[key] = full
        return work, weights

    def _candidate_role(self, cand: str, spec: dict, fallback: str) -> str:
        """Return a candidate's role label for the toolchain record."""
        if cand in spec["use"]:
            return "use"
        if cand in spec.get("probe", []):
            return "probe"
        if cand == fallback and cand != self.faithful:
            return "fallback"
        return "reference"

    def _blend_candidate(
        self, state: _ComposeState, cand: str, work: Region, base_crop: numpy.ndarray
    ) -> tuple[numpy.ndarray | None, list[float]]:
        """Read, tone-match, and pyramid-blend one candidate inside `work.box`."""
        if cand == AS_LAID:
            return base_crop.copy(), [0.0, 0.0, 0.0]
        cache = state.cache if work.name == "bokeh" else None
        img = self._read(state.photo, cand, box=work.box, cache=cache)
        if img is None:
            return None, [0.0, 0.0, 0.0]
        shift = [0.0, 0.0, 0.0]
        if cand != self.faithful:
            wy0, wy1, wx0, wx1 = work.box
            anchor = state.photo.faithful[wy0:wy1, wx0:wx1]
            thresholds = self.recipe["thresholds"]
            img, shift = lab_mean_shift(
                img, anchor, work.mask > 0.5,
                thresholds["tone_max_dl"], thresholds["tone_max_dab"],
            )
        trial = lap_blend(base_crop, img, work.mask, self.recipe["blend"]["levels"])
        del img
        return trial, shift

    def _score_candidates(
        self, state: _ComposeState, work: Region, spec: dict, qstate: dict | None
    ) -> tuple[dict, dict]:
        """Blend and score every candidate for one non-base region."""
        wy0, wy1, wx0, wx1 = work.box
        base_crop = state.out[wy0:wy1, wx0:wx1]
        gate = self.recipe["gating"]
        fallback = spec.get("fallback", self.faithful)
        if fallback == AS_LAID:
            self._before[work.name] = base_crop.copy()
        order = [self.faithful]
        for cand in spec["use"] + spec.get("probe", []) + [fallback]:
            if cand not in order:
                order.append(cand)
        scored, trials = {}, {}
        for cand in order:
            trial, shift = self._blend_candidate(state, cand, work, base_crop)
            if trial is None:
                scored[cand] = {"on_disk": False}
                continue
            result = {"tone_shift_lab": shift}
            ref = scored.get(self.faithful)
            for chk in spec.get("checks", []):
                result[chk] = state.checker.run(chk, work, trial, ref)
            gating = [chk for chk in spec.get("checks", []) if gate.get(chk, True)]
            result["passes"] = all(result[chk].get("pass", True) for chk in gating)
            result["role"] = self._candidate_role(cand, spec, fallback)
            scored[cand] = result
            if qstate is not None and (cand == self.faithful or cand in spec["use"]):
                ftrial = trials.get(self.faithful) if cand != self.faithful else trial
                self._q_measure(qstate, cand, trial, result, ftrial)
            if cand in spec["use"] or cand in (self.faithful, fallback):
                trials[cand] = trial
            else:
                del trial
        return scored, trials

    def _skip_reasons(self, spec: dict, scored: dict, skipped: list[str]) -> str:
        """Describe why candidates ahead of the winner in `spec['use']` were skipped."""
        gate = self.recipe["gating"]
        reasons = []
        for used in skipped:
            if not scored.get(used, {}).get("on_disk", True):
                reasons.append(f"{used}: not on disk")
                continue
            failed = [
                chk for chk in spec.get("checks", [])
                if gate.get(chk, True) and not scored[used][chk].get("pass", True)
            ]
            reasons.append(f"{used}: failed {', '.join(failed)}")
        return "; ".join(reasons)

    def _pick_first_passing(self, spec: dict, scored: dict, trials: dict) -> tuple[str | None, str]:
        """Pick the first `use` candidate in recipe order that passed every gate, or fallback."""
        for cand in spec["use"]:
            if cand not in trials or not scored[cand]["passes"]:
                continue
            skipped = list(spec["use"][:spec["use"].index(cand)])
            why = self._skip_reasons(spec, scored, skipped) if skipped else "first in the recipe"
            return cand, why
        fallback = spec.get("fallback", self.faithful)
        if fallback == AS_LAID:
            return AS_LAID, (
                "no candidate passed every check; the composite stays as it was laid "
                "(the region's fallback)"
            )
        picked = self.faithful if self.faithful in trials else None
        why = (
            "no candidate passed every check; the faithful frame (compromise)"
            if picked
            else "no candidate on disk"
        )
        return picked, why

    def _lay_base(self, state: _ComposeState, spec: dict, entry: dict) -> None:
        """Select and store the base frame for a photo."""
        if state.quality:
            out = self._q_base(state.photo, spec, state.regions, state.cache, entry)
            state.out = out.copy()
            return
        for cand in spec["use"]:
            out = self._read(state.photo, cand, cache=state.cache)
            if out is not None:
                entry.update(picked=cand, why="first base candidate on disk")
                state.out = out.copy()
                return
        raise FileNotFoundError(f"no base candidate on disk for {state.photo.name}")

    def _prepare_region_work(self, state: _ComposeState, rname: str, entry: dict) -> Region | None:
        """Validate, feather, and pad one region for blending, or record why it was skipped."""
        spec = self.recipe["regions"][rname]
        if state.photo.name in spec.get("skip", []):
            entry.update(picked=None, why="skipped for this photo by the recipe")
            state.regions.pop(rname, None)
            self.log(f"{rname}: skipped by the recipe")
            return None
        reg = state.regions.get(rname)
        if reg is None:
            why = (
                state.masker_log.get(spec["masker"], {}).get("why")
                or "the masker found no such region in this photo"
            )
            entry.update(picked=None, why=why)
            return None
        feather = self.recipe["blend"]["feather_px"]
        if feather > 0:
            reg.mask = numpy.clip(cv2.GaussianBlur(reg.mask, (0, 0), feather), 0, 1)
        pad = 3 * (2 ** self.recipe["blend"]["levels"])
        work, weights = self._build_work_region(rname, reg, state.photo.frame_size, pad)
        entry["info"] = {key: val for key, val in reg.info.items() if not key.startswith("_")}
        entry["area_px"] = int((weights > 0.5).sum())
        return work

    def _lay_region(self, state: _ComposeState, rname: str) -> None:
        """Pick a candidate for one region and lay it onto `state.out`."""
        spec = self.recipe["regions"][rname]
        entry = {"masker": spec["masker"], "use": spec["use"], "probe": spec.get("probe", [])}
        state.chain["regions"][rname] = entry
        if rname == "base":
            self._lay_base(state, spec, entry)
            return
        work = self._prepare_region_work(state, rname, entry)
        if work is None:
            return
        qstate = (
            self._q_region(state.photo, rname, work, state.regions, state.out)
            if state.quality
            else None
        )
        scored, trials = self._score_candidates(state, work, spec, qstate)
        picked, why = self._pick_first_passing(spec, scored, trials)
        if qstate is not None:
            picked, why = self._q_choose(qstate, spec, scored, (picked, why), entry)
        if picked is not None:
            wy0, wy1, wx0, wx1 = work.box
            state.out[wy0:wy1, wx0:wx1] = numpy.clip(trials[picked], 0, 1)
            self._apply_local_fill(state, work, qstate, trials, picked)
        entry.update(picked=picked, why=why, scores=scored, box=list(work.box))
        if spec.get("fallback", self.faithful) != self.faithful:
            entry["fallback"] = spec["fallback"]
        state.regions[rname] = work
        state.laid.append(rname)
        del trials
        self.log(f"{rname}: {picked} ({why})")

    def _apply_local_fill(
        self,
        state: _ComposeState,
        work: Region,
        qstate: dict | None,
        trials: dict,
        picked: str,
    ) -> None:
        """Apply optional tile-level local fill on a quality-picked region."""
        lf_cfg = self.qtable.get("local_fill") if qstate is not None else None
        if (
            not lf_cfg
            or qstate["gate_only"]
            or qstate["ctx"].region not in lf_cfg.get("regions", [])
            or picked == AS_LAID
        ):
            return
        wy0, wy1, wx0, wx1 = work.box
        passing = [cand for cand in qstate.get("clean", []) if cand in trials and cand != AS_LAID]
        filled, used = qpick.local_fill(
            trials, picked, passing, work.mask > 0.5,
            qpick._luma(state.photo.faithful[wy0:wy1, wx0:wx1]), qstate["edges"], lf_cfg,
        )
        if filled is not None:
            state.out[wy0:wy1, wx0:wx1] = filled
            entry = state.chain["regions"][work.name]
            entry["local_fill"] = {"tiles_from": used, "tile_px": int(lf_cfg.get("tile", 64))}
            self.log(f"{work.name}: local fill from {used}")

    def _apply_grain(self, state: _ComposeState) -> None:
        """Add matched film grain over the regions that asked for it."""
        gmask = numpy.zeros(state.photo.frame_size, numpy.float32)
        skin_core = numpy.zeros(state.photo.frame_size, bool)
        for rname in self.recipe["order"]:
            if not (self.recipe["regions"][rname].get("grain") and rname in state.regions):
                continue
            if not state.chain["regions"][rname].get("picked"):
                continue
            reg = state.regions[rname]
            top, bottom, left, right = reg.box
            gmask[top:bottom, left:right] = numpy.maximum(gmask[top:bottom, left:right], reg.mask)
            if "skin" in reg.cores:
                skin_core[top:bottom, left:right] |= reg.cores["skin"]
        if gmask.any():
            state.out, ginfo = detail.add_grain(
                state.out, state.photo.input_up, gmask, skin_core, state.photo.face_width, 1234
            )
            state.chain["grain"] = dict(ginfo)
        else:
            state.chain["grain"] = {"note": "no face region took a candidate, no grain"}

    def _init_compose_state(self, photo: Photo) -> _ComposeState:
        """Build initial toolchain record, region masks, and quality settings for `compose`."""
        faithful_name = self.faithful
        self._crops = {}
        self._before = {}
        regions, masker_log = self.find_regions(photo)
        cand_paths = {
            key: (str(val) if Path(val).exists() else None)
            for key, val in photo.candidates.items()
        }
        chain = {
            "name": photo.name, "member": photo.member, "faithful": faithful_name,
            "masks_from": self.recipe.get("masks_from", faithful_name),
            "maskers": masker_log, "regions": {},
            "candidates": cand_paths, "notes": photo.notes,
        }
        quality = self.recipe.get("pick", "first") == "quality"
        if quality:
            chain["pick"] = "quality"
            chain["qpick_context"] = dict(photo.notes.get("context", {}))
            self.qcrops: dict = {}
            self._q_tools()
            kind = photo.notes.get("faithful_kind", faithful_name)
            self.qtable = qpick.for_faithful(self.qtable_as_written, kind)
            chain["faithful_kind"] = kind
        return _ComposeState(
            photo=photo, regions=regions, masker_log=masker_log, chain=chain,
            checker=Checker(photo, self.models, self.recipe["thresholds"]),
            cache={}, laid=[], out=None, quality=quality,
        )

    def compose(self, photo: Photo) -> tuple[numpy.ndarray, dict, dict]:
        """Compose every recipe region and return `(composite, toolchain_record, regions)`."""
        order = self.recipe["order"]
        state = self._init_compose_state(photo)
        late = [rname for rname in order if self.recipe["regions"][rname].get("after_grain")]
        for rname in order:
            if rname not in late:
                self._lay_region(state, rname)
        state.out = self.recheck(photo, state.out, state.regions, state.laid, state.chain)
        self._apply_grain(state)
        if late:
            first_late = len(state.laid)
            for rname in late:
                self._lay_region(state, rname)
            rolled = state.chain["rollback"] if isinstance(state.chain["rollback"], list) else []
            state.out = self.recheck(
                photo, state.out, state.regions, state.laid[first_late:], state.chain
            )
            late_rolled = (
                state.chain["rollback"] if isinstance(state.chain["rollback"], list) else []
            )
            state.chain["rollback"] = (rolled + late_rolled) or "none"
            state.chain["after_grain"] = late
        edge_cfg = self.qtable.get("edge_colour") if state.quality else None
        if edge_cfg:
            state.out, share = qpick.edge_colour(
                numpy.clip(state.out, 0, 1), photo.faithful, float(edge_cfg["excess"])
            )
            state.chain["edge_colour"] = {
                "excess": float(edge_cfg["excess"]), "pixels_changed": round(share, 5),
            }
            self.log(f"edge colour: {share:.2%} of the pixels took the faithful frame's colour")
        state.chain["toolchain"] = toolchain_string(state.chain, order)
        return numpy.clip(state.out, 0, 1).astype(numpy.float32), state.chain, state.regions

    # -- the quality pick (recipe key `pick: quality`, pipeline/qpick.py) -------------------------

    def _q_tools(self):
        """Load the qpick table and IQA models on first use (callers may stub `self.iqa`)."""
        if getattr(self, "qtable", None) is None:
            table_cfg = self.recipe.get("qpick_table")
            table_path = Path(table_cfg) if table_cfg else qpick.TABLE_FILE
            if not table_path.is_absolute():
                table_path = qpick.TABLE_FILE.parent.parent / table_path
            self.qtable = qpick.load_table(table_path)
            self.qtable_as_written = self.qtable
        if getattr(self, "iqa", None) is None:
            self.iqa = qpick.IQA("cpu")
        return self.qtable, self.iqa

    def _q_context(
        self, photo: Photo, rname: str, mask: numpy.ndarray, box, regions: dict
    ) -> qpick.Context:
        """Build a qpick Context using the defocus masker's blurry-and-far map when present."""
        dbg = regions["bokeh"].info.get("_debug", {}) if regions.get("bokeh") is not None else {}
        soft = (dbg["blurry"] & dbg["far"]) if "blurry" in dbg and "far" in dbg else None
        share = qpick.in_focus_share(soft, mask, box, photo.frame_size)
        out_of_focus = None if share is None else share < 0.5
        return qpick.region_context(rname, photo.notes.get("context", {}), out_of_focus)

    def _q_region(
        self, photo: Photo, rname: str, work: Region, regions: dict, out: numpy.ndarray
    ) -> dict:
        """Prepare quality-pick measurement targets and patch boxes for one region."""
        table, _ = self._q_tools()
        context = self._q_context(photo, rname, work.mask, work.box, regions)
        factors, rows, gate_only = qpick.factors_for(table, context)
        wy0, wy1, wx0, wx1 = work.box
        core = work.mask > 0.5
        luma_faithful = qpick._luma(photo.faithful[wy0:wy1, wx0:wx1])
        patches = qpick.patch_boxes(core, luma_faithful)
        view_scale = (
            min(1.0, qpick.VIEW_EDGE / max(photo.frame_size))
            if table.get("strokes_at_view")
            else 1.0
        )
        qstate = {
            "ctx": context, "factors": factors, "rows": rows, "gate_only": gate_only,
            "core": core, "mask": work.mask, "patches": patches,
            "edges": qpick.edge_pixels(luma_faithful, core), "box": work.box,
            "raw": {}, "same_as": {}, "kept": [], "name": rname, "photo": photo, "out": out,
            "lids": work.cores.get("lids") if factors.get("strokes") else None,
            "view": view_scale,
        }
        ys_nz, xs_nz = numpy.nonzero(core)
        small = len(ys_nz) and (
            ys_nz.max() - ys_nz.min() < qpick.CROP
            and xs_nz.max() - xs_nz.min() < qpick.CROP
        )
        if patches and not small:
            py0, py1, px0, px1 = patches[0]
            qstate["crop_center"] = [(py0 + py1) // 2, (px0 + px1) // 2]
        elif len(ys_nz):
            qstate["crop_center"] = [
                int(ys_nz.min() + ys_nz.max()) // 2,
                int(xs_nz.min() + xs_nz.max()) // 2,
            ]
        else:
            qstate["crop_center"] = [core.shape[0] // 2, core.shape[1] // 2]
        self.qcrops[rname] = {
            "center_frame": [qstate["crop_center"][0] + wy0, qstate["crop_center"][1] + wx0],
            "crops": {},
        }
        return qstate

    def _q_face512(self, qstate: dict, trial: numpy.ndarray) -> numpy.ndarray | None:
        """Extract the aligned 512 face crop for face-region quality evaluation."""
        geometry = qstate["photo"].geometry
        if geometry is None or qstate["name"] not in qpick.FACE_REGIONS:
            return None
        gy0, gy1, gx0, gx1 = geometry.box
        wy0, wy1, wx0, wx1 = qstate["box"]
        canvas = qstate["out"][gy0:gy1, gx0:gx1].copy()
        iy0, iy1, ix0, ix1 = max(gy0, wy0), min(gy1, wy1), max(gx0, wx0), min(gx1, wx1)
        if iy1 > iy0 and ix1 > ix0:
            patch = trial[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0]
            canvas[iy0 - gy0:iy1 - gy0, ix0 - gx0:ix1 - gx0] = patch
        return score.face_crop_512(canvas, geometry.lm - numpy.array([gx0, gy0], numpy.float64))

    def _q_measure(
        self, qstate: dict, cand: str, trial: numpy.ndarray, result: dict, ftrial: numpy.ndarray
    ) -> None:
        """Compute raw quality numbers for one candidate trial in `qstate`."""
        if qstate["gate_only"]:
            return
        for prev, ptrial in qstate["kept"]:
            if qpick.same_pixels(trial, ptrial, qstate["core"]):
                qstate["raw"][cand] = dict(qstate["raw"][prev])
                qstate["same_as"][cand] = prev
                return
        photo = qstate["photo"]
        wy0, wy1, wx0, wx1 = qstate["box"]
        ctxd = photo.notes.get("context", {})
        ident = result.get("identity", {}).get("vs_input")
        _, iqa = self._q_tools()
        need_face = bool(qstate["factors"].get("face_iqa"))
        qstate["raw"][cand] = qpick.measure(
            trial, ftrial, photo.input_up[wy0:wy1, wx0:wx1], qstate["core"], qstate["mask"],
            qstate["patches"], iqa, qstate["ctx"], ctxd.get("shrink_factor"),
            self._q_face512(qstate, trial) if need_face else None, ident,
            qstate["edges"], qstate["lids"], qstate["view"],
        )
        qstate["kept"].append((cand, trial))

    def _q_select_and_record(
        self, qstate: dict, spec: dict, first_pick: tuple, qual_rec: dict, entry: dict
    ):
        """Run sharpness filter, VLM adjustment, and tie-breaking for `_q_choose`."""
        first, first_why = first_pick
        table = self.qtable
        passing = qual_rec["passing"]
        units = qual_rec["units"]
        share = (
            qpick.never_softer_share(table, qstate["ctx"])
            if qstate["factors"].get("detail", 0) > 0
            else None
        )
        bar_max = qpick.bar_overshoot_max(table, qstate["ctx"])
        running, dropped = qpick.never_softer(
            qstate["raw"], units, passing, share, over_max_raw=bar_max
        )
        qstate["clean"] = qpick.clean(qstate["raw"], units, passing, over_max_raw=bar_max)
        if dropped:
            qual_rec["softer_than_the_sharpest"] = dropped
        totals = {cand: qpick.total(units[cand], qstate["factors"]) for cand in running}
        if (table.get("vlm") or {}).get("enabled"):
            (wy0, wy1, wx0, wx1), (center_y, center_x) = qstate["box"], qstate["crop_center"]
            ref_crop = qpick.crop_at(qstate["photo"].input_up[wy0:wy1, wx0:wx1], center_y, center_x)
            totals = qpick.vlm_adjust(
                table, qstate["ctx"].rtype, totals, self.qcrops[qstate["name"]]["crops"],
                ref_crop, self.faithful, qual_rec,
            )
        if (first == AS_LAID or first not in passing) and not passing:
            qual_rec["why"] = "no candidate passed every gate: " + first_why
            entry["quality"] = qual_rec
            return first, first_why
        picked, why = qpick.choose(
            totals, first if first in running else None, spec["use"], table["margin"]
        )
        if dropped and first in dropped:
            why += f"; the recipe's pick {first} was out: {dropped[first]}"
        picked, why = self._q_forced(qstate["name"], passing, picked, why)
        qual_rec["why"] = why
        entry["quality"] = qual_rec
        return picked, why

    def _q_choose(self, qstate: dict, spec: dict, scored: dict, first_pick: tuple, entry: dict):
        """Select the quality winner among passing `use` candidates and record details."""
        first, first_why = first_pick
        table = self.qtable
        qual_rec = {
            "context": qstate["ctx"].as_dict(),
            "rows": qstate["rows"],
            "factors": qstate["factors"],
            "patches_box_px": [list(map(int, patch)) for patch in qstate["patches"]],
            "crop_center_frame": self.qcrops[qstate["name"]]["center_frame"],
        }
        entry["first_pick"] = {"picked": first, "why": first_why}
        qstate["kept"].clear()
        if qstate["gate_only"]:
            qual_rec["why"] = (
                "gate-only region: the recipe order decides among candidates that pass"
            )
            entry["quality"] = qual_rec
            return first, first_why + " (gate-only region)"
        ref = qstate["raw"].get(self.faithful, {})
        passing = [
            cand for cand in spec["use"]
            if cand in qstate["raw"] and scored.get(cand, {}).get("passes")
        ]
        scales, free = qpick.scales_for(table, qstate["ctx"])
        units = {
            cand: qpick.units(qstate["raw"][cand], ref, scales, table["clip"], free)
            for cand in qstate["raw"]
        }
        qual_rec.update(
            raw=qstate["raw"],
            units=units,
            totals={cand: qpick.total(units[cand], qstate["factors"]) for cand in units},
            same_pixels_as=qstate["same_as"],
            passing=passing,
        )
        return self._q_select_and_record(qstate, spec, first_pick, qual_rec, entry)

    def _q_forced(self, rname: str, passing: list, picked, why: str):
        """Override the pick with `self.q_force[rname]` when it passed its gates."""
        forced = (getattr(self, "q_force", None) or {}).get(rname)
        if forced is None or forced == picked or forced not in passing:
            return picked, why
        return forced, f"whole-frame check: {forced} in place of {picked} ({why})"

    @staticmethod
    def _base_free_mask(frame_hw: tuple[int, int], regions: dict) -> numpy.ndarray:
        """Compute a boolean mask of pixels outside every non-base region."""
        height, width = frame_hw
        scale = 512 / max(height, width)
        small_h, small_w = max(8, round(height * scale)), max(8, round(width * scale))
        claimed = numpy.zeros((small_h, small_w), numpy.float32)
        for rname, reg in regions.items():
            if rname == "base":
                continue
            top, bottom, left, right = reg.box
            new_size = (
                max(1, round((right - left) * scale)),
                max(1, round((bottom - top) * scale)),
            )
            resized = cv2.resize(reg.mask, new_size, interpolation=cv2.INTER_AREA)
            ys_start, xs_start = round(top * scale), round(left * scale)
            crop_h = min(resized.shape[0], small_h - ys_start)
            crop_w = min(resized.shape[1], small_w - xs_start)
            patch = claimed[ys_start:ys_start + crop_h, xs_start:xs_start + crop_w]
            claimed[ys_start:ys_start + crop_h, xs_start:xs_start + crop_w] = numpy.maximum(
                patch, resized[:crop_h, :crop_w]
            )
        free_small = (claimed < 0.5).astype(numpy.uint8)
        return cv2.resize(free_small, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)

    def _measure_base_candidates(
        self,
        photo: Photo,
        use_list: list,
        free: numpy.ndarray,
        patches: list,
        context: qpick.Context,
    ) -> tuple[dict, dict]:
        """Load and score every available `use` candidate across free base patches."""
        _, iqa = self._q_tools()
        shrink = photo.notes.get("context", {}).get("shrink_factor")
        raw, frames = {}, {}
        for cand in [self.faithful] + [used for used in use_list if used != self.faithful]:
            img = self._read(photo, cand, cache=None)
            if img is None:
                continue
            frames[cand] = img
            per_patch = []
            for top, bottom, left, right in patches:
                core = free[top:bottom, left:right]
                faithful_tile = photo.faithful[top:bottom, left:right]
                per_patch.append(
                    qpick.measure(
                        img[top:bottom, left:right], faithful_tile,
                        photo.input_up[top:bottom, left:right], core,
                        core.astype(numpy.float32), [(0, bottom - top, 0, right - left)],
                        iqa, context, shrink, None, None,
                        qpick.edge_pixels(qpick._luma(faithful_tile), core),
                    )
                )
            raw[cand] = {
                key: (
                    round(float(numpy.mean([
                        patch[key] for patch in per_patch if patch.get(key) is not None
                    ])), 4)
                    if any(patch.get(key) is not None for patch in per_patch)
                    else None
                )
                for key in qpick.TERMS
            }
        return raw, frames

    def _q_base_local_fill(self, photo: Photo, base_ctx: dict) -> numpy.ndarray:
        """Apply optional tile-level local fill to the chosen base frame."""
        table, picked = self.qtable, base_ctx["picked"]
        frames, entry = base_ctx["frames"], base_ctx["entry"]
        out = frames[picked]
        lf_cfg = table.get("local_fill")
        if not (lf_cfg and "base" in lf_cfg.get("regions", []) and len(frames) > 1):
            return out
        luma_f = qpick._luma(photo.faithful)
        candidates = [
            cand for cand in base_ctx["raw"] if cand in base_ctx["use"] and cand in frames
        ]
        clean_cands = qpick.clean(
            base_ctx["raw"], base_ctx["units"], candidates,
            over_max_raw=qpick.bar_overshoot_max(table, base_ctx["context"]),
        )
        filled, used = qpick.local_fill(
            frames, picked, clean_cands, base_ctx["free"],
            luma_f, qpick.edge_pixels(luma_f, base_ctx["free"]), lf_cfg,
        )
        del luma_f
        if filled is not None:
            out = filled
            entry["local_fill"] = {"tiles_from": used, "tile_px": int(lf_cfg.get("tile", 64))}
            self.log(f"base: local fill from {used}")
        return out

    def _q_base_vlm_and_pick(
        self, photo: Photo, base_args: dict, prep: dict
    ) -> tuple[str, dict]:
        """Apply optional VLM adjustment and select the final base candidate."""
        table, context = self.qtable, base_args["context"]
        spec, patches = base_args["spec"], base_args["patches"]
        frames, entry = base_args["frames"], base_args["entry"]
        height, width = photo.frame_size
        totals = prep["totals"]
        running, dropped, first = prep["running"], prep["dropped"], prep["first"]
        center = (
            [(patches[0][0] + patches[0][1]) // 2, (patches[0][2] + patches[0][3]) // 2]
            if patches
            else [height // 2, width // 2]
        )
        if (table.get("vlm") or {}).get("enabled"):
            crops = {cand: qpick.crop_at(frame, *center) for cand, frame in frames.items()}
            totals = qpick.vlm_adjust(
                table, context.rtype, totals, crops,
                qpick.crop_at(photo.input_up, *center), self.faithful, entry,
            )
        picked, why = qpick.choose(
            totals, first if first in running else None, spec["use"], table["margin"]
        )
        if dropped and first in dropped:
            why += f"; the recipe's pick {first} was out: {dropped[first]}"
        picked, why = self._q_forced("base", list(totals), picked, why)
        self.qcrops["base"] = {
            "center_frame": center,
            "crops": {cand: qpick.crop_at(frame, *center) for cand, frame in frames.items()},
        }
        entry.update(
            picked=picked, why=why,
            first_pick={"picked": first, "why": "first base candidate on disk"},
            quality={
                "context": context.as_dict(), "rows": base_args["rows"],
                "factors": base_args["factors"], "raw": base_args["raw"],
                "units": prep["units"], "totals": totals, "why": why,
                "patches_box_px": [list(map(int, patch)) for patch in patches],
                **({"softer_than_the_sharpest": dropped} if dropped else {}),
                "crop_center_frame": center,
            },
        )
        return picked, prep["units"]

    def _q_base_select(self, photo: Photo, base_args: dict) -> tuple[str, dict]:
        """Normalize base quality metrics, filter soft candidates, and pick a winner."""
        table, context, raw = self.qtable, base_args["context"], base_args["raw"]
        spec, factors, frames = base_args["spec"], base_args["factors"], base_args["frames"]
        first = next(cand for cand in spec["use"] if cand in frames)
        scales, allow = qpick.scales_for(table, context)
        units = {
            cand: qpick.units(raw[cand], raw[self.faithful], scales, table["clip"], allow)
            for cand in raw
        }
        share = qpick.never_softer_share(table, context) if factors.get("detail", 0) > 0 else None
        use_cands = [cand for cand in raw if cand in spec["use"]]
        running, dropped = qpick.never_softer(
            raw, units, use_cands, share, over_max_raw=qpick.bar_overshoot_max(table, context),
        )
        totals = {cand: qpick.total(units[cand], factors) for cand in running}
        prep = {
            "units": units, "totals": totals, "running": running,
            "dropped": dropped, "first": first,
        }
        return self._q_base_vlm_and_pick(photo, base_args, prep)

    def _q_base(
        self, photo: Photo, spec: dict, regions: dict, cache: dict, entry: dict
    ) -> numpy.ndarray:
        """Select the base frame by quality over patches outside all other regions."""
        del cache
        table, _ = self._q_tools()
        height, width = photo.frame_size
        free = self._base_free_mask(photo.frame_size, regions)
        context = self._q_context(
            photo, "base", free.astype(numpy.float32), (0, height, 0, width), regions
        )
        factors, rows, _ = qpick.factors_for(table, context)
        luma_faithful = qpick._luma(photo.faithful)
        patches = qpick.patch_boxes(free, luma_faithful)
        del luma_faithful
        raw, frames = self._measure_base_candidates(photo, spec["use"], free, patches, context)
        if not frames:
            raise FileNotFoundError(f"no base candidate on disk for {photo.name}")
        base_args = {
            "context": context, "raw": raw, "spec": spec, "patches": patches,
            "factors": factors, "rows": rows, "frames": frames, "entry": entry,
        }
        picked, units = self._q_base_select(photo, base_args)
        base_ctx = {
            "picked": picked, "raw": raw, "units": units, "use": spec["use"],
            "free": free, "context": context, "frames": frames, "entry": entry,
        }
        out = self._q_base_local_fill(photo, base_ctx)
        del frames
        return out

    def _rollback_region(
        self, photo: Photo, out: numpy.ndarray, check_ctx: dict, failed: list[str]
    ) -> None:
        """Roll back one failed region to its fallback crop, sparing later covered pixels."""
        idx = check_ctx["idx"]
        rname = check_ctx["laid"][idx]
        entry = check_ctx["chain"]["regions"][rname]
        spec = self.recipe["regions"][rname]
        work = check_ctx["regions"][rname]
        wy0, wy1, wx0, wx1 = work.box
        cover = self._cover(idx, check_ctx["laid"], check_ctx["regions"], check_ctx["chain"], work)
        target = spec.get("fallback", self.faithful)
        before = getattr(self, "_before", {}).get(rname) if target == AS_LAID else None
        if before is None:
            target = self.faithful
        fallback_crop = before if before is not None else photo.faithful[wy0:wy1, wx0:wx1]
        blended = lap_blend(
            out[wy0:wy1, wx0:wx1], fallback_crop,
            work.mask * (1 - cover), self.recipe["blend"]["levels"],
        )
        out[wy0:wy1, wx0:wx1] = numpy.clip(blended, 0, 1)
        picked = entry.get("picked")
        entry["rolled_back"] = {"from": picked, "to": target, "failed_at_the_end": failed}
        self.log(
            f"{rname}: rolled back from {picked} to {target} "
            f"(failed {', '.join(failed)} on the finished composite)"
        )

    def _recheck_one(self, photo: Photo, out: numpy.ndarray, check_ctx: dict) -> bool:
        """Run final gating checks on one laid region and roll back if a check fails."""
        rname = check_ctx["laid"][check_ctx["idx"]]
        entry, spec = check_ctx["chain"]["regions"][rname], self.recipe["regions"][rname]
        picked = entry.get("picked")
        checks = [chk for chk in spec.get("checks", []) if self.recipe["gating"].get(chk, True)]
        if picked in (None, self.faithful, AS_LAID) or not checks:
            return False
        work = check_ctx["regions"][rname]
        wy0, wy1, wx0, wx1 = work.box
        ref = entry["scores"].get(self.faithful)
        final = out[wy0:wy1, wx0:wx1]
        results = {chk: check_ctx["checker"].run(chk, work, final, ref) for chk in checks}
        failed = [
            chk for chk in checks
            if not results[chk].get("pass", True) and entry["scores"][picked][chk].get("pass", True)
        ]
        keep_keys = (
            "pass", "vs_input", "vs_gallery", "count", "texture",
            "ratio", "ncc", "delta_lab", "flag",
        )
        entry["final_check"] = {
            "failed_now": failed,
            **{
                chk: {key: val for key, val in res_dict.items() if key in keep_keys}
                for chk, res_dict in results.items()
            },
        }
        if not failed:
            return False
        self._rollback_region(photo, out, check_ctx, failed)
        return True

    def recheck(
        self, photo: Photo, out: numpy.ndarray, regions: dict, laid: list, chain: dict
    ) -> numpy.ndarray:
        """Re-run gating checks on the finished composite and roll back failed regions.

        Each pick was scored before later regions went on top of it, so once every region is
        laid, gating checks rerun on the final image and roll back regressions except where
        a later region covers them.
        """
        checker = Checker(photo, self.models, self.recipe["thresholds"])
        rolled = []
        check_ctx = {
            "regions": regions, "laid": laid, "chain": chain, "checker": checker, "idx": 0,
        }
        for idx in range(len(laid) - 1, -1, -1):
            check_ctx["idx"] = idx
            if self._recheck_one(photo, out, check_ctx):
                rolled.append(laid[idx])
        chain["rollback"] = rolled or "none"
        return out

    @staticmethod
    def _cover(idx: int, laid: list, regions: dict, chain: dict, work: Region) -> numpy.ndarray:
        """Compute how much of work's box is covered by regions laid after `laid[idx]`."""
        wy0, wy1, wx0, wx1 = work.box
        cover = numpy.zeros(work.mask.shape, numpy.float32)
        for later in laid[idx + 1:]:
            if chain["regions"][later].get("picked") is None:
                continue
            later_reg = regions[later]
            ly0, ly1, lx0, lx1 = later_reg.box
            iy0, iy1, ix0, ix1 = max(wy0, ly0), min(wy1, ly1), max(wx0, lx0), min(wx1, lx1)
            if iy1 > iy0 and ix1 > ix0:
                cover[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0] = numpy.maximum(
                    cover[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0],
                    later_reg.mask[iy0 - ly0:iy1 - ly0, ix0 - lx0:ix1 - lx0],
                )
        return cover


def toolchain_string(chain: dict, order: list) -> str:
    """Format one-line `region@candidate` summary matching 4KAgent's toolchain format.

    Joined with `; ` because candidate names contain hyphens; rolled-back regions show both
    their final target and original pick.
    """
    parts = []
    for rname in order:
        entry = chain["regions"].get(rname, {})
        picked = entry.get("picked")
        if picked is None:
            continue
        rolled = entry.get("rolled_back")
        text = (
            f"{rname}@{rolled['to']} (rolled back from {rolled['from']})"
            if rolled
            else f"{rname}@{picked}"
        )
        parts.append(text)
    return "; ".join(parts)


# -- overlay ---------------------------------------------------------------------------------------

CANDIDATE_COLOURS = {
    "noface": (60, 140, 255),
    "seedvr2": (255, 150, 40),
    "seedvr2-detail": (240, 220, 40),
    "seedvr2-detail-q": (40, 210, 80),
    "refs": (230, 40, 40),
    "flux-detail": (220, 60, 220),
    "kandinsky": (40, 220, 220),
    "ft": (120, 200, 255),
    "seedvr2-detail-ft": (150, 255, 120),
    "refs-skin-ft": (255, 120, 180),
}


def _draw_overlay_legend(out: numpy.ndarray, chain: dict, order: list) -> None:
    """Draw a candidate-colour legend onto the top-left corner of an overlay image."""
    used = sorted({
        (chain["regions"][rname].get("rolled_back") or {}).get("to")
        or chain["regions"][rname].get("picked")
        for rname in order
        if chain["regions"].get(rname, {}).get("picked")
    } - {AS_LAID})
    legend_y = 8
    font = cv2.FONT_HERSHEY_SIMPLEX
    for cand in used:
        col = CANDIDATE_COLOURS.get(cand, (128, 128, 128))
        cv2.rectangle(out, (8, legend_y), (26, legend_y + 16), col, -1)
        cv2.putText(out, cand, (32, legend_y + 13), font, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, cand, (32, legend_y + 13), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        legend_y += 22


def overlay(
    img: numpy.ndarray, regions: dict, chain: dict, order: list, max_edge: int = 1600
) -> numpy.ndarray:
    """Render a uint8 RGB diagnostic overlay showing each region's chosen candidate."""
    height, width = img.shape[:2]
    scale = min(1.0, max_edge / max(height, width))
    size = (round(width * scale), round(height * scale))
    base = cv2.resize(numpy.clip(img, 0, 1), size, interpolation=cv2.INTER_AREA)
    source_idx = numpy.full((size[1], size[0]), -1, numpy.int32)
    names = list(CANDIDATE_COLOURS)
    base_pick = chain["regions"]["base"].get("picked")
    source_idx[:] = names.index(base_pick) if base_pick in names else -1
    outlines = []
    for rname in order:
        if rname == "base" or rname not in regions:
            continue
        entry = chain["regions"][rname]
        pick = (entry.get("rolled_back") or {}).get("to") or entry.get("picked")
        if pick in (None, AS_LAID):          # nothing laid: the colours under it stay
            continue
        reg = regions[rname]
        top, bottom, left, right = reg.box
        full = numpy.zeros((height, width), numpy.uint8)
        full[top:bottom, left:right] = (reg.mask > 0.5).astype(numpy.uint8)
        small = cv2.resize(full, size, interpolation=cv2.INTER_NEAREST).astype(bool)
        source_idx[small] = names.index(pick) if pick in names else -1
        outlines.append((rname, small))
    tint = numpy.zeros_like(base)
    for idx, cand in enumerate(names):
        tint[source_idx == idx] = numpy.array(CANDIDATE_COLOURS[cand], numpy.float32) / 255.0
    out = (numpy.clip(base * 0.55 + tint * 0.45, 0, 1) * 255 + 0.5).astype(numpy.uint8)
    for rname, mask in outlines:
        cnts, _ = cv2.findContours(
            mask.astype(numpy.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 1)
        if cnts:
            x, y, _, _ = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            cv2.putText(
                out, rname, (x + 2, max(12, y + 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
            )
    _draw_overlay_legend(out, chain, order)
    return out

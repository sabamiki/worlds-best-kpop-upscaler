"""Mask v2: fewer, better masks for the compositor (docs/mask-research.md, docs/mask-downloads.md).

One masker, "mask_v2", gives the regions that used to come from three sources:

- hair: a soft alpha matte. Sapiens2 (0.8B) finds the hair over the whole frame and in a window round it;
  SAM 2.1 (Hiera Large) cuts a cleaner hard mask from points sampled on Sapiens2's sure hair, with negative
  points on the sure face, hat and background next to it; ViTMatte (small) then solves the alpha inside a
  trimap band drawn round that mask, which takes in the strand edges and anywhere the two disagree. On
  Christmas Epsilon, Sapiens v1 missed the hair below the shoulders (IoU 0.50 against the matte) and its head
  pass called the hat fur an arm; Sapiens2 (0.91), SAM 2.1 (0.95) and the matte all cover the whole hair.
- person: BiRefNet_HR-matting's alpha over the whole frame (the silhouette with soft hair edges). It
  can't tell hair from hat inside the body, so it's never used as a hair mask.
- clothing, body_skin: Sapiens2's groups over the whole frame, with the hair taken out.
- face, eyes, face_covered: ParseNet in the face's 512 crop, as before (compositor.ParseNetMasker).

Use it from a recipe: give a region `masker: mask_v2`, and build the compositor with
`Compositor(recipe, maskers=mask_v2.with_mask_v2(compositor.default_maskers()))`. with_mask_v2 also puts
"mask_v2" into compositor.MASKER_ORDER (right after parsenet), because find_regions skips any masker the
order doesn't name. Every model loads from its local folder with the Hugging Face hub offline.

Device: the Models object's device ("cpu" by default; "cuda" only under the GPU lock). CPU times on the
9800X3D for a 2880 x 4320 frame: Sapiens2 about 15 s a pass, SAM 2.1 about 10 s, ViTMatte about 20 s on a
2000-pixel window, BiRefNet about 50 s.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch

from . import compositor as C
from . import paths

SAPIENS2 = paths.BIG_MODELS / "segment" / "sapiens2-seg-0.8b"
SAM2 = paths.BIG_MODELS / "segment" / "sam2.1-hiera-large"
VITMATTE = paths.BIG_MODELS / "matting" / "vitmatte-small-composition-1k"
BIREFNET = paths.BIG_MODELS / "matting" / "birefnet-hr-matting"

# Sapiens2's 29 classes (sapiens2 docs/SEG.md); the HF config only says LABEL_0..28.
S2_CLASSES = ("Background", "Apparel", "Eyeglass", "Face_Neck", "Hair", "Left_Foot", "Left_Hand", "Left_Lower_Arm",
              "Left_Lower_Leg", "Left_Shoe", "Left_Sock", "Left_Upper_Arm", "Left_Upper_Leg", "Lower_Clothing",
              "Right_Foot", "Right_Hand", "Right_Lower_Arm", "Right_Lower_Leg", "Right_Shoe", "Right_Sock",
              "Right_Upper_Arm", "Right_Upper_Leg", "Torso", "Upper_Clothing", "Lower_Lip", "Upper_Lip",
              "Lower_Teeth", "Upper_Teeth", "Tongue")
S2 = {n: i for i, n in enumerate(S2_CLASSES)}
S2_GROUPS = {
    "clothing": ["Upper_Clothing", "Lower_Clothing", "Apparel", "Left_Shoe", "Right_Shoe", "Left_Sock", "Right_Sock"],
    "body_skin": ["Torso", "Left_Upper_Arm", "Right_Upper_Arm", "Left_Lower_Arm", "Right_Lower_Arm", "Left_Hand",
                  "Right_Hand", "Left_Upper_Leg", "Right_Upper_Leg", "Left_Lower_Leg", "Right_Lower_Leg",
                  "Left_Foot", "Right_Foot"],
}
NOT_HAIR = ["Face_Neck", "Apparel", "Background", "Upper_Clothing", "Eyeglass"]   # where negative points come from

SURE = 0.8                  # Sapiens2 probability that counts as sure, for points
SAM_AGREE = 0.6             # SAM's mask is used when its IoU with Sapiens2's hair is at least this
MATTE_MAX_SIDE = 2048       # ViTMatte runs on the hair window shrunk to this side at most
BIREFNET_SIZE = 2048        # BiRefNet_HR-matting's training size


def _rgb(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def _spread_points(mask: np.ndarray, n: int, rng: np.random.Generator) -> list:
    """Up to n (x, y) points inside mask, spread out (farthest-point sampling from a random start)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    pts = np.stack([xs, ys], 1).astype(np.float64)
    if len(pts) > 20000:
        pts = pts[rng.choice(len(pts), 20000, replace=False)]
    chosen = [pts[rng.integers(len(pts))]]
    d = np.linalg.norm(pts - chosen[0], axis=1)
    while len(chosen) < min(n, len(pts)):
        i = int(d.argmax())
        chosen.append(pts[i])
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return [[float(x), float(y)] for x, y in chosen]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


class MaskV2Masker(C.RegionMasker):
    name = "mask_v2"

    def __init__(self, parse: C.ParseNetMasker | None = None):
        self.parse = parse or C.ParseNetMasker()
        self._m: dict = {}
        self.state: dict = {}

    def available(self):
        missing = [p.name for p in (SAPIENS2, SAM2, VITMATTE, BIREFNET) if not (p / "model.safetensors").exists()]
        return (not missing), ("missing: " + ", ".join(missing)) if missing else ""

    # -- models (loaded on first use) ------------------------------------------------------------

    def _load(self, key, device):
        if key in self._m:
            return self._m[key]
        import transformers as T
        if key == "sapiens2":
            m = (T.Sapiens2ForSemanticSegmentation.from_pretrained(str(SAPIENS2)).eval().to(device),
                 T.AutoImageProcessor.from_pretrained(str(SAPIENS2)))
        elif key == "sam2":
            m = (T.Sam2Model.from_pretrained(str(SAM2)).eval().to(device), T.Sam2Processor.from_pretrained(str(SAM2)))
        elif key == "vitmatte":
            m = (T.VitMatteForImageMatting.from_pretrained(str(VITMATTE)).eval().to(device),
                 T.VitMatteImageProcessor.from_pretrained(str(VITMATTE)))
        else:   # birefnet: the repo's own birefnet.py, read before first use (bb_pretrained false: no torch.load)
            m = T.AutoModelForImageSegmentation.from_pretrained(str(BIREFNET), trust_remote_code=True).eval().float().to(device)
        self._m[key] = m
        return m

    # -- passes ----------------------------------------------------------------------------------

    def sapiens2_probs(self, rgb8: np.ndarray, device: str) -> np.ndarray:
        """29 x H x W class probabilities at rgb8's size."""
        from PIL import Image
        model, proc = self._load("sapiens2", device)
        inp = proc(images=Image.fromarray(rgb8), return_tensors="pt").to(device)
        with torch.inference_mode():
            lg = model(**inp).logits[0].float()
        p = torch.softmax(lg, 0)[None]
        p = torch.nn.functional.interpolate(p, size=rgb8.shape[:2], mode="bilinear", align_corners=False)[0]
        return p.cpu().numpy()

    def sam_hair(self, rgb8, pos, neg, prior: np.ndarray, device: str):
        """SAM 2.1's hair mask (probability) from the points, the candidate closest to the Sapiens2 prior."""
        from PIL import Image
        model, proc = self._load("sam2", device)
        inp = proc(images=Image.fromarray(rgb8), input_points=[[pos + neg]],
                   input_labels=[[[1] * len(pos) + [0] * len(neg)]], return_tensors="pt").to(device)
        with torch.inference_mode():
            o = model(**inp, multimask_output=True)
        masks = proc.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu(), binarize=False)[0][0]
        probs = torch.sigmoid(masks).numpy()
        ious = [_iou(p > 0.5, prior) for p in probs]
        k = int(np.argmax(ious))
        return probs[k], ious[k], [round(float(s), 3) for s in o.iou_scores[0, 0].cpu()]

    def matte(self, rgb8, hard: np.ndarray, unsure: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
        """ViTMatte alpha for the hair from a trimap round `hard`; `unsure` pixels go in the unknown band too."""
        from PIL import Image
        h, w = hard.shape
        s = min(1.0, MATTE_MAX_SIDE / max(h, w))
        side = max(h, w) * s
        k_in = C._disk(max(4, int(0.008 * side)))
        k_out = C._disk(max(6, int(0.013 * side)))
        hb = hard.astype(np.uint8)
        tri = np.full((h, w), 128, np.uint8)
        tri[cv2.erode(hb, k_in) > 0] = 255
        tri[cv2.dilate(hb, k_out) == 0] = 0
        tri[unsure] = 128
        img, t = rgb8, tri
        if s < 1:
            size = (round(w * s), round(h * s))
            img = cv2.resize(rgb8, size, interpolation=cv2.INTER_AREA)
            t = cv2.resize(tri, size, interpolation=cv2.INTER_NEAREST)
        model, proc = self._load("vitmatte", device)
        inp = proc(images=Image.fromarray(img), trimaps=Image.fromarray(t), return_tensors="pt").to(device)
        with torch.inference_mode():
            a = model(**inp).alphas[0, 0].float().cpu().numpy()[:img.shape[0], :img.shape[1]]
        if s < 1:
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(a, 0, 1), tri

    def person_alpha(self, rgb8, device: str) -> np.ndarray:
        model = self._load("birefnet", device)
        x = cv2.resize(rgb8, (BIREFNET_SIZE, BIREFNET_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        xt = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(device)
        with torch.inference_mode():
            p = model(xt)[-1].sigmoid()[0, 0].float().cpu().numpy()
        return cv2.resize(p, (rgb8.shape[1], rgb8.shape[0]), interpolation=cv2.INTER_LINEAR)

    # -- the masker ------------------------------------------------------------------------------

    def masks(self, photo: C.Photo, models: C.Models) -> dict:
        dev = models.device
        H, W = photo.hw
        rgb8 = _rgb(photo.for_masks)
        rng = np.random.default_rng(0)
        out, st = {}, {"device": dev}
        # 1. Sapiens2 over the frame, then again in a window round its hair; hair is the max of the two.
        pf = self.sapiens2_probs(rgb8, dev)
        hair_p = pf[S2["Hair"]]
        ys, xs = np.nonzero(hair_p > 0.5)
        if len(ys) == 0:
            st["why"] = "Sapiens2 found no hair"
        else:
            m = int(0.06 * max(H, W))
            y0, y1 = max(0, ys.min() - m), min(H, ys.max() + m)
            x0, x1 = max(0, xs.min() - m), min(W, xs.max() + m)
            win = rgb8[y0:y1, x0:x1]
            pw = self.sapiens2_probs(win, dev)
            prior_p = np.maximum(hair_p[y0:y1, x0:x1], pw[S2["Hair"]])
            prior = prior_p > 0.5
            # 2. SAM 2.1 from points: sure hair positive, sure face/hat/background within reach negative.
            sure = cv2.erode((prior_p > SURE).astype(np.uint8), C._disk(max(3, int(0.01 * max(win.shape))))) > 0
            near = cv2.dilate(prior.astype(np.uint8), C._disk(max(8, int(0.04 * max(win.shape))))) > 0
            notp = pw[[S2[n] for n in NOT_HAIR]].max(0) > SURE
            pos = _spread_points(sure, 6, rng)
            neg = _spread_points(notp & near & ~prior, 8, rng)
            hard, why = prior, "Sapiens2 hair (no SAM points)"
            if pos:
                sp, iou, scores = self.sam_hair(win, pos, neg, prior, dev)
                st.update(sam_iou_with_sapiens2=round(iou, 3), sam_scores=scores, points={"pos": len(pos), "neg": len(neg)})
                if iou >= SAM_AGREE:
                    hard, why = sp > 0.5, "SAM 2.1 hair"
                else:
                    why = f"Sapiens2 hair (SAM 2.1 disagreed, IoU {iou:.2f})"
            unsure = hard ^ prior
            # 3. ViTMatte alpha in the band round it.
            alpha, _ = self.matte(win, hard, unsure, dev)
            st.update(hair_from=why, hair_window=[int(y0), int(y1), int(x0), int(x1)])
            reg = C.Region("hair", (int(y0), int(y1), int(x0), int(x1)), alpha.astype(np.float32), self.name,
                           {"sources": why + " + ViTMatte alpha"})
            reg.cores["hair"] = cv2.erode((alpha > 0.9).astype(np.uint8), C._disk(3)) > 0
            out["hair"] = reg
        # 4. Clothing and body skin from Sapiens2, hair taken out.
        hair_full = np.zeros((H, W), np.float32)
        if "hair" in out:
            y0, y1, x0, x1 = out["hair"].box
            hair_full[y0:y1, x0:x1] = out["hair"].mask
        for g, names in S2_GROUPS.items():
            m = np.clip(pf[[S2[n] for n in names]].sum(0) - hair_full, 0, 1)
            if (m > 0.5).sum() > 0.001 * H * W:
                out[g] = C.Region(g, (0, H, 0, W), cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5), self.name,
                                  {"sources": "Sapiens2 " + "+".join(names[:3]) + ("..." if len(names) > 3 else "")})
        # 5. The person silhouette.
        out["person"] = C.Region("person", (0, H, 0, W), self.person_alpha(rgb8, dev).astype(np.float32), self.name,
                                 {"sources": "BiRefNet_HR-matting"})
        # 6. Faces from ParseNet, as before (its own hair is dropped).
        if self.parse.available()[0]:
            for k, r in self.parse.masks(photo, models).items():
                if k != "hair":
                    out[k] = C.Region(r.name, r.box, r.mask, self.name, {**r.info, "sources": "ParseNet"}, dict(r.cores))
        self.state = {"used": st, "why": st.get("why", "")}
        return out


def with_mask_v2(maskers: dict) -> dict:
    """The compositor's maskers plus mask_v2 (sharing ParseNet), with mask_v2 in compositor.MASKER_ORDER."""
    if "mask_v2" not in C.MASKER_ORDER:
        C.MASKER_ORDER.insert(C.MASKER_ORDER.index("parsenet") + 1, "mask_v2")
    out = dict(maskers)
    out["mask_v2"] = MaskV2Masker(maskers.get("parsenet"))
    return out

"""Stage 4: paste restored faces back into the stage 2 frame (research.md section 1, stage 4).

Our own helper, built on facexlib's FaceRestoreHelper logic, because the
stage 2 frame is bigger than the image the faces were cropped from. Per face:

1. Map the aligned 512 face into the frame: the inverse of the stage 1
   alignment, scaled by the real stage 2 / stage 1 size ratio, with
   pixel-centre mapping (an output pixel's centre sits at
   (x + 0.5) * scale - 0.5 in input pixels).
2. When the face covers more than 512 px in the frame, enlarge the restored
   face with 4xNomos2_hq_dat2 first and shrink it to the exact size, so it
   isn't softer than the frame around it.
3. Mask: ParseNet face classes (no hat, neck, necklace, clothes, background,
   or hair, see PASTE_HAIR), blurred in the 512 face space so the feather grows with the
   face, times facexlib's eroded and blurred square mask, times the gate's
   opacity.
4. LAB colour match of the face to the stage 2 pixels under the mask.
5. Grain, last: fine luma grain at the noise level of the frame around the
   face, so the face isn't cleaner than its surroundings.
"""

import math

import cv2
import numpy as np
import torch

from . import gpu, loaders, measure, paths, tiles

# ParseNet classes (PSFRGAN order, checked on the test portrait's label map):
# 0 background, 1 skin, 2 nose, 3 glasses, 4-5 eyes, 6-7 brows, 8-9 ears,
# 10 mouth, 11-12 lips, 13 hair, 14 hat, 15 earring, 16 necklace, 17 neck,
# 18 clothes. Never pasted: background, hat, necklace, neck and clothes.
#
# Hair (13) is left out too, so the frame keeps its own stage 2 hair. facexlib
# pastes hair, and so did the first smoke run, but the 512 crop's top edge
# cuts straight across the hair, which left a visible band where sharp
# stage 2 hair met softer CodeFormer hair (both branches, 2026-11-30). With
# hair out, the edge of the paste runs along the hairline, a natural edge.
# Set PASTE_HAIR = True to go back to facexlib's set.
PASTE_HAIR = False
FACE_CLASSES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15] + ([13] if PASTE_HAIR else [])
PARSE_BLUR_SIGMA_512 = 11.0   # facexlib's value, applied twice in 512 face space; starting value
PARSE_EDGE_CLEAR_512 = 10     # zero this many 512-space pixels at the crop border (facexlib)
L_STD_CLAMP = (0.9, 1.1)      # starting value, tune on real photos. Limits on the L contrast change
AB_STD_CLAMP = (0.7, 1.4)     # starting value, tune on real photos. Limits on the a and b spread change
ENLARGE_MODEL = "4xNomos2_hq_dat2"  # research.md: enlarge a restored face that covers more than 512 px
GRAIN_SEED = 1234


def _map_to_frame(affine: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """2x3 map from aligned 512 pixels to stage 2 frame pixels."""
    inv = cv2.invertAffineTransform(np.asarray(affine, dtype=np.float64))
    return np.array([[sx * inv[0, 0], sx * inv[0, 1], sx * inv[0, 2] + 0.5 * sx - 0.5],
                     [sy * inv[1, 0], sy * inv[1, 1], sy * inv[1, 2] + 0.5 * sy - 0.5]])


def _from_size(m: np.ndarray, size: int) -> np.ndarray:
    """Re-base a map that takes 512-grid pixels so it takes size-grid pixels instead."""
    r = 512.0 / size
    pre = np.array([[r, 0, 0.5 * r - 0.5], [0, r, 0.5 * r - 0.5], [0, 0, 1]])
    return (np.vstack([m, [0, 0, 1]]) @ pre)[:2]


def map_points(m: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return pts @ m[:, :2].T + m[:, 2]


def frame_box(face, sx: float, sy: float, x0: float, y0: float, x1: float, y1: float, frame_hw) -> list[int]:
    """Bounding box in the frame of a rectangle given in aligned 512 pixels."""
    m = _map_to_frame(np.asarray(face.affine), sx, sy)
    pts = map_points(m, [[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
    h, w = frame_hw
    return [int(max(0, math.floor(pts[:, 0].min()))), int(max(0, math.floor(pts[:, 1].min()))),
            int(min(w, math.ceil(pts[:, 0].max()) + 1)), int(min(h, math.ceil(pts[:, 1].max()) + 1))]


def parse_mask(restored_512: np.ndarray, parsenet) -> tuple[np.ndarray, np.ndarray]:
    """Soft 512x512 face mask from ParseNet, and the raw label map."""
    x = loaders.to_nchw(restored_512).to("cuda") * 2.0 - 1.0
    with torch.inference_mode():
        labels = parsenet(x)[0].argmax(dim=1).squeeze(0).cpu().numpy()
    hard = np.isin(labels, FACE_CLASSES).astype(np.float32)
    soft = cv2.GaussianBlur(hard, (0, 0), PARSE_BLUR_SIGMA_512)
    soft = cv2.GaussianBlur(soft, (0, 0), PARSE_BLUR_SIGMA_512)
    e = PARSE_EDGE_CLEAR_512
    soft[:e, :] = soft[-e:, :] = soft[:, :e] = soft[:, -e:] = 0.0
    return np.clip(soft, 0, 1), labels


def _masked_stats(lab: np.ndarray, wt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = wt.sum()
    mean = (lab * wt[..., None]).reshape(-1, 3).sum(0) / total
    var = (((lab - mean) ** 2) * wt[..., None]).reshape(-1, 3).sum(0) / total
    return mean, np.sqrt(np.maximum(var, 1e-8))


def match_lab(face: np.ndarray, target: np.ndarray, wt: np.ndarray) -> tuple[np.ndarray, dict]:
    """Shift the face's LAB mean (and, within limits, spread) to the target pixels under wt."""
    lab_f = cv2.cvtColor(np.clip(face, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    lab_t = cv2.cvtColor(np.clip(target, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    mf, sf = _masked_stats(lab_f, wt)
    mt, st = _masked_stats(lab_t, wt)
    ratio = st / sf
    ratio[0] = np.clip(ratio[0], *L_STD_CLAMP)
    ratio[1:] = np.clip(ratio[1:], *AB_STD_CLAMP)
    out = (lab_f - mf) * ratio + mt
    rgb = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(rgb, 0, 1), {"lab_mean_shift": np.round(mt - mf, 3).tolist(), "lab_std_ratio": np.round(ratio, 3).tolist()}


class Paster:
    """Holds ParseNet and the enlarge model for one frame's faces. Call close() when done."""

    def __init__(self):
        self.parsenet = loaders.load_parsenet("cuda")
        self._enlarger = None
        self._enlarger_dtype = None

    def close(self) -> None:
        self.parsenet = None
        self._enlarger = None
        gpu.free_gpu()

    def _enlarge(self, face_512: np.ndarray, size: int) -> np.ndarray:
        """4x the restored face with 4xNomos2_hq_dat2, then shrink to size x size."""
        if self._enlarger is None:
            model = loaders.load_spandrel(paths.UPSCALE[ENLARGE_MODEL])
            self._enlarger_dtype = loaders.pick_dtype(model, "fp16")
            self._enlarger = model.to("cuda", dtype=self._enlarger_dtype)
        big, _ = tiles.run_tiled(tiles.spandrel_fn(self._enlarger, "cuda", self._enlarger_dtype),
                                 loaders.to_nchw(face_512), self._enlarger.scale, 256, 32)
        big = loaders.to_hwc(big)
        return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)

    def paste(self, frame: np.ndarray, face, restored_512: np.ndarray, stage1_hw, rng) -> tuple[np.ndarray, dict]:
        """Paste one restored face into frame (HxWx3 float32, changed in place and returned)."""
        H, W = frame.shape[:2]
        h1, w1 = stage1_hw
        sx, sy = W / w1, H / h1
        m512 = _map_to_frame(np.asarray(face.affine), sx, sy)
        k = math.sqrt(abs(np.linalg.det(m512[:, :2])))  # frame pixels per aligned pixel
        size = max(16, int(round(512 * k)))
        info = {"frame_scale": [round(sx, 4), round(sy, 4)], "face_side_in_frame_px": size, "opacity": face.opacity}

        # Face at its final pixel size, so the warp below only rotates and shifts.
        if size > 512:
            face_img = self._enlarge(restored_512, size)
            info["enlarged_with"] = ENLARGE_MODEL
        else:
            face_img = cv2.resize(restored_512, (size, size), interpolation=cv2.INTER_AREA)
            info["enlarged_with"] = None
        soft_512, labels = parse_mask(restored_512, self.parsenet)
        info["parse_face_share"] = round(float(np.isin(labels, FACE_CLASSES).mean()), 4)
        soft = cv2.resize(soft_512, (size, size), interpolation=cv2.INTER_LINEAR)
        m = _from_size(m512, size)

        # Work in a region of interest around the face.
        corners = map_points(m, [[0, 0], [size, 0], [0, size], [size, size]])
        x0, y0 = int(max(0, math.floor(corners[:, 0].min()) - 2)), int(max(0, math.floor(corners[:, 1].min()) - 2))
        x1, y1 = int(min(W, math.ceil(corners[:, 0].max()) + 3)), int(min(H, math.ceil(corners[:, 1].max()) + 3))
        rw, rh = x1 - x0, y1 - y0
        mr = m.copy()
        mr[:, 2] -= [x0, y0]
        roi = frame[y0:y1, x0:x1].copy()

        warped = cv2.warpAffine(face_img, mr, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        warped = np.clip(warped, 0, 1)
        parse_w = cv2.warpAffine(soft, mr, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # facexlib's square mask: warp, erode the border, erode by 2 x edge, blur.
        square = cv2.warpAffine(np.ones((size, size), np.float32), mr, (rw, rh), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        e0 = max(2, int(2 * k))
        square = cv2.erode(square, np.ones((e0, e0), np.uint8))
        edge = max(1, int(math.sqrt(square.sum())) // 20)
        square = cv2.erode(square, np.ones((2 * edge, 2 * edge), np.uint8))
        square = cv2.GaussianBlur(square, (2 * edge + 1, 2 * edge + 1), 0)
        mask = np.clip(parse_w * square, 0, 1) * face.opacity
        info["feather_sigma_px"] = round(PARSE_BLUR_SIGMA_512 * math.sqrt(2) * k, 1)
        info["square_edge_px"] = edge

        # Colour: match the face to the stage 2 pixels under the core of the mask.
        core = (mask >= 0.5 * face.opacity).astype(np.float32)
        if core.sum() > 64:
            warped, colour = match_lab(warped, roi, core)
            info.update(colour)

        before = roi.copy()
        roi = mask[..., None] * warped + (1.0 - mask[..., None]) * roi

        # Grain, last: bring the face up to the noise level of the frame around it.
        ring = (cv2.dilate(square, np.ones((2 * edge + 1, 2 * edge + 1), np.uint8)) > 0.01) & (mask < 0.02)
        ring_sigma = measure.noise_sigma(measure.gray255(before), ring) if ring.sum() > 256 else 0.0
        face_sigma = measure.noise_sigma(measure.gray255(roi), mask > 0.95 * face.opacity) if (mask > 0.95 * face.opacity).sum() > 256 else 0.0
        add = math.sqrt(max(0.0, ring_sigma ** 2 - face_sigma ** 2))
        if add > 0:
            grain = rng.normal(0.0, add / 255.0, size=(rh, rw)).astype(np.float32)
            roi = roi + (mask * grain)[..., None]
        info.update(grain_ring_sigma=ring_sigma, grain_face_sigma=face_sigma, grain_added_sigma=round(add, 3))

        frame[y0:y1, x0:x1] = np.clip(roi, 0, 1)
        info["roi"] = [x0, y0, x1, y1]
        self.last_mask = (mask, (x0, y0, x1, y1))  # for the debug images
        return frame, info

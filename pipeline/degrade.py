"""Phone-photo degradation for held-out tests and training pairs (docs/research.md section 4.3).

The chain follows the order in 4.3:

1. random-kernel downscale (the phone shot is smaller than the sharp original)
2. light Gaussian noise
3. noise-reduction smear: bilateral or chroma blur (optional)
4. mild unsharp-mask halo (optional)
5. JPEG, 4:2:0, on a grid shifted by a few pixels
6. a platform resize round trip (down a little, back up to the same size)
7. a second JPEG on the picture's own grid, so its blocks don't line up with
   step 5's, which is what a repost looks like

Differences from 4.3 as written, on purpose: step 5 is always JPEG (no HEVC),
step 7 is always JPEG (no WebP), and step 6 comes back to the same size so the
net scale stays exactly what the caller asked for.

Two sets of ranges:
- "v1" is the chain the teeth test (issue 5) used. The default call,
  degrade_jpeg(rgb, seed), still gives the same bytes as before, so a teeth-test
  rerun matches its records.
- "v2" is tuned on 2026-12-01 against Han's squashed copies next to their X
  originals (_index\\real_pairs.csv, tools/degrade_vs_real.py). It is the one
  configs/wtp_destroyer.yml copies.

Everything comes from one numpy generator seeded per photo, so the same seed
gives the same bytes every time. The settings dict records every choice.
"""

import cv2
import numpy as np

DOWNSCALE = 4                     # net size change for the teeth test and training, so the result lines up with the original
KERNELS = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR,
           "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}
PSNR_SANE = (24.0, 32.0)          # the range the astronaut test should land in

# Every range is [low, high]. Quality ranges include both ends.
PRESETS = {
    "v1": {
        "kernels": ["area", "linear", "cubic", "lanczos"],
        "noise_sigma": [1.0, 3.0],
        "smear_chance": 0.7,
        "bilateral_share": 0.5,          # of the smeared photos, this share gets bilateral, the rest chroma blur
        "bilateral_sigma_color": [15.0, 35.0],
        "bilateral_sigma_space": [1.0, 2.0],
        "chroma_sigma": [1.0, 2.5],
        "unsharp_chance": 0.5,
        "unsharp_amount": [0.1, 0.3],
        "unsharp_radius": [1.0, 1.5],
        "jpeg1_quality": [60, 90],
        "grid_shift_chance": None,       # None: always shift, with no extra draw
        "grid_shift": [1, 7],
        "resize_chance": None,           # None: always, with no extra draw (keeps the teeth-test bytes)
        "resize_scale": [0.85, 0.98],
        "jpeg2_quality": [40, 90],
    },
    "v2": {
        "kernels": ["linear", "cubic", "lanczos"],
        "noise_sigma": [0.0, 1.0],
        "smear_chance": 0.2,
        "bilateral_share": 0.5,
        "bilateral_sigma_color": [10.0, 20.0],
        "bilateral_sigma_space": [1.0, 1.5],
        "chroma_sigma": [1.0, 2.0],
        "unsharp_chance": 0.2,
        "unsharp_amount": [0.05, 0.15],
        "unsharp_radius": [1.0, 1.5],
        "jpeg1_quality": [80, 95],
        "grid_shift_chance": 0.5,
        "grid_shift": [1, 7],
        "resize_chance": 0.2,
        "resize_scale": [0.9, 0.98],
        "jpeg2_quality": [50, 70],
    },
}
DEFAULT_PRESET = "v1"


def crop_to_multiple(rgb: np.ndarray, m: int = DOWNSCALE) -> np.ndarray:
    """Crop from the bottom and right so the top-left pixel grid stays put."""
    h, w = rgb.shape[:2]
    return np.ascontiguousarray(rgb[: h - h % m, : w - w % m])


def _gray_noise(rng, shape, sigma):
    return rng.normal(0.0, sigma / 255.0, size=shape).astype(np.float32)


def _encode_jpeg(rgb_u8: np.ndarray, quality: int) -> bytes:
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR") and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_420"):
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb_u8[..., ::-1]), params)
    if not ok:
        raise RuntimeError("cv2 couldn't encode the JPEG step")
    return buf.tobytes()


def _decode_jpeg(data: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(bgr[..., ::-1])


def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def degrade_jpeg(rgb_uint8: np.ndarray, seed: int, preset: str = DEFAULT_PRESET,
                 out_size: tuple[int, int] | None = None) -> tuple[bytes, dict]:
    """The full chain. Returns the final JPEG bytes (what the phone repost file would hold) and the settings.

    With out_size left out, the input is cropped to a multiple of 4 first (the
    crop is in the settings) and the output is one quarter of the cropped size
    on each side. With out_size = (width, height), step 1 resizes straight to
    that size instead, for comparing against a real copy of a known size.
    """
    p = PRESETS[preset]
    rng = np.random.default_rng(int(seed))
    if out_size is None:
        src = crop_to_multiple(np.asarray(rgb_uint8, dtype=np.uint8))
        h, w = src.shape[:2]
        target = (w // DOWNSCALE, h // DOWNSCALE)
        factor = DOWNSCALE
    else:
        src = np.ascontiguousarray(np.asarray(rgb_uint8, dtype=np.uint8))
        h, w = src.shape[:2]
        target = (int(out_size[0]), int(out_size[1]))
        factor = round(w / target[0], 4)
    cfg: dict = {"seed": int(seed), "input_size": [int(rgb_uint8.shape[1]), int(rgb_uint8.shape[0])],
                 "cropped_to": [int(w), int(h)], "downscale": factor, "steps": []}
    if preset != "v1":
        cfg["preset"] = preset

    # 1. random-kernel downscale
    kernel_name = str(rng.choice(list(p["kernels"])))
    small = src if target == (w, h) else cv2.resize(src, target, interpolation=KERNELS[kernel_name])
    cfg["steps"].append({"step": "downscale", "kernel": kernel_name, "factor": factor,
                         "size": [small.shape[1], small.shape[0]]})

    # 2. light noise, same sigma on each channel
    sigma = float(rng.uniform(*p["noise_sigma"]))
    x = small.astype(np.float32) / 255.0 + _gray_noise(rng, small.shape, sigma)
    cfg["steps"].append({"step": "noise", "sigma_0_255": round(sigma, 3)})

    # 3. noise-reduction smear
    x = np.clip(x, 0.0, 1.0)
    if rng.uniform() < p["smear_chance"]:
        img8 = _to_u8(x)
        if rng.uniform() < p["bilateral_share"]:
            d = 5
            sc = float(rng.uniform(*p["bilateral_sigma_color"]))
            ss = float(rng.uniform(*p["bilateral_sigma_space"]))
            smeared = cv2.bilateralFilter(img8, d, sc, ss)
            cfg["steps"].append({"step": "smear", "kind": "bilateral", "sigma_color": round(sc, 2),
                                 "sigma_space": round(ss, 3)})
        else:
            sc = float(rng.uniform(*p["chroma_sigma"]))
            ycc = cv2.cvtColor(img8, cv2.COLOR_RGB2YCrCb)
            ycc[..., 1:] = cv2.GaussianBlur(ycc[..., 1:], (0, 0), sc)
            smeared = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
            cfg["steps"].append({"step": "smear", "kind": "chroma_blur", "sigma": round(sc, 3)})
        x = smeared.astype(np.float32) / 255.0
    else:
        cfg["steps"].append({"step": "smear", "kind": "none"})

    # 4. unsharp halo
    if rng.uniform() < p["unsharp_chance"]:
        amount = float(rng.uniform(*p["unsharp_amount"]))
        rad = float(rng.uniform(*p["unsharp_radius"]))
        blur = cv2.GaussianBlur(x, (0, 0), rad)
        x = np.clip(x + amount * (x - blur), 0.0, 1.0)
        cfg["steps"].append({"step": "unsharp", "amount": round(amount, 3), "radius": round(rad, 3)})
    else:
        cfg["steps"].append({"step": "unsharp", "amount": 0.0})

    # 5. first JPEG, 4:2:0. Its 8x8 grid is shifted a few pixels (roll, encode, decode, roll back),
    # so the picture stays put and only the grid moves against the repost in step 7.
    q1 = int(rng.integers(p["jpeg1_quality"][0], p["jpeg1_quality"][1] + 1))
    g0, g1 = p["grid_shift"]
    if p["grid_shift_chance"] is None or rng.uniform() < p["grid_shift_chance"]:
        dy, dx = int(rng.integers(g0, g1 + 1)), int(rng.integers(g0, g1 + 1))
    else:
        dy, dx = 0, 0
    rolled = np.roll(_to_u8(x), (dy, dx), axis=(0, 1))
    data1 = _encode_jpeg(rolled, q1)
    x = np.roll(_decode_jpeg(data1), (-dy, -dx), axis=(0, 1)).astype(np.float32) / 255.0
    cfg["steps"].append({"step": "jpeg", "quality": q1, "sampling": "4:2:0", "grid_shift_px": [dx, dy]})

    # 6. platform resize round trip, back to the same size
    if p["resize_chance"] is None or rng.uniform() < p["resize_chance"]:
        s = float(rng.uniform(*p["resize_scale"]))
        dh, dw = max(1, round(x.shape[0] * s)), max(1, round(x.shape[1] * s))
        down = cv2.resize(x, (dw, dh), interpolation=cv2.INTER_AREA)
        x = cv2.resize(down, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_CUBIC)
        x = np.clip(x, 0.0, 1.0)
        cfg["steps"].append({"step": "resize_round_trip", "scale": round(s, 4)})
    else:
        cfg["steps"].append({"step": "resize_round_trip", "scale": 1.0})

    # 7. repost: the final JPEG, on the picture's own grid. Its blocks don't line up with step 5's.
    q2 = int(rng.integers(p["jpeg2_quality"][0], p["jpeg2_quality"][1] + 1))
    data2 = _encode_jpeg(_to_u8(x), q2)
    cfg["steps"].append({"step": "repost_jpeg", "quality": q2, "sampling": "4:2:0"})
    cfg["jpeg_quality_final"] = q2
    return data2, cfg


def degrade_phone(rgb_uint8: np.ndarray, seed: int, preset: str = DEFAULT_PRESET,
                  out_size: tuple[int, int] | None = None) -> tuple[np.ndarray, dict]:
    """The chain, decoded: (rgb uint8, settings). One quarter size unless out_size is given."""
    data, cfg = degrade_jpeg(rgb_uint8, seed, preset=preset, out_size=out_size)
    rgb = _decode_jpeg(data)
    cfg["output_size"] = [int(rgb.shape[1]), int(rgb.shape[0])]
    return rgb, cfg


def psnr(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    mse = np.mean((a_u8.astype(np.float64) - b_u8.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else round(10.0 * np.log10(255.0 ** 2 / mse), 2)

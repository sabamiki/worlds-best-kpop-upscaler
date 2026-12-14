"""Tests for the OLED grade's v2 (pipeline/grade.py, 2026-12-02): Charles saw near-black blotches in the
folds of Alpha's red velvet in the -oled files. No GPU, no Drive.

    .venv/Scripts/python.exe -I tests/test_grade.py
"""

import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pipeline import grade  # noqa: E402

# v1's output on golden_frame(), made with the grade as it was before v2 (commit d1c8112), on the GPU host.
V1_GOLDEN = {
    ((), 1.0): "9d241ae38a19317ffad80137f837f558e72b2d6a45dd8add7dd4ddd8cf772de2",
    (((40, 10, 90, 70),), 1.0): "6309f6bdb4be889e8e8a6f6dfe6d49f436325c75325b10ffaacbd393e82b042d",
    (((40, 10, 90, 70),), 0.8): "21253b40d513a5832a89be276a7cbbe4943f2dda3cdd340cabc6a569419dadbc",
}


def u16(rgb01):
    return np.clip(np.round(np.clip(rgb01, 0, 1) * 65535), 0, 65535).astype(np.uint16)


def golden_frame():
    rng = np.random.default_rng(7)
    h, w = 96, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack([0.1 + 0.8 * xx / w, 0.05 + 0.6 * yy / h, 0.3 + 0.2 * np.sin(xx / 9)], -1)
    base[20:50, 30:70] = [0.45, 0.07, 0.16]
    base += rng.normal(0, 0.01, base.shape).astype(np.float32)
    return u16(base)


def hazy_velvet(noise=0.006):
    """A stage with no real black (hazy blue-grey, luma 0.3 to 0.7), a little dark hair, and a deep red
    velvet panel whose fold runs from lit (R 0.65) to shadow (R 0.40), with fine grain. Alpha's numbers."""
    rng = np.random.default_rng(3)
    h, w = 600, 800
    img = np.empty((h, w, 3), np.float32)
    img[:] = np.linspace(0.35, 0.75, w, dtype=np.float32)[None, :, None] * np.array([0.9, 0.95, 1.1], np.float32)
    img[:40, :200] = (0.16, 0.12, 0.11)                                   # hair, about 1% of the frame
    fold = np.linspace(0.65, 0.40, 400, dtype=np.float32)                 # lit to shadow, left to right
    red = np.stack([fold, fold * 0.17, fold * 0.37], -1)
    img[100:500, 200:600] = red[None, :, :]
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.5)
    img[100:500, 200:600] *= (1.0 + noise / 0.1 * grain[100:500, 200:600])[..., None]
    return u16(img)


def rel_std(a16, ys, xs):
    r = a16[ys, xs, 0].astype(np.float64)
    return float(r.std() / r.mean())


class V1Reproduces(unittest.TestCase):
    def test_v1_matches_the_old_grade_bit_for_bit(self):
        if sys.platform != "win32":
            self.skipTest("the golden hashes come from the GPU host's OpenCV build")
        img = golden_frame()
        for (boxes, s), want in V1_GOLDEN.items():
            out = grade.oled_grade(img, [tuple(b) for b in boxes], s, version="v1")
            self.assertEqual(hashlib.sha256(out.tobytes()).hexdigest(), want, f"boxes={boxes} strength={s}")

    def test_v2_is_the_default_and_differs(self):
        img = golden_frame()
        self.assertEqual(grade.GRADE_VERSION, "v2")
        self.assertTrue(np.array_equal(grade.oled_grade(img, [], 1.0), grade.oled_grade(img, [], 1.0, version="v2")))
        self.assertFalse(np.array_equal(grade.oled_grade(img, [], 1.0), grade.oled_grade(img, [], 1.0, version="v1")))

    def test_unknown_version_is_refused(self):
        with self.assertRaises(ValueError):
            grade.oled_grade(golden_frame(), [], 1.0, version="v3")


class BlackCurve(unittest.TestCase):
    def test_monotonic_bounded_and_identity_above_the_toe(self):
        x = np.linspace(0.0, 1.0, 20001, dtype=np.float64)[1:]
        for p1, p10 in ((0.2, 0.525), (0.147, 0.19), (0.02, 0.1), (0.3, 0.32), (0.06, 0.5), (0.004, 0.2)):
            v = np.concatenate([np.full(200, p1 - 0.001), np.full(1800, p1 + 0.001),
                                np.full(8000, p10)]).astype(np.float32)
            fl = grade.black_floor_v2(np.repeat(v, 4).reshape(-1, 2))
            y = grade.black_curve_v2(x.astype(np.float32), fl["p1"], fl["gamma"], fl["toe_end"]).astype(np.float64)
            self.assertGreaterEqual(float(np.diff(y).min()), 0.0, f"p1={p1}")
            local_gamma = np.diff(np.log(np.maximum(y, 1e-30))) / np.diff(np.log(x))
            ok = y[1:] > 1e-20
            self.assertLessEqual(float(local_gamma[ok].max()), grade.V2_GAMMA_MAX + 1e-2, f"p1={p1}")
            self.assertLessEqual(float((np.diff(y) / np.diff(x)).max()), grade.V2_GAMMA_MAX + 1e-2)
            self.assertEqual(float(grade.black_curve_v2(np.zeros(1, np.float32), fl["p1"], fl["gamma"], fl["toe_end"])[0]), 0.0)
            above = x >= fl["toe_end"]
            self.assertLess(float(np.abs(y[above] - x[above]).max()), 1e-5)
            self.assertTrue(np.all(y <= x + 1e-6))

    def test_v1_toe_was_steep_on_a_hazy_frame(self):
        """v1's lift on luma, for Alpha's numbers (p1 0.147, p10 0.1865): slope over 3.5 across the toe here (4.7 on the real frame)."""
        x = np.linspace(0.1, 0.3, 4001, dtype=np.float32)
        old = (grade.BLACK_TARGET, grade.BLACK_TAPER_MAX, grade.BLACK_MAX_LIFT)
        lum = np.concatenate([np.full(10, 0.147), np.full(90, 0.1865), np.full(900, 0.5)]).astype(np.float32)
        lum = np.tile(lum, (2, 2))
        y, info = grade._black_lift(np.concatenate([lum.ravel(), x]).reshape(1, -1))
        self.assertEqual(old, (grade.BLACK_TARGET, grade.BLACK_TAPER_MAX, grade.BLACK_MAX_LIFT))
        y = y.ravel()[-x.size:].astype(np.float64)
        self.assertGreater((np.diff(y) / np.diff(x.astype(np.float64))).max(), 3.5)


class DeepRed(unittest.TestCase):
    def test_no_channel_clipping_on_a_deep_red_gradient(self):
        """R 0.25 to 1.0 with G and B at a deep red's share: no channel hits 0 or the top, red stays in
        order along the gradient, and the hue (G/R, B/R) barely moves."""
        h, w = 300, 1000
        img = np.full((h, w, 3), 0.5, np.float32)
        r = np.linspace(0.25, 1.0, 800, dtype=np.float32)
        img[50:250, 100:900] = np.stack([r, r * 0.12, r * 0.30], -1)[None]
        img16 = u16(img)
        out = grade.oled_grade(img16, [], 1.0)
        patch = out[60:240, 110:890].astype(np.int64)
        self.assertGreater(int(patch.min()), 0, "a channel went to 0")
        self.assertLess(int(patch.max()), round(grade.CHANNEL_CEIL * 65535) + 1)
        self.assertEqual(int((patch >= 65535).sum()), 0)
        row = patch.mean(axis=0)
        self.assertTrue(np.all(np.diff(row[:, 0]) >= -2.0), "red is not monotonic along the gradient")
        src = img16[60:240, 110:890].astype(np.float64)
        for c in (1, 2):
            a = src[..., c] / src[..., 0]
            b = patch[..., c] / patch[..., 0]
            self.assertLess(float(np.abs(b - a).max()), 0.03, f"channel {c} ratio moved")

    def test_hazy_velvet_fold_keeps_its_grain(self):
        """The bug: on a frame with no black, v1 read the velvet as the black point and blew its grain up.
        v2 keeps the fold's grain within 1.5x of the input; v1 more than 4x."""
        img = hazy_velvet()
        ys, xs = slice(150, 450), slice(520, 590)        # the shadow end of the fold
        src = rel_std(img, ys, xs)
        v1 = rel_std(grade.oled_grade(img, [], 1.0, version="v1"), ys, xs)
        v2 = rel_std(grade.oled_grade(img, [], 1.0), ys, xs)
        self.assertGreater(v1 / src, 4.0, f"v1 {v1 / src:.2f}x (the bug should show on this frame)")
        self.assertLess(v2 / src, 1.5, f"v2 {v2 / src:.2f}x")
        shadow_r = grade.oled_grade(img, [], 1.0)[ys, xs, 0].mean() / img[ys, xs, 0].mean()
        self.assertGreater(float(shadow_r), 0.85, "v2 darkened the velvet's shadow too far")

    def test_v2_still_deepens_a_lifted_neutral_frame(self):
        """v1 forced p1 to true black whatever it cost (tests/test_quality.py pins that to v1). v2 takes a
        lifted floor down as far as the capped gamma allows: at least a third here, never to a clip."""
        ramp = np.linspace(0, 1, 600, dtype=np.float32)[None, :].repeat(200, 0)
        lift16 = u16(0.05 + 0.95 * np.stack([ramp, ramp * 0.8, ramp * 0.6], -1))
        out = grade.oled_grade(lift16, [], 1.0)
        rep = grade.grade_report(lift16, out, [])
        self.assertLess(rep["p1_luma_after"], 0.67 * rep["p1_luma_before"])
        self.assertGreater(int(out.min()), 0)


if __name__ == "__main__":
    unittest.main()

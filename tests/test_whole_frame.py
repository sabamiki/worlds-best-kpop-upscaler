"""The whole-frame consistency gate (pipeline/whole_frame.py) on synthetic frames: no photos or models needed."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import whole_frame as WF  # noqa: E402

H, W = 600, 480


def cfg():
    c = WF.config()
    c["views"] = {"phone": 480}       # the frame's own size: no resampling in the tests
    c["block_views"] = ["phone"]
    c["warn_views"] = ["phone"]
    c["cap_to_original"] = []
    c["min_px"] = 1500
    return c


def regions():
    yy, xx = np.mgrid[0:H, 0:W]
    face = (((yy - 150) / 90.0) ** 2 + ((xx - 240) / 70.0) ** 2 <= 1).astype(np.float32)
    face_skin = (((yy - 150) / 70.0) ** 2 + ((xx - 240) / 50.0) ** 2 <= 1).astype(np.float32)
    hair = np.zeros((H, W), np.float32)
    hair[40:260, 100:160] = 1
    hair[40:260, 320:380] = 1
    skin = np.zeros((H, W), np.float32)
    skin[260:340, 140:340] = 1
    cloth = np.zeros((H, W), np.float32)
    cloth[340:560, 120:360] = 1
    return {"face": face, "face_skin": face_skin, "hair": hair, "body_skin": skin, "clothing": cloth,
            "bokeh": np.zeros((H, W), np.float32)}


def scene(seed=0, noise=3.0):
    """Blocks of random grey with soft edges everywhere (so every region has edges), plus grain."""
    rng = np.random.default_rng(seed)
    blocks = rng.uniform(60, 200, (H // 12 + 1, W // 12 + 1)).astype(np.float32)
    img = cv2.resize(blocks, (W + 12, H + 12), interpolation=cv2.INTER_NEAREST)[6:H + 6, 3:W + 3]
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    img = img + rng.normal(0, noise, img.shape).astype(np.float32)
    return np.repeat(np.clip(img / 255.0, 0, 1)[..., None], 3, axis=2).astype(np.float32)


def sharpen(img, amount=1.5, sigma=1.2):
    return np.clip(img + amount * (img - cv2.GaussianBlur(img, (0, 0), sigma)), 0, 1)


def paste(base, other, mask):
    m = cv2.GaussianBlur(mask, (0, 0), 2)[..., None]
    return base * (1 - m) + other * m


class WholeFrameTest(unittest.TestCase):
    def setUp(self):
        self.c = cfg()
        self.rg = regions()
        self.orig = scene()

    def gate(self, res):
        return WF.gate_arrays(self.orig, res, self.rg, self.c)

    def test_self_is_zero_and_passes(self):
        v = self.gate(self.orig.copy())
        self.assertEqual(v.status, "pass")
        for s in v.views["phone"]["surrounds"].values():
            self.assertAlmostEqual(s.get("d", 0.0), 0.0, places=6)

    def test_uniform_sharpening_passes(self):
        """The whole frame sharpened the same way: every ratio holds, so it passes."""
        v = self.gate(sharpen(self.orig))
        self.assertEqual(v.status, "pass", v.summary())

    def test_face_only_sharpening_is_a_beauty_filter(self):
        v = self.gate(paste(self.orig, sharpen(self.orig, 2.5), self.rg["face"]))
        self.assertEqual(v.status, "fail")
        kinds = {(f["kind"], f["surround"]) for f in v.flags}
        self.assertIn(("crisp", "clothing"), kinds)
        # the fix only raises the surrounds; nothing lowers the face (Charles: "her body is too soft")
        self.assertTrue(all(act.startswith("raise_") or act == "grain_match_body" for act in v.actions), v.actions)
        self.assertIn("raise_body", v.actions)
        self.assertNotIn("smooth", " ".join(v.actions))

    def test_soft_body_under_the_same_face_fails(self):
        body = np.maximum(self.rg["body_skin"], self.rg["clothing"])
        v = self.gate(paste(self.orig, cv2.GaussianBlur(self.orig, (0, 0), 4.0), body))
        self.assertEqual(v.status, "fail")
        self.assertTrue(any(f["kind"] == "crisp" and f["surround"] in ("skin", "clothing") for f in v.flags))

    def test_mild_mismatch_warns_and_ships(self):
        """A slightly softer body: measurable, on the sheet as a warning, but not blocking."""
        body = np.maximum(self.rg["body_skin"], self.rg["clothing"])
        # softer edges with the grain kept: a blur alone also strips the grain, which fails as grainy_face
        soft = cv2.GaussianBlur(scene(noise=0.0), (0, 0), 2.5)
        soft = soft + np.random.default_rng(1).normal(0, 2.0 / 255, soft.shape[:2])[..., None].astype(np.float32)
        v = self.gate(paste(self.orig, soft, body))
        self.assertEqual(v.status, "warn", v.summary())
        self.assertTrue(v.ok)
        self.assertTrue(all(f["level"] == "warn" for f in v.flags))

    def test_crunchy_hair_round_the_face_fails_the_other_way(self):
        v = self.gate(paste(self.orig, sharpen(self.orig, 3.0), self.rg["hair"]))
        self.assertTrue(any(f["kind"] == "crunch" and f["surround"] == "hair" for f in v.flags), v.summary())
        self.assertIn("lower_hair", v.actions)

    def test_clean_face_on_grainy_skin(self):
        clean = scene(noise=0.0)
        v = self.gate(paste(self.orig, clean, self.rg["face"]))
        self.assertTrue(any(f["kind"] == "clean_face" and f["surround"] == "skin" for f in v.flags), v.summary())
        self.assertIn("grain_match_face", v.actions)

    def test_grainy_face_on_smooth_skin_raises_the_body(self):
        """A face with more grain than the body's: the fix adds matching grain to the body, never takes it off the face."""
        smooth = scene(noise=0.0)
        body = np.maximum(self.rg["body_skin"], self.rg["clothing"])
        v = self.gate(paste(self.orig, smooth, body))
        self.assertTrue(any(f["kind"] == "grainy_face" and f["surround"] == "skin" for f in v.flags), v.summary())
        self.assertIn("grain_match_body", v.actions)
        self.assertFalse(any("lower_face" in act for act in v.actions), v.actions)

    def test_shallow_depth_of_field_is_not_a_filter(self):
        """A soft background in the original that stays soft is fine: only a change in the ratio counts."""
        bg = 1 - np.maximum.reduce([self.rg[k] for k in ("face", "hair", "body_skin", "clothing")])
        soft_orig = paste(self.orig, cv2.GaussianBlur(self.orig, (0, 0), 2.5), bg)
        v = WF.gate_arrays(soft_orig, sharpen(soft_orig, 0.3), self.rg, self.c)
        self.assertEqual(v.status, "pass", v.summary())

    def test_no_face_is_not_checked(self):
        rg = dict(self.rg)
        rg["face"] = np.zeros((H, W), np.float32)
        rg["face_skin"] = np.zeros((H, W), np.float32)
        v = WF.gate_arrays(self.orig, self.orig, rg, self.c)
        self.assertEqual(v.status, "not checked")
        self.assertTrue(v.ok)
        self.assertFalse(v.checked)

    def test_missing_regions_is_not_checked(self):
        v = WF.gate_name("no-such-photo-xyz", self.orig, original=self.orig)
        self.assertEqual(v.status, "not checked")

    def test_rotated_result_is_not_checked(self):
        v = self.gate(np.ascontiguousarray(np.rot90(self.orig)))
        self.assertEqual(v.status, "not checked")
        self.assertIn("shape", v.note)

    def test_view_cap(self):
        c = {"cap_to_original": ["desktop"]}
        self.assertEqual(WF.view_px("desktop", 2560, 1950, c), 1950)
        self.assertEqual(WF.view_px("desktop", 2560, 4096, c), 2560)
        self.assertEqual(WF.view_px("phone", 1300, 900, c), 1300)

    def test_verdict_json(self):
        v = self.gate(paste(self.orig, sharpen(self.orig, 2.5), self.rg["face"]))
        j = v.to_json()
        self.assertEqual(j["status"], "fail")
        self.assertEqual(len(j["action_text"]), len(j["actions"]))


if __name__ == "__main__":
    unittest.main()

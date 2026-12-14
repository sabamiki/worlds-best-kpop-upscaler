"""Tests for the request routing (pipeline/request_route.py), the rules tools/run_request.py runs before anything:
Charles's standing order of 2026-12-02, docs/triage.md and docs/processed-photos.md. Stub triage rows, no files
read, no models, no GPU. They pass with build's pipeline/triage.py (no full_size()) and with PR #22's.

    .venv/Scripts/python.exe -I tests/test_request_route.py
"""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import grade, triage  # noqa: E402
from pipeline import request_route as R  # noqa: E402

CLEANUP = R.CLEANUP_VERDICT


def pr22_triage():
    """pipeline/triage.py as PR #22 has it: clean up at full size starts from the best copy, and full_size()."""
    def upscale_source(row, posted):
        if row and row.get("verdict") == CLEANUP:
            p = row.get("best_copy_path")
            return Path(p) if p and Path(p).is_file() else Path(posted)
        return triage.upscale_source(row, posted)
    return SimpleNamespace(upscale_source=upscale_source,
                           full_size=lambda row: bool(row) and row.get("verdict") == CLEANUP)


def build_triage():
    """pipeline/triage.py as build has it before PR #22: no full_size()."""
    return SimpleNamespace(upscale_source=triage.upscale_source)


class Routing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.posted = d / "posted.jpg"
        self.best = d / "best.jpg"
        self.posted.write_bytes(b"x")
        self.best.write_bytes(b"x")

    def tearDown(self):
        self.tmp.cleanup()

    def row(self, verdict):
        return {"request": "posted.jpg", "verdict": verdict, "best_copy_path": self.best}

    def test_stops(self):
        for verdict in (triage.GREAT, triage.ASK, triage.VIDEO):
            for mod in (build_triage(), pr22_triage(), triage):
                st = R.start(self.row(verdict), self.posted, mod)
                self.assertIsNone(st["start"], verdict)
                self.assertIn(verdict.split(" (")[0], st["why"])
                plan = R.decide(st, None, [])
                self.assertEqual(plan["route"], R.STOP)
                with self.assertRaises(ValueError):   # forcing a route doesn't get past a stop
                    R.decide(st, None, [], force="gentle")

    def test_no_row_upscales_the_posted_file(self):
        st = R.start(None, self.posted, triage)
        self.assertEqual(st["start"], self.posted)
        self.assertFalse(st["full_size"])
        plan = R.decide(st, "A", [])
        self.assertEqual((plan["route"], plan["scale"], plan["sharpen"]), (R.UPSCALE, 4, True))

    def test_better_copy(self):
        st = R.start(self.row(triage.BETTER), self.posted, triage)
        self.assertEqual(st["start"], self.best)
        self.assertEqual(R.decide(st, "C", [])["route"], R.UPSCALE)

    def test_upscale_starts_from_the_posted_file(self):
        st = R.start(self.row(triage.UPSCALE), self.posted, triage)
        self.assertEqual(st["start"], self.posted)
        self.assertEqual(R.decide(st, "C", [])["route"], R.UPSCALE)

    def test_cleanup_with_full_size(self):
        st = R.start(self.row(CLEANUP), self.posted, pr22_triage())
        self.assertEqual(st["start"], self.best)
        self.assertTrue(st["full_size"])
        self.assertEqual(st["notes"], [])
        plan = R.decide(st, "C", [])
        self.assertEqual((plan["route"], plan["scale"], plan["sharpen"]), (R.CLEANUP, 1, False))
        # processed too: full size still wins, never enlarged
        self.assertEqual(R.decide(st, "C", ["processed"])["scale"], 1)

    def test_cleanup_before_pr22_still_full_size(self):
        st = R.start(self.row(CLEANUP), self.posted, build_triage())
        self.assertTrue(st["full_size"])
        self.assertEqual(st["start"], self.best)
        self.assertTrue(any("full_size()" in n for n in st["notes"]))
        plan = R.decide(st, "C", [])
        self.assertEqual((plan["route"], plan["scale"]), (R.CLEANUP, 1))

    def test_missing_full_size_is_said_on_every_row(self):
        st = R.start(self.row(triage.UPSCALE), self.posted, build_triage())
        self.assertTrue(any("full_size()" in n for n in st["notes"]))
        self.assertFalse(any(n.startswith("WARNING") for n in st["notes"]))

    def test_processed(self):
        st = R.start(self.row(triage.UPSCALE), self.posted, triage)
        plan = R.decide(st, "C", ["processed"])
        self.assertEqual((plan["route"], plan["scale"], plan["sharpen"]), (R.GENTLE, 2, False))
        self.assertEqual(plan["face_strength"], R.FACE_STRENGTH_MODERATE)
        self.assertEqual(R.decide(st, "C", ["processed"], wanted_scale=1.5)["scale"], 1.5)   # the smaller one
        self.assertEqual(R.decide(st, "D", ["processed", "low-bpp"])["route"], R.GENTLE)     # any class

    def test_not_processed_or_not_known(self):
        st = R.start(self.row(triage.UPSCALE), self.posted, triage)
        self.assertIn("not flagged processed", R.decide(st, "C", ["low-bpp"])["why"])
        self.assertIn("couldn't fire", R.decide(st, "C", [], face_known=False)["why"])

    def test_forced_route_keeps_the_rules(self):
        st = R.start(self.row(triage.UPSCALE), self.posted, triage)
        plan = R.decide(st, "C", [], force="gentle")
        self.assertEqual((plan["route"], plan["rules_route"], plan["forced"]), (R.GENTLE, R.UPSCALE, True))
        self.assertFalse(plan["sharpen"])
        same = R.decide(st, "C", ["processed"], force="gentle")
        self.assertFalse(same["forced"])


def measured(**kw):
    """A measure_start() dict for a big, clean 4096 px photo; keyword arguments change single readings."""
    m = {"width": 3072, "height": 4096, "loss2_median": 0.031, "loss2": 0.04, "face_px": 250.0,
         "texture_skin": 0.12, "texture_hair": 0.17, "noise_route": 0.06, "true_mp": 3.1, "blown_up": 2.0,
         "halo": 0.07}
    m.update(kw)
    return m


class ZoomAndRestore(unittest.TestCase):
    """restore and zoom detail (--v7 only): flag and pass cases for each, from the measurements alone."""

    def setUp(self):
        from pipeline import request_v7 as RV
        self.cfg = RV.load_config()
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.posted = d / "posted.jpg"
        self.posted.write_bytes(b"x")
        self.full = R.start({"request": "posted.jpg", "verdict": CLEANUP, "best_copy_path": self.posted},
                            self.posted, pr22_triage())
        self.up = R.start({"request": "posted.jpg", "verdict": triage.UPSCALE}, self.posted, triage)

    def tearDown(self):
        self.tmp.cleanup()

    def go(self, st, cls, flags, m, **kw):
        return R.decide(st, cls, flags, measured=m, cfg=self.cfg, **kw)

    # zoom detail
    def test_big_clean_class_d_goes_to_zoom_detail_at_the_configured_scale(self):
        plan = self.go(self.full, "D", ["low-bpp"], measured())
        self.assertEqual((plan["route"], plan["scale"], plan["sharpen"]),
                         (R.ZOOM, float(self.cfg["zoom_detail"]["scale"]), False))
        self.assertFalse(plan["reading"]["blurry"] or plan["reading"]["grainy"])
        cfg3 = dict(self.cfg, zoom_detail=dict(self.cfg["zoom_detail"], scale=3))
        self.assertEqual(R.decide(self.full, "D", [], measured=measured(), cfg=cfg3)["scale"], 3)
        self.assertEqual(self.go(self.full, "D", [], measured(), wanted_scale=1.5)["scale"], 1.5)

    def test_a_soft_phone_photo_at_full_size_restores(self):
        # d7a87d3e: class C (a phone's noise reduction smear), no reading fires, triage says high quality
        m = measured(loss2_median=0.0617, texture_skin=0.0965, texture_hair=0.0878, noise_route=0.432)
        plan = self.go(self.full, "C", [], m)
        self.assertEqual((plan["route"], plan["scale"]), (R.RESTORE, 1))
        self.assertTrue(plan["reading"]["soft"])
        self.assertIn("noise reduction smear", plan["why"])
        # Epsilon's slide 1: class C as well, but clean (shadow noise 0.056), so it keeps zoom detail
        m1 = measured(loss2_median=0.0309, texture_skin=0.0785, texture_hair=0.1762, noise_route=0.056)
        plan = self.go(self.full, "C", ["low-bpp"], m1)
        self.assertEqual(plan["route"], R.ZOOM)
        self.assertFalse(plan["reading"]["soft"])
        # not at full size: the usual chain, as before
        plan = self.go(self.up, "C", [], measured(width=2000, height=1500))
        self.assertEqual(plan["route"], R.UPSCALE)
        self.assertFalse(plan["reading"]["soft"])

    def test_zoom_detail_needs_full_size(self):
        # a clean class D photo triage sends to the usual chain keeps it
        plan = self.go(self.up, "D", [], measured(width=1600, height=1300, loss2_median=0.2))
        self.assertEqual((plan["route"], plan["scale"]), (R.UPSCALE, 4))

    def test_zoom_detail_skips_class_a(self):
        plan = self.go(self.full, "A", [], measured(width=900, height=1200))
        self.assertEqual(plan["route"], R.CLEANUP)

    # restore
    def test_processed_but_blurry_goes_to_restore(self):
        m = measured(loss2_median=0.013, texture_skin=0.044, texture_hair=0.033, noise_route=0.115)
        plan = self.go(self.full, "C", ["low-bpp", "processed"], m)
        self.assertEqual((plan["route"], plan["scale"], plan["sharpen"]), (R.RESTORE, 1, False))
        self.assertTrue(plan["reading"]["blurry"])
        self.assertFalse(plan["reading"]["grainy"])
        # not full size: the gentle size the processed rule gave, still no sharpening
        plan = self.go(self.up, "C", ["processed"], m)
        self.assertEqual((plan["route"], plan["scale"], plan["sharpen"]), (R.RESTORE, 2, False))

    def test_blurry_by_loss2_alone_without_a_face(self):
        m = measured(loss2_median=0.015, face_px=None, texture_skin=None, texture_hair=None)
        plan = self.go(self.full, "C", [], m)
        self.assertEqual((plan["route"], plan["sharpen"]), (R.RESTORE, True))
        self.assertIn("no face texture reading", plan["reading"]["why"])

    def test_smeared_face_alone_is_blurry(self):
        plan = self.go(self.full, "C", [], measured(texture_skin=0.05, texture_hair=0.08))
        self.assertEqual(plan["route"], R.RESTORE)
        # one reading low isn't enough, and a face too small isn't judged
        self.assertEqual(self.go(self.full, "D", [], measured(texture_skin=0.05))["route"], R.ZOOM)
        self.assertEqual(self.go(self.full, "D", [], measured(texture_skin=0.05, texture_hair=0.08,
                                                              face_px=100.0))["route"], R.ZOOM)

    def test_grainy_goes_to_restore_at_the_old_size(self):
        plan = self.go(self.up, "B", [], measured(width=2000, height=1500, loss2_median=0.2, noise_route=1.8))
        self.assertEqual((plan["route"], plan["scale"], plan["sharpen"]), (R.RESTORE, 4, True))
        self.assertTrue(plan["reading"]["grainy"])
        self.assertEqual(self.go(self.full, "D", [], measured(noise_route=1.5))["route"], R.RESTORE)   # the line
        self.assertEqual(self.go(self.full, "D", [], measured(noise_route=1.49))["route"], R.ZOOM)

    def test_blur_line(self):
        line = self.cfg["routes"]["blur_loss2"]
        self.assertEqual(self.go(self.full, "D", [], measured(loss2_median=line))["route"], R.ZOOM)
        self.assertEqual(self.go(self.full, "D", [], measured(loss2_median=line - 0.001))["route"], R.RESTORE)

    def test_restore_leaves_phone_copies_alone(self):
        small = measured(width=900, height=1200, loss2_median=0.01, noise_route=2.0)
        plan = self.go(self.up, "A", [], small)
        self.assertEqual((plan["route"], plan["scale"]), (R.UPSCALE, 4))
        self.assertFalse(plan["reading"]["restore"])
        self.assertEqual(self.go(self.up, "A", ["processed"], small)["route"], R.GENTLE)

    # the rules stay as they were without the measurements, and STOP stays STOP
    def test_old_routes_without_measurements(self):
        self.assertEqual(R.decide(self.full, "C", [])["route"], R.CLEANUP)
        self.assertEqual(R.decide(self.up, "C", ["processed"])["route"], R.GENTLE)
        self.assertNotIn("reading", R.decide(self.full, "C", []))

    def test_stop_still_stops(self):
        st = R.start({"request": "posted.jpg", "verdict": triage.GREAT}, self.posted, triage)
        plan = self.go(st, None, [], measured())
        self.assertEqual(plan["route"], R.STOP)
        self.assertNotIn("reading", plan)


class GradeSwitch(unittest.TestCase):
    def test_local_contrast_switch(self):
        rng = np.random.default_rng(0)
        img = (rng.random((96, 64, 3)) * 65535).astype(np.uint16)
        box = [[10, 10, 50, 60]]
        self.assertTrue(np.array_equal(grade.oled_grade(img, box, 0.8),
                                       grade.oled_grade(img, box, 0.8, local_contrast=grade.LOCAL_CONTRAST)))
        self.assertFalse(np.array_equal(grade.oled_grade(img, box, 0.8),
                                        grade.oled_grade(img, box, 0.8, local_contrast=0.0)))


if __name__ == "__main__":
    unittest.main()

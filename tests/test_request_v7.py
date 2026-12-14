"""Tests for the request runner's v7 decisions (pipeline/request_v7.py, configs/request_v7.yml): who a face is, how
hard it's redrawn, the non-member rule, v7b's trigger and the batch list. No models, no GPU, no photos.

    .venv/Scripts/python.exe -I tests/test_request_v7.py
"""

import sys
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import request_v7 as RV  # noqa: E402

CFG = RV.load_config()


def sims(best="Epsilon", cos=0.7, second=0.3):
    out = {m: 0.05 for m in RV.MEMBERS}
    others = [m for m in RV.MEMBERS if m != best]
    out[best], out[others[0]] = cos, second
    return out


class Identify(unittest.TestCase):
    def test_member(self):
        r = RV.identify(sims(), 300, CFG)
        self.assertEqual((r["status"], r["member"]), ("member", "Epsilon"))

    def test_under_the_floor_is_a_non_member(self):
        r = RV.identify(sims(cos=0.40, second=0.1), 300, CFG)
        self.assertEqual((r["status"], r["member"]), ("non-member", None))

    def test_ambiguous_is_not_a_member(self):
        r = RV.identify(sims(cos=0.60, second=0.45), 300, CFG)
        self.assertEqual((r["status"], r["member"]), ("ambiguous", None))

    def test_tiny(self):
        self.assertEqual(RV.identify(sims(), 30, CFG)["status"], "tiny")

    def test_the_ten_test_photos_numbers(self):
        # CPU check of 2026-12-02: the lowest own-member cosine and margin among the members' faces still pass
        self.assertEqual(RV.identify(sims(cos=0.598, second=0.332), 300, CFG)["status"], "member")
        # slide 3 (the face behind the phone) doesn't
        self.assertEqual(RV.identify(sims("Delta", 0.072, 0.065), 300, CFG)["member"], None)


class Strength(unittest.TestCase):
    def test_grows_with_face_size(self):
        got = [RV.strength_for(w, "D", False, CFG)[0] for w in (60, 120, 200, 500)]
        self.assertEqual(got, sorted(got))
        self.assertEqual(got[-1], 0.8)

    def test_damage_and_processed_are_gentler(self):
        d = RV.strength_for(500, "D", False, CFG)[0]
        c = RV.strength_for(500, "C", False, CFG)[0]
        a = RV.strength_for(500, "A", False, CFG)[0]
        p = RV.strength_for(500, "C", True, CFG)[0]
        self.assertTrue(d > c > a)
        self.assertLess(p, c)

    def test_tiny_and_damaged_stays_faithful(self):
        s, why = RV.strength_for(50, "A", True, CFG)
        self.assertIsNone(s)
        self.assertIn("faithful", why)

    def test_never_over_max(self):
        self.assertLessEqual(RV.strength_for(10 ** 6, "D", False, CFG)[0], CFG["strength"]["max"])


class NonMemberRule(unittest.TestCase):
    def plan(self, ident, w=300, bokeh=0.0, cls="D", flags=()):
        return RV.face_plan(ident, w, cls, flags, bokeh, CFG)

    def test_member_gets_our_lora_and_her_reference(self):
        p = self.plan(RV.identify(sims("Beta"), 300, CFG))
        self.assertEqual((p["mode"], p["member"], p["lora"], p["reference"]), (RV.LORA, "Beta", "ours", True))

    def test_non_member_gets_stock_and_no_reference(self):
        for ident in (RV.identify(sims(cos=0.3), 300, CFG), RV.identify(sims(cos=0.6, second=0.5), 300, CFG)):
            p = self.plan(ident)
            self.assertEqual((p["mode"], p["member"], p["lora"], p["reference"]), (RV.STOCK, None, "stock", False))
            self.assertEqual(p["strength"], CFG["non_member"]["strength"])

    def test_small_non_member_stays_faithful(self):
        p = self.plan(RV.identify(sims(cos=0.3), 60, CFG), w=60)
        self.assertEqual((p["mode"], p["lora"], p["reference"]), (RV.FAITHFUL, None, False))

    def test_out_of_focus_face_stays_faithful(self):
        p = self.plan(RV.identify(sims(), 300, CFG), bokeh=0.8)
        self.assertEqual(p["mode"], RV.FAITHFUL)
        self.assertIsNone(p["member"])

    def test_check_plan_refuses_a_member_lora_on_someone_else(self):
        for bad in ({"mode": RV.STOCK, "member": None, "lora": "ours", "reference": False},
                    {"mode": RV.STOCK, "member": None, "lora": "stock", "reference": True},
                    {"mode": RV.FAITHFUL, "member": "Epsilon", "lora": None, "reference": False},
                    {"mode": RV.LORA, "member": None, "lora": "ours", "reference": True},
                    {"mode": RV.LORA, "member": "Somebody", "lora": "ours", "reference": True}):
            with self.assertRaises(ValueError):
                RV.check_plan(bad)

    def test_identity_fail_keeps_the_faithful_face(self):
        p = self.plan(RV.identify(sims(cos=0.3), 300, CFG))
        tries = [{"strength": s, "seed": seed, "fails": ["identity vs its own face 0.85 under 0.9"]}
                 for s, seed in RV.tries_for(p, CFG)]
        self.assertEqual(len(tries), 1)          # stock gets one try
        out = RV.after_locks(p, tries, CFG)
        self.assertEqual((out["used"], out["gates_passed"]), ("faithful", False))


class Tries(unittest.TestCase):
    def test_member_tries_then_one_lower(self):
        p = RV.face_plan(RV.identify(sims(), 500, CFG), 500, "D", [], 0.0, CFG)
        t = RV.tries_for(p, CFG)
        self.assertEqual([s for s, _ in t], [0.8, 0.8, round(0.8 - CFG["strength"]["retry_drop"], 3)])

    def test_first_pass_is_used(self):
        p = RV.face_plan(RV.identify(sims(), 500, CFG), 500, "D", [], 0.0, CFG)
        out = RV.after_locks(p, [{"strength": 0.8, "seed": 1, "fails": ["mouth corner moved 9 px"]},
                                 {"strength": 0.8, "seed": 7, "fails": []}], CFG)
        self.assertEqual((out["used"], out["seed"], out["gates_passed"]), ("flux", 7, True))

    def test_faithful_has_no_tries(self):
        p = RV.face_plan(RV.identify(sims(), 300, CFG), 300, "D", [], 0.9, CFG)
        self.assertEqual(RV.tries_for(p, CFG), [])


class Body(unittest.TestCase):
    def test_full_body_runs(self):
        b = RV.body_decision(10 * 100 * 100, 100 * 100, 600, 100, False, "upscale", CFG)
        self.assertTrue(b["run"])
        self.assertEqual(b["strength"], CFG["body"]["strength"])

    def test_close_up_doesnt(self):
        self.assertFalse(RV.body_decision(1.5 * 100 * 100, 100 * 100, 250, 100, False, "upscale", CFG)["run"])

    def test_processed_is_gentler(self):
        b = RV.body_decision(10 * 100 * 100, 100 * 100, 600, 100, True, "gentle-2x", CFG)
        self.assertEqual(b["strength"], CFG["body"]["strength_processed"])

    def test_zoom_detail_runs_on_a_close_up_at_its_strength(self):
        b = RV.body_decision(1.5 * 100 * 100, 100 * 100, 250, 100, False, "zoom-detail", CFG, damage_class="C")
        self.assertEqual((b["run"], b["strength"]), (True, CFG["zoom_detail"]["body_strength"]))

    def test_restore_strength_by_damage_class(self):
        table = CFG["restore"]["body_strength_by_damage"]
        for cls in ("B", "C", "D", None):
            b = RV.body_decision(1.5 * 100 * 100, 100 * 100, 250, 100, True, "restore", CFG, damage_class=cls)
            self.assertTrue(b["run"])
            self.assertEqual(b["strength"], table[cls or ""])   # processed doesn't lower it

    def test_no_face_no_v7b_on_the_new_routes(self):
        for route in ("zoom-detail", "restore"):
            self.assertFalse(RV.body_decision(10000, 0, 600, 0, False, route, CFG, damage_class="C")["run"])


class AboveNyquist(unittest.TestCase):
    """tools/request_v7.above_nyquist (zoom detail's v7b layer) on synthetic frames: a low-frequency change from v7b
    must not come through, its fine detail must, and the shrunk-back frame must equal the faithful one."""

    @classmethod
    def setUpClass(cls):
        import os
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import request_v7 as T
        except Exception as e:  # noqa: BLE001  (a checkout without the model libraries)
            raise unittest.SkipTest(f"tools/request_v7.py doesn't import here: {e}")
        cls.T = T

    def test_rule(self):
        import cv2
        import numpy as np
        rng = np.random.default_rng(0)
        h, w, k = 64, 48, 2
        small = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 2)
        base = cv2.resize(small, (w * k, h * k), interpolation=cv2.INTER_CUBIC)
        xx = np.mgrid[0:h * k, 0:w * k][1].astype(np.float32)
        top = np.clip(base + (0.15 * np.sin(xx / 40.0))[..., None]
                      + 0.05 * rng.standard_normal(base.shape).astype(np.float32), 0, 1)
        mask = np.zeros((h * k, w * k), np.float32)
        mask[20:110, 10:80] = 1
        mask = cv2.GaussianBlur(mask, (0, 0), 2)
        inp = cv2.resize(base, (w, h), interpolation=cv2.INTER_AREA)
        out, rec = self.T.above_nyquist(base, top, mask, k, inp)

        def lo(x):
            return cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)

        def hp(x):
            return x - cv2.GaussianBlur(x, (0, 0), 0.375 * k)
        self.assertGreater(np.abs(lo(top) - lo(base)).mean(), 0.05)       # v7b's own low-frequency change
        self.assertLess(np.abs(lo(out) - lo(base)).mean(), 0.002)         # doesn't come through
        self.assertGreater(rec["shrink_psnr_vs_base_db"], 50)
        self.assertIn("shrink_psnr_vs_input_db", rec)
        inside = mask > 0.99
        self.assertGreater(np.corrcoef(hp(out)[inside].ravel(), hp(top)[inside].ravel())[0, 1], 0.9)
        outside = cv2.dilate(mask, np.ones((9, 9), np.uint8)) < 0.01
        self.assertLess(float(np.abs(out - base)[outside].max()), 0.001)  # the faithful frame outside the person


class FinalRecipe(unittest.TestCase):
    """tools/request_v7.py's final recipe parts that run without the card: the tile names, refs2's ladder and pick,
    the clothing tries and gate, the face blend, the job's regions standing in for flux_v7's, and the last layers'
    order (text from the base after the bokeh)."""

    @classmethod
    def setUpClass(cls):
        import os
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import request_v7 as T
        except Exception as e:  # noqa: BLE001  (a checkout without the model libraries)
            raise unittest.SkipTest(f"tools/request_v7.py doesn't import here: {e}")
        cls.T = T
        cls.rc7 = T.F7.recipe()
        cls.br = T.body_profile(cls.rc7, CFG)
        cls._log = T.log
        T.log = lambda *a, **k: None   # no test lines in logs\request_v7.log

    @classmethod
    def tearDownClass(cls):
        cls.T.log = cls._log

    def job(self, masks: dict):
        import tempfile
        import types
        import numpy as np
        d = Path(tempfile.mkdtemp())
        np.savez_compressed(d / "masks.npz", **{k: v.astype(np.float16) for k, v in masks.items()})
        return types.SimpleNamespace(name="test-job", work=d, start=None)

    def test_a_blocky_upscale_is_deblocked_for_the_redraws_and_a_clean_or_1x_one_isnt(self):
        import json
        import tempfile
        import types
        from unittest import mock
        import cv2
        import numpy as np
        from pipeline import cleanup
        d = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(3)
        blocky = 0.5 + 0.05 * np.kron(rng.standard_normal((32, 32)), np.ones((8, 8)))
        smooth = 0.5 + 0.05 * cv2.GaussianBlur(rng.standard_normal((256, 256)), (0, 0), 2.0)
        calls = []

        def fake(rgb, path):
            calls.append(str(path))
            return cv2.GaussianBlur(rgb, (0, 0), 1.0), {}

        def job(img, name):
            f = d / f"{name}.png"
            cv2.imwrite(str(f), (np.clip(np.repeat(img[..., None], 3, 2), 0, 1) * 255).astype(np.uint8))
            w = d / name
            w.mkdir()
            return types.SimpleNamespace(name=name, work=w, start=f, cfg=CFG,
                                         jload=lambda n, w=w: json.loads((w / n).read_text()) if (w / n).exists() else {},
                                         jsave=lambda n, o, w=w: (w / n).write_text(json.dumps(o)))
        with mock.patch.object(cleanup, "_run_spandrel", fake):
            j = job(blocky, "blocky")
            out, how = self.T.start_rgb(j, (1024, 1024))
            self.assertEqual(how, "FBCNN")
            self.assertEqual(len(calls), 1)
            self.assertTrue((j.work / "deblocked.png").exists())
            self.assertEqual(self.T.start_rgb(j, (1024, 1024))[1], "FBCNN")
            self.assertEqual(len(calls), 1)                                    # the second time reads the copy
            self.assertIsNone(self.T.start_rgb(job(blocky, "blocky1x"), (256, 256))[1])   # 1x: no upscale
            self.assertIsNone(self.T.start_rgb(job(smooth, "clean"), (1024, 1024))[1])     # no blocks to take out
            self.assertEqual(len(calls), 1)

    def test_the_shipped_base_is_from_the_input_and_only_the_redraws_see_the_deblocked_one(self):
        import json
        import tempfile
        import types
        from unittest import mock
        import cv2
        import numpy as np
        d = Path(tempfile.mkdtemp())
        rgb = np.random.default_rng(5).random((32, 48, 3)).astype(np.float32)
        f = d / "in.png"
        cv2.imwrite(str(f), (rgb * 255).astype(np.uint8))
        raw = cv2.imread(str(f))[..., ::-1].astype(np.float32) / 255
        db = np.full_like(raw, 0.5)
        w = d / "w"
        w.mkdir()
        job = types.SimpleNamespace(name="t", work=w, start=f, cfg=CFG,
                                    jload=lambda n: json.loads((w / n).read_text()) if (w / n).exists() else {},
                                    jsave=lambda n, o: (w / n).write_text(json.dumps(o)))

        def sr(model, dtype, x):
            x = np.asarray(x, np.float32)
            x = x / 255 if x.max() > 1.5 else x
            return np.repeat(np.repeat(x[..., :3], 2, 0), 2, 1)
        T = self.T
        with mock.patch.object(T.F7, "load_sr", lambda ck: (None, None)), mock.patch.object(T.F7, "run_sr", sr), \
                mock.patch.object(T, "base_checkpoint", lambda cfg: (Path("ck"), "test")):
            with mock.patch.object(T, "start_rgb", lambda job, wh: (db, "FBCNN")):
                rec = T.make_base(job, (96, 64))
                self.assertEqual(rec["redraw_deblock"], "FBCNN")
                self.assertLess(np.abs(T.V.read01(w / "base.png") - sr(0, 0, raw)).max(), 0.01)   # the input's own
                self.assertLess(np.abs(T.redraw_base(job) - 0.5).max(), 0.01)                       # the deblocked one
            with mock.patch.object(T, "start_rgb", lambda job, wh: (raw, None)):
                rec = T.make_base(job, (96, 64))
                self.assertIsNone(rec["redraw_deblock"])
                self.assertFalse((w / "base_redraw.png").exists())
                self.assertLess(np.abs(T.redraw_base(job) - sr(0, 0, raw)).max(), 0.01)

    def test_tile_keys_differ_by_prompt_seed_and_dry(self):
        prep = {"start_sha": "a" * 64, "route": "upscale", "scale": 4}
        k = self.T.tile_key(prep, "stock", 0.999, tag="tex_", seed=11)
        self.assertNotEqual(k, self.T.tile_key(prep, "stock", 0.999, tag="texm_", seed=11))
        self.assertNotEqual(k, self.T.tile_key(prep, "stock", 0.999, tag="tex_", seed=12))
        self.assertNotEqual(k, self.T.tile_key(prep, "stock", 0.999, tag="tex_", seed=11, dry=True))
        self.assertNotEqual(k, self.T.tile_key(prep, "stock", 0.999))   # the old no-CFG tiles never read back
        self.assertNotEqual(k, self.T.tile_key({**prep, "redraw_deblock": "FBCNN"}, "stock", 0.999, tag="tex_", seed=11))

    def test_body_profile_is_body_tex(self):
        self.assertEqual(CFG["final"]["body_profile"], "body_tex")
        self.assertEqual((self.br["lora"], self.br["cfg"], self.br["pick"], self.br["steps"], self.br["seed"]),
                         ("stock", 4.0, 0.999, 10, 11))

    def test_refs2_ladder(self):
        self.assertEqual(self.T.refs2_ladder(CFG, 768), [(768, 384, 2), (768, 384, 1), (512, 384, 1)])
        self.assertEqual(self.T.refs2_ladder(CFG, 1024)[0], (1024, 384, 2))   # refs2 at the face's native size
        self.assertEqual(self.T.refs2_ladder(CFG, 1280)[0], (1152, 384, 2))
        self.assertEqual(self.T.refs2_ladder(CFG, 512), [(512, 384, 2), (512, 384, 1)])

    def test_refs2_ladder_steps_through_1024_and_768_before_512(self):
        # 2026-12-05: 1152 did not fit beside a desktop on 3.5 GB of the card, and the face was drawn at 512
        self.assertEqual(self.T.refs2_ladder(CFG, 1280),
                         [(1152, 384, 2), (1152, 384, 1), (1024, 384, 2), (1024, 384, 1),
                          (768, 384, 2), (768, 384, 1), (512, 384, 1)])
        self.assertEqual(self.T.refs2_ladder(CFG, 1024),
                         [(1024, 384, 2), (1024, 384, 1), (768, 384, 2), (768, 384, 1), (512, 384, 1)])
        sizes = [s for s, _, _ in self.T.refs2_ladder(CFG, 1280)]
        self.assertEqual(sizes, sorted(sizes, reverse=True))          # never a bigger size after a smaller one

    def test_refs2_pick_best_clean_gallery(self):
        runs = [{"lora": "stock", "fails": [], "gallery": 0.61, "gallery_base": 0.6},
                {"lora": "face", "fails": ["gallery identity -0.020 under the base"], "gallery": 0.70},
                {"lora": "v6", "fails": [], "gallery": 0.65, "gallery_base": 0.6}]
        self.assertEqual(self.T.refs2_pick(runs)[0], "v6")
        use, why = self.T.refs2_pick([runs[1]])
        self.assertIsNone(use)
        self.assertIn("under the base", why)
        self.assertIsNone(self.T.refs2_pick([])[0])

    def test_flux_res_native(self):
        # the face at its own crop size up to flux_res.max, no smoke cap; the work room follows the largest face
        self.assertEqual(self.T.flux_res(1104, CFG), 1104)
        self.assertEqual(self.T.flux_res(2144, CFG), CFG["flux_res"]["max"])
        self.assertEqual(self.T.flux_res(300, CFG), 512)
        self.assertLessEqual(self.T.flux_res(1024, CFG, face=False), 896)   # the body's tiles keep the smoke cap

    def test_a_small_faithful_face_says_why_plainly(self):
        import types
        L = self.T.RV.LORA
        fr = lambda i: {"index": i, "plan": {"mode": L}, "path": "faithful",
                        "outcome": {"used": "faithful", "why": "every try failed the locks (teeth missing)"}}
        faces = [fr(0), fr(1)]
        prep = {"faces": [{"width_px": 89.0}, {"width_px": 240.0}]}
        self.T.small_faces_plain(types.SimpleNamespace(name="t"), prep, faces)
        self.assertIn("89 px face", faces[0]["path"])
        self.assertIn("this small", faces[0]["outcome"]["why"])
        self.assertIn("teeth missing", faces[0]["outcome"]["why"])   # the tries' fails stay on record
        self.assertEqual(faces[1]["path"], "faithful")                 # a big face keeps the plain verdict

    def test_member_override_replans_without_touching_the_auto_id(self):
        import tempfile
        import types
        d = Path(tempfile.mkdtemp())
        (d / "v7").mkdir()
        job = types.SimpleNamespace(name="test-job", req=d, work=d / "v7", start=None, cfg=CFG,
                                    jsave=lambda n, o: (d / "v7" / n).write_text(json.dumps(o), encoding="utf-8"))
        ident = {"best": "Beta", "cos": 0.43, "second": 0.26, "margin": 0.17, "member": None, "status": "non-member"}
        prep = {"damage_class": None, "flags": [], "faces": [{"index": 0, "width_px": 300.0, "ident": dict(ident),
                                                              "bokeh_share": 0.0, "pose": [0, 0, 0], "mouth_state": None,
                                                              "plan": {"mode": "stock"}}]}
        old = self.T.pick_reference
        self.T.pick_reference = lambda m, pose, ms, k=1: [{"key": f"{m}/r{i}"} for i in range(k)]
        try:
            self.assertFalse(self.T.apply_member_overrides(job, prep))     # no member.json: nothing changes
            (d / "member.json").write_text(json.dumps({"faces": {"0": "Beta"}}), encoding="utf-8")
            self.assertTrue(self.T.apply_member_overrides(job, prep))
            f = prep["faces"][0]
            self.assertEqual((f["plan"]["mode"], f["plan"]["member"]), ("lora", "Beta"))
            self.assertIn("member override", f["plan"]["why"])
            self.assertEqual(f["ident"], ident)                             # the automatic ID is kept as it was
            self.assertEqual(f["reference"]["key"], "Beta/r0")
            self.assertFalse(self.T.apply_member_overrides(job, prep))     # already applied
            (d / "member.json").write_text(json.dumps({"faces": {}}), encoding="utf-8")
            self.assertTrue(self.T.apply_member_overrides(job, prep))      # dropped: back to the automatic plan
            self.assertEqual(prep["faces"][0]["plan"]["mode"], "stock")
            self.assertNotIn("reference", prep["faces"][0])
        finally:
            self.T.pick_reference = old

    def test_refs_look_keeps_the_base_and_tops_up_its_grain(self):
        import cv2
        import numpy as np
        F7 = self.T.F7
        n = 512
        rng = np.random.default_rng(3)
        yy, xx = np.mgrid[0:n, 0:n]
        base = np.repeat((0.55 + 0.1 * np.sin(xx / 90.0))[..., None], 3, 2).astype(np.float32)   # smooth shading
        speck = cv2.GaussianBlur(rng.standard_normal((n, n)).astype(np.float32), (0, 0), 0.8)[..., None]
        img = base + 0.03 * speck                                                         # the redraw's speckle
        w = np.ones((n, n), np.float32)
        out, info = F7.skin_refs_look(img, base, w, None, 256.0, 4.0, top_up="noise")              # the older top-up
        self.assertLess(float(np.abs(out - base).mean()), float(np.abs(img - base).mean()) / 2)   # the speckle goes
        self.assertGreater(info["fine_after_x1000"], info["fine_before_x1000"])                  # a slight grain comes back
        self.assertLessEqual(info["fine_after_x1000"], 4.0 * 1.05)                               # never past her refs
        plain, pi = F7.skin_refs_look(img, base, w, None, 256.0, None)
        self.assertNotIn("fine_after_x1000", pi)                                                 # the plain pass: no grain
        self.assertEqual(F7.skin_fine(None)[0], None)
        self.assertIn("plain pass", F7.skin_fine("Nobody")[1])

    def test_refs_look_grain_grows_only_where_the_base_has_a_pattern(self):
        import cv2
        import numpy as np
        F7 = self.T.F7
        n = 512
        rng = np.random.default_rng(5)
        pat = cv2.GaussianBlur(rng.standard_normal((n, n)).astype(np.float32), (0, 0), 1.2)
        base = np.full((n, n), 0.55, np.float32)
        base[:, n // 2:] += 0.004 * pat[:, n // 2:] / float(pat.std())    # a faint pattern on the right, smooth left
        base = np.repeat(base[..., None], 3, 2)
        w = np.ones((n, n), np.float32)
        out, info = F7.skin_refs_look(base.copy(), base, w, None, 256.0, 6.0)
        self.assertEqual(info["top_up"], "base")
        d = (out - base)[..., 0]
        left, right = float(np.abs(d[:, 40:n // 2 - 60]).mean()), float(np.abs(d[:, n // 2 + 60:n - 40]).mean())
        self.assertLess(left, right / 5)                                   # no new pattern on the smooth side
        self.assertGreater(float(np.corrcoef(d[:, n // 2 + 60:n - 40].ravel(), pat[:, n // 2 + 60:n - 40].ravel())[0, 1]), 0.5)

    def test_refs_look_on_an_upscaled_jpeg_keeps_its_blocks_out_and_its_real_detail(self):
        # photo 6 at 4x: the base's 8 px JPEG blocks came back on her neck as pale blotches 32 px across
        import cv2
        import numpy as np
        F7 = self.T.F7
        n, s = 768, 4
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        blocks = cv2.resize(np.kron(0.02 * rng.standard_normal((n // 32, n // 32)), np.ones((8, 8))).astype(np.float32),
                            (n, n), interpolation=cv2.INTER_CUBIC)                # 8 px blocks at 1x, upscaled 4x
        bump = 0.05 * np.exp(-((yy - 384) ** 2 + (xx - 384) ** 2) / (2 * 60.0 ** 2))  # a real shape, far over 32 px
        r = rng.standard_normal((n, n)).astype(np.float32)
        pores = cv2.GaussianBlur(r, (0, 0), 2.0) - cv2.GaussianBlur(r, (0, 0), 5.0)
        pores = 0.004 * pores / pores.std()                                    # fine skin grain
        clean = 0.55 + 0.05 * np.sin(xx / 150.0) + bump + pores
        base = np.repeat((clean + blocks)[..., None], 3, 2).astype(np.float32)
        img = np.repeat(clean[..., None], 3, 2).astype(np.float32)
        w = np.ones((n, n), np.float32)
        fh = 1229.0                                                            # her face at 4x: s6 about 29 px
        old, _ = F7.skin_refs_look(img, base, w, None, fh, None)
        cut, info = F7.skin_refs_look(img, base, w, None, fh, None, block=8.0 * s)
        self.assertEqual(info["block_px"], 32.0)
        corr = lambda o: float(np.corrcoef((o - img)[64:-64, 64:-64, 0].ravel(), blocks[64:-64, 64:-64].ravel())[0, 1])  # noqa: E731
        self.assertGreater(corr(old), 0.5)                                     # without the rule the blocks come back
        self.assertLess(abs(corr(cut)), 0.1)                                   # the band cut keeps them all out
        rise = lambda a: float(a[376:393, 376:393].mean() - a[376:393, 112:129].mean())  # noqa: E731  (bump top over flank)
        self.assertGreater(rise(cut[..., 0]), 0.95 * rise(old[..., 0]))        # the 60 px bump stays as it did
        # the grain top-up takes only the base's grain finer than a quarter block; this synthetic base's fine band is
        # mostly block edges (a real upscaled one isn't: photo 6's neck came out clean), so only a looser bound here
        old_t, _ = F7.skin_refs_look(img, base, w, None, fh, 4.0)
        new_t, _ = F7.skin_refs_look(img, base, w, None, fh, 4.0, block=8.0 * s)
        self.assertLess(corr(new_t), 0.7 * corr(old_t))
        # a dark cup beside the skin: the block path's blurs stay on the skin, so no dark band and no pale rim at
        # the edge (photo 6, coordinator 2026-12-03)
        wc = np.ones((n, n), np.float32)
        wc[:, 500:] = 0
        wc[:, 490:500] = 0.5                                                   # the mask's soft edge
        dark = base.copy()
        dark[:, 500:] = 0.08
        img_c = img.copy()
        img_c[:, 500:] = 0.08
        out_c, _ = F7.skin_refs_look(img_c, dark, wc, None, fh, None, block=8.0 * s)
        near = float(out_c[200:600, 440:488, 0].mean() - img_c[200:600, 440:488, 0].mean())
        far = float(out_c[200:600, 200:300, 0].mean() - img_c[200:600, 200:300, 0].mean())
        self.assertLess(abs(near - far), 0.004)                                 # the strip by the edge isn't pulled dark
        # the gate: the input's block grid, measured at its own size
        small = 0.5 + 0.03 * np.kron(rng.standard_normal((32, 32)), np.ones((8, 8))).astype(np.float32)
        smooth = 0.5 + 0.03 * cv2.GaussianBlur(rng.standard_normal((256, 256)).astype(np.float32), (0, 0), 2.0)
        self.assertGreater(F7.jpeg_blockiness(np.repeat(small[..., None], 3, 2)), F7.BLOCKY_MIN)
        self.assertLess(F7.jpeg_blockiness(np.repeat(smooth[..., None], 3, 2)), 1.2)

    def test_the_strand_keep_keeps_strands_and_drops_sand(self):
        import cv2
        import numpy as np
        F7 = self.T.F7
        n = 600
        rng = np.random.default_rng(9)
        m = np.zeros((n, n), np.uint8)
        cv2.line(m, (40, 40), (300, 120), 1, 2)                              # a strand: long and thin
        ys, xs = rng.integers(350, 590, 600), rng.integers(10, 590, 600)
        m[ys, xs] = 1                                                        # sand: scattered specks
        m[400:430, 400:440] = 1                                              # a blob
        net = (rng.random((200, 200)) < 0.35).astype(np.uint8)               # sand joined into one long network
        m[130:330, 350:550] = cv2.dilate(net, np.ones((2, 2), np.uint8))
        out, info = F7.strand_shaped(m, n * 10)
        self.assertEqual(int(out[40:125, 40:305].sum()), int(m[40:125, 40:305].sum()))   # the strand is kept whole
        self.assertEqual(int(out[340:, :].sum()), 0)                                       # sand and the blob are gone
        self.assertEqual(int(out[130:330, 350:550].sum()), 0)                              # and so does a sand network
        self.assertEqual(info["kept"], 1)

    def test_faint_light_flyaways_by_the_hair_stay_and_faint_dark_lines_and_sand_dont(self):
        import cv2
        import numpy as np
        F7 = self.T.F7
        n = 600
        rng = np.random.default_rng(4)
        yo = np.full((n, n), 0.5, np.float32)
        ys, xs = rng.integers(0, n, 900), rng.integers(100, n, 900)
        yo[ys, xs] += 0.15                                                   # bright sand specks
        cv2.line(yo, (115, 40), (140, 560), 0.58, 1)                         # a faint light flyaway by the hair
        cv2.line(yo, (150, 40), (175, 560), 0.42, 1)                         # a faint dark line by the hair
        cv2.line(yo, (420, 40), (445, 560), 0.58, 1)                         # a faint light line far from it
        hq = np.zeros((n, n), np.float32)
        hq[:, :100] = 1
        ws = np.ones((n, n), np.float32)
        ws[:, :100] = 0
        out, info = F7.strand_keep(yo, ws, hq)
        self.assertGreater(int(out[60:540, 110:146].sum()), 300)            # the flyaway is kept
        self.assertEqual(int(out[60:540, 147:180].sum()), 0)                 # the faint dark line isn't
        self.assertEqual(int(out[:, 200:].sum()), 0)                         # nor sand, nor the far faint line

    def test_a_gingham_sharpened_in_place_keeps_its_pattern_and_a_bent_one_doesnt(self):
        import cv2
        import numpy as np
        F7 = self.T.F7
        n = 600
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        check = lambda x, y: 0.5 + 0.2 * np.sign(np.sin(x / 9.0)) * 0.5 + 0.2 * np.sign(np.sin(y / 9.0)) * 0.5
        base = np.repeat(cv2.GaussianBlur(check(xx, yy).astype(np.float32), (0, 0), 2.0)[..., None], 3, 2)
        sharp = np.repeat(check(xx, yy).astype(np.float32)[..., None], 3, 2)                      # the same checks
        bent = np.repeat(check(xx + 6 * np.sin(yy / 40.0), yy).astype(np.float32)[..., None], 3, 2)   # wavy lines
        mask = np.ones((n, n), bool)
        self.assertGreater(F7.pattern_kept(sharp, base, mask), 0.85)
        self.assertLess(F7.pattern_kept(bent, base, mask), 0.85)

    def test_speckle_in_a_prints_flat_colour_fails_its_tile_and_a_sharpened_hatch_doesnt(self):
        import cv2
        import numpy as np
        F7 = self.T.F7
        n = 512
        rng = np.random.default_rng(5)
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        squares = np.where((xx // 64 + yy // 64) % 2 == 0, 0.8, 0.4).astype(np.float32)
        hatch = 0.08 * np.sign(np.sin((xx + yy) * np.pi / 3.0)).astype(np.float32)   # a fine diagonal print
        y_base = squares.copy()
        y_base[:256, 256:] += cv2.GaussianBlur(hatch, (0, 0), 3.0)[:256, 256:]      # the base blurred the hatch away
        y_img = squares.copy()
        y_img[:256, 256:] += hatch[:256, 256:]                                         # the try sharpened it back
        sp = rng.random((256, 256)) < 0.03
        y_img[:256, :256] += 0.12 * sp                                                 # white glitter in the squares
        rgb = lambda y: np.repeat(np.clip(y, 0, 1)[..., None], 3, 2)
        on = np.ones((n, n), bool)
        bad, rows = F7.flat_speckle_tiles(rgb(y_img), rgb(y_base), on, 2.0)
        self.assertEqual([r["at"] for r in rows], [[0, 0]])
        self.assertEqual(float(bad[300:, :].sum()), 0.0)

    def test_swimwear_is_lycra_whatever_qwen_calls_it(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import body_material as BM
        self.assertEqual(BM.fix_swimwear("bikini: cotton; flower: fabric"),
                         f"bikini: {BM.SWIM_MATERIAL}; flower: fabric")
        self.assertEqual(BM.fix_swimwear("red top: velvet"), "red top: velvet")
        self.assertEqual(BM.fix_swimwear("bikini top: crinkle swim fabric"), "bikini top: crinkle swim fabric")

    def test_an_item_qwen_gave_no_fabric_is_asked_again(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import body_material as BM
        asked = []
        ask = lambda q, n=60: (asked.append(q), "Crinkle swim fabric.")[1]   # noqa: E731
        line = BM.fill_materials("black bikini top with metal studs; denim shorts", ask)
        self.assertEqual(line, "black bikini top with metal studs: crinkle swim fabric; denim shorts")
        self.assertEqual(len(asked), 1)                                     # denim shorts already says its fabric
        self.assertEqual(BM.fill_materials("red top: velvet", ask), "red top: velvet")
        self.assertEqual(BM.textured(line), ["denim", "crinkle"])

    def test_the_clean_clothing_fallback_takes_noise_out_and_draws_nothing_new(self):
        import numpy as np
        F7 = self.T.F7
        n = 200
        rng = np.random.default_rng(3)
        img = np.full((n, n, 3), 0.5, np.float32)
        img[:, 100:] = 0.3
        noisy = np.clip(img + rng.normal(0, 0.03, img.shape).astype(np.float32), 0, 1)
        mask = np.zeros((n, n), bool)
        mask[20:180, 20:180] = True
        out = F7.clean_clothing(noisy, mask)
        self.assertLess(float(np.abs(out - img)[40:160, 40:90].std()), 0.6 * float(np.abs(noisy - img)[40:160, 40:90].std()))
        self.assertTrue(np.array_equal(out[:10], noisy[:10]))                     # outside the mask: untouched
        self.assertLessEqual(float(out[40:160, 40:160].max()), float(noisy[40:160, 40:160].max()) + 1e-3)

    def test_a_hand_keeps_its_creases_and_only_loud_grain_is_evened(self):
        import cv2
        import numpy as np
        F7 = self.T.F7
        n = 300
        rng = np.random.default_rng(9)
        y = np.full((n, n), 0.7, np.float32) + rng.normal(0, 0.01, (n, n)).astype(np.float32)
        y[:, 230:] += rng.normal(0, 0.05, (n, 70)).astype(np.float32)        # a loud patch of grit
        cv2.line(y, (60, 20), (70, 280), 0.45, 2)                             # a knuckle crease
        img = np.repeat(y[..., None], 3, 2)
        w = np.ones((n, n), np.float32)
        out, info = F7.hand_even(img, w)
        band = lambda a: a[..., 0] - cv2.GaussianBlur(a[..., 0], (0, 0), 1.5)
        self.assertLess(float(np.abs(out - img)[20:280, 60:72].max()), 0.02)   # the crease stays as drawn
        self.assertLess(float(band(out)[:, 245:].std()), 0.7 * float(band(img)[:, 245:].std()))  # the grit is evened
        self.assertLessEqual(float(np.abs(band(out))[:, 10:40].mean()), float(np.abs(band(img))[:, 10:40].mean()) + 1e-4)  # nothing added

    def test_skin_the_parse_gave_to_the_straps_comes_back_and_the_straps_dont(self):
        import numpy as np
        F7 = self.T.F7
        n = 400
        base = np.zeros((n, n, 3), np.float32)
        base[:] = (0.92, 0.72, 0.62)                                          # skin
        base[:, 180:220] = (0.25, 0.18, 0.15)                                 # a dark strap
        base[300:, 300:] = (0.55, 0.62, 0.78)                                 # blue denim
        skin_q = np.zeros((n // 4, n // 4), bool)
        skin_q[:, :35] = True                                                 # the parse's skin stops short of the strap
        skin_q[:, 65:] = True
        skin_q[75:, 75:] = False
        out, info = F7.skin_reclaim(base, skin_q, np.zeros_like(skin_q), near=0.12)   # a small frame
        self.assertGreater(float(out[10:290, 150:175].mean()), 0.9)          # the skin by the strap comes back
        self.assertLess(float(out[:, 184:216].max()), 0.05)                   # the strap doesn't
        self.assertLess(float(out[304:, 304:].max()), 0.05)                   # nor the denim

    def test_accessories_take_the_body_pass_with_the_original_colour(self):
        import cv2
        import numpy as np
        F7 = self.T.F7
        n = 256
        rng = np.random.default_rng(12)
        acc = np.zeros((n, n), bool)
        acc[60:200, 60:200] = True
        yy, xx = np.mgrid[0:n, 0:n]
        shade = (0.5 + 0.2 * np.sin(xx / 14.0) * np.cos(yy / 17.0))[..., None]            # the prop's own shapes
        base = np.clip(shade * np.array([0.2, 0.75, 0.75], np.float32), 0, 1).astype(np.float32)   # teal
        detail = 0.012 * rng.standard_normal((n, n, 1)).astype(np.float32)
        grey = np.repeat(cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)[..., None], 3, 2)           # same light, teal gone
        body = np.clip(grey + detail, 0, 1).astype(np.float32)                              # detail, colour shifted
        v61 = cv2.GaussianBlur(base, (0, 0), 2.0)
        out, rows = F7.accessory_pick(acc, {"v6.1": v61, "body pass": body, "base": base}, base)
        self.assertEqual([r["pick"] for r in rows], ["body pass"], rows)
        lab = lambda a: cv2.cvtColor(np.clip(a, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)[100:160, 100:160]
        self.assertLess(float(np.abs(lab(out)[..., 1:] - lab(base)[..., 1:]).mean()), 3.0)   # the original's teal
        hp = lambda a: (a - cv2.GaussianBlur(a, (0, 0), 1.5))[100:160, 100:160].std()
        self.assertGreater(hp(out), 2 * hp(base))                                           # the body pass's detail

    def test_relock_refs2_runs_within_the_gallery_drop(self):
        # photo 8: v7 passed, every refs2 run failed only on its gallery under the base's; within 0.025 they pass now
        locks = {"gallery_drop": 0.025, "gallery_flag": 0.01}
        fr = {"index": 0, "plan": {"mode": "lora"}, "outcome": {"used": "flux"}, "tries": [],
              "refs2": {"use": None, "runs": [
                  {"lora": "stock", "fails": ["gallery identity -0.016 under the base"], "gallery": 0.70},
                  {"lora": "face", "fails": ["gallery identity -0.002 under the base"], "gallery": 0.72},
                  {"lora": "v6", "fails": ["gallery identity -0.030 under the base"], "gallery": 0.69}]}}
        changed = self.T.relock([fr], locks)
        r2 = fr["refs2"]
        self.assertEqual(r2["use"], "face")
        self.assertEqual(r2["runs"][0]["identity_flag"], -0.016)
        self.assertNotIn("identity_flag", r2["runs"][1])
        self.assertTrue(r2["runs"][2]["fails"])
        self.assertEqual(len(changed), 1)

    def test_refs2_fallback_keeps_v7s_locks_and_the_wrinkle_check(self):
        # refs2 standing in for a failed v7 face passes only on v7's own locks plus fine lines no worse than the base's
        self.assertEqual(self.T.fallback_fails({"fails": []}, 0.10, 0.105, 0.10), [])
        self.assertEqual(self.T.fallback_fails({"fails": ["gallery identity -0.012"]}, 0.10, 0.10, 0.10),
                         ["gallery identity -0.012"])
        self.assertIn("fine lines", self.T.fallback_fails({"fails": []}, 0.10, 0.12, 0.10)[0])

    def test_teeth_only(self):
        self.assertTrue(self.T.teeth_only(["teeth_sanity: missing teeth", "midline_gap: dark teeth gap"]))
        self.assertFalse(self.T.teeth_only(["teeth_sanity: missing teeth", "gallery identity -0.012"]))
        self.assertFalse(self.T.teeth_only([]))
        self.assertEqual(CFG["final"]["refs2"]["fallback_loras"], ["face", "v6"])

    def test_face_path(self):
        self.assertEqual(self.T.face_path({"outcome": {"used": "faithful"}}), "faithful")
        self.assertEqual(self.T.face_path({"outcome": {"used": "flux"}, "refs2": {"use": None}}), "v7")
        self.assertEqual(self.T.face_path({"outcome": {"used": "flux"}, "refs2": {"use": "face"}}), "v7 mixed with refs2 face")
        self.assertTrue(self.T.face_path({"outcome": {"used": "refs2", "lora": "v6"}}).startswith("refs2 v6"))

    def test_clothing_tries(self):
        t = self.T.clothing_tries(self.br, 0.999)
        self.assertEqual([x["seed"] for x in t], [11, 12, 13, 14])
        self.assertEqual([x["strength"] for x in t], [0.999] + list(self.br["clothing_notches"]))
        self.assertEqual(t[0]["tag"], self.br["tag"])
        self.assertEqual(len({x["tag"] for x in t}), 4)

    def clothing_masks(self, n=512):
        import numpy as np
        cl = np.zeros((n, n), np.float32)
        cl[100:420, 100:420] = 1
        return {"clothing": cl, "body_skin": np.zeros((n, n), np.float32), "hair": np.zeros((n, n), np.float32)}

    def test_clothing_gate_rerolls_then_keeps_the_first_clean_try(self):
        import numpy as np
        n = 512
        job = self.job(self.clothing_masks(n))
        rng = np.random.default_rng(1)
        base = 0.5 + 0.02 * rng.standard_normal((n, n, 3)).astype(np.float32)             # the base's own grain
        xx = np.mgrid[0:n, 0:n][1].astype(np.float32)
        ribs = base + (0.2 * np.sin(2 * np.pi * xx / 8))[..., None]                      # a knit rib
        clean = base + 0.005 * rng.standard_normal(base.shape).astype(np.float32)         # nap, no new texture
        frames = {0: ribs, 1: ribs, 2: clean}
        rolled = []
        tries = self.T.clothing_tries(self.br, 0.999)
        body = {"cloth_tiles": [[0, 0, 256]], "clothing_px": 1, "strength": 0.999}
        rest = base + 0.05
        out, info = self.T.clothing_gate(job, base, rest, body, self.br,
                                         lambda t: frames[tries.index(t)], lambda t: rolled.append(t["seed"]))
        self.assertEqual(info["use"], "try 2")
        self.assertEqual(rolled, [12, 13])
        self.assertEqual([x["ok"] for x in info["tries"]], [False, False, True])
        self.assertTrue(all("peak" in x and "rise" in x for x in info["tries"]))
        self.assertLessEqual(info["tries"][2]["rise"], self.br["material_keep"]["rise_max"])
        self.assertLess(float(np.abs(out[200:300, 200:300] - clean[200:300, 200:300]).max()), 1e-4)
        self.assertLess(float(np.abs(out[:40, :40] - rest[:40, :40]).max()), 1e-4)    # the skin-only redraw outside

    def test_a_textured_item_gets_headroom_and_the_plain_clothing_beside_it_doesnt(self):
        import numpy as np
        n = 512
        job = self.job(self.clothing_masks(n))
        tq = np.zeros((n, n), np.uint8)
        tq[100:420, 100:260] = 1                                                          # the denim item, left
        (job.work / "body").mkdir()
        cl = np.zeros((n, n), np.uint8)
        cl[100:420, 100:420] = 1
        np.savez_compressed(job.work / "body" / "parse.npz", textured=tq, clothing=cl)
        rng = np.random.default_rng(1)
        base = 0.5 + 0.02 * rng.standard_normal((n, n, 3)).astype(np.float32)
        import cv2
        r = np.random.default_rng(9).standard_normal((n, n)).astype(np.float32)
        bp = cv2.GaussianBlur(r, (0, 0), 1.0) - cv2.GaussianBlur(r, (0, 0), 3.0)
        twill = base + (0.03 * bp / bp.std())[..., None]                                # an irregular weave
        body = {"cloth_tiles": [[0, 0, 256]], "clothing_px": 1, "strength": 0.999}
        out, info = self.T.clothing_gate(job, base, base + 0.05, body, self.br, lambda t: twill, lambda t: None)
        # texture rise about 6: over the plain limit (3), under the textured one (x3); x0.3 passes the plain
        self.assertEqual(info["use_by_region"], {"plain": "try 0 x0.3", "textured": "try 0"})
        self.assertLess(float(np.abs(out[200:300, 120:240] - twill[200:300, 120:240]).mean()), 1e-3)
        scaled = base + 0.3 * (twill - base)
        self.assertLess(float(np.abs(out[200:300, 300:400] - scaled[200:300, 300:400]).mean()), 1e-3)

    def test_a_textured_items_own_repeat_is_judged_by_headroom_and_a_printed_one_keeps_the_pattern_check(self):
        # photo 6: the studded crinkle top's base repeats (peak 84), and a redraw that draws the crinkle again can't
        # keep it pixel for pixel (pattern kept 0.55 on every seed); a textured item that names a print still can't move
        import json
        import numpy as np
        n = 512

        def run(material):
            job = self.job(self.clothing_masks(n))
            tq = np.zeros((n, n), np.uint8)
            tq[100:420, 100:380] = 1
            cl = np.zeros((n, n), np.uint8)
            cl[100:420, 100:420] = 1
            (job.work / "body").mkdir()
            np.savez_compressed(job.work / "body" / "parse.npz", textured=tq, clothing=cl)
            (job.work / "body" / "parse.json").write_text(json.dumps({"prompts": {
                "bikini top": {"textured": True, "headroom": True}, "skirt": {}}}), encoding="utf-8")
            (job.work / "body" / "materials.json").write_text(json.dumps({
                "materials": f"bikini top: {material}; skirt: cotton"}), encoding="utf-8")
            rng = np.random.default_rng(1)
            base = 0.5 + 0.005 * rng.standard_normal((n, n, 3)).astype(np.float32)
            xx = np.mgrid[0:n, 0:n][1].astype(np.float32)
            weave = np.zeros((n, n), np.float32)
            weave[:, 100:380] = 0.03 * np.sin(2 * np.pi * xx[:, 100:380] / 6)
            base = base + weave[..., None]
            redraw = base.copy()
            redraw[:, 100:380] += (0.03 * np.sin(2 * np.pi * xx[:, 100:380] / 6 + 2.0)
                                   - weave[:, 100:380])[..., None]              # the weave drawn again, shifted
            body = {"cloth_tiles": [[0, 0, 256]], "clothing_px": 1, "strength": 0.999}
            return self.T.clothing_gate(job, base, base + 0.05, body, self.br, lambda t: redraw, lambda t: None)[1]

        info = run("crinkle swim fabric")
        self.assertEqual(info["pattern_by_region"]["textured"], "headroom only")
        self.assertEqual(info["use_by_region"]["textured"], "try 0")
        self.assertFalse(any("pattern" in w for w in info["tries"][0]["failed_on"]))
        info = run("gingham seersucker")
        self.assertEqual(info["textured_prints"], ["gingham"])
        self.assertTrue(info["pattern_by_region"]["textured"]["patterned"])
        self.assertIn("pattern (textured)", info["tries"][0]["failed_on"])
        self.assertNotEqual(info["use_by_region"]["textured"], "try 0")

    def test_only_the_textured_item_gets_the_textured_mask_and_only_when_sam_separates_it(self):
        import tempfile
        import numpy as np
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        import body_parse as BP
        d = Path(tempfile.mkdtemp())
        (d / "body").mkdir()
        (d / "body" / "materials.json").write_text(json.dumps({"materials": "baseball jersey: cotton; denim shorts: denim"}))
        n = 100
        jersey, shorts = np.zeros((n, n), bool), np.zeros((n, n), bool)
        jersey[:50], shorts[50:] = True, True
        masks = {"baseball jersey": jersey, "denim shorts": shorts}
        sam = lambda rgb, t: (masks.get(t, np.zeros((n, n), bool)), 0.9)   # noqa: E731
        rgb = np.zeros((n, n, 3), np.uint8)
        hits = {}
        self.assertTrue(np.array_equal(BP.textured_mask("x", sam, rgb, hits, d), shorts))
        self.assertTrue(hits["denim shorts"]["headroom"])
        masks["denim shorts"] = np.ones((n, n), bool)                       # SAM took the jersey with the shorts
        self.assertFalse(BP.textured_mask("x", sam, rgb, {}, d).any())

    def test_clothing_gate_all_fail_takes_the_clean_frame_cleaned_up(self):
        import numpy as np
        n = 512
        job = self.job(self.clothing_masks(n))
        base = 0.5 + 0.02 * np.random.default_rng(4).standard_normal((n, n, 3)).astype(np.float32)
        xx = np.mgrid[0:n, 0:n][1].astype(np.float32)
        ribs = base + (0.2 * np.sin(2 * np.pi * xx / 8))[..., None]
        body = {"cloth_tiles": [[0, 0, 256]], "clothing_px": 1, "strength": 0.999}
        out, info = self.T.clothing_gate(job, base, base + 0.05, body, self.br, lambda t: ribs, lambda t: None)
        self.assertEqual(info["use"], "clean-up")   # every try failed: the clean frame, denoised and sharpened
        self.assertIn("texture_rise", info["why"])
        self.assertEqual(len(info["tries"]), 2 + len(self.br["clothing_notches"]))   # the tries, then try 0 x0.3
        self.assertEqual(info["tries"][-1]["tag"], "try 0 scaled")
        c_, b_ = out[200:300, 200:300], base[200:300, 200:300]   # the clean frame (here the base), its noise taken out
        self.assertLess(abs(float(c_.mean() - b_.mean())), 0.01)
        self.assertLess(float(c_.std()), 0.6 * float(b_.std()))
        outside = base + 0.1
        out, info = self.T.clothing_gate(job, base, base + 0.05, body, self.br, lambda t: ribs, lambda t: None, outside)
        self.assertLess(abs(float(out[200:300, 200:300].mean() - base[200:300, 200:300].mean())), 0.01)   # not the outside frame
        br_old = dict(self.br, material_keep=dict(self.br["material_keep"], clean_fallback=False))
        out, info = self.T.clothing_gate(job, base, base + 0.05, body, br_old, lambda t: ribs, lambda t: None, outside)
        self.assertLess(float(np.abs(out[200:300, 200:300] - outside[200:300, 200:300]).max()), 1e-4)   # the old fallback

    def test_coarse_texture_fails_on_the_rise_alone(self):
        import numpy as np
        n = 512
        job = self.job(self.clothing_masks(n))
        rng = np.random.default_rng(5)
        base = 0.5 + 0.01 * rng.standard_normal((n, n, 3)).astype(np.float32)
        import cv2
        blobs = cv2.resize(np.random.default_rng(6).standard_normal((n // 4, n // 4)).astype(np.float32), (n, n),
                           interpolation=cv2.INTER_NEAREST)
        loops = base + 0.08 * cv2.GaussianBlur(blobs, (0, 0), 1.0)[..., None]   # coarse, not periodic: waffle loops
        body = {"cloth_tiles": [[0, 0, 256]], "clothing_px": 1, "strength": 0.999}
        out, info = self.T.clothing_gate(job, base, base, body, self.br, lambda t: loops, lambda t: None)
        self.assertEqual(info["use"], "clean-up")
        self.assertIn("texture_rise", info["tries"][0]["failed_on"])
        self.assertNotIn("peak", info["tries"][0]["failed_on"])

    def test_all_fail_then_try_0_scaled_passes(self):
        import cv2
        import numpy as np
        n = 512
        job = self.job(self.clothing_masks(n))
        base = 0.5 + 0.01 * np.random.default_rng(5).standard_normal((n, n, 3)).astype(np.float32)
        blobs = cv2.resize(np.random.default_rng(6).standard_normal((n // 4, n // 4)).astype(np.float32), (n, n),
                           interpolation=cv2.INTER_NEAREST)
        loops = base + 0.02 * cv2.GaussianBlur(blobs, (0, 0), 1.0)[..., None]   # rough enough to fail in full, fine at x0.3
        body = {"cloth_tiles": [[0, 0, 256]], "clothing_px": 1, "strength": 0.999}
        out, info = self.T.clothing_gate(job, base, base, body, self.br, lambda t: loops, lambda t: None)
        a = self.br["material_keep"]["scaled_try"]
        self.assertEqual(info["use"], f"try 0 x{a:g}", info["tries"])
        self.assertTrue(info["tries"][-1]["ok"])
        want = base + a * (loops - base)
        self.assertLess(float(np.abs(out[200:300, 200:300] - want[200:300, 200:300]).max()), 1e-4)

    def test_studs_keep_the_outside_frame(self):
        import numpy as np
        n = 512
        job = self.job(self.clothing_masks(n))
        rng = np.random.default_rng(10)
        outside = 0.4 + 0.01 * rng.standard_normal((n, n, 3)).astype(np.float32)
        yy, xx = np.mgrid[0:n, 0:n]
        for cy, cx in ((200, 200), (260, 330), (350, 250)):
            outside[(yy - cy) ** 2 + (xx - cx) ** 2 <= 9] = 0.95                       # three bright studs
        tr = outside + 0.005 * rng.standard_normal(outside.shape).astype(np.float32)
        tr[(yy - 200) ** 2 + (xx - 200) ** 2 <= 9] = 0.6                               # the try rings a stud
        body = {"cloth_tiles": [[0, 0, 256]], "clothing_px": 1, "strength": 0.999}
        out, info = self.T.clothing_gate(job, outside, outside, body, self.br, lambda t: tr, lambda t: None, outside)
        self.assertEqual(info["use"], "try 0")
        self.assertEqual(info["studs"], 3)
        self.assertLess(abs(float(out[200, 200, 0]) - 0.95), 0.01)
        self.assertLess(float(np.abs(out[300:320, 380:400] - tr[300:320, 380:400]).max()), 1e-4)   # fabric keeps the try

    def test_a_soft_try_fails_on_the_crispness_floor(self):
        import cv2
        import numpy as np
        n = 512
        job = self.job(self.clothing_masks(n))
        rng = np.random.default_rng(7)
        outside = 0.5 + 0.02 * rng.standard_normal((n, n, 3)).astype(np.float32)   # the crisp reference
        soft = cv2.GaussianBlur(outside, (0, 0), 2.0)
        clean = outside + 0.005 * rng.standard_normal(outside.shape).astype(np.float32)
        frames = {0: soft, 1: clean}
        tries = self.T.clothing_tries(self.br, 0.999)
        body = {"cloth_tiles": [[0, 0, 256]], "clothing_px": 1, "strength": 0.999}
        out, info = self.T.clothing_gate(job, outside, outside, body, self.br, lambda t: frames[tries.index(t)],
                                         lambda t: None, outside)
        self.assertEqual(info["tries"][0]["failed_on"], ["crispness floor"])
        self.assertLess(info["tries"][0]["sharp_vs_outside"], info["sharp_floor"])
        self.assertEqual(info["use"], "try 1")

    def test_a_soft_patch_of_a_passing_try_takes_the_outside_frame(self):
        import cv2
        import numpy as np
        n = 512
        job = self.job(self.clothing_masks(n))
        rng = np.random.default_rng(8)
        outside = 0.5 + 0.02 * rng.standard_normal((n, n, 3)).astype(np.float32)
        tr = outside + 0.005 * rng.standard_normal(outside.shape).astype(np.float32)
        tr[150:256, 150:256] = cv2.GaussianBlur(tr, (0, 0), 2.0)[150:256, 150:256]   # soft inside the first tile
        body = {"cloth_tiles": [[0, 0, 256]], "clothing_px": 1, "strength": 0.999}
        out, info = self.T.clothing_gate(job, outside, outside, body, self.br, lambda t: tr, lambda t: None, outside)
        self.assertEqual(info["use"], "try 0")
        self.assertEqual([r["at"] for r in info["soft_tiles"]], [[0, 0]])
        self.assertLess(float(np.abs(out[180:230, 180:230] - outside[180:230, 180:230]).max()), 0.01)
        self.assertLess(float(np.abs(out[300:400, 300:400] - tr[300:400, 300:400]).max()), 1e-4)   # a crisp tile keeps the try

    def test_window_crop_and_teeth(self):
        import tempfile
        import numpy as np
        rng = np.random.default_rng(9)
        H, W, s = 200, 200, 100
        outside = rng.random((H, W, 3)).astype(np.float32)
        d = Path(tempfile.mkdtemp())
        win = rng.random((64, 64, 3)).astype(np.float32)
        self.T.V.save16(d / "mw.png", win)
        fr = {"mouth_window": {"pass": True, "file": str(d / "mw.png"), "xys": [80, 90, 64]}}
        c = self.T.window_crop(outside, fr, 50, 50, s)
        self.assertLess(float(np.abs(c[40:100, 30:94] - win[0:60]).max()), 1e-4)   # the window at its own place
        self.assertTrue(np.array_equal(c[:30, :30], outside[50:80, 50:80]))
        self.assertIsNone(self.T.window_crop(outside, {"mouth_window": {"pass": False}}, 50, 50, s))
        v7c = rng.random((s, s, 3)).astype(np.float32)
        mouth = np.zeros((s, s), np.float32)
        mouth[40:60, 30:70] = 1
        sharp = v7c.copy()   # the window, as sharp as v7 and in the same place
        got, info = self.T.paste_teeth(v7c * 0.5, v7c, None, mouth, sharp, "x")
        self.assertEqual(info["teeth"], "mouth window")
        got, info = self.T.paste_teeth(v7c * 0.5, v7c, None, mouth, None, "x")
        self.assertEqual(info["teeth"], "v7")   # no window, no refs2: v7's teeth over the crop
        self.assertLess(float(np.abs(got[48:52, 45:55] - v7c[48:52, 45:55]).max()), 1e-4)
        _, info = self.T.paste_teeth(v7c, v7c, None, None, None, "x")
        self.assertEqual(info["teeth"], "as pasted")

    def test_timing_keeps_every_stage(self):
        import tempfile
        import types
        d = Path(tempfile.mkdtemp())
        job = types.SimpleNamespace(name="t", work=d)
        job.jload = lambda n: self.T.json.loads((d / n).read_text(encoding="utf-8")) if (d / n).exists() else {}
        job.jsave = lambda n, o: self.T.V.jdump(d / n, o)
        self.T.timing(job, "outside_frame", 12.34, source="ft")
        self.T.timing(job, "mouth_window", 5)
        st = job.jload("timing.json")["stages"]
        self.assertEqual(st["outside_frame"], {"seconds": 12.3, "source": "ft"})
        self.assertEqual(st["mouth_window"]["seconds"], 5.0)

    def test_job_parse_resolves_and_work_comes_back(self):
        import numpy as np
        F7 = self.T.F7
        n = 64
        job = self.job({"face": np.zeros((n, n), np.float32), "clothing": np.zeros((n, n), np.float32)})
        (job.work / "body").mkdir()
        cl = np.zeros((n, n), np.uint8)
        cl[10:30, 10:30] = 1
        np.savez_compressed(job.work / "body" / "parse.npz", clothing=cl, person=cl, accessories=np.zeros_like(cl),
                            hair=np.zeros_like(cl), body_skin=np.zeros_like(cl))
        before = F7.WORK
        with self.T.JobRegions(job) as jr:
            self.assertEqual(F7.WORK / jr.name / "body", job.work / "body")
            q = F7.clothing_q(jr.name, 2 * n, 2 * n)   # from the job's parse, not the compositor's empty clothing
            self.assertGreater(float(q.sum()), 0)
        self.assertEqual(F7.WORK, before)

    def test_job_regions_stand_in_and_come_back(self):
        import numpy as np
        import flux_lora_v6 as V6
        F7 = self.T.F7
        before = (F7.qpick_regions, F7.wf_gate, V6.regions)
        face = np.zeros((100, 80), np.float32)
        face[20:60, 20:60] = 1
        job = self.job({"face": face, "hair": np.zeros_like(face), "text": np.zeros_like(face)})
        with self.T.JobRegions(job) as jr:
            rg = F7.qpick_regions("anything", self.rc7, 160, 200)
            self.assertEqual(set(rg), {"face", "hair"})
            self.assertEqual(rg["face"].shape, (200, 160))
            self.assertEqual(set(V6.regions("anything", 40, 50, keys=("text", "clothing"))), {"text"})
            jr.drop = ("face",)
            self.assertNotIn("face", F7.qpick_regions("anything", self.rc7, 160, 200))
        self.assertEqual((F7.qpick_regions, F7.wf_gate, V6.regions), before)

    def test_anchor_parts_takes_the_bases_part_only_where_refs2_is_soft(self):
        import cv2
        import numpy as np
        s, bl = 256, self.rc7["blend"]
        g = {"xys": [0, 0, s], "iod": 0.4 * s}
        rng = np.random.default_rng(3)
        basec = np.clip(0.5 + 0.25 * rng.standard_normal((s, s, 3)), 0, 1).astype(np.float32)
        soft = cv2.GaussianBlur(basec, (0, 0), 2.5)
        eyes = np.zeros((s, s), np.float32)
        eyes[90:110, 60:200] = 1
        mouth = np.zeros((s, s), np.float32)
        mouth[180:200, 90:170] = 1
        m = np.ones((s, s), np.float32)
        feat = {"eyes": eyes, "mouth": mouth}
        out, info = self.T.anchor_parts(soft, basec, m, g, bl, feat)
        self.assertEqual(info["lips"]["face"], "base")
        self.assertEqual(info["lashes and lid edge"]["face"], "base")
        self.assertTrue(np.allclose(out[100, 130], basec[100, 130], atol=0.02))   # inside the eyes: the base's
        self.assertTrue(np.allclose(out[20, 20], soft[20, 20], atol=1e-4) or info["brows"].get("face") == "base")
        same, info2 = self.T.anchor_parts(basec, basec, m, g, bl, feat)
        self.assertTrue(all(v.get("face", "refs2") == "refs2" for v in info2.values()))
        self.assertTrue(np.allclose(same, basec))

    def test_hair_colour_takes_the_bases_low_colour_and_keeps_the_strands(self):
        import cv2
        import numpy as np
        rng = np.random.default_rng(5)
        s = 160
        strands = (0.15 * rng.standard_normal((s, s, 1))).astype(np.float32)
        base = np.clip(np.array([0.45, 0.25, 0.2], np.float32) + 0 * strands, 0, 1)
        img = np.clip(np.array([0.2, 0.18, 0.2], np.float32) + strands, 0, 1)
        hair = np.zeros((s, s), np.float32)
        hair[20:140, 20:140] = 1
        out, info = self.T.F7.hair_colour(img, base, hair, 8.0)
        lo = lambda a: cv2.GaussianBlur(a, (0, 0), 8)
        c = (slice(60, 100), slice(60, 100))
        self.assertLess(float(np.abs(lo(out)[c] - lo(base)[c]).mean()), 0.03)   # the colour is the base's
        hp = lambda a: a - lo(a)
        self.assertGreater(np.corrcoef(hp(out)[c].ravel(), hp(img)[c].ravel())[0, 1], 0.9)   # the strands stay
        self.assertTrue(np.allclose(out[:10, :10], img[:10, :10]))   # nothing outside the hair

    def test_skin_profile_reads_flat_skin_and_drops_creased_or_noisy_refs(self):
        import numpy as np
        import skin_profile as SP
        rng = np.random.default_rng(3)
        s = 300
        skin = np.zeros((s, s), bool)
        skin[60:240, 60:240] = True
        flat = np.full((s, s, 3), 0.7, np.float32) + 0.003 * rng.standard_normal((s, s, 1)).astype(np.float32)
        box = [120, 0, 180, 40]
        a = SP.measure(flat, skin, box)
        self.assertNotIn("skipped", a)
        self.assertLess(a["0.8-2.5"], 5)
        creased = flat.copy()
        for x in range(60, 240, 12):                      # knuckles and finger edges every 12 px
            creased[60:240, x:x + 2] -= 0.25
        b = SP.measure(creased, skin, box)
        self.assertIn("creases", b["skipped"])
        noisy = flat + 0.03 * rng.standard_normal((s, s, 1)).astype(np.float32)
        c = SP.measure(noisy, skin, box)
        self.assertIn("camera noise", c["skipped"])

    def test_hair_strands_tints_thin_strands_and_leaves_broad_sheen(self):
        import cv2
        import numpy as np
        s = 300
        brown = np.array([0.30, 0.18, 0.12], np.float32)
        base = np.tile(brown, (s, s, 1))
        img = base.copy()
        img[40:260, 80] = [0.75, 0.75, 0.78]                  # a thin grey-white flyaway, 1 px wide
        img[40:260, 170:210] += 0.12                          # a broad sheen band, 40 px wide
        hair = np.zeros((s, s), np.float32)
        hair[20:280, 20:280] = 1
        out, info = self.T.F7.hair_strands(img, base, hair, 4.0)   # an upscaled frame
        lab = lambda a: cv2.cvtColor(np.clip(a, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
        lo, li, lb = lab(out), lab(img), lab(base)
        chroma = lambda L, y, x: float(np.hypot(L[y, x, 1], L[y, x, 2]))
        self.assertGreater(chroma(lo, 150, 80), chroma(li, 150, 80) + 5)       # the strand takes her hair colour
        self.assertLess(lo[150, 80, 0], li[150, 80, 0] - 10)                    # and loses most of its lift
        self.assertLess(float(np.abs(out[60:240, 180:200] - img[60:240, 180:200]).max()), 0.01)   # the sheen stays
        self.assertTrue(np.allclose(out[:10, :10], img[:10, :10]))             # nothing outside the hair
        self.assertGreater(info["strand_px_share"], 0)

    def test_covered_cut_keeps_the_base_only_where_the_body_is_under_water(self):
        import tempfile
        import types
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            (work / "body").mkdir()
            cov = np.zeros((100, 80), np.uint8)
            cov[60:, :] = 1                                  # the pool from row 60 down
            np.savez_compressed(work / "body" / "parse.npz", covered=cov, person=np.ones((100, 80), np.uint8))
            bm = np.zeros((400, 320), np.float32)
            bm[40:360, 100:220] = 1                          # the body, standing in it
            cut, info = self.T.covered_cut(types.SimpleNamespace(work=work, name="t", start=None), bm, 4.0)
        self.assertGreater(float(cut[330, 160]), 0.99)       # legs under the water: the base
        self.assertEqual(float(cut[100, 160]), 0.0)          # dry body above it: untouched
        self.assertEqual(float(cut[330, 20]), 0.0)           # water with no body: nothing to cut
        self.assertGreater(info["body_cut_share"], 0.3)

    def test_blend_crop(self):
        import numpy as np
        rng = np.random.default_rng(2)
        s = 128
        g = {"xys": [0, 0, s], "iod": 30.0, "roll": 0.0, "center": [64.0, 64.0]}
        v7 = rng.random((s, s, 3)).astype(np.float32)
        r2 = rng.random((s, s, 3)).astype(np.float32)
        basec = rng.random((s, s, 3)).astype(np.float32)
        bl = dict(self.rc7["blend"])
        zero = np.zeros((s, s), np.float32)
        self.assertTrue(np.allclose(self.T.blend_crop(v7, r2, basec, zero, g, bl)[0], v7))
        self.assertTrue(np.allclose(self.T.blend_crop(v7, v7, basec, np.ones((s, s), np.float32), g, bl)[0], v7))
        flat, share = self.T.blend_crop(v7, r2, basec, np.ones((s, s), np.float32), g, {**bl, "local": False})
        self.assertTrue(np.allclose(flat, v7 + bl["use"] * (r2 - v7), atol=1e-6))
        m = self.T.F7.ellipse_mask(g, self.rc7)
        _, share = self.T.blend_crop(v7, r2, basec, m, g, {**bl, "local": True})
        self.assertGreaterEqual(float((share - bl["use"] * m).min()), -1e-5)   # never under blend.use inside the mask
        self.assertLessEqual(float(share.max()), 1.0 + 1e-6)

    def test_text_comes_from_the_base_after_the_bokeh(self):
        import numpy as np
        rng = np.random.default_rng(3)
        H, W, k = 120, 160, 2.0
        out = rng.random((H, W, 3)).astype(np.float32)
        base = rng.random((H, W, 3)).astype(np.float32)
        bokeh = np.zeros((H, W), np.float32)
        bokeh[:, :80] = 1
        text = np.zeros((H, W), np.float32)
        text[40:80, 30:60] = 1   # inside the bokeh
        got, info = self.T.bokeh_then_text(out, base, {"bokeh": bokeh, "text": text}, k)
        self.assertTrue(info["bokeh_kept"] and info["text_kept"])
        self.assertLess(float(np.abs(got[50:70, 40:50] - base[50:70, 40:50]).max()), 1e-4)   # the base, not its blur
        self.assertGreater(float(np.abs(got[:20, :20] - out[:20, :20]).mean()), 0.05)   # the bokeh changed
        self.assertTrue(np.array_equal(got[:, 140:], out[:, 140:]))                 # neither touches the rest
        outside = rng.random((H, W, 3)).astype(np.float32)
        acc = np.zeros((H, W), np.float32)
        acc[10:30, 100:130] = 1   # a microphone outside the bokeh
        got, info = self.T.bokeh_then_text(out, base, {"bokeh": bokeh, "text": text}, k, outside, acc)
        self.assertLess(float(np.abs(got[50:70, 40:50] - outside[50:70, 40:50]).max()), 1e-4)   # text: the outside frame
        self.assertLess(float(np.abs(got[15:25, 105:125] - outside[15:25, 105:125]).max()), 1e-3)   # accessories too
        self.assertGreater(float(np.abs(got[:20, :20] - out[:20, :20]).mean()), 0.05)   # the bokeh still the base's
        self.assertTrue(np.array_equal(got[:, 140:], out[:, 140:]))


class Batch(unittest.TestCase):
    def test_list(self):
        rows = {"a.jpg": {"verdict": "upscale", "short": "a", "folder": "2026-11"},
                "b.jpg": {"verdict": "already great", "short": "b", "folder": "2026-11"},
                "c.jpg": {"verdict": "ask Charles", "short": "c", "folder": "2026-11"},
                "d.jpg": {"verdict": "upscale (from video)", "short": "d", "folder": "2026-12"},
                "e.jpg": {"verdict": "clean up at full size", "short": "e", "folder": "2026-12"}}
        got = {i["short"]: i["action"] for i in RV.batch_todo(rows, {})}
        self.assertEqual(got, {"a": "run", "b": "deliver", "e": "run"})

    def test_done_key_changes_with_a_new_call_or_copy(self):
        k = RV.done_key("upscale", "abc")
        self.assertNotEqual(k, RV.done_key("clean up at full size", "abc"))
        self.assertNotEqual(k, RV.done_key("upscale", "abd"))

    def test_verdict_line(self):
        p = RV.face_plan(RV.identify(sims(), 500, CFG), 500, "D", [], 0.0, CFG)
        line = RV.verdict_line({"request": "x.jpg", "short": "x", "route": "upscale", "scale": 4,
                                "faces": [{"ident": {"status": "member"}, "plan": p,
                                           "outcome": {"used": "flux", "strength": 0.8, "gates_passed": True}}],
                                "body": {"run": False}})
        self.assertEqual(line["members"], ["Epsilon"])
        self.assertEqual(line["faces"], ["Epsilon lora 0.8 -> flux"])
        self.assertEqual((line["gates_passed"], line["gates_failed"]), (1, 0))


if __name__ == "__main__":
    unittest.main()

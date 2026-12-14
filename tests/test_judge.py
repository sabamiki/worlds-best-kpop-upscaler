"""Tests for pipeline/judge.py with the network call stubbed: the letter shuffle and its key, the two-order rule, patch
picking on synthetic images, the cost cap, and that only the question and the pictures go into a request.
No GPU, no router, no model files.

    .venv/Scripts/python.exe -I tests/test_judge.py
"""

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from pipeline import judge  # noqa: E402


def solid(v, s=64):
    return np.full((s, s, 3), v, np.uint8)


def decode_bodies(body):
    """The JPEG pictures of a request body as RGB arrays, in order."""
    out = []
    for blk in body["messages"][0]["content"]:
        if blk["type"] == "image":
            out.append(np.asarray(Image.open(io.BytesIO(base64.b64decode(blk["source"]["data"]))).convert("RGB")))
    return out


def brighter_judge(cost=0.01, text_wrap=None):
    """A blind stub judge: for each picture it names the letter whose top-row panel is brightest. It sees only the
    request body, like the real model."""
    calls = []

    def stub(body):
        calls.append(body)
        pics = decode_bodies(body)
        answers = []
        for n, im in enumerate(pics, 1):
            h = im.shape[0] // 2
            n_panels = 2 if im.shape[1] < 175 else 3
            w = (im.shape[1] - 10 * (n_panels - 1)) // n_panels
            means = [im[80:h - 10, i * (w + 10) + 5:i * (w + 10) + w - 5].mean() for i in range(n_panels)]
            answers.append({"n": n, "best": "ABC"[int(np.argmax(means))], "why": "brighter"})
        text = json.dumps({"pictures": answers})
        return {"content": [{"type": "text", "text": text}], "usage": {"cost": cost, "input_tokens": 1, "output_tokens": 1}}
    stub.calls = calls
    return stub


class LetterKeys(unittest.TestCase):
    def test_every_version_changes_letter_between_orders(self):
        for versions in (["a", "b"], ["a", "b", "c"]):
            for seed in range(20):
                k1, k2 = judge.letter_keys(versions, seed)
                self.assertEqual(sorted(k1.values()), sorted(versions))
                self.assertEqual(sorted(k2.values()), sorted(versions))
                inv1 = {v: L for L, v in k1.items()}
                inv2 = {v: L for L, v in k2.items()}
                for v in versions:
                    self.assertNotEqual(inv1[v], inv2[v], (versions, seed))

    def test_same_seed_same_key_and_seeds_vary(self):
        self.assertEqual(judge.letter_keys(["a", "b", "c"], "x:1"), judge.letter_keys(["a", "b", "c"], "x:1"))
        firsts = {tuple(judge.letter_keys(["a", "b", "c"], f"x:{i}")[0].values()) for i in range(40)}
        self.assertGreater(len(firsts), 3)


class Verdicts(unittest.TestCase):
    def a(self, best, worst=None):
        return {"best": best, "worst": worst, "why": ""}

    def test_agreement_counts(self):
        k1, k2 = {"A": "x", "B": "y"}, {"A": "y", "B": "x"}
        v = judge.verdict(k1, self.a("A"), k2, self.a("B"))
        self.assertEqual(v["best"], "x")
        self.assertFalse(v["no_call"])

    def test_position_bias_is_no_call(self):
        k1, k2 = {"A": "x", "B": "y"}, {"A": "y", "B": "x"}
        v = judge.verdict(k1, self.a("A"), k2, self.a("A"))     # always says A
        self.assertIsNone(v["best"])
        self.assertTrue(v["no_call"])

    def test_same_and_missing_answers_are_no_call(self):
        k1, k2 = {"A": "x", "B": "y"}, {"A": "y", "B": "x"}
        self.assertTrue(judge.verdict(k1, self.a("same"), k2, self.a("same"))["no_call"])
        self.assertTrue(judge.verdict(k1, self.a(None), k2, self.a("B"))["no_call"])
        self.assertTrue(judge.verdict(k1, self.a("A"), k2, self.a("same"))["no_call"])

    def test_worst_needs_agreement_too(self):
        k1 = {"A": "x", "B": "y", "C": "z"}
        k2 = {"A": "y", "B": "z", "C": "x"}
        v = judge.verdict(k1, self.a("A", "C"), k2, self.a("C", "B"))
        self.assertEqual((v["best"], v["worst"]), ("x", "z"))
        v = judge.verdict(k1, self.a("A", "C"), k2, self.a("C", "A"))
        self.assertEqual((v["best"], v["worst"]), ("x", None))

    def test_parse_answer(self):
        t = 'noise {"pictures": [{"n": 1, "best": "b", "why": "x"}, {"n": 2, "best": "same"}, {"n": 3, "best": "Q"}]} tail'
        got = judge.parse_answer(t, 4, 2)
        self.assertEqual(got[1]["best"], "B")
        self.assertEqual(got[2]["best"], "same")
        self.assertIsNone(got[3]["best"])      # not a letter on offer
        self.assertIsNone(got[4]["best"])      # missing
        self.assertIsNone(judge.parse_answer("no json", 1, 2)[1]["best"])
        self.assertIsNone(judge.parse_answer('{"pictures": [{"n": 1, "best": "C"}]}', 1, 2)[1]["best"])


class Request(unittest.TestCase):
    def test_only_question_and_pictures(self):
        pics = [b"\xff\xd8abc", b"\xff\xd8def"]
        text = judge.question("neutral", 2)
        body = judge.build_body(text, pics)
        self.assertEqual(set(body), {"model", "max_tokens", "messages"})
        self.assertEqual(len(body["messages"]), 1)
        content = body["messages"][0]["content"]
        texts = [b["text"] for b in content if b["type"] == "text"]
        self.assertEqual(texts, [text, "Picture 1:", "Picture 2:"])
        self.assertEqual([b["type"] for b in content if b["type"] != "text"], ["image", "image"])
        flat = json.dumps(body)
        for forbidden in ("tensor", "Charles", "C:\\\\", "B:\\\\", "data\\\\", "GROUP", "Alpha", "Epsilon", "Beta", "Gamma",
                          "Delta", "pipeline"):
            self.assertNotIn(forbidden, flat, forbidden)

    def test_a_full_run_sends_nothing_but_those(self):
        with tempfile.TemporaryDirectory() as d:
            stub = brighter_judge()
            crops = [{"v1": solid(200), "v2": solid(90)}, {"v1": solid(100), "v2": solid(180)}]
            meta = [{"kind": "skin", "box": [0, 0, 64]}, {"kind": "hair", "box": [64, 0, 64]}]
            judge.compare_patches("private-name-xyz", crops, meta, "neutral", judge.Spend(Path(d) / "s.json"), stub,
                                  out_dir=Path(d) / "pics", paths={"v1": "C:\\secret\\a.png", "v2": "C:\\secret\\b.png"})
            for body in stub.calls:
                flat = json.dumps(body)
                self.assertNotIn("private-name-xyz", flat)
                self.assertNotIn("secret", flat)
                for blk in body["messages"][0]["content"]:
                    if blk["type"] == "text":
                        self.assertTrue(blk["text"].startswith("Picture ") or blk["text"] == judge.question("neutral", 2))

    def test_the_two_variants_differ_only_by_the_rubric(self):
        n, r = judge.question("neutral", 3), judge.question("rubric", 3)
        for word in ("plastic", "leathery", "pebbly", "airbrushed"):
            self.assertNotIn(word, n.lower())
            self.assertIn(word, r.lower())
        self.assertIn("ENJOY", n)
        self.assertIn("ENJOY", r)
        with self.assertRaises(ValueError):
            judge.question("nope", 2)


class NoTally(unittest.TestCase):
    """The judge rewards crispness and Charles doesn't, so skin, face and unclassified patches are shown, never tallied."""

    def test_only_hair_clothing_hardware_background_are_tallied(self):
        self.assertEqual(set(judge.TALLY_KINDS), {"hair", "clothing", "hardware", "background"})
        with tempfile.TemporaryDirectory() as d:
            kinds = ("skin", "face", "difference", "hair", "background")
            rec = judge.compare_patches("t", [{"good": solid(230), "bad": solid(60)} for _ in kinds],
                                        [{"kind": k, "box": [0, 0, 64]} for k in kinds], "neutral",
                                        judge.Spend(Path(d) / "s.json"), brighter_judge(), out_dir=Path(d) / "p", seed="s")
            t = rec["tally"]
            self.assertEqual(t["patches"], 2)
            self.assertEqual(t["not_tallied"], 3)
            self.assertEqual(t["wins"], {"good": 2, "bad": 0})
            self.assertEqual(set(t["by_kind"]), {"hair", "background"})
            text = judge.report([rec])
            self.assertEqual(text.count("]): shown, no tally"), 3)
            self.assertIn("2 (+3 shown, no tally)", text)

    def test_a_skin_only_comparison_has_no_leader(self):
        with tempfile.TemporaryDirectory() as d:
            rec = judge.compare_patches("t", [{"good": solid(230), "bad": solid(60)}] * 2,
                                        [{"kind": "skin", "box": [0, 0, 64]}] * 2, "neutral",
                                        judge.Spend(Path(d) / "s.json"), brighter_judge(), out_dir=Path(d) / "p")
            self.assertIsNone(rec["tally"]["leader"])
            self.assertEqual(rec["tally"]["patches"], 0)
            self.assertEqual(len(rec["patches"]), 2)                       # the answers are still in the record


class Reference(unittest.TestCase):
    def test_question_names_the_original_and_no_fault(self):
        for n in (2, 3):
            q = judge.question("reference", n)
            self.assertIn("original", q)
            self.assertIn("restoration", q)
            for word in ("plastic", "leathery", "pebbly", "airbrushed", "fringe", "halo", "rim", "scratch"):
                self.assertNotIn(word, q.lower().replace("primary", ""), word)

    def test_sheet_has_an_original_panel_first(self):
        plain = judge.sheet_jpeg({"a": solid(200), "b": solid(50)}, {"A": "a", "B": "b"})
        withref = judge.sheet_jpeg({"a": solid(200), "b": solid(50)}, {"A": "a", "B": "b"}, reference=solid(120))
        w0 = np.asarray(Image.open(io.BytesIO(plain))).shape[1]
        w1 = np.asarray(Image.open(io.BytesIO(withref))).shape[1]
        self.assertEqual(w1, w0 + 64 + 10)
        im = np.asarray(Image.open(io.BytesIO(withref)).convert("RGB"))
        self.assertAlmostEqual(float(im[80:120, 10:50].mean()), 120, delta=6)       # the original is the left panel

    def test_the_reference_question_needs_refs_and_only_it(self):
        with tempfile.TemporaryDirectory() as d:
            sp = judge.Spend(Path(d) / "s.json")
            crops, meta = [{"a": solid(200), "b": solid(50)}], [{"kind": "x", "box": [0, 0, 64]}]
            with self.assertRaises(ValueError):
                judge.compare_patches("t", crops, meta, "reference", sp, brighter_judge())
            with self.assertRaises(ValueError):
                judge.compare_patches("t", crops, meta, "neutral", sp, brighter_judge(), refs=[solid(9)])

    def test_compare_images_cuts_the_original_at_the_same_place(self):
        seen = []

        def stub(body):
            seen.append(decode_bodies(body))
            n = len(seen[-1])
            t = json.dumps({"pictures": [{"n": i, "best": "A"} for i in range(1, n + 1)]})
            return {"content": [{"type": "text", "text": t}], "usage": {"cost": 0.01}}
        rng = np.random.default_rng(3)
        base = rng.integers(90, 130, (360, 480, 3), dtype=np.uint8)
        changed = base.copy()
        changed[100:260, 100:300] = np.clip(changed[100:260, 100:300].astype(int) + 70, 0, 255)
        original = base[::2, ::2].copy()                         # a smaller input, to be enlarged
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "j"
            rec = judge.compare_images("r", {"a": base, "b": changed}, "reference", n=1, size=64, spend=judge.Spend(work / "s.json"),
                                       post_fn=stub, work=work, f=2, original=original)
            self.assertEqual(rec["variant"], "reference")
            self.assertEqual(len(rec["patches"]), 1)
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0][0].shape[1], 3 * 64 + 20)                 # original plus two versions
            with self.assertRaises(ValueError):
                judge.compare_images("r", {"a": base, "b": changed}, "reference", size=64, spend=judge.Spend(work / "s.json"),
                                     post_fn=stub, work=work, f=2)


class Comparison(unittest.TestCase):
    def test_blind_judge_that_sees_better_wins_both_orders(self):
        with tempfile.TemporaryDirectory() as d:
            crops = [{"good": solid(230), "bad": solid(60)} for _ in range(3)]
            meta = [{"kind": k, "box": [0, 0, 64]} for k in ("hair", "clothing", "background")]
            rec = judge.compare_patches("t", crops, meta, "neutral", judge.Spend(Path(d) / "s.json"), brighter_judge(),
                                        out_dir=Path(d) / "pics", seed="s")
            self.assertEqual(rec["tally"]["wins"], {"good": 3, "bad": 0})
            self.assertEqual(rec["tally"]["leader"], "good")
            self.assertEqual(rec["tally"]["no_call"], 0)
            self.assertEqual(len(list((Path(d) / "pics").glob("*.jpg"))), 6)      # 3 patches x 2 orders
            for p in rec["patches"]:
                k1, k2 = p["orders"][0]["key"], p["orders"][1]["key"]
                self.assertNotEqual(k1, k2)
            self.assertAlmostEqual(rec["cost"], 0.02, places=4)                      # 3 pictures -> 1 request per order

    def test_a_judge_that_always_says_A_makes_no_calls(self):
        def always_a(body):
            n = sum(b["type"] == "image" for b in body["messages"][0]["content"])
            t = json.dumps({"pictures": [{"n": i, "best": "A"} for i in range(1, n + 1)]})
            return {"content": [{"type": "text", "text": t}], "usage": {"cost": 0.01}}
        with tempfile.TemporaryDirectory() as d:
            rec = judge.compare_patches("t", [{"x": solid(200), "y": solid(50)}] * 4, [{"kind": "hair", "box": [0, 0, 64]}] * 4,
                                        "neutral", judge.Spend(Path(d) / "s.json"), always_a, out_dir=Path(d) / "p")
            self.assertEqual(rec["tally"]["no_call"], 4)
            self.assertIsNone(rec["tally"]["leader"])

    def test_three_versions_and_batching(self):
        with tempfile.TemporaryDirectory() as d:
            stub = brighter_judge()
            crops = [{"a": solid(250), "b": solid(150), "c": solid(50)} for _ in range(5)]
            rec = judge.compare_patches("t", crops, [{"kind": "hair", "box": [0, 0, 64]}] * 5, "rubric",
                                        judge.Spend(Path(d) / "s.json"), stub, per_request=2, out_dir=Path(d) / "p")
            self.assertEqual(rec["tally"]["wins"]["a"], 5)
            self.assertEqual(len(stub.calls), 6)                  # 3 requests of 2,2,1 pictures, per order
            self.assertEqual(sum(b["type"] == "image" for b in stub.calls[0]["messages"][0]["content"]), 2)


class Money(unittest.TestCase):
    def test_cap_stops_before_the_request_that_could_cross_it(self):
        with tempfile.TemporaryDirectory() as d:
            sp = judge.Spend(Path(d) / "s.json", cap=0.05, reserve=0.02)
            stub = brighter_judge(cost=0.02)
            with self.assertRaises(judge.BudgetExceeded):
                judge.ask_pictures([judge.sheet_jpeg({"a": solid(200), "b": solid(50)}, {"A": "a", "B": "b"})] * 6, 2, "neutral", sp, stub, per_request=1)
            self.assertLessEqual(sp.total, 0.05)
            self.assertEqual(len(stub.calls), 2)                   # 0.02, 0.04, then 0.04 + 0.02 > 0.05

    def test_spend_persists_across_runs(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            judge.Spend(p).add(0.12)
            again = judge.Spend(p)
            self.assertAlmostEqual(again.total, 0.12)
            again.add(None)                                         # unknown cost counts as the reserve
            self.assertAlmostEqual(judge.Spend(p).total, 0.12 + judge.RESERVE)
            self.assertEqual(judge.Spend(p).requests, 2)


def textured(h, w, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(100, 140, (h, w, 3), dtype=np.uint8)


class Picking(unittest.TestCase):
    def setUp(self):
        self.H, self.W = 400, 600
        self.base = textured(self.H, self.W, 1)

    def noisy(self, box, amp=60, seed=2):
        a = self.base.copy()
        x, y, w, h = box
        rng = np.random.default_rng(seed)
        a[y:y + h, x:x + w] = np.clip(a[y:y + h, x:x + w].astype(int) + rng.integers(-amp, amp + 1, (h, w, 3)), 0, 255).astype(np.uint8)
        return a

    def test_by_difference_alone(self):
        ims = {"a": self.base, "b": self.noisy((330, 90, 128, 128))}
        got = judge.pick_patches(ims, None, n=1, size=128, f=2)
        x, y, s = got[0]["box"]
        self.assertEqual(s, 128)
        self.assertLess(abs(x - 330), 24)
        self.assertLess(abs(y - 90), 24)
        self.assertEqual(got[0]["kind"], "difference")

    def test_no_two_patches_overlap_much_and_all_inside(self):
        ims = {"a": self.base, "b": self.noisy((0, 0, 600, 400), 30)}
        got = judge.pick_patches(ims, None, n=6, size=96, f=2)
        self.assertEqual(len(got), 6)
        for g in got:
            x, y, s = g["box"]
            self.assertTrue(0 <= x and 0 <= y and x + s <= self.W and y + s <= self.H)
        for i, p in enumerate(got):
            for q in got[i + 1:]:
                ox = max(0, min(p["box"][0], q["box"][0]) + 96 - max(p["box"][0], q["box"][0]))
                oy = max(0, min(p["box"][1], q["box"][1]) + 96 - max(p["box"][1], q["box"][1]))
                self.assertLessEqual(ox * oy / (96 * 96), 0.25 + 1e-9)

    def test_picks_are_the_same_every_time(self):
        ims = {"a": self.base, "b": self.noisy((100, 100, 200, 200))}
        self.assertEqual(judge.pick_patches(ims, None, n=4, size=96, f=2), judge.pick_patches(ims, None, n=4, size=96, f=2))

    def test_with_a_parse_each_kind_gets_a_patch_even_when_another_area_differs_more(self):
        ims = {"a": self.base, "b": self.noisy((0, 0, 600, 400), 10)}
        # a big difference in the background (right) and smaller ones elsewhere
        ims["b"][:, 400:] = self.noisy((400, 0, 200, 400), 90)[:, 400:]
        shape = (self.H // 2, self.W // 2)
        parse = {k: np.zeros(shape, np.float32) for k in judge.KINDS}
        parse["background"][:, 200:] = 1
        parse["skin"][:, :100] = 1
        parse["hair"][:100, 100:200] = 1
        parse["clothing"][100:, 100:200] = 1
        parse["face"][50:150, 40:90] = 1
        got = judge.pick_patches(ims, parse, n=5, size=96, f=2)
        self.assertEqual({g["kind"] for g in got}, set(judge.KINDS))
        by = {g["kind"]: g for g in got}
        self.assertGreaterEqual(by["background"]["box"][0], 380)
        self.assertLess(by["skin"]["box"][0], 200)
        self.assertGreaterEqual(by["clothing"]["box"][1], 150)

    def test_a_kind_with_no_pixels_is_skipped_and_the_rest_go_by_difference(self):
        ims = {"a": self.base, "b": self.noisy((200, 100, 200, 200))}
        shape = (self.H // 2, self.W // 2)
        parse = {k: np.zeros(shape, np.float32) for k in judge.KINDS}
        parse["skin"][:, :] = 1
        got = judge.pick_patches(ims, parse, n=3, size=96, f=2)
        self.assertEqual([g["kind"] for g in got], ["skin", "difference", "difference"])

    def test_untouched_areas_are_not_asked_about(self):
        ims = {"a": self.base, "b": self.noisy((300, 100, 100, 100))}
        got = judge.pick_patches(ims, None, n=6, size=96, f=2)
        self.assertGreaterEqual(len(got), 1)
        for g in got:                            # every patch overlaps the changed square
            self.assertTrue(g["box"][0] + 96 > 300 and g["box"][0] < 400 and g["box"][1] + 96 > 100 and g["box"][1] < 200)
        self.assertEqual(judge.pick_patches({"a": self.base, "b": self.base.copy()}, None, n=3, size=96, f=2), [])

    def test_versions_of_another_size_are_brought_to_the_first(self):
        small = self.base[::2, ::2].copy()
        out, resized = judge.align_sizes({"a": self.base, "b": small})
        self.assertEqual(resized, ["b"])
        self.assertEqual(out["b"].shape, self.base.shape)

    def test_a_slow_colour_shift_is_not_a_difference(self):
        shifted = np.clip(self.base.astype(int) + 25, 0, 255).astype(np.uint8)
        d = judge.difference_map({"a": self.base, "b": shifted}, f=2)
        self.assertLess(float(d[10:-10, 10:-10].mean()), 1.0)


class EvalSet(unittest.TestCase):
    def cands(self):
        out = []
        for m in judge.MEMBERS:
            for i, (ratio, dmg) in enumerate([(0.30, "D"), (0.15, "D"), (0.08, "C"), (0.29, "D"), (0.10, "C")]):
                out.append({"short": f"{m}{i}", "member": m, "damage": dmg, "face_ratio": ratio, "holdout": i != 4})
        return out

    def test_framing_classes(self):
        self.assertEqual([judge.framing(r) for r in (0.30, 0.22, 0.17, 0.13, 0.12, 0.06)],
                         ["close-up", "close-up", "upper body", "upper body", "full body", "full body"])

    def test_three_per_member_spread_over_framing_and_damage(self):
        picks = judge.select_evalset(self.cands())
        self.assertEqual(len(picks), 15)
        for m in judge.MEMBERS:
            mine = [p for p in picks if p["member"] == m]
            self.assertEqual(len(mine), 3)
            self.assertEqual({p["framing"] for p in mine}, {"close-up", "upper body", "full body"})
            self.assertEqual({p["damage"] for p in mine}, {"C", "D"})
            self.assertTrue(all(p["why"] for p in mine))

    def test_same_input_same_picks_and_short_members_give_what_they_have(self):
        c = self.cands()
        self.assertEqual([p["short"] for p in judge.select_evalset(c)], [p["short"] for p in judge.select_evalset(list(reversed(c)))])
        few = [x for x in c if not (x["member"] == "Beta" and x["short"] != "Beta0")]
        picks = judge.select_evalset(few)
        self.assertEqual(sum(p["member"] == "Beta" for p in picks), 1)
        self.assertEqual(len(picks), 13)

    def test_holdout_photos_win_ties(self):
        c = [{"short": "x", "member": "Epsilon", "damage": "D", "face_ratio": 0.3, "holdout": False},
             {"short": "y", "member": "Epsilon", "damage": "D", "face_ratio": 0.3, "holdout": True}]
        self.assertEqual(judge.select_evalset(c, per_member=1)[0]["short"], "y")


    def test_the_same_picture_twice_is_picked_once(self):
        c = [{"short": "x", "member": "Epsilon", "damage": "D", "face_ratio": 0.3, "holdout": True, "phash": "ff00ff00ff00ff00"},
             {"short": "y", "member": "Epsilon", "damage": "C", "face_ratio": 0.3, "holdout": True, "phash": "ff00ff00ff00ff01"},
             {"short": "z", "member": "Epsilon", "damage": "C", "face_ratio": 0.1, "holdout": True, "phash": "00ff00ff00ff00ff"}]
        self.assertTrue(judge.near("ff00ff00ff00ff00", "ff00ff00ff00ff01"))
        self.assertFalse(judge.near("ff00ff00ff00ff00", "00ff00ff00ff00ff"))
        self.assertFalse(judge.near(None, "ff00ff00ff00ff00"))
        got = [p["short"] for p in judge.select_evalset(c)]
        self.assertEqual(len(got), 2)
        self.assertIn("z", got)


class Whole(unittest.TestCase):
    """compare_images, report and load_records with the network stubbed, in a temp work folder."""

    def images(self, d):
        rng = np.random.default_rng(5)
        base = rng.integers(90, 130, (360, 480, 3), dtype=np.uint8)
        better = base.copy()
        better[100:260, 100:300] = np.clip(better[100:260, 100:300].astype(int) + rng.integers(-40, 41, (160, 200, 3)) + 60, 0, 255)
        return {"plain": base, "rich": better}

    def test_compare_images_report_and_records(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "judge"
            pz = Path(d) / "parse.npz"                       # nobody in the picture: every pixel is background
            np.savez(pz, person=np.zeros((180, 240), np.uint8))
            rec = judge.compare_images("zz-test", self.images(d), "neutral", n=3, size=64, spend=judge.Spend(work / "s.json"),
                                       post_fn=brighter_judge(), work=work, f=2, parse_path=pz)
            self.assertGreaterEqual(len(rec["patches"]), 1)
            self.assertEqual(rec["tally"]["leader"], "rich")
            self.assertTrue(rec["parse"])
            files = list((work / "records").glob("zz-test__neutral__*.json"))
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text())["tally"]["wins"], rec["tally"]["wins"])
            loaded = judge.load_records(work, "zz-test")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(judge.load_records(work, "other"), [])
            text = judge.report(loaded)
            self.assertIn("zz-test", text)
            self.assertIn("rich", text)
            self.assertIn("No comparisons yet", judge.report([]))
            self.assertTrue(list((work / "pictures").glob("*/p1_o1.jpg")))

    def test_identical_versions_ask_nothing_and_cost_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "judge"
            stub = brighter_judge()
            a = self.images(d)["plain"]
            rec = judge.compare_images("same", {"a": a, "b": a.copy()}, "neutral", size=64, spend=judge.Spend(work / "s.json"),
                                       post_fn=stub, work=work, f=2)
            self.assertEqual(rec["patches"], [])
            self.assertEqual(stub.calls, [])
            self.assertEqual(rec["cost"], 0.0)
            self.assertIn("same", judge.report([rec]))


class Sheets(unittest.TestCase):
    def test_sheet_shows_every_version_at_100_and_200(self):
        jpg = judge.sheet_jpeg({"a": solid(200, 64), "b": solid(50, 64)}, {"A": "a", "B": "b"})
        im = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
        self.assertEqual(im.shape[1], 64 * 2 + 10)
        self.assertGreater(im.shape[0], 2 * 64)
        jpg3 = judge.sheet_jpeg({"a": solid(200), "b": solid(50), "c": solid(120)}, {"A": "c", "B": "a", "C": "b"})
        self.assertEqual(np.asarray(Image.open(io.BytesIO(jpg3))).shape[1], 64 * 3 + 20)

    def test_the_key_decides_which_version_is_under_which_letter(self):
        jpg = judge.sheet_jpeg({"a": solid(220), "b": solid(40)}, {"A": "b", "B": "a"})
        im = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
        left, right = im[80:120, 10:50].mean(), im[80:120, 74 + 10:74 + 50].mean()
        self.assertLess(left, right)        # A holds the dark version b


if __name__ == "__main__":
    unittest.main()

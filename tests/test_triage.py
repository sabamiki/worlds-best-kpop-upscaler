"""Tests for the request triage (pipeline/triage.py, tools/triage.py) on a made-up Drive: the verdict lines and the
ask band, a blown-up copy counted at its real size, Charles's calls beating the line, reruns, the Christmas frames
and the hourly no-op. No network, no Drive, no GPU.

    .venv/Scripts/python.exe -I tests/test_triage.py
"""

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import triage as TT  # noqa: E402  (tools/triage.py)
from pipeline import triage as T  # noqa: E402

CFG = dict(T.DEFAULTS)


def scene(w, h, seed=1, blur=0.8) -> np.ndarray:
    """A made-up photo with detail at every size: shapes, thin lines and a little grain, softened a touch the way a
    lens does. Hard pixel edges ring when they're blown up, which no real photo does, and heavy grain would make
    pipeline/measure.py call it class B."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = rng.integers(40, 200, 3)
    for _ in range(160):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(8, 120)), c, -1)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 200)), y + int(rng.integers(10, 200))), c, -1)
    for _ in range(w * h // 640):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.line(img, (x, y), (x + int(rng.integers(-30, 30)), y + int(rng.integers(-30, 30))), c, 1)
    img = np.clip(img + rng.normal(0, 1.0, (h, w, 1)), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (0, 0), blur)


def jpeg(arr, q) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=q)
    return buf.getvalue()


def blow_up(arr, w, h) -> np.ndarray:
    import cv2
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_LANCZOS4)


def grey(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("L"))


def meas(real, q=90, dc="D", lossless=False, near=False):
    return {"real_long": real, "long": real, "stretch": 1.0, "stretch_near": near, "quality": q, "lossless": lossless,
            "damage_class": dc}


class Verdicts(unittest.TestCase):
    def test_great_needs_size_quality_and_a_clean_class(self):
        self.assertEqual(T.decide(meas(4032, 86), CFG, False)[0], T.GREAT)
        self.assertEqual(T.decide(meas(3000, 85), CFG, False)[0], T.GREAT)
        self.assertEqual(T.decide(meas(3000, None, lossless=True), CFG, False)[0], T.GREAT)
        self.assertEqual(T.decide(meas(4032, 95, "A"), CFG, False)[0], T.UPSCALE)
        v, why = T.decide(meas(4032, 95, "B"), CFG, True)
        self.assertEqual(v, T.BETTER)
        self.assertIn("damage class B", why)

    def test_soft_or_processed_is_never_great(self):
        # docs/processed-photos.md: class C (blown up, or a smeared face) and the processed flag
        self.assertEqual(T.decide(meas(4032, 95, "C"), CFG, False)[0], T.UPSCALE)
        self.assertEqual(T.decide(meas(2500, 90, "C"), CFG, False)[0], T.UPSCALE)    # not even an ask
        m = {**meas(4032, 95, "D"), "flags": ["processed"]}
        v, why = T.decide(m, CFG, False)
        self.assertEqual(v, T.UPSCALE)
        self.assertIn("flagged processed", why)
        self.assertEqual(T.decide({**meas(4032, 95, "D"), "flags": ["low-bpp"]}, CFG, False)[0], T.GREAT)

    def test_the_ask_band(self):
        self.assertEqual(T.decide(meas(2400, 90), CFG, False)[0], T.ASK)    # size just under
        self.assertEqual(T.decide(meas(2999, 90), CFG, False)[0], T.ASK)
        self.assertEqual(T.decide(meas(4096, 84), CFG, False)[0], T.ASK)    # quality just under
        self.assertEqual(T.decide(meas(4096, 80), CFG, False)[0], T.ASK)
        self.assertEqual(T.decide(meas(4096, None), CFG, False)[0], T.ASK)  # a WebP with no readable quality
        self.assertEqual(T.decide(meas(4096, 95, near=True), CFG, False)[0], T.ASK)
        self.assertEqual(T.decide(meas(2399, 95), CFG, False)[0], T.UPSCALE)
        self.assertEqual(T.decide(meas(4096, 79), CFG, False)[0], T.UPSCALE)
        self.assertEqual(T.decide(meas(2500, 70), CFG, True)[0], T.BETTER)

    def test_the_lines_come_from_the_config_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "triage.json"
            p.write_text(json.dumps({"_about": "notes", "great_long_side": 2000, "ask_long_side": 1500}))
            cfg = T.load_config(p)
        self.assertNotIn("_about", cfg)
        self.assertEqual(T.decide(meas(2048, 90), cfg, False)[0], T.GREAT)
        self.assertEqual(T.decide(meas(1600, 90), cfg, False)[0], T.ASK)
        self.assertEqual(cfg["great_quality"], 85)   # defaults fill what the file leaves out

    def test_calls_beat_the_line_and_agreement_counts(self):
        self.assertEqual(T.final_verdict(T.UPSCALE, "great", False), T.GREAT)
        self.assertEqual(T.final_verdict(T.GREAT, "upscale", True), T.BETTER)
        self.assertEqual(T.final_verdict(T.GREAT, "upscale", False), T.UPSCALE)
        self.assertEqual(T.final_verdict(T.ASK, "", False), T.ASK)
        self.assertEqual(T.final_verdict(T.VIDEO, "great", False), T.VIDEO)
        rows = [{"request": "a", "threshold_verdict": T.GREAT, "charles_call": "great"},
                {"request": "b", "threshold_verdict": T.GREAT, "charles_call": "upscale"},
                {"request": "c", "threshold_verdict": T.BETTER, "charles_call": "upscale"},
                {"request": "d", "threshold_verdict": T.ASK, "charles_call": "great"},
                {"request": "e", "threshold_verdict": T.UPSCALE, "charles_call": ""}]
        a = T.agreement(rows)
        self.assertEqual((a["calls"], a["agreed"], a["disagreed"], a["asked"]), (4, 2, 1, 1))

    def test_a_samsung_multi_picture_file_has_a_jpeg_quality(self):
        from pipeline import measure
        a, b = Image.fromarray(scene(320, 240, seed=1)), Image.fromarray(scene(320, 240, seed=2))
        buf = io.BytesIO()
        a.save(buf, "MPO", save_all=True, append_images=[b], quality=86)
        buf.seek(0)
        with Image.open(buf) as im:
            self.assertEqual(im.format, "MPO")
        buf.seek(0)
        self.assertEqual(measure.jpeg_quality(buf)[0], 86)

    def test_short_names(self):
        self.assertEqual(T.short_name("1577-1578-rn_image_picker_lib_temp_d7a87d3e-d3eb-45f5.jpg"), "d7a87d3e")
        self.assertEqual(T.short_name("1577-1578-Beta_Christmas_4K.jpg"), "Beta_Christmas_4K")
        self.assertEqual(T.short_name("epsilon-DgXklaTktjD-slide1.jpg"), "epsilon-DgXklaTktjD-slide1")

    def test_upscale_source(self):
        with tempfile.TemporaryDirectory() as d:
            best = Path(d) / "best.jpg"
            best.write_bytes(b"x")
            posted = Path(d) / "posted.jpg"
            self.assertIsNone(T.upscale_source({"verdict": T.GREAT}, posted))
            self.assertIsNone(T.upscale_source({"verdict": T.ASK}, posted))
            self.assertEqual(T.upscale_source({"verdict": T.BETTER, "best_copy_path": best}, posted), best)
            self.assertEqual(T.upscale_source({"verdict": T.UPSCALE, "best_copy_path": best}, posted), posted)
            self.assertIsNone(T.upscale_source({"verdict": T.VIDEO}, posted))   # the Christmas runner's job
            self.assertEqual(T.upscale_source(None, posted), posted)


class RealSize(unittest.TestCase):
    def test_a_blown_up_copy_counts_at_its_real_size(self):
        small = scene(1200, 1600, seed=3)
        for q in (85, 95):
            g = grey(jpeg(blow_up(small, 3000, 4000), q))
            real, stretch, _ = T.real_size(4000, T.stretch_readings(g, CFG["stretch_steps"]), CFG)
            self.assertGreaterEqual(stretch, 2, f"q{q}")
            self.assertLess(real, 2400, f"q{q}")      # under the ask band, so never great

    def test_a_real_big_photo_counts_in_full(self):
        g = grey(jpeg(scene(3000, 4000, seed=4), 90))
        readings = T.stretch_readings(g, CFG["stretch_steps"])
        real, stretch, near = T.real_size(4000, readings, CFG)
        self.assertEqual((real, stretch, near), (4000, 1.0, False), readings)

    def test_a_first_reading_close_to_the_cutoff_asks(self):
        cut = CFG["stretch_cutoff"]
        self.assertEqual(T.real_size(4000, [cut + 0.01, 2.0], CFG), (4000, 1.0, True))
        self.assertEqual(T.real_size(4000, [cut + 0.2, 2.0], CFG), (4000, 1.0, False))
        self.assertEqual(T.real_size(4000, [1.1, 1.2, cut + 0.3], CFG), (1600, 2.5, False))   # steps 2 and 2.5 read low


# -- whole runs on a made-up Drive -----------------------------------------------------------------------

TEST_CFG = {"great_long_side": 1500, "ask_long_side": 1200, "great_quality": 85, "ask_quality": 80}


class TempDrive:
    """A Drive with four requests: a big clean one, a small one with a big web original, a small one with nothing
    better, and a Christmas frame. The web report already has verdicts for the three that get searched."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.drive = base / "drive"
        self.data = base / "data"
        self.labels = base / "refs" / "triage_labels.json"
        self.config = base / "triage.json"
        self.key_file = base / "vision-key"     # only ever checked for; the search itself is faked
        self.config.write_text(json.dumps(TEST_CFG))
        self.req = self.drive.joinpath(*T.REQUESTS) / "2026-12"
        self.req.mkdir(parents=True)
        web = self.drive / "inbox-upgraded" / "web"
        web.mkdir(parents=True)
        (self.drive / "inbox" / "video").mkdir(parents=True)
        (self.drive / "inbox" / "video" / "christmas-2160p60.mp4").write_bytes(b"not really a video")
        self.names = {}
        # The clean ones are a touch sharper than scene()'s default, which pipeline/measure.py calls C (soft),
        # and C is never already great.
        self.put("big", "1-1-rn_image_picker_lib_temp_aaaa1111-x.jpg", jpeg(scene(1200, 1600, seed=1, blur=0.6), 92))
        self.put("small", "1-2-rn_image_picker_lib_temp_bbbb2222-x.jpg", jpeg(scene(600, 800, seed=2), 92))
        self.put("upgr", "1-3-rn_image_picker_lib_temp_cccc3333-x.jpg",
                 jpeg(blow_up(scene(1200, 1600, seed=5), 600, 800), 92))
        self.put("xmas", "1-4-Epsilon_Christmas_4K.jpg", jpeg(scene(900, 1600, seed=6), 95))
        big = jpeg(scene(1200, 1600, seed=5, blur=0.6), 90)
        saved = Path(self.names["upgr"]).stem + ".web.jpg"
        (web / saved).write_bytes(big)
        inbox_rel = str((self.req / self.names["upgr"]).relative_to(self.drive))
        (web / (saved + ".json")).write_text(json.dumps({
            "file_name": self.names["upgr"], "inbox_file": inbox_rel, "saved": saved, "verdict": "upgrade: bigger",
            "site": "i.redd.it", "source_url": "https://i.redd.it/x.jpg", "page_url": "https://www.reddit.com/r/x",
            "new_px": "1200x1600", "new_bytes": len(big), "scale": 2.0, "crop_box": None}))
        with open(web / "report.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["file_name", "verdict", "why"])
            w.writeheader()
            w.writerow({"file_name": self.names["big"], "verdict": "found but no better", "why": "1.00x the pixels"})
            w.writerow({"file_name": self.names["small"], "verdict": "no match", "why": "the search found no copies"})
            w.writerow({"file_name": self.names["upgr"], "verdict": "upgraded", "why": "4.00x the pixels"})

    def put(self, key, name, data):
        self.names[key] = name
        (self.req / name).write_bytes(data)
        (self.req / (name + ".json")).write_text(json.dumps({"message_url": f"https://discord.com/x/{key}"}))

    def args(self, *extra):
        return ["--drive", str(self.drive), "--config", str(self.config), "--labels", str(self.labels),
                "--data", str(self.data), "--refs", str(self.data / "no-refs"), "--key-file", str(self.key_file), *extra]

    def rows(self):
        with open(self.drive / "_index" / "triage.csv", newline="", encoding="utf-8") as fh:
            return {T.short_name(r["request"]): r for r in csv.DictReader(fh)}

    def check(self):
        return self.drive / "triage" / "check"

    def close(self):
        self.tmp.cleanup()


class Runs(unittest.TestCase):
    def setUp(self):
        self.d = TempDrive()
        self.logs = []
        self.searched = []
        self._web, self._x = TT.run_web_search, TT.run_x_check
        TT.run_web_search = lambda drive, names, minutes, log, key=None: self.searched.append(list(names))
        TT.run_x_check = lambda drive, log: self.searched.append(["x"])

    def tearDown(self):
        TT.run_web_search, TT.run_x_check = self._web, self._x
        self.d.close()

    def log(self, line):
        self.logs.append(str(line))

    def run_triage(self, *extra):
        self.logs.clear()
        return TT.main(self.d.args(*extra), log=self.log)

    def test_first_run_verdicts_check_folder_and_sheet(self):
        self.assertEqual(self.run_triage(), 0)
        rows = self.d.rows()
        self.assertEqual(rows["aaaa1111"]["verdict"], T.GREAT)
        self.assertEqual(rows["aaaa1111"]["source"], "posted on discord")
        self.assertEqual(rows["aaaa1111"]["page_url"], "https://discord.com/x/big")
        self.assertEqual(rows["bbbb2222"]["verdict"], T.UPSCALE)
        self.assertEqual(rows["cccc3333"]["verdict"], T.GREAT)          # its web original is big and clean
        self.assertIn(".web.jpg", rows["cccc3333"]["best_copy"])
        self.assertEqual(rows["cccc3333"]["source"], "i.redd.it")
        self.assertEqual(rows["Epsilon_Christmas_4K"]["verdict"], T.VIDEO)
        self.assertIn("christmas-2160p60.mp4", rows["Epsilon_Christmas_4K"]["page_url"])
        self.assertEqual(self.searched, [])                              # every request already has a web verdict
        check = self.d.check()
        self.assertEqual(sorted(p.name for p in check.iterdir() if p.is_file() and p.suffix == ".jpg"),
                         ["aaaa1111.jpg", "cccc3333.jpg"])
        self.assertTrue((check / "great").is_dir() and (check / "upscale").is_dir())
        self.assertTrue((check / "sheets" / "aaaa1111.jpg").is_file())
        self.assertIn("2 waiting for you", (check / "index.html").read_text(encoding="utf-8"))
        loaded = T.load_triage(self.d.drive)
        self.assertEqual(loaded[self.d.names["upgr"]]["best_copy_path"].name,
                         Path(self.d.names["upgr"]).stem + ".web.jpg")

    def test_the_christmas_frame_is_never_searched_and_new_requests_are(self):
        (self.d.drive / "inbox-upgraded" / "web" / "report.csv").unlink()
        self.run_triage()
        self.assertEqual(len(self.searched), 1)
        names = self.searched[0]
        self.assertNotIn(self.d.names["xmas"], names)
        self.assertEqual(sorted(names), sorted([self.d.names["big"], self.d.names["small"]]))  # upgr has a sidecar

    def test_charles_calls_beat_the_line_and_survive_reruns(self):
        self.run_triage()
        check = self.d.check()
        os.replace(check / "aaaa1111.jpg", check / "upscale" / "aaaa1111.jpg")   # he thinks it still needs work
        os.replace(check / "cccc3333.jpg", check / "great" / "cccc3333.jpg")
        self.run_triage()
        rows = self.d.rows()
        self.assertEqual((rows["aaaa1111"]["verdict"], rows["aaaa1111"]["charles_call"]), (T.UPSCALE, "upscale"))
        self.assertEqual(rows["aaaa1111"]["threshold_verdict"], T.GREAT)
        self.assertEqual(rows["cccc3333"]["verdict"], T.GREAT)
        self.assertTrue(any("agreed with Charles on 1 of 2" in line for line in self.logs), self.logs)
        labels = json.loads(self.d.labels.read_text())
        self.assertEqual(labels["labels"][self.d.names["big"]]["threshold_at_call"], T.GREAT)
        drive_copy = json.loads((self.d.drive / "_index" / "triage_labels.json").read_text())
        self.assertEqual(drive_copy, labels)
        # filed copies aren't made again at the top, and a third run changes nothing
        self.assertFalse((check / "aaaa1111.jpg").exists())
        before = (self.d.drive / "_index" / "triage.csv").read_text().splitlines()
        self.run_triage()
        after = (self.d.drive / "_index" / "triage.csv").read_text().splitlines()
        strip = lambda lines: [ln.rsplit(",", 1)[0] for ln in lines]   # noqa: E731  (all but checked_at)
        self.assertEqual(strip(before), strip(after))
        self.assertEqual(json.loads(self.d.labels.read_text()), labels)
        self.assertFalse((check / "aaaa1111.jpg").exists())
        # he changes his mind: the call moves, it isn't added twice
        os.replace(check / "upscale" / "aaaa1111.jpg", check / "great" / "aaaa1111.jpg")
        self.run_triage()
        self.assertEqual(self.d.rows()["aaaa1111"]["verdict"], T.GREAT)
        self.assertEqual(json.loads(self.d.labels.read_text())["labels"][self.d.names["big"]]["call"], "great")

    def test_a_call_on_a_threshold_upscale(self):
        self.run_triage()
        check = self.d.check()
        Image.new("RGB", (8, 8)).save(check / "great" / "bbbb2222.jpg")   # he dropped one in by hand
        self.run_triage()
        self.assertEqual(self.d.rows()["bbbb2222"]["verdict"], T.GREAT)

    def test_hourly_is_a_quiet_no_op_when_nothing_is_new(self):
        self.run_triage()
        csv_before = (self.d.drive / "_index" / "triage.csv").stat().st_mtime_ns
        self.assertEqual(self.run_triage("--hourly"), 0)
        self.assertEqual(self.logs, [])
        self.assertEqual((self.d.drive / "_index" / "triage.csv").stat().st_mtime_ns, csv_before)
        self.assertEqual(self.searched, [])
        # a new request wakes it up
        self.d.put("new", "1-5-rn_image_picker_lib_temp_dddd4444-x.jpg", jpeg(scene(600, 800, seed=9), 90))
        self.run_triage("--hourly")
        self.assertTrue(self.logs and "1 new request" in self.logs[0], self.logs)
        self.assertEqual(self.searched, [[self.d.names["new"]]])
        self.assertIn("dddd4444", self.d.rows())

    def test_hourly_tries_a_missing_search_again_once_there_is_a_key(self):
        (self.d.drive / "inbox-upgraded" / "web" / "report.csv").unlink()
        self.run_triage()                                   # the fake search writes no verdicts
        self.assertEqual(self.d.rows()["aaaa1111"]["web_check"], "not searched yet")
        self.searched.clear()
        self.run_triage("--hourly")                         # no key file: nothing to retry with, so quiet
        self.assertEqual((self.logs, self.searched), ([], []))
        self.d.key_file.write_text("x")
        self.run_triage("--hourly")
        self.assertIn("2 search(es) to try again", self.logs[0])
        self.assertEqual(sorted(self.searched[0]), sorted([self.d.names["big"], self.d.names["small"]]))

    def test_dry_run_writes_nothing(self):
        self.run_triage("--dry-run")
        self.assertFalse((self.d.drive / "_index").exists())
        self.assertFalse(self.d.check().exists())
        self.assertFalse(self.d.labels.exists())


if __name__ == "__main__":
    unittest.main()

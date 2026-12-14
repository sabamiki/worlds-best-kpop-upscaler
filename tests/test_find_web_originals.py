"""Tests for tools/find_web_originals.py with a fake HTTP layer: the size rules, the free tier guard, the key
staying out of links and logs, which photos it picks, report merging, the picture match, and a whole run on a
temp Drive that pipeline/upgrades.py then reads. No network, no Drive, no GPU.

    .venv/Scripts/python.exe -I tests/test_find_web_originals.py
"""

import csv
import datetime
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import find_web_originals as W  # noqa: E402
from pipeline import upgrades  # noqa: E402

KEY = "AIzaFAKEKEY-0123456789abcdefghijklmnopq"  # the real shape: AIza plus 35 characters


def scene(w=1200, h=1600, seed=1) -> np.ndarray:
    """A made-up photo with detail at every size: shapes, edges and fine texture."""
    rng = np.random.default_rng(seed)
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = rng.integers(40, 200, 3)
    for _ in range(140):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(8, 120)), c, -1)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 200)), y + int(rng.integers(10, 200))), c, -1)
    noise = rng.normal(0, 18, (h, w, 1))
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def jpeg(arr: np.ndarray, q: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=q)
    return buf.getvalue()


def png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def resize(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    import cv2
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA if w < arr.shape[1] else cv2.INTER_CUBIC)


def grey_of(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return W.grey(im)


class FakeHttp:
    """Answers the API call with `answer` and downloads from `files` ({url: bytes or an exception})."""

    def __init__(self, answer=None, files=None, status=200):
        self.answer = answer if answer is not None else {"responses": [{"webDetection": {}}]}
        self.files = files or {}
        self.status = status
        self.posts, self.gets = [], []

    def post(self, url, headers, body, timeout=60):
        self.posts.append((url, dict(headers), body))
        data = self.answer if isinstance(self.answer, bytes) else json.dumps(self.answer).encode()
        return self.status, data

    def get(self, url, headers, timeout=None, max_bytes=None):
        self.gets.append((url, dict(headers)))
        v = self.files.get(url)
        if isinstance(v, Exception):
            raise v
        if v is None:
            return 404, b""
        return 200, v


def web_answer(*urls, partial=(), pages=()):
    wd = {"fullMatchingImages": [{"url": u} for u in urls],
          "partialMatchingImages": [{"url": u} for u in partial],
          "pagesWithMatchingImages": list(pages)}
    return {"responses": [{"webDetection": wd}]}


class SizeRuleTests(unittest.TestCase):
    def test_twitter(self):
        self.assertEqual(W.biggest_versions("https://pbs.twimg.com/media/HOE1T0CbkAA5tds?format=jpg&name=small")[0],
                         "https://pbs.twimg.com/media/HOE1T0CbkAA5tds?format=jpg&name=orig")
        self.assertEqual(W.biggest_versions("https://pbs.twimg.com/media/HOE1T0CbkAA5tds.png:large")[0],
                         "https://pbs.twimg.com/media/HOE1T0CbkAA5tds?format=png&name=orig")
        self.assertEqual(W.biggest_versions("https://pbs.twimg.com/profile_images/1/a.jpg"),
                         ["https://pbs.twimg.com/profile_images/1/a.jpg"])

    def test_weibo(self):
        self.assertEqual(W.biggest_versions("https://wx3.sinaimg.cn/mw690/abc123.jpg"),
                         ["https://wx3.sinaimg.cn/large/abc123.jpg", "https://wx3.sinaimg.cn/mw2000/abc123.jpg",
                          "https://wx3.sinaimg.cn/mw690/abc123.jpg"])

    def test_naver_drops_type(self):
        self.assertEqual(W.biggest_versions("https://postfiles.pstatic.net/MjAy/IMG_1.jpg?type=w773")[0],
                         "https://postfiles.pstatic.net/MjAy/IMG_1.jpg")
        self.assertEqual(W.biggest_versions("https://search.pstatic.net/x.jpg?src=a&type=b400")[0],
                         "https://search.pstatic.net/x.jpg?src=a")

    def test_pinterest(self):
        self.assertEqual(W.biggest_versions("https://i.pinimg.com/736x/ab/cd/ef/abcdef.jpg")[0],
                         "https://i.pinimg.com/originals/ab/cd/ef/abcdef.jpg")
        self.assertEqual(W.biggest_versions("https://i.pinimg.com/75x75_RS/ab/cd/ef/abcdef.jpg")[0],
                         "https://i.pinimg.com/originals/ab/cd/ef/abcdef.jpg")

    def test_reddit(self):
        self.assertEqual(W.biggest_versions("https://preview.redd.it/abc123xyz.jpg?width=640&auto=webp&s=f00")[0],
                         "https://i.redd.it/abc123xyz.jpg")
        self.assertEqual(W.biggest_versions("https://preview.redd.it/alpha-at-the-airport-v0-abc123xyz.jpg?s=1")[0],
                         "https://i.redd.it/abc123xyz.jpg")

    def test_wordpress(self):
        self.assertEqual(W.biggest_versions("https://news.example.kr/wp-content/uploads/2024/05/alpha-1024x683.jpg?w=300")[0],
                         "https://news.example.kr/wp-content/uploads/2024/05/alpha.jpg")
        self.assertEqual(W.biggest_versions("https://i0.wp.com/site.com/a/b.jpg?resize=300%2C200")[0],
                         "https://i0.wp.com/site.com/a/b.jpg")

    def test_google(self):
        self.assertEqual(W.biggest_versions("https://blogger.googleusercontent.com/img/b/R29v/s320/alpha.jpg")[0],
                         "https://blogger.googleusercontent.com/img/b/R29v/s0/alpha.jpg")
        self.assertEqual(W.biggest_versions("https://lh3.googleusercontent.com/abcDEF=w1200-h630-p-k-no-nu")[0],
                         "https://lh3.googleusercontent.com/abcDEF=s0")

    def test_tumblr_and_instagram_stay_as_they_are(self):
        for u in ("https://64.media.tumblr.com/abc/def/s1280x1920/x.jpg",
                  "https://scontent-icn2-1.cdninstagram.com/v/t51/1_n.jpg?stp=dst&_nc_ht=x&oh=00_AY&oe=6750",
                  "https://scontent.fsel1-1.fna.fbcdn.net/v/t39/1_n.jpg?oh=1&oe=2"):
            self.assertEqual(W.biggest_versions(u), [u])

    def test_unknown_site_stays(self):
        self.assertEqual(W.biggest_versions("https://example.com/a.jpg?x=1"), ["https://example.com/a.jpg?x=1"])

    def test_every_rule_has_a_test(self):
        tested = {"twitter", "weibo", "naver", "pinterest", "reddit", "wordpress", "google", "tumblr", "instagram"}
        self.assertEqual({r[0] for r in W.SIZE_RULES}, tested)


class CandidateTests(unittest.TestCase):
    def test_order_pages_and_skips(self):
        answer = web_answer("https://a.com/1.jpg", "https://cdn.discordapp.com/attachments/1/2/x.jpg",
                            "x-raw-image:///abc", partial=("https://b.com/2.jpg", "https://a.com/1.jpg"),
                            pages=[{"url": "https://page.com/post", "fullMatchingImages": [{"url": "https://a.com/1.jpg"}],
                                    "partialMatchingImages": [{"url": "https://c.com/3.jpg"}]}])
        got = W.candidates(answer)
        self.assertEqual([c["url"] for c in got], ["https://a.com/1.jpg", "https://b.com/2.jpg", "https://c.com/3.jpg"])
        self.assertEqual(got[0]["page_url"], "https://page.com/post")
        self.assertEqual([c["kind"] for c in got], ["full", "partial", "page partial"])
        self.assertEqual(W.candidates({}), [])


class GuardTests(unittest.TestCase):
    def test_counter_per_month(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "vision-calls.json"
            nov = datetime.datetime(2026, 11, 30, tzinfo=datetime.timezone.utc)
            dec = datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc)
            self.assertEqual(W.calls_this_month(f, dec), 0)
            W.add_call(f, nov)
            self.assertEqual(W.add_call(f, dec), 1)
            self.assertEqual(W.add_call(f, dec), 2)
            self.assertEqual(W.calls_this_month(f, nov), 1)
            self.assertEqual(W.calls_this_month(f, dec), 2)
            self.assertFalse(Path(str(f) + ".tmp").exists())

    def test_two_runs_counting_at_once_lose_nothing(self):
        # the hourly run and the finder bot share vision-calls.json
        import threading
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "vision-calls.json"
            taken = []

            def hourly():
                for _ in range(60):
                    W.add_call(f)

            def bot():
                for _ in range(60):
                    if W.take_call(f, 10_000) is not None:
                        taken.append(1)

            runs = [threading.Thread(target=hourly), threading.Thread(target=bot)]
            for t in runs:
                t.start()
            for t in runs:
                t.join()
            self.assertEqual(W.calls_this_month(f), 120)
            self.assertEqual(len(taken), 60)
            self.assertFalse(Path(str(f) + ".lock").exists())

    def test_take_call_stops_at_its_own_stop(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "vision-calls.json"
            self.assertEqual(W.take_call(f, 2), 1)
            self.assertEqual(W.take_call(f, 2), 2)
            self.assertIsNone(W.take_call(f, 2))
            self.assertEqual(W.calls_this_month(f), 2)

    def test_a_crashed_runs_lock_gets_cleared(self):
        import os
        import time as _time
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "vision-calls.json"
            lock = Path(str(f) + ".lock")
            lock.write_text("")
            old = _time.time() - W.LOCK_STALE_S - 5
            os.utime(lock, (old, old))
            self.assertEqual(W.add_call(f), 1)
            self.assertFalse(lock.exists())

    def test_a_live_lock_times_out_instead_of_hanging(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "vision-calls.json"
            Path(str(f) + ".lock").write_text("")
            with self.assertRaises(TimeoutError):
                with W.counter_lock(f, wait=0.2):
                    pass

    def test_stop_at_900(self):
        self.assertTrue(W.may_call(899, False))
        self.assertFalse(W.may_call(900, False))
        self.assertFalse(W.may_call(5000, False))
        self.assertTrue(W.may_call(900, True))


class TempDrive:
    """A Drive folder with squashed inbox photos, measure.csv, photos.csv and a key file."""

    def __init__(self, names_roles, quality=60):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.drive = base / "drive"
        self.inbox = self.drive / "inbox" / "discord" / "x" / "thread-community-archive" / "2026-12"
        self.inbox.mkdir(parents=True)
        (self.drive / "_index").mkdir()
        self.key_file = base / "config" / "vision-key"
        self.key_file.parent.mkdir()
        self.key_file.write_text(KEY + "\n", encoding="utf-8")
        self.data = base / "data"
        self.refs = base / "refs"
        self.refs.mkdir()
        self.originals = {}
        mrows, prows = [], []
        for i, (name, role) in enumerate(names_roles):
            orig = scene(seed=i + 1)
            self.originals[name] = orig
            small = resize(orig, 600, 800)
            (self.inbox / name).write_bytes(jpeg(small, quality))
            mrows.append({"file_name": name, "post": "thread-community-archive", "width": 600, "height": 800,
                          "bpp": "0.5", "jpeg_quality": str(quality)})
            if role is not None:
                prows.append({"inbox_path": "B:\\Google Drive\\x\\inbox\\" + name, "role": role, "members": "Alpha"})
        write_csv(self.drive / "_index" / "measure.csv", mrows)
        write_csv(self.drive / "_index" / "photos.csv", prows)

    def args(self, *extra):
        return ["--drive", str(self.drive), "--key-file", str(self.key_file), "--data", str(self.data),
                "--refs", str(self.refs), "--pause", "0", *extra]

    def web(self):
        return self.drive / "inbox-upgraded" / "web"

    def report(self):
        with open(self.web() / "report.csv", newline="", encoding="utf-8") as fh:
            return {r["file_name"]: r for r in csv.DictReader(fh)}

    def close(self):
        self.tmp.cleanup()


def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r}) or ["file_name"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


class PickTests(unittest.TestCase):
    def test_squashed(self):
        self.assertTrue(W.is_squashed({"jpeg_quality": "60", "bpp": "1.0"}))
        self.assertTrue(W.is_squashed({"jpeg_quality": "92", "bpp": "0.2"}))
        self.assertFalse(W.is_squashed({"jpeg_quality": "92", "bpp": "1.0"}))
        self.assertFalse(W.is_squashed({"jpeg_quality": "", "bpp": "8.3"}))   # a PNG

    def test_done_and_upgraded(self):
        with tempfile.TemporaryDirectory() as d:
            up = Path(d)
            (up / "x-orig").mkdir()
            (up / "web").mkdir()
            (up / "x-orig" / "a.orig.jpg.json").write_text(json.dumps({"file_name": "a.jpg", "verdict": "upgrade: bigger"}))
            (up / "web" / "b.web.jpg.json").write_text(json.dumps({"inbox_file": "inbox/p/b.jpg", "verdict": "upgrade: bigger"}))
            (up / "x-orig" / "c.orig.jpg.json").write_text(json.dumps({"file_name": "c.jpg", "verdict": "no better"}))
            (up / "web" / "broken.json").write_text("{")
            self.assertEqual(W.upgraded_names(up), {"a.jpg", "b.jpg"})
        report = {"d.jpg": {"verdict": "no match"}, "e.jpg": {"verdict": "error: timed out"}}
        self.assertTrue(W.is_done("a.jpg", report, {"a.jpg"}))
        self.assertTrue(W.is_done("d.jpg", report, set()))
        self.assertFalse(W.is_done("e.jpg", report, set()))   # errors are tried again
        self.assertFalse(W.is_done("f.jpg", report, set()))

    def test_order_and_skips(self):
        photos = [{"file_name": n, "path": Path(n), "post": "p"} for n in ("a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg")]
        measure = {"a.jpg": {"jpeg_quality": "60"}, "b.jpg": {"jpeg_quality": "60"}, "c.jpg": {"jpeg_quality": "95", "bpp": "2"},
                   "d.jpg": {"jpeg_quality": "60"}}
        roles = W.roles_by_name([{"inbox_path": "B:\\x\\b.jpg", "role": "matched"},
                                 {"inbox_path": "B:\\x\\b.jpg", "role": "reference"},
                                 {"inbox_path": "B:\\x\\a.jpg", "role": "dropped"}])
        self.assertEqual(roles["b.jpg"]["role"], "reference")
        got = W.pick_photos(photos, measure, roles, {"d.jpg": {"verdict": "no match"}}, set(),
                            measure_fn=lambda p: {"jpeg_quality": "60"})
        # c isn't squashed, d has a verdict, e is measured on the spot; references first, dropped last
        self.assertEqual([g["file_name"] for g in got], ["b.jpg", "e.jpg", "a.jpg"])
        got = W.pick_photos(photos, measure, roles, {}, set(), new_only_names={"a.jpg"})
        self.assertEqual([g["file_name"] for g in got], ["a.jpg"])

    def test_report_merge(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report.csv"
            W.write_report(path, {"a.jpg": {"file_name": "a.jpg", "verdict": "no match"},
                                  "b.jpg": {"file_name": "b.jpg", "verdict": "error: x"}})
            W.merge_report(path, {"b.jpg": {"file_name": "b.jpg", "verdict": "upgraded"}})
            got = W.read_report(path)
            self.assertEqual({k: v["verdict"] for k, v in got.items()}, {"a.jpg": "no match", "b.jpg": "upgraded"})
            self.assertFalse(Path(str(path) + ".tmp").exists())


class MatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orig = scene(seed=7)                          # 1200x1600, the "original"
        cls.han = jpeg(resize(cls.orig, 600, 800), 60)     # Han's squashed copy
        cls.han_grey = grey_of(cls.han)
        cls.info = {"w": 600, "h": 800, "bytes": len(cls.han), "quality": 60}

    def cand(self, data):
        with Image.open(io.BytesIO(data)) as im:
            fmt, (w, h) = im.format, im.size
        q = W.jpeg_quality_of(data) if fmt == "JPEG" else None
        return {"bytes": len(data), "format": fmt, "w": w, "h": h, "quality": q}

    def check(self, data, faces=None):
        g = grey_of(data)
        m = W.match(self.han_grey, g)
        if m is None:
            return None, None
        return m, W.judge(self.info, self.cand(data), m, faces, self.han_grey, g)

    def test_bigger_original_is_an_upgrade(self):
        m, (verdict, why) = self.check(jpeg(self.orig, 92))
        self.assertGreater(m["score"], 0.95)
        self.assertAlmostEqual(m["scale"], 2.0, delta=0.02)
        self.assertGreater(m["coverage"], 0.98)
        self.assertEqual(verdict, "upgrade: bigger", why)

    def test_blown_up_copy_is_not(self):
        m, (verdict, why) = self.check(jpeg(resize(grey_rgb(self.han), 1200, 1600), 92))
        self.assertEqual(verdict, "no better", why)
        self.assertIn("blown up", why)

    def test_different_picture_does_not_match(self):
        m, _ = self.check(jpeg(scene(seed=99), 92))
        self.assertIsNone(m)

    def test_crop_keeps_or_loses_the_face(self):
        crop = self.orig[0:1300, 0:1100]                      # the top left of the picture, about 3/4 of it
        m, (verdict, why) = self.check(jpeg(crop, 92), faces=[[50, 50, 200, 250]])
        self.assertEqual(verdict, "upgrade: bigger", why)
        self.assertEqual(m["crop_box"], [0, 0, 1100, 1300])
        self.assertAlmostEqual(m["coverage"], 0.745, delta=0.01)
        m, (verdict, why) = self.check(jpeg(crop, 92), faces=[[50, 50, 200, 250], [450, 600, 590, 790]])
        self.assertEqual((verdict, why), ("no better", "crop cuts into a face"))
        m, (verdict, why) = self.check(jpeg(crop, 92), faces=None)  # no face boxes: needs most of the frame
        self.assertEqual(verdict, "no better")

    def test_same_size_less_compressed(self):
        m, (verdict, why) = self.check(jpeg(resize(self.orig, 600, 800), 95))
        self.assertEqual(verdict, "upgrade: same size, less compressed", why)
        m, (verdict, why) = self.check(png(grey_rgb(self.han)))   # Han's copy saved as PNG: more bytes, nothing new
        self.assertEqual(verdict, "no better", why)


def grey_rgb(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"))


class RunTests(unittest.TestCase):
    def setUp(self):
        self.d = TempDrive([("1-1-aaa.jpg", "reference"), ("1-2-bbb.jpg", "target"), ("1-3-ccc.jpg", None)])
        self.logs = []

    def tearDown(self):
        self.d.close()

    def log(self, line):
        self.logs.append(str(line))

    def test_missing_key(self):
        self.d.key_file.unlink()
        http = FakeHttp()
        self.assertEqual(W.main(self.d.args(), http, self.log), 2)
        self.assertEqual(len(self.logs), 1)
        self.assertIn("No Vision API key", self.logs[0])
        self.logs.clear()
        self.assertEqual(W.main(self.d.args("--new-only", "--quiet-without-key"), http, self.log), 0)
        self.assertEqual(self.logs, [])
        self.assertEqual(http.posts, [])

    def test_whole_run_upgrade_no_match_and_a_dead_link(self):
        big = jpeg(self.d.originals["1-1-aaa.jpg"], 92)
        answer = web_answer("https://dead.example/x.jpg", "https://wx1.sinaimg.cn/mw690/aaa.jpg",
                            "https://other.example/y.jpg",
                            pages=[{"url": "https://weibo.com/123", "fullMatchingImages": [{"url": "https://wx1.sinaimg.cn/mw690/aaa.jpg"}]}])
        http = FakeHttp(answer, files={"https://dead.example/x.jpg": TimeoutError("timed out"),
                                       "https://wx1.sinaimg.cn/large/aaa.jpg": big,
                                       "https://other.example/y.jpg": jpeg(scene(seed=50), 90)})
        self.assertEqual(W.main(self.d.args("--limit", "2"), http, self.log), 0)
        # the API: two photos (references and targets first), key only in the header
        self.assertEqual(len(http.posts), 2)
        for url, headers, body in http.posts:
            self.assertNotIn(KEY, url)
            self.assertEqual(headers["X-Goog-Api-Key"], KEY)
            self.assertNotIn(KEY.encode(), body)
            req = json.loads(body)["requests"][0]
            self.assertEqual(req["features"], [{"type": "WEB_DETECTION", "maxResults": W.MAX_RESULTS}])
            with Image.open(io.BytesIO(__import__("base64").b64decode(req["image"]["content"]))) as im:
                self.assertLessEqual(max(im.size), W.UPLOAD_EDGE)
                self.assertNotIn("exif", im.info)
        self.assertTrue(all(h["User-Agent"].startswith("Mozilla/5.0") for _, h in http.gets))
        self.assertEqual(dict(http.gets)["https://wx1.sinaimg.cn/large/aaa.jpg"]["Referer"], "https://weibo.com/")
        rep = self.d.report()
        self.assertEqual(set(rep), {"1-1-aaa.jpg", "1-2-bbb.jpg"})
        self.assertEqual(rep["1-1-aaa.jpg"]["verdict"], "upgraded")
        self.assertEqual(rep["1-1-aaa.jpg"]["site"], "weibo")
        self.assertEqual(rep["1-1-aaa.jpg"]["page_url"], "https://weibo.com/123")
        self.assertEqual(rep["1-2-bbb.jpg"]["verdict"], "no match")   # the same answer, but it's not this picture
        saved = self.d.web() / "1-1-aaa.web.jpg"
        self.assertEqual(saved.read_bytes(), big)
        side = json.loads((self.d.web() / "1-1-aaa.web.jpg.json").read_text())
        self.assertEqual(side["file_name"], "1-1-aaa.jpg")
        self.assertEqual(side["verdict"], "upgrade: bigger")
        self.assertEqual(side["new_px"], "1200x1600")
        self.assertIsNone(side["crop_box"])
        # answers saved, calls counted, nothing anywhere holds the key
        self.assertEqual(len(list((self.d.data / "responses").glob("*.json"))), 2)
        self.assertEqual(W.calls_this_month(W.counter_file(self.d.key_file)), 2)
        for f in list(self.d.drive.rglob("*")) + list(self.d.data.rglob("*")):
            if f.is_file() and f.suffix in (".json", ".csv"):
                self.assertNotIn(KEY, f.read_text(encoding="utf-8"), f)
        self.assertFalse(any(KEY in line for line in self.logs))
        # pipeline/upgrades.py swaps it in and lists it as a real pair
        ups = upgrades.load_upgrades(self.d.drive)
        inbox = str(self.d.inbox / "1-1-aaa.jpg")
        self.assertEqual(ups[inbox]["path"], str(saved))
        self.assertEqual(ups[inbox]["source"], "web")
        upgrades.write_real_pairs(ups, self.d.drive / "_index" / "real_pairs.csv")
        with open(self.d.drive / "_index" / "real_pairs.csv", newline="") as fh:
            row = next(csv.DictReader(fh))
        self.assertEqual((row["source"], row["media_id"], row["crop_box"]), ("web", "", ""))
        # a rerun skips both photos and only the third is left; redoing one is free from the saved answer
        http2 = FakeHttp(answer, files=http.files)
        W.main(self.d.args("--dry-run"), http2, self.log)
        self.assertIn("would search 1-3-ccc.jpg [no role]", self.logs[-1])
        W.main(self.d.args("--only", "1-1-aaa.jpg"), http2, self.log)
        self.assertEqual(http2.posts, [])

    def test_free_tier_guard_stops_the_run(self):
        counter = W.counter_file(self.d.key_file)
        counter.write_text(json.dumps({W.month(): W.FREE_STOP}))
        http = FakeHttp()
        W.main(self.d.args(), http, self.log)
        self.assertEqual(http.posts, [])
        self.assertTrue(any("free tier guard" in line for line in self.logs))
        self.assertFalse((self.d.web() / "report.csv").exists())
        W.main(self.d.args("--allow-paid", "--limit", "1"), http, self.log)
        self.assertEqual(len(http.posts), 1)
        self.assertEqual(W.calls_this_month(counter), W.FREE_STOP + 1)

    def test_bad_key_stops_and_is_never_echoed(self):
        http = FakeHttp({"error": {"code": 400, "message": f"API key not valid: {KEY}"}}, status=403)
        self.assertEqual(W.main(self.d.args(), http, self.log), 1)
        self.assertEqual(len(http.posts), 1)                     # stopped after the first photo
        self.assertTrue(any("HTTP 403" in line for line in self.logs))
        self.assertFalse(any(KEY in line for line in self.logs))
        self.assertFalse((self.d.web() / "report.csv").exists())  # nothing recorded, so it's tried again

    def test_key_file_with_a_pasted_command_stops_without_printing_it(self):
        # 2026-12-01: copying the setup commands out of chat replaced the key on the clipboard, so the
        # key file held the commands themselves.
        junk = "mkdir -p ~/.config/upscaler && pbpaste > key\nscp key gpu-host:key"
        self.d.key_file.write_text(junk, encoding="utf-8")
        http = FakeHttp()
        self.assertEqual(W.main(self.d.args(), http, self.log), 2)
        self.assertEqual(http.posts, [])
        self.assertEqual(len(self.logs), 1)
        self.assertIn("doesn't hold a Google API key", self.logs[0])
        self.assertNotIn("mkdir", self.logs[0])
        self.assertFalse((self.d.web() / "report.csv").exists())

    def test_scrub_catches_escaped_and_key_shaped_text(self):
        key = KEY
        self.assertEqual(W.scrub(f"Invalid header value {key.encode()!r}", key), "Invalid header value b'[key]'")
        self.assertEqual(W.scrub(f"value {key + chr(10) + 'x'!r}", key), "value '[key]\\nx'")
        self.assertEqual(W.scrub("echoed AIza" + "B" * 35 + " back", None), "echoed [key] back")

    def test_one_bad_photo_does_not_stop_the_run(self):
        http = FakeHttp({"responses": [{"error": {"code": 3, "message": "Bad image data."}}]})
        self.assertEqual(W.main(self.d.args(), http, self.log), 0)
        self.assertEqual(len(http.posts), 3)
        self.assertTrue(all(r["verdict"].startswith("error") for r in self.d.report().values()))
        self.assertEqual(list((self.d.data / "responses").glob("*.json")) if (self.d.data / "responses").exists() else [], [])

    def test_invalid_key_as_400_stops(self):
        body = {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                          "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}}
        http = FakeHttp(body, status=400)
        self.assertEqual(W.main(self.d.args(), http, self.log), 1)
        self.assertEqual(len(http.posts), 1)
        self.assertFalse((self.d.web() / "report.csv").exists())

    def test_rewrite_that_lands_on_a_placeholder(self):
        big = jpeg(self.d.originals["1-1-aaa.jpg"], 92)
        http = FakeHttp(web_answer("https://wx1.sinaimg.cn/mw690/aaa.jpg"),
                        files={"https://wx1.sinaimg.cn/large/aaa.jpg": jpeg(scene(seed=77), 90),   # "image removed"
                               "https://wx1.sinaimg.cn/mw2000/aaa.jpg": big})
        W.main(self.d.args("--only", "1-1-aaa.jpg"), http, self.log)
        rep = self.d.report()["1-1-aaa.jpg"]
        self.assertEqual((rep["verdict"], rep["source_url"]), ("upgraded", "https://wx1.sinaimg.cn/mw2000/aaa.jpg"))

    def test_new_only(self):
        http = FakeHttp()
        W.main(self.d.args("--new-only"), http, self.log)
        self.assertEqual(len(http.posts), 1)                     # only 1-3-ccc.jpg isn't in photos.csv
        self.assertEqual(set(self.d.report()), {"1-3-ccc.jpg"})
        write_csv(self.d.drive / "_index" / "photos.csv", [])
        http = FakeHttp()
        W.main(self.d.args("--new-only"), http, self.log)
        self.assertEqual(http.posts, [])                         # no photos.csv: the hourly run does nothing
        self.assertIn("photos.csv is missing or empty", self.logs[-1])


class ApiErrorsInARowTests(unittest.TestCase):
    def test_three_in_a_row_stop_the_run(self):
        d = TempDrive([("a.jpg", "reference"), ("b.jpg", "reference"), ("c.jpg", "reference"), ("d.jpg", "reference")])
        try:
            http = FakeHttp({"error": {"code": 400, "message": "Request had an odd field."}}, status=400)
            logs = []
            self.assertEqual(W.main(d.args(), http, logs.append), 0)
            self.assertEqual(len(http.posts), W.MAX_API_ERRORS)
            self.assertEqual(len(d.report()), W.MAX_API_ERRORS)
            self.assertTrue(any("API errors in a row" in line for line in logs))
        finally:
            d.close()


class FaceBoxTests(unittest.TestCase):
    def test_boxes_from_the_caches(self):
        caches = [{}, {str(Path("/in/a.jpg")): {"scale": 0.5, "faces": [{"box": [-10, 20, 100, 120]}, {"box": [300, 300, 310, 310]}]}}]
        # scaled to full size, clipped to the 400x400 frame, and the tiny background face left out
        self.assertEqual(W.face_boxes(Path("/in/a.jpg"), caches, (400, 400)), [[0, 40, 200, 240]])
        self.assertIsNone(W.face_boxes(Path("/in/b.jpg"), caches, (400, 400)))


class BestUpgradeTests(unittest.TestCase):
    def test_more_pixels_wins_across_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp)
            rel = "inbox/p/1-2-a.jpg"
            for parts, saved, px, nbytes in ((upgrades.X_ORIG, "1-2-a.orig.jpg", "1000x1000", 900),
                                             (upgrades.WEB, "1-2-a.web.jpg", "2000x2000", 500)):
                folder = drive.joinpath(*parts)
                folder.mkdir(parents=True)
                (folder / saved).write_bytes(b"x")
                (folder / (saved + ".json")).write_text(json.dumps({"inbox_file": rel, "saved": saved, "new_px": px,
                                                                    "new_bytes": nbytes, "verdict": "upgrade: bigger"}))
            ups = upgrades.load_upgrades(drive)
            self.assertEqual(Path(ups[str(drive / "inbox" / "p" / "1-2-a.jpg")]["path"]).name, "1-2-a.web.jpg")


if __name__ == "__main__":
    unittest.main()

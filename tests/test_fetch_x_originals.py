"""Tests for tools/fetch_x_originals.py: which names are X media IDs, what counts as already checked, and
the upgrade verdict. No network, no Drive.

    .venv/Scripts/python.exe -I tests/test_fetch_x_originals.py
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import fetch_x_originals as X  # noqa: E402


class MediaIdTests(unittest.TestCase):
    def test_x_names_match(self):
        self.assertEqual(X.media_id("HAb123def456_7g.jpg"), "HAb123def456_7g")
        self.assertEqual(X.media_id("1000000000000000001-1000000000000000002-HAb123def456_7g.jpg"), "HAb123def456_7g")
        self.assertEqual(X.media_id("1000000000000000003-1000000000000000004-HCd234fgh567-8i.png"), "HCd234fgh567-8i")
        self.assertEqual(X.media_id("HEf345hij678KLM.JPEG"), "HEf345hij678KLM")

    def test_date_stamped_phone_names_do_not_match(self):
        self.assertIsNone(X.media_id("20260517_090737.jpg"))
        self.assertIsNone(X.media_id("1000000000000000005-1000000000000000006-20260305_071903.jpg"))
        self.assertIsNone(X.media_id("123456789012345.jpg"))

    def test_other_names_do_not_match(self):
        self.assertIsNone(X.media_id("HAb123def456_7.jpg"))           # 14 characters
        self.assertIsNone(X.media_id("HAb123def456_7gg.jpg"))         # 16 characters
        self.assertIsNone(X.media_id("HAb123def456_7g.jpg.json"))     # a sidecar
        self.assertIsNone(X.media_id("HAb123def456_7g.gif"))
        self.assertIsNone(X.media_id("Alpha_Christmas_4K.jpg"))
        self.assertIsNone(X.media_id("RDT_20250401_201111380217311178183731.jpg"))


class CheckedTests(unittest.TestCase):
    def test_upgrade_sidecar_or_final_verdict_counts_as_checked(self):
        report = {"a.jpg": {"verdict": "no better"}, "b.jpg": {"verdict": "gone (404)"},
                  "c.jpg": {"verdict": "error <urlopen error timed out>"}, "d.jpg": {"verdict": ""}}
        self.assertTrue(X.is_checked("a.jpg", report, set()))
        self.assertTrue(X.is_checked("b.jpg", report, set()))
        self.assertFalse(X.is_checked("c.jpg", report, set()))   # errors are tried again
        self.assertFalse(X.is_checked("d.jpg", report, set()))
        self.assertFalse(X.is_checked("e.jpg", report, set()))
        self.assertTrue(X.is_checked("e.jpg", report, {"e.jpg"}))

    def test_reads_sidecars_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "x.orig.jpg.json").write_text(json.dumps({"file_name": "x.jpg", "saved": "x.orig.jpg"}), encoding="utf-8")
            (d / "broken.json").write_text("{", encoding="utf-8")
            self.assertEqual(X.upgraded_names(d), {"x.jpg"})
            X.write_report(d / "report.csv", {"b.jpg": {"file_name": "b.jpg", "verdict": "no better"},
                                              "a.jpg": {"file_name": "a.jpg", "verdict": "gone (404)"}})
            self.assertFalse((d / "report.csv.tmp").exists())
            with open(d / "report.csv", newline="", encoding="utf-8") as fh:
                self.assertEqual([r["file_name"] for r in csv.DictReader(fh)], ["a.jpg", "b.jpg"])
            self.assertEqual(set(X.read_report(d / "report.csv")), {"a.jpg", "b.jpg"})

    def test_lists_x_photos_with_their_post(self):
        with tempfile.TemporaryDirectory() as d:
            inbox = Path(d) / "inbox"
            folder = inbox / "discord" / "server" / "upscaler" / "thread-unsorted" / "2026-11"
            folder.mkdir(parents=True)
            for n in ("1-2-HAb123def456_7g.jpg", "1-2-HAb123def456_7g.jpg.json", "1-3-20260517_090737.jpg"):
                (folder / n).write_bytes(b"x")
            got = X.list_x_photos(inbox)
            self.assertEqual([(g["file_name"], g["post"], g["media_id"]) for g in got],
                             [("1-2-HAb123def456_7g.jpg", "thread-unsorted", "HAb123def456_7g")])


class VerdictTests(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(X.verdict((1000, 1000), 100, (2000, 2000), 50, 0.99), "upgrade: bigger")
        self.assertEqual(X.verdict((1000, 1000), 100, (1000, 1000), 200, 0.99), "upgrade: same size, less compressed")
        self.assertEqual(X.verdict((1000, 1000), 100, (1000, 1000), 110, 0.99), "no better")
        self.assertEqual(X.verdict((1000, 1000), 100, (2000, 2000), 500, 0.5), "different picture or crop")


if __name__ == "__main__":
    unittest.main()

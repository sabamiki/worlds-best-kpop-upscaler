"""Tests for pipeline/imgio.py: reading a results image whose PNG was compacted to .jpg/.heic, and writing finals.
No GPU, no Drive, no model files.

    .venv/Scripts/python.exe -I tests/test_imgio.py
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pipeline import images, imgio, sheet  # noqa: E402
from pipeline.upscayl import png_size, read_any  # noqa: E402


def _frame(h=48, w=64) -> np.ndarray:
    """A smooth 16-bit RGB gradient (jpg and heic keep it within a few levels)."""
    y, x = np.mgrid[0:h, 0:w]
    a = np.stack([x / w, y / h, (x + y) / (w + h)], axis=-1)
    return (a * 60000 + 2000).astype(np.uint16)


class TestResolve(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_png_wins_when_it_exists(self):
        a = _frame()
        cv2.imwrite(str(self.d / "x.png"), a[..., ::-1])
        imgio.write_final(self.d / "x", a, png=False, heic=True)       # jpg and heic next to it
        self.assertEqual(imgio.resolve(self.d / "x.png"), self.d / "x.png")
        self.assertEqual(imgio.imread(self.d / "x.png", cv2.IMREAD_UNCHANGED).dtype, np.uint16)

    def test_a_newer_jpg_wins_over_a_stale_png(self):
        # Epsilon_qpick, 2026-12-02: a rerun wrote only the .jpg and left the old PNG, which shadowed the fix
        a = _frame()
        cv2.imwrite(str(self.d / "x.png"), a[..., ::-1])
        imgio.write_final(self.d / "x", a, png=False, heic=False)
        old = (self.d / "x.png").stat().st_mtime - 3600
        os.utime(self.d / "x.png", (old, old))
        self.assertEqual(imgio.resolve(self.d / "x.png"), self.d / "x.jpg")

    def test_missing_png_falls_back_to_jpg_then_heic(self):
        imgio.write_final(self.d / "x-oled", _frame(), png=False, heic=True)
        p = self.d / "x-oled.png"
        self.assertEqual(imgio.resolve(p).suffix, ".jpg")
        self.assertTrue(imgio.exists(p))
        (self.d / "x-oled.jpg").unlink()
        self.assertEqual(imgio.resolve(p).suffix, ".heic")
        self.assertTrue(imgio.exists(p))
        (self.d / "x-oled.heic").unlink()
        self.assertEqual(imgio.resolve(p), p)
        self.assertFalse(imgio.exists(p))
        self.assertIsNone(imgio.imread(p, cv2.IMREAD_UNCHANGED))

    def test_a_dot_in_the_stem_survives(self):
        a = _frame()
        names = imgio.write_final(self.d / "Alpha_v5.1-lora-0.55", a, png=False, heic=False)
        self.assertEqual(names, ["Alpha_v5.1-lora-0.55.jpg"])
        self.assertEqual(imgio.resolve(self.d / "Alpha_v5.1-lora-0.55.png").name, "Alpha_v5.1-lora-0.55.jpg")

    def test_non_png_paths_are_left_alone(self):
        p = self.d / "nope.jpg"
        self.assertEqual(imgio.resolve(p), p)
        self.assertFalse(imgio.exists(p))


class TestReaders(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.a = _frame()
        imgio.write_final(self.d / "x-oled", self.a, png=False, heic=True)

    def _check(self, rgb8: np.ndarray):
        self.assertEqual(rgb8.shape, self.a.shape)
        self.assertLess(np.abs(rgb8.astype(np.int32) - self.a.astype(np.int32) / 257).mean(), 3.0)

    def test_read_rgb16_scales_8bit_to_16(self):
        got = imgio.read_rgb16(self.d / "x-oled.png")
        self.assertEqual(got.dtype, np.uint16)
        self.assertLess(np.abs(got.astype(np.int32) - self.a.astype(np.int32)).mean(), 3 * 257)

    def test_read_any_and_read_image_use_the_fallback(self):
        self._check(read_any(self.d / "x-oled.png"))
        rgb, meta = images.read_image(self.d / "x-oled.png")
        self.assertEqual(rgb.shape, self.a.shape)
        self.assertEqual(meta["bit_depth"], 8)

    def test_heic_only_still_reads(self):
        (self.d / "x-oled.jpg").unlink()
        self._check(read_any(self.d / "x-oled.png"))
        self._check(imgio.imread(self.d / "x-oled.png", cv2.IMREAD_COLOR)[..., ::-1])
        rgb, _ = images.read_image(self.d / "x-oled.png")
        self.assertEqual(rgb.shape, self.a.shape)

    def test_open_result_and_png_size(self):
        with imgio.open_result(self.d / "x-oled.png") as im:
            self.assertEqual(im.size, (64, 48))
        self.assertEqual(png_size(self.d / "x-oled.png"), (64, 48))

    def test_glob_finds_compacted_images_once(self):
        imgio.write_final(self.d / "y", self.a, png=False, heic=False)
        cv2.imwrite(str(self.d / "z.png"), self.a[..., ::-1])
        names = [p.name for p in imgio.glob(self.d, "*.png")]
        self.assertEqual(names, ["x-oled.jpg", "y.jpg", "z.png"])


class TestWriteFinal(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_oled_stem_gets_jpg_and_heic_and_no_png(self):
        names = imgio.write_final(self.d / "Beta_composite-oled", _frame())
        self.assertEqual(names, ["Beta_composite-oled.jpg", "Beta_composite-oled.heic"])
        self.assertFalse((self.d / "Beta_composite-oled.png").exists())

    def test_natural_stem_gets_a_jpg_only(self):
        self.assertEqual(imgio.write_final(self.d / "Beta_composite", _frame()), ["Beta_composite.jpg"])

    def test_png_only_when_asked(self):
        a = _frame()
        names = imgio.write_final(self.d / "x-oled", a, png=True)
        self.assertEqual(names, ["x-oled.png", "x-oled.jpg", "x-oled.heic"])
        back = cv2.imread(str(self.d / "x-oled.png"), cv2.IMREAD_UNCHANGED)[..., ::-1]
        self.assertTrue(np.abs(back.astype(np.int32) - a.astype(np.int32)).max() <= 1)

    def test_jpg_is_444_and_q95(self):
        from PIL import Image
        imgio.write_final(self.d / "x", _frame(), heic=False)
        with Image.open(self.d / "x.jpg") as im:
            self.assertEqual(im.size, (64, 48))
            self.assertEqual(im.layer[0][1:3], (1, 1))        # luma not subsampled against chroma
            self.assertEqual(im.layer[1][1:3], (1, 1))

    def test_float_input(self):
        names = imgio.write_final(self.d / "f", _frame().astype(np.float32) / 65535.0, heic=False)
        self.assertEqual(names, ["f.jpg"])


def _png(path: Path, a: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), a[..., ::-1])
    return path


def _touch(path: Path, t: float) -> None:
    os.utime(path, (t, t))


class _Tree(unittest.TestCase):
    """A temp results folder and lossless folder patched into imgio, so nothing here touches Drive or data/."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.d = Path(self._tmp.name)
        self.res, self.low = self.d / "results", self.d / "lossless"
        self.res.mkdir()
        for name, val in (("RESULTS", self.res), ("LOSSLESS", self.low)):
            patch = mock.patch.object(imgio, name, val)
            patch.start()
            self.addCleanup(patch.stop)
        self.a = _frame()


class TestResolveWithLossless(_Tree):
    T = 1_700_000_000.0

    def _set(self, with_drive_png=False):
        """day/x with a lossless PNG, a jpg and a heic on Drive, all at the same time."""
        imgio.write_final(self.res / "day" / "x", self.a, png=False, heic=True)
        mirror = _png(self.low / "day" / "x.png", self.a)
        paths = [mirror, self.res / "day" / "x.jpg", self.res / "day" / "x.heic"]
        if with_drive_png:
            paths.append(_png(self.res / "day" / "x.png", self.a))
        for f in paths:
            _touch(f, self.T)
        return mirror

    def test_the_lossless_png_wins_when_its_exports_have_the_same_mtime(self):
        mirror = self._set()
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), mirror)
        self.assertTrue(imgio.exists(self.res / "day" / "x.png"))
        self.assertEqual(imgio.imread(self.res / "day" / "x.png", cv2.IMREAD_UNCHANGED).dtype, np.uint16)

    def test_the_lossless_png_is_the_candidate_even_when_a_drive_png_exists(self):
        mirror = self._set(with_drive_png=True)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), mirror)

    def test_an_export_within_a_minute_does_not_beat_the_png(self):
        mirror = self._set()
        _touch(self.res / "day" / "x.jpg", self.T + 59)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), mirror)

    def test_beta_v7b_tex_a_heic_332_s_newer_than_the_lossless_png_does_not_win(self):
        # the approved 16-bit final's heic was encoded 332 s after the PNG: the 8-bit export must not be read
        mirror = self._set()
        _touch(self.res / "day" / "x.heic", self.T + 332)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), mirror)
        self.assertEqual(imgio.imread(self.res / "day" / "x.png", cv2.IMREAD_UNCHANGED).dtype, np.uint16)

    def test_a_jpg_or_heic_hours_newer_than_the_lossless_png_does_not_win_either(self):
        mirror = self._set()
        _touch(self.res / "day" / "x.jpg", self.T + 3 * 3600)
        _touch(self.res / "day" / "x.heic", self.T + 5 * 3600)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), mirror)

    def test_without_a_lossless_png_a_drive_png_still_loses_to_a_jpg_more_than_60_s_newer(self):
        # Epsilon_qpick, 2026-12-02: a rerun wrote only a jpg and the old PNG stayed on Drive
        _png(self.res / "day" / "x.png", self.a)
        imgio.write_final(self.res / "day" / "x", self.a, png=False, heic=True)
        for f in ("x.png", "x.jpg", "x.heic"):
            _touch(self.res / "day" / f, self.T)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), self.res / "day" / "x.png")
        _touch(self.res / "day" / "x.jpg", self.T + 59)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), self.res / "day" / "x.png")
        _touch(self.res / "day" / "x.jpg", self.T + 3600)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), self.res / "day" / "x.jpg")
        _touch(self.res / "day" / "x.heic", self.T + 7200)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), self.res / "day" / "x.heic")

    def test_a_drive_png_newer_than_the_mirror_does_not_matter_the_mirror_is_the_candidate(self):
        mirror = self._set(with_drive_png=True)
        _touch(self.res / "day" / "x.png", self.T + 9999)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), mirror)

    def test_without_a_lossless_png_exports_are_looked_up_beside_the_drive_path_never_the_mirror(self):
        (self.res / "day").mkdir(parents=True)
        _touch(_png(self.res / "day" / "x.png", self.a), self.T)
        imgio.write_final(self.low / "day" / "x", self.a, png=False, heic=False)     # a jpg in the lossless folder
        _touch(self.low / "day" / "x.jpg", self.T + 9999)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), self.res / "day" / "x.png")
        imgio.write_final(self.res / "day" / "x", self.a, png=False, heic=False)
        _touch(self.res / "day" / "x.jpg", self.T + 9999)
        self.assertEqual(imgio.resolve(self.res / "day" / "x.png"), self.res / "day" / "x.jpg")

    def test_a_png_only_in_the_mirror_resolves_and_reads(self):
        mirror = _png(self.low / "day" / "only.png", self.a)
        self.assertEqual(imgio.resolve(self.res / "day" / "only.png"), mirror)
        self.assertTrue(imgio.exists(self.res / "day" / "only.png"))
        self.assertEqual(imgio.read_rgb16(self.res / "day" / "only.png").dtype, np.uint16)

    def test_nothing_anywhere_leaves_the_path_alone(self):
        p = self.res / "day" / "none.png"
        self.assertEqual(imgio.resolve(p), p)
        self.assertFalse(imgio.exists(p))


class TestGlobWithLossless(_Tree):
    def test_a_png_that_only_exists_in_the_mirror_is_found_once_per_stem(self):
        day = self.res / "day"
        _png(self.low / "day" / "a_qpick.png", self.a)                                   # mirror only
        _png(self.low / "day" / "b_qpick.png", self.a)                                   # mirror plus jpg on Drive
        imgio.write_final(day / "b_qpick", self.a, png=False, heic=False)
        imgio.write_final(day / "c_qpick", self.a, png=False, heic=False)                # jpg only
        _png(day / "d_qpick.png", self.a)                                                # Drive png only
        got = imgio.glob(day, "*_qpick.png")
        self.assertEqual([p.name for p in got], ["a_qpick.png", "b_qpick.png", "c_qpick.jpg", "d_qpick.png"])
        self.assertEqual(got[0], self.low / "day" / "a_qpick.png")
        self.assertEqual(got[1], self.low / "day" / "b_qpick.png")      # the lossless PNG wins

    def test_a_stem_with_a_lossless_png_gives_that_file_whatever_the_export_times(self):
        day = self.res / "day"
        m = _png(self.low / "day" / "a_qpick.png", self.a)
        imgio.write_final(day / "a_qpick", self.a, png=False, heic=False)
        _touch(m, 1_700_000_000.0)
        _touch(day / "a_qpick.jpg", 1_700_009_000.0)
        self.assertEqual(imgio.glob(day, "*_qpick.png"), [m])

    def test_a_missing_mirror_folder_is_fine(self):
        day = self.res / "day"
        _png(day / "d.png", self.a)
        self.assertEqual(imgio.glob(day, "*.png"), [day / "d.png"])


class TestStashLossless(_Tree):
    def _drive_png(self, rel="day/x.png", seed=0, mtime=1_700_000_000.0) -> Path:
        rng = np.random.default_rng(seed)
        p = _png(self.res / rel, (rng.random((24, 32, 3)) * 60000).astype(np.uint16))
        _touch(p, mtime)
        return p

    def test_a_fresh_move_keeps_the_bytes_and_the_mtime_and_removes_the_source(self):
        src = self._drive_png()
        want, mt = src.read_bytes(), src.stat().st_mtime_ns
        got = imgio.stash_lossless(src)
        self.assertEqual(got.outcome, "moved")
        self.assertEqual(got.path, self.low / "day" / "x.png")
        self.assertEqual(got.path.read_bytes(), want)
        self.assertEqual(got.path.stat().st_mtime_ns, mt)
        self.assertFalse(src.exists())

    def test_an_identical_file_already_in_the_mirror_just_removes_the_drive_png(self):
        src = self._drive_png()
        dst = self.low / "day" / "x.png"
        dst.parent.mkdir(parents=True)
        dst.write_bytes(src.read_bytes())
        _touch(dst, 1_600_000_000.0)
        got = imgio.stash_lossless(src)
        self.assertEqual(got, (dst, "duplicate"))
        self.assertFalse(src.exists())
        self.assertEqual(dst.stat().st_mtime, 1_600_000_000.0)      # the mirror file was not touched

    def test_a_different_file_in_the_mirror_is_never_overwritten(self):
        src = self._drive_png(seed=1)
        dst = self.low / "day" / "x.png"
        dst.parent.mkdir(parents=True)
        _png(dst, (np.random.default_rng(2).random((24, 32, 3)) * 60000).astype(np.uint16))   # a newer, different render
        mirror_bytes, mirror_t = dst.read_bytes(), dst.stat().st_mtime_ns
        src_bytes = src.read_bytes()
        self.assertNotEqual(src_bytes, mirror_bytes)
        got = imgio.stash_lossless(src)
        self.assertEqual(got.outcome, "superseded")
        self.assertEqual(got.path, self.low / "_superseded" / "day" / "x.png")
        self.assertEqual(got.path.read_bytes(), src_bytes)
        self.assertFalse(src.exists())
        self.assertEqual(dst.read_bytes(), mirror_bytes)
        self.assertEqual(dst.stat().st_mtime_ns, mirror_t)

    def test_a_second_superseded_file_gets_a_numeric_suffix_and_a_rerun_is_idempotent(self):
        mirror = self.low / "day" / "x.png"
        mirror.parent.mkdir(parents=True)
        mirror.write_bytes(b"newest render")
        first = self._drive_png(seed=1)
        first_bytes = first.read_bytes()
        self.assertEqual(imgio.stash_lossless(first).path, self.low / "_superseded" / "day" / "x.png")
        second = self._drive_png(seed=3)
        got = imgio.stash_lossless(second)
        self.assertEqual(got.path, self.low / "_superseded" / "day" / "x_2.png")
        self.assertEqual((self.low / "_superseded" / "day" / "x.png").read_bytes(), first_bytes)
        again = self._drive_png(seed=1)                                # the first render turns up on Drive again
        self.assertEqual(imgio.stash_lossless(again), (self.low / "_superseded" / "day" / "x.png", "superseded"))
        self.assertFalse(again.exists())
        self.assertFalse((self.low / "_superseded" / "day" / "x_3.png").exists())

    def test_the_copy_path_verifies_and_keeps_the_mtime(self):
        src = self._drive_png()
        want, mt = src.read_bytes(), src.stat().st_mtime_ns
        real, calls = os.replace, []

        def replace(a, b):
            calls.append((Path(a).name, Path(b).name))
            if len(calls) == 1:
                raise OSError("not the same volume")
            return real(a, b)
        with mock.patch("os.replace", side_effect=replace):
            got = imgio.stash_lossless(src)
        self.assertEqual(calls, [("x.png", "x.png"), ("x.png.part", "x.png")])
        self.assertEqual(got.outcome, "moved")
        self.assertEqual(got.path.read_bytes(), want)
        self.assertEqual(got.path.stat().st_mtime_ns, mt)
        self.assertFalse(src.exists())
        self.assertEqual([p.name for p in got.path.parent.iterdir()], ["x.png"])      # no .part left

    def test_a_copy_that_does_not_match_keeps_the_source_and_leaves_no_part(self):
        src = self._drive_png()
        want = src.read_bytes()
        real_copy = imgio.shutil.copyfile

        def bad_copy(a, b):
            real_copy(a, b)
            Path(b).write_bytes(b"truncated")
            return b
        with mock.patch("os.replace", side_effect=OSError("no")), mock.patch.object(imgio.shutil, "copyfile", bad_copy):
            with self.assertRaises(OSError):
                imgio.stash_lossless(src)
        self.assertEqual(src.read_bytes(), want)
        self.assertFalse((self.low / "day" / "x.png").exists())
        self.assertFalse((self.low / "day" / "x.png.part").exists())

    def test_a_path_outside_results_raises_and_is_left_alone(self):
        other = _png(self.d / "elsewhere" / "x.png", self.a)
        with self.assertRaises(ValueError):
            imgio.stash_lossless(other)
        self.assertTrue(other.exists())
        self.assertFalse(self.low.exists())

    def test_a_missing_source_raises(self):
        with self.assertRaises(FileNotFoundError):
            imgio.stash_lossless(self.res / "day" / "gone.png")


class TestSheetFreshness(_Tree):
    def test_up_to_date_reads_the_mtime_of_a_png_that_only_exists_in_the_mirror(self):
        orig = self.res / "day" / "orig.jpg"
        imgio.write_final(self.res / "day" / "orig", self.a, png=False, heic=False)
        mirror = _png(self.low / "day" / "x_v7.png", self.a)           # no PNG and no jpg on Drive
        photos = [{"name": "x", "original": str(orig), "ours": {"v7": str(self.res / "day" / "x_v7.png")}}]
        sig = sheet._signature(photos, ())
        html, jpg = self.d / "s.html", self.d / "s.jpg"
        html.write_text(f"<!-- sheet-signature {sig} -->", encoding="utf-8")
        jpg.write_bytes(b"jpg")
        for f in (orig, html, jpg):
            _touch(f, 1_700_000_000.0)
        _touch(mirror, 1_700_000_000.0 - 100)
        self.assertTrue(sheet._up_to_date(html, jpg, photos, sig))
        _touch(mirror, 1_700_000_000.0 + 100)                            # a newer lossless PNG makes the sheet stale
        self.assertFalse(sheet._up_to_date(html, jpg, photos, sig))


if __name__ == "__main__":
    unittest.main()

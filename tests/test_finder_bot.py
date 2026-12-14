"""Tests for the finder bot (issue #18): the search core with fake downloads, the rate limits with a fake clock,
the line bank against its cases, and picture gathering from fake Discord messages. No network, no Discord.

    .venv/Scripts/python.exe -I tests/test_finder_bot.py
"""

import datetime
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from test_find_web_originals import KEY, FakeHttp, jpeg, png, resize, scene, web_answer  # noqa: E402

from bot import finder_bot as B  # noqa: E402
from bot import finder_core as C  # noqa: E402
from bot.limits import Limits, State, human_wait  # noqa: E402
from bot.lines import CASES, Lines, load_bank, placeholders  # noqa: E402


class Tmp:
    def __init__(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name)
        self.key_file = self.root / "vision-key"
        self.key_file.write_text(KEY)
        self.data = self.root / "finder"

    def finder(self, http, **kw):
        kw.setdefault("pause", 0)
        return C.Finder(self.data, self.key_file, http=http, log=lambda *_: None, **kw)

    def calls(self):
        return C.W.calls_this_month(C.W.counter_file(self.key_file))

    def close(self):
        self.t.cleanup()


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.d = Tmp()
        self.big = scene(1200, 1600)
        self.mine = jpeg(resize(self.big, 600, 800), 60)   # a friend's squashed copy

    def tearDown(self):
        self.d.close()

    def test_bigger_copy(self):
        url = "https://example.com/full.jpg"
        http = FakeHttp(web_answer(url), {url: jpeg(self.big, 95)})
        r = self.d.finder(http).find(self.mine, "pic.jpg")
        self.assertEqual(r.case, C.BIGGER)
        self.assertTrue(r.searched)
        self.assertEqual(r.facts["direct"], url)
        self.assertEqual(r.facts["times"], "4")
        self.assertEqual(self.d.calls(), 1)
        self.assertIn("1200x1600", C.facts_block(r))

    def test_same_picture_asked_again_is_free(self):
        url = "https://example.com/full.jpg"
        http = FakeHttp(web_answer(url), {url: jpeg(self.big, 95)})
        f = self.d.finder(http)
        f.find(self.mine, "pic.jpg")
        r = f.find(self.mine, "other-name.jpg")
        self.assertEqual(r.case, C.BIGGER)
        self.assertEqual(r.prefixes, ["cache_hit"])
        self.assertFalse(r.searched)
        self.assertEqual(self.d.calls(), 1)

    def test_already_the_biggest(self):
        url = "https://example.com/small.jpg"
        http = FakeHttp(web_answer(url), {url: jpeg(resize(self.big, 400, 533), 90)})
        r = self.d.finder(http).find(self.mine)
        self.assertEqual(r.case, C.ALREADY)

    def test_upscale_of_a_small_copy_isnt_bigger(self):
        url = "https://example.com/upscaled.jpg"
        import io
        import numpy as np
        from PIL import Image
        theirs = np.asarray(Image.open(io.BytesIO(self.mine)).convert("RGB"))
        fake = jpeg(resize(theirs, 1200, 1600), 92)   # someone blew up this exact squashed copy
        http = FakeHttp(web_answer(url), {url: fake})
        r = self.d.finder(http).find(self.mine)
        self.assertEqual(r.case, C.ALREADY)

    def test_no_copies(self):
        r = self.d.finder(FakeHttp(web_answer())).find(self.mine)
        self.assertEqual(r.case, C.NO_COPIES)

    def test_different_pictures_only(self):
        url = "https://example.com/other.jpg"
        http = FakeHttp(web_answer(url), {url: jpeg(scene(1200, 1600, seed=9), 95)})
        self.assertEqual(self.d.finder(http).find(self.mine).case, C.NO_COPIES)

    def test_dead_links(self):
        url = "https://example.com/gone.jpg"
        r = self.d.finder(FakeHttp(web_answer(url))).find(self.mine)
        self.assertEqual(r.case, C.DEAD)

    def test_only_on_instagram(self):
        ans = web_answer(pages=[{"url": "https://www.instagram.com/p/abc/"}])
        r = self.d.finder(FakeHttp(ans)).find(self.mine)
        self.assertEqual(r.case, C.LOCKED)
        self.assertEqual(r.facts["site"], "instagram")
        self.assertIn("instagram.com/p/abc", C.facts_block(r))

    def test_weibo_copy_gets_attached(self):
        url = "https://wx1.sinaimg.cn/large/abc.jpg"
        http = FakeHttp(web_answer(url), {url: jpeg(self.big, 95)})
        r = self.d.finder(http).find(self.mine)
        self.assertEqual(r.case, C.BIGGER)
        self.assertIsNotNone(r.attach)
        self.assertIn("won't open on its own", C.facts_block(r))

    def test_x_named_file_skips_the_search(self):
        orig = "https://pbs.twimg.com/media/HPxOUhqagAAqz_t?format=jpg&name=orig"
        http = FakeHttp(web_answer(), {orig: jpeg(self.big, 95)})
        r = self.d.finder(http).find(self.mine, "HPxOUhqagAAqz_t.jpg")
        self.assertEqual(r.case, C.BIGGER)
        self.assertEqual(r.prefixes, ["x_free"])
        self.assertFalse(r.searched)
        self.assertEqual(http.posts, [])
        self.assertEqual(self.d.calls(), 0)

    def test_x_copy_the_same_size_as_yours_still_gets_searched(self):
        # Beta, 2026-12-04: X's orig was 2203x2748 like his, and the bot said "already max size" without searching
        orig = "https://pbs.twimg.com/media/HYjFwPfWoAAloKx?format=jpg&name=orig"
        mine = jpeg(resize(self.big, 600, 800), 95)
        fansite = "https://fansite.example/full.jpg"
        http = FakeHttp(web_answer(fansite, orig), {orig: jpeg(resize(self.big, 600, 800), 95),
                                                    fansite: jpeg(self.big, 95)})
        r = self.d.finder(http).find(mine, "HYjFwPfWoAAloKx.jpg")
        self.assertEqual(r.case, C.BIGGER)
        self.assertEqual(r.facts["direct"], fansite)
        self.assertTrue(r.searched)
        self.assertNotIn("x_free", r.prefixes)
        self.assertEqual(self.d.calls(), 1)

    def test_x_copy_stands_when_the_search_finds_nothing_bigger(self):
        orig = "https://pbs.twimg.com/media/HYjFwPfWoAAloKx?format=jpg&name=orig"
        mine = jpeg(resize(self.big, 600, 800), 95)
        http = FakeHttp(web_answer(orig), {orig: jpeg(resize(self.big, 600, 800), 95)})
        r = self.d.finder(http).find(mine, "HYjFwPfWoAAloKx.jpg")
        self.assertEqual(r.case, C.ALREADY)
        self.assertTrue(r.searched)
        self.assertEqual(r.facts["copies"], 1)   # X's copy counted once, not again when Google lists it

    def test_x_copy_answers_when_the_month_is_used_up(self):
        counter = C.W.counter_file(self.d.key_file)
        for _ in range(3):
            C.W.add_call(counter)
        orig = "https://pbs.twimg.com/media/HYjFwPfWoAAloKx?format=jpg&name=orig"
        mine = jpeg(resize(self.big, 600, 800), 95)
        http = FakeHttp(web_answer(), {orig: jpeg(resize(self.big, 600, 800), 95)})
        r = self.d.finder(http, stop=3).find(mine, "HYjFwPfWoAAloKx.jpg")
        self.assertEqual(r.case, C.ALREADY)
        self.assertEqual(r.prefixes, ["x_free"])
        self.assertFalse(r.searched)

    def test_a_bigger_blown_up_copy_is_owned_up_to(self):
        # Beta, 2026-12-04: X's 2203x2748 lost to reddit's 1642x2048 as blown up, and the reply never said so
        import io
        import numpy as np
        from PIL import Image
        theirs = np.asarray(Image.open(io.BytesIO(self.mine)).convert("RGB"))
        fake, real = "https://example.com/upscaled.jpg", "https://example.com/real.jpg"
        http = FakeHttp(web_answer(fake, real), {fake: jpeg(resize(theirs, 1200, 1600), 92),
                                                 real: jpeg(resize(self.big, 900, 1200), 95)})
        r = self.d.finder(http).find(self.mine)
        self.assertEqual((r.case, r.facts["direct"]), (C.BIGGER, real))
        self.assertEqual(r.facts["passed_over"]["url"], fake)
        self.assertIn("1200x1600 too, but it looks blown up", C.facts_block(r))

    def test_free_x_answer_offers_roulette(self):
        orig = "https://pbs.twimg.com/media/HPxOUhqagAAqz_t?format=jpg&name=orig"
        http = FakeHttp(web_answer(), {orig: jpeg(resize(self.big, 900, 1200), 95)})
        r = self.d.finder(http).find(self.mine, "HPxOUhqagAAqz_t.jpg")
        self.assertTrue(r.facts.get("x_unsearched"))
        again = self.d.finder(http).find(self.mine, "HPxOUhqagAAqz_t.jpg")   # still offered on a cache hit
        self.assertEqual(again.prefixes, ["cache_hit"])
        self.assertTrue(again.facts.get("x_unsearched"))

    def test_roulette_win(self):
        orig = "https://pbs.twimg.com/media/HPxOUhqagAAqz_t?format=jpg&name=orig"
        fansite = "https://fansite.example/full.jpg"
        http = FakeHttp(web_answer(fansite, orig), {orig: jpeg(resize(self.big, 900, 1200), 95),
                                                    fansite: jpeg(self.big, 95)})
        f = self.d.finder(http)
        self.assertTrue(f.find(self.mine, "HPxOUhqagAAqz_t.jpg").facts.get("x_unsearched"))
        r = f.find(self.mine, "HPxOUhqagAAqz_t.jpg", spin=True)
        self.assertEqual((r.case, r.facts["direct"], r.facts["beat_x"]), (C.BIGGER, fansite, True))
        self.assertTrue(r.searched)
        self.assertEqual(self.d.calls(), 1)
        after = f.find(self.mine, "HPxOUhqagAAqz_t.jpg")              # the cache now has the searched answer
        self.assertEqual(after.facts["direct"], fansite)
        self.assertFalse(after.facts.get("x_unsearched"))

    def test_roulette_after_a_cache_hit_on_a_pasted_copy(self):
        # the same bytes pasted as "image.png" hit the cache, which still offers roulette; the bot passes X's link
        orig = "https://pbs.twimg.com/media/HPxOUhqagAAqz_t?format=jpg&name=orig"
        fansite = "https://fansite.example/full.jpg"
        http = FakeHttp(web_answer(fansite, orig), {orig: jpeg(resize(self.big, 900, 1200), 95),
                                                    fansite: jpeg(self.big, 95)})
        f = self.d.finder(http)
        first = f.find(self.mine, "HPxOUhqagAAqz_t.jpg")
        again = f.find(self.mine, "image.png")
        self.assertTrue(again.facts.get("x_unsearched"))
        r = f.find(self.mine, "image.png", again.facts["direct"], spin=True)
        self.assertEqual((r.case, r.facts["direct"], r.facts["beat_x"]), (C.BIGGER, fansite, True))
        self.assertEqual(first.facts["direct"], orig)

    def test_roulette_without_xs_copy_searches_nothing(self):
        http = FakeHttp(web_answer("https://fansite.example/full.jpg"))      # X 404s
        r = self.d.finder(http).find(self.mine, "HPxOUhqagAAqz_t.jpg", spin=True)
        self.assertEqual(r.case, C.SEARCH_DOWN)
        self.assertFalse(r.searched)
        self.assertEqual(self.d.calls(), 0)

    def test_a_same_size_repost_doesnt_win_roulette(self):
        orig = "https://pbs.twimg.com/media/HPxOUhqagAAqz_t?format=jpg&name=orig"
        repost = "https://fansite.example/repost.png"
        http = FakeHttp(web_answer(repost, orig), {orig: jpeg(self.big, 80), repost: png(self.big)})
        r = self.d.finder(http).find(self.mine, "HPxOUhqagAAqz_t.jpg", spin=True)
        self.assertFalse(r.facts["beat_x"])

    def test_roulette_loss(self):
        orig = "https://pbs.twimg.com/media/HPxOUhqagAAqz_t?format=jpg&name=orig"
        smaller = "https://fansite.example/small.jpg"
        http = FakeHttp(web_answer(smaller, orig), {orig: jpeg(self.big, 95),
                                                    smaller: jpeg(resize(self.big, 900, 1200), 95)})
        r = self.d.finder(http).find(self.mine, "HPxOUhqagAAqz_t.jpg", spin=True)
        self.assertEqual((r.case, r.facts["direct"], r.facts["beat_x"]), (C.BIGGER, orig, False))
        self.assertTrue(r.searched)

    def test_month_used_up(self):
        counter = C.W.counter_file(self.d.key_file)
        for _ in range(3):
            C.W.add_call(counter)
        r = self.d.finder(FakeHttp(web_answer()), stop=3).find(self.mine)
        self.assertEqual(r.case, C.MONTH_GONE)
        self.assertEqual(self.d.calls(), 3)

    def test_bad_key_is_search_dead_and_server_error_is_search_down(self):
        dead = self.d.finder(FakeHttp({"error": {"message": "API key not valid"}}, status=400)).find(self.mine)
        self.assertEqual(dead.case, C.SEARCH_DEAD)
        self.assertNotIn(KEY, dead.detail)
        down = self.d.finder(FakeHttp({"error": {"message": "backend"}}, status=503)).find(jpeg(self.big, 50))
        self.assertEqual(down.case, C.SEARCH_DOWN)

    def test_missing_key(self):
        self.d.key_file.unlink()
        self.assertEqual(self.d.finder(FakeHttp()).find(self.mine).case, C.SEARCH_DEAD)

    def test_not_a_photo_and_broken_file(self):
        f = self.d.finder(FakeHttp())
        self.assertEqual(f.find(b"this is a text file, not a picture").case, C.NOT_A_PHOTO)
        self.assertEqual(f.find(self.mine[:200]).case, C.UNREADABLE)

    def test_png_from_a_friend(self):
        url = "https://example.com/full.jpg"
        http = FakeHttp(web_answer(url), {url: jpeg(self.big, 95)})
        r = self.d.finder(http).find(png(resize(self.big, 600, 800)))
        self.assertEqual(r.case, C.BIGGER)

    def test_deadline_before_any_download_is_a_timeout(self):
        url = "https://example.com/full.jpg"
        ticks = iter([0, 1000, 1000, 1000])
        f = self.d.finder(FakeHttp(web_answer(url), {url: jpeg(self.big, 95)}), clock=lambda: next(ticks))
        self.assertEqual(f.find(self.mine).case, C.TIMEOUT)


def beach(people, w=1200, h=900, seed=3):
    """A made-up frame of a shoot: the same backdrop every time, with `people` (x, y fractions) in front of it."""
    import cv2
    img = scene(w, h, seed=seed)
    for fx, fy in people:
        cv2.ellipse(img, (int(w * fx), int(h * fy)), (int(w * 0.035), int(h * 0.09)), 0, 0, 360, (8, 8, 16), -1)
        cv2.circle(img, (int(w * fx), int(h * (fy - 0.11))), int(w * 0.022), (8, 8, 16), -1)
    return img


class SameFrameTests(unittest.TestCase):
    """Charles, 2026-12-04: a different frame of the same sunset was upscaled in place of his picture."""

    def verdict(self, mine, other):
        a, b = C.W.grey(Image_of(mine)), C.W.grey(Image_of(other))
        m = C.W.match(a, b)
        return "no match" if m is None else C.content_differs(a, b, m)

    def test_true_copies_are_the_same_photo(self):
        base = beach([(0.45, 0.8), (0.65, 0.82)])
        for name, other in (("2x", resize(base, 2400, 1800)), ("small", resize(base, 600, 450)),
                            ("recompressed", base)):
            self.assertIsNone(self.verdict(base, other), name)

    def test_a_logo_or_caption_on_the_border_is_still_the_same_photo(self):
        import cv2
        base = beach([(0.45, 0.8), (0.65, 0.82)])
        marked = resize(base, 2400, 1800).copy()
        cv2.rectangle(marked, (1900, 1700), (2350, 1780), (250, 250, 250), -1)          # bottom right corner
        self.assertIsNone(self.verdict(base, marked))
        barred = resize(base, 2400, 1800).copy()
        cv2.rectangle(barred, (0, 1750), (2400, 1800), (0, 0, 0), -1)                    # a caption bar along the bottom
        self.assertIsNone(self.verdict(base, barred))

    def test_a_filter_or_crop_is_still_the_same_photo(self):
        import numpy as np
        base = beach([(0.45, 0.8), (0.65, 0.82)])
        big = resize(base, 2400, 1800).astype(np.float32) / 255
        toned = (np.clip(big ** 0.7 * 1.1 - 0.05, 0, 1) * 255).astype(np.uint8)
        self.assertIsNone(self.verdict(base, toned))
        h, w = big.shape[:2]
        y, x = np.mgrid[0:h, 0:w]
        vig = 1 - 0.4 * np.clip(np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) - 0.35, 0, 1)
        self.assertIsNone(self.verdict(base, (big * vig[..., None] * 255).astype(np.uint8)))
        self.assertIsNone(self.verdict(base, resize(base[54:846, 72:1128], 1800, 1350)))     # cropped 6%

    def test_another_frame_of_the_shoot_is_not(self):
        mine = beach([(0.45, 0.8), (0.65, 0.82)])
        sibling = beach([(0.38, 0.78), (0.70, 0.84)])                  # same backdrop, the people moved
        why = self.verdict(mine, resize(sibling, 2400, 1800))
        self.assertIn("another frame", why)
        self.assertIn("another frame", self.verdict(mine, sibling))

    def test_a_moved_subject_in_the_middle_is_not(self):
        mine = beach([(0.45, 0.5)])
        self.assertIn("another frame", self.verdict(mine, beach([(0.55, 0.5)])))

    def frames(self):
        mine_arr = beach([(0.45, 0.8), (0.65, 0.82)])
        other_arr = beach([(0.38, 0.78), (0.70, 0.84)])             # the same shoot, the people moved
        return mine_arr, other_arr

    def test_only_another_frame_is_offered_with_a_heads_up(self):
        d = Tmp()
        self.addCleanup(d.close)
        mine_arr, other_arr = self.frames()
        mine = jpeg(resize(mine_arr, 600, 450), 75)
        url = "https://example.com/other-frame.jpg"
        r = d.finder(FakeHttp(web_answer(url), {url: jpeg(resize(other_arr, 1800, 1350), 92)})).find(mine)
        self.assertEqual(r.case, C.BIGGER)                              # a bigger picture, offered, not hidden
        self.assertTrue(r.facts["near"])
        self.assertFalse(r.facts["exact_is_biggest"])
        self.assertEqual(r.facts["direct"], url)
        block = C.facts_block(r)
        self.assertIn("-# heads up: this isn't your exact picture", block)
        self.assertNotIn("already the biggest of its own frame", block)

    def test_an_exact_better_copy_beats_another_frame_and_gets_no_heads_up(self):
        d = Tmp()
        self.addCleanup(d.close)
        mine_arr, other_arr = self.frames()
        other, real = "https://example.com/other-frame.jpg", "https://example.com/real.jpg"
        http = FakeHttp(web_answer(other, real), {other: jpeg(resize(other_arr, 2400, 1800), 92),
                                                  real: jpeg(resize(mine_arr, 1800, 1350), 92)})
        r = d.finder(http).find(jpeg(resize(mine_arr, 600, 451), 75))
        self.assertEqual((r.case, r.facts["direct"]), (C.BIGGER, real))
        self.assertNotIn("near", r.facts)
        self.assertNotIn("heads up", C.facts_block(r))

    def test_when_his_exact_picture_is_already_the_biggest_the_other_frame_still_shows_up(self):
        d = Tmp()
        self.addCleanup(d.close)
        mine_arr, other_arr = self.frames()
        exact_small, other = "https://example.com/small-copy.jpg", "https://example.com/other-frame.jpg"
        http = FakeHttp(web_answer(exact_small, other), {exact_small: jpeg(resize(mine_arr, 400, 300), 85),
                                                         other: jpeg(resize(other_arr, 1800, 1350), 92)})
        r = d.finder(http).find(jpeg(resize(mine_arr, 600, 450), 75))
        self.assertEqual((r.case, r.facts["near"], r.facts["exact_is_biggest"]), (C.BIGGER, True, True))
        self.assertIn("yours is already the biggest of its own frame", C.facts_block(r))

    def test_another_frame_that_isnt_bigger_is_not_offered(self):
        d = Tmp()
        self.addCleanup(d.close)
        mine_arr, other_arr = self.frames()
        url = "https://example.com/small-other-frame.jpg"
        r = d.finder(FakeHttp(web_answer(url), {url: jpeg(resize(other_arr, 400, 300), 85)})).find(
            jpeg(resize(mine_arr, 600, 450), 75))
        self.assertEqual(r.case, C.NO_COPIES)

    def test_the_near_copy_is_saved_and_comes_back_from_the_cache_with_its_heads_up(self):
        d = Tmp()
        self.addCleanup(d.close)
        mine_arr, other_arr = self.frames()
        url = "https://example.com/other-frame.jpg"
        mine = jpeg(resize(mine_arr, 600, 450), 75)
        http = FakeHttp(web_answer(url), {url: jpeg(resize(other_arr, 1800, 1350), 92)})
        d.finder(http).find(mine)
        again = d.finder(http).find(mine)
        self.assertEqual(again.prefixes, ["cache_hit"])
        self.assertIn("heads up", C.facts_block(again))

    def test_answers_saved_before_the_check_are_searched_again(self):
        d = Tmp()
        self.addCleanup(d.close)
        f = d.finder(FakeHttp(web_answer()))
        f.find(jpeg(scene(500, 600, seed=8), 80))
        (meta,) = list((d.data / "cache").glob("*.json"))
        rec = json.loads(meta.read_text())
        self.assertEqual(rec["version"], C.CACHE_VERSION)
        rec.pop("version")                                              # what an answer from before looks like
        rec["case"], rec["facts"] = "bigger", {"direct": "https://example.com/wrong-frame.jpg"}
        meta.write_text(json.dumps(rec))
        r = d.finder(FakeHttp(web_answer())).find(jpeg(scene(500, 600, seed=8), 80))
        self.assertNotEqual(r.prefixes, ["cache_hit"])                  # not served from the old record
        self.assertEqual(r.case, C.NO_COPIES)


def Image_of(arr):
    from PIL import Image
    return Image.fromarray(arr)


class SafeHttpTests(unittest.TestCase):
    def test_private_hosts_are_refused(self):
        self.assertFalse(C.public_host("127.0.0.1"))
        self.assertFalse(C.public_host("localhost"))
        self.assertFalse(C.public_host("192.168.1.10"))
        self.assertFalse(C.public_host(""))
        with self.assertRaises(C.Refused):
            C.SafeHttp().get("http://127.0.0.1:8188/view?filename=x.png", {})

    def test_public_host_check_can_be_swapped_for_tests(self):
        h = C.SafeHttp(host_ok=lambda host: False)
        with self.assertRaises(C.Refused):
            h.get("https://example.com/a.jpg", {})


class LimitTests(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.now = [datetime.datetime(2026, 12, 1, 12, 0).timestamp()]
        self.state = State(Path(self.t.name) / "state.json")
        self.lim = Limits(self.state, {"cooldown_s": 30, "per_user_per_day": 2, "per_server_per_day": 3},
                          owner_id=1, clock=lambda: self.now[0])

    def tearDown(self):
        self.t.cleanup()

    def go(self, uid, charge=True):
        case, fields = self.lim.check(uid)
        if case is None:
            self.lim.started(uid)
            if charge:
                self.lim.charge(uid)
        self.now[0] += 31
        return case, fields

    def test_cooldown(self):
        self.lim.started(5)
        case, fields = self.lim.check(5)
        self.assertEqual(case, "cooldown")
        self.assertEqual(fields["wait"], "30s")
        self.assertEqual(self.lim.check(5, cooldown=False), (None, {}))    # a roulette spin skips it

    def test_a_roulette_spin_still_hits_the_day_cap(self):
        self.go(5)
        self.go(5)
        self.assertEqual(self.lim.check(5, cooldown=False)[0], "user_cap")

    def test_per_person_and_server_caps_and_the_reset(self):
        self.assertIsNone(self.go(5)[0])
        self.assertIsNone(self.go(5)[0])
        case, fields = self.go(5)
        self.assertEqual(case, "user_cap")
        self.assertEqual(fields["used"], 2)
        self.assertIsNone(self.go(6)[0])
        self.assertEqual(self.go(7)[0], "server_cap")
        self.now[0] += 24 * 3600
        self.assertIsNone(self.go(5)[0])

    def test_free_answers_dont_count(self):
        for _ in range(5):
            self.assertIsNone(self.go(5, charge=False)[0])

    def test_refund(self):
        self.go(5)
        self.lim.refund(5)
        self.assertEqual(self.lim.left_today(5), 2)

    def test_owner_skips_caps_and_pause(self):
        for _ in range(5):
            self.assertIsNone(self.go(1)[0])
        self.lim.set_paused(True)
        self.assertIsNone(self.lim.check(1)[0])
        self.assertEqual(self.lim.check(5)[0], "paused")

    def test_state_survives_a_restart(self):
        self.go(5)
        again = Limits(State(self.state.path), {"per_user_per_day": 2}, 1, clock=lambda: self.now[0])
        self.assertEqual(again.left_today(5), 1)

    def test_human_wait(self):
        self.assertEqual(human_wait(5), "5s")
        self.assertEqual(human_wait(125), "2 min")
        self.assertEqual(human_wait(3 * 3600 + 600), "3h 10m")


class LineTests(unittest.TestCase):
    def test_bank_matches_the_cases(self):
        bank = load_bank()
        self.assertEqual(set(bank), set(CASES), "every case needs lines, and no extra cases")
        for case, lines in bank.items():
            allowed = CASES[case][0]
            self.assertTrue(lines, case)
            for line in lines:
                self.assertLessEqual(placeholders(line), allowed, f"{case}: {line}")
                self.assertNotIn("—", line)
                self.assertNotIn("@everyone", line)
                self.assertNotIn("@here", line)
                self.assertNotIn("<@&", line)
                # bot lines stay friendly and never leak internal host names
                self.assertNotRegex(line.lower(), r"\bgpu-host\b", line)
                self.assertLess(len(line), 300, line)

    def test_every_line_once_before_repeats_and_never_twice_in_a_row(self):
        with tempfile.TemporaryDirectory() as d:
            state = State(Path(d) / "state.json")
            lines = Lines({"x": ["a", "b", "c"]}, state, random.Random(3), jitter=False)
            first = [lines.pick("x", 9) for _ in range(3)]
            self.assertEqual(sorted(first), ["a", "b", "c"])
            picks = first + [lines.pick("x", 9) for _ in range(30)]
            for a, b in zip(picks, picks[1:]):
                self.assertNotEqual(a, b)

    def test_a_line_needing_a_missing_value_is_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            lines = Lines({"x": ["checked {copies} copies", "yours is the biggest"]}, State(Path(d) / "s.json"),
                          jitter=False)
            self.assertEqual({lines.pick("x", 1, copies=None) for _ in range(10)}, {"yours is the biggest"})
            self.assertIn("checked 3 copies", {lines.pick("x", 1, copies=3) for _ in range(10)})

    def test_catchphrases_cool_down_across_cases(self):
        bank = {"a": ["serving the politburo again", "plain line one"],
                "b": ["the politburo thanks you", "plain line two", "plain line three"],
                "c": ["politburo politburo", "another plain one"]}
        with tempfile.TemporaryDirectory() as d:
            lines = Lines(bank, State(Path(d) / "s.json"), random.Random(1), jitter=False)
            got = [lines.pick(case, 1) for case in ("a", "b", "c")]
            self.assertLessEqual(sum("politburo" in g for g in got), 1, got)

    def test_a_person_doesnt_see_a_line_again_soon(self):
        bank = {"x": [f"line {n}" for n in range(12)]}
        with tempfile.TemporaryDirectory() as d:
            lines = Lines(bank, State(Path(d) / "s.json"), random.Random(5), jitter=False)
            picks = [lines.pick("x", 7) for _ in range(30)]
            for n in range(len(picks) - 10):
                self.assertNotIn(picks[n], picks[n + 1:n + 10])

    def test_humanize_never_touches_placeholders(self):
        rng = random.Random(0)
        for _ in range(300):
            out = B.core and __import__("bot.lines", fromlist=["humanize"]).humanize(
                "you got {times}x off {site} lmao {user} your folder 💀", rng)
            for ph in ("{times}", "{site}", "{user}"):
                self.assertIn(ph, out)

    def test_fills_placeholders_and_blanks_missing_ones(self):
        with tempfile.TemporaryDirectory() as d:
            lines = Lines({"x": ["{times}x for {user} {site}"]}, State(Path(d) / "s.json"), jitter=False)
            self.assertEqual(lines.pick("x", 1, user="han", times="2.5"), "2.5x for han")


def msg(attachments=(), embeds=(), snapshots=()):
    return SimpleNamespace(attachments=list(attachments), embeds=list(embeds), message_snapshots=list(snapshots))


def att(name, ct):
    return SimpleNamespace(filename=name, content_type=ct, url=f"https://cdn.discordapp.com/attachments/1/2/{name}")


def emb(kind, url, proxy, image=True):
    img = SimpleNamespace(url=url, proxy_url=proxy)
    none = SimpleNamespace(url=None, proxy_url=None)
    return SimpleNamespace(type=kind, url=url, image=img if image else none, thumbnail=none if image else img)


class PictureTests(unittest.TestCase):
    def test_attachments_previews_and_forwards(self):
        tweet = emb("rich", "https://pbs.twimg.com/media/HPxOUhqagAAqz_t.jpg",
                    "https://media.discordapp.net/external/abc/https/pbs.twimg.com/media/HPxOUhqagAAqz_t.jpg")
        fwd = SimpleNamespace(attachments=[att("fwd.png", "image/png")], embeds=[])
        pics, other = B.pictures_in(msg([att("a.jpg", "image/jpeg"), att("clip.mp4", "video/mp4")], [tweet], [fwd]))
        self.assertEqual([p.name for p in pics], ["a.jpg", "HPxOUhqagAAqz_t.jpg", "fwd.png"])
        self.assertEqual(other, 1)
        self.assertTrue(pics[1].source_url.startswith("https://pbs.twimg.com/"))

    def test_typed_links_are_never_fetched(self):
        # a preview whose proxy isn't Discord's CDN, and a raw link with no preview, both give nothing
        bad = emb("image", "http://127.0.0.1:8188/view?x.png", "http://127.0.0.1:8188/view?x.png", image=False)
        pics, _ = B.pictures_in(msg(embeds=[bad]))
        self.assertEqual(pics, [])

    def test_videos_and_svgs_arent_photos(self):
        pics, other = B.pictures_in(msg([att("logo.svg", "image/svg+xml")], [emb("gifv", "u", "p")]))
        self.assertEqual((pics, other), ([], 2))


class ChannelModeTests(unittest.TestCase):
    CFG = {"skip_channels": [100], "allowed_channels": []}

    def test_the_forum_and_its_posts_are_the_temple(self):
        self.assertEqual(B.channel_mode(self.CFG, SimpleNamespace(id=100, parent_id=None)), "temple")
        self.assertEqual(B.channel_mode(self.CFG, SimpleNamespace(id=555, parent_id=100)), "temple")

    def test_everywhere_else_answers_unless_a_list_is_set(self):
        self.assertEqual(B.channel_mode(self.CFG, SimpleNamespace(id=200, parent_id=None)), "answer")
        cfg = {"skip_channels": [100], "allowed_channels": [300]}
        self.assertEqual(B.channel_mode(cfg, SimpleNamespace(id=200, parent_id=None)), "ignore")
        self.assertEqual(B.channel_mode(cfg, SimpleNamespace(id=301, parent_id=300)), "answer")

    def test_example_config_loads_and_respects_protected_forums(self):
        cfg = B.load_config(B.CONFIG.with_name("config.example.json"))
        self.assertIsInstance(cfg, dict)
        cfg["skip_channels"] = [999]
        forum = SimpleNamespace(id=999, parent_id=None)
        self.assertEqual(B.channel_mode(cfg, forum), "temple")


class StatusTests(unittest.TestCase):
    """One status message per request, edited in place (Charles, 2026-12-05: "the processing messages are spamming")."""

    def channel(self, log):
        class Sent:
            def __init__(self, text):
                self.text = text

            async def edit(self, content=None, **k):
                log.append(("edit", content))

        async def post(text, view=None):
            log.append(("post", text))
            return Sent(text)

        return post

    def test_lines_collapse_into_one_message(self):
        import asyncio
        log = []
        st = B.Status(None, self.channel(log), None, log=lambda *a: None)
        st.multi = True

        async def run():
            st.head = "-# on 1 of 3"
            await st.flush()                     # the passing state alone never makes a (pinging) message
            self.assertEqual(log, [])
            await st.put(1, "not_kpop roast")
            await st.put(2, "no copies roast https://example.com/x")
            st.line(3, "posted: https://discord.com/channels/1/2/3", keep_links=True)
            await st.finish()

        asyncio.run(run())
        self.assertEqual([k for k, _ in log], ["post", "edit", "edit"])
        final = log[-1][1]
        self.assertIn("**1** \u00b7 not_kpop roast", final)
        self.assertIn("**2** \u00b7 no copies roast", final)
        self.assertNotIn("example.com", final)                              # links stay out of the collapsed view
        self.assertIn("https://discord.com/channels/1/2/3", final)           # except the jump to his result
        self.assertNotIn("on 1 of 3", final)                                 # the passing state is gone at the end

    def test_an_expired_private_message_moves_to_the_channel_with_everything(self):
        import asyncio
        log = []

        class Gone:
            dropped = False

            async def note(self, text, view=None):
                log.append(("private", text))
                return len([k for k, _ in log if k == "private"]) < 2      # Discord stops taking edits

            async def drop(self):
                Gone.dropped = True

        st = B.Status(Gone(), self.channel(log), None, log=lambda *a: None)
        st.multi = True

        async def run():
            await st.put(1, "first")
            await st.put(2, "second")

        asyncio.run(run())
        self.assertEqual([k for k, _ in log], ["private", "private", "post"])
        self.assertIn("first", log[-1][1])
        self.assertIn("second", log[-1][1])
        self.assertIsNone(st.private)

    def test_a_private_message_with_nothing_to_say_is_deleted(self):
        import asyncio

        class P:
            dropped = False

            async def note(self, text, view=None):
                return True

            async def drop(self):
                P.dropped = True

        st = B.Status(P(), None, None)
        st.head = "grabbing..."
        asyncio.run(st.finish())
        self.assertTrue(P.dropped)

    def test_ten_long_lines_still_fit_one_message(self):
        st = B.Status()
        st.multi = True
        for n in range(1, 11):
            st.line(n, "x" * 500)
        self.assertLessEqual(len(st.render()), 2000)
        self.assertIn("**10**", st.render())                                 # the newest ones are kept


class UncappedTests(unittest.TestCase):
    def test_a_day_cap_of_0_means_none_and_the_month_still_stops_it(self):
        from bot.limits import Limits, State, UNCAPPED
        with tempfile.TemporaryDirectory() as d:
            lim = Limits(State(Path(d) / "s.json"), {"per_user_per_day": 0, "per_server_per_day": 0, "cooldown_s": 0}, 1)
            self.assertTrue(lim.uncapped)
            for _ in range(50):
                lim.charge(2)
            self.assertEqual(lim.check(2), (None, {}))
            bot = B.FinderBot.__new__(B.FinderBot)
            bot.limits, bot.finder, bot.owner_id = lim, SimpleNamespace(months_left=lambda: 300, stop=900), 1
            self.assertEqual(bot.left_today(2), 300)                     # what's left of the month, never a billion
            self.assertEqual(bot.quota_footer(SimpleNamespace(id=2)), "\n-# no daily cap rn \u00b7 month 300 of 900")
            capped = Limits(State(Path(d) / "t.json"), {"per_user_per_day": 10, "per_server_per_day": 30}, 1)
            self.assertFalse(capped.uncapped)
            self.assertLess(capped.per_user, UNCAPPED)


class PersonGateTests(unittest.TestCase):
    def prompts(self, d):
        import numpy as np
        f = Path(d) / "p.npz"
        # two person descriptions on axes 0 and 1, two other descriptions on axes 2 and 3
        np.savez(f, vectors=np.eye(4, dtype=np.float32), labels=np.array(["a woman", "a back view", "food", "a meme"]),
                 is_person=np.array([True, True, False, False]))
        return f

    def test_a_picture_the_encoder_calls_a_person_is_one(self):
        import io
        import numpy as np
        from PIL import Image
        from bot.person_gate import PersonGate
        buf = io.BytesIO()
        Image.new("RGB", (60, 90), (200, 100, 50)).save(buf, "JPEG")
        with tempfile.TemporaryDirectory() as d:
            f = self.prompts(d)
            toward = lambda axis: (lambda x: np.tile(np.eye(4, dtype=np.float32)[axis], (len(x), 1)))
            back = PersonGate(prompts=f, encoder=toward(1), log=lambda *_: None).check(buf.getvalue())
            self.assertEqual((back.on, back.person, back.best), (True, True, "a back view"))
            meme = PersonGate(prompts=f, encoder=toward(3), log=lambda *_: None).check(buf.getvalue())
            self.assertEqual((meme.on, meme.person, meme.best), (True, False, "a meme"))
            self.assertFalse(PersonGate(prompts=f, encoder=toward(3), log=lambda *_: None).check(b"not a picture").person)

    def test_without_the_weights_it_is_off_and_says_no_person(self):
        from bot.person_gate import PersonGate
        g = PersonGate(weights=Path("/nope/ViT-B-32.pt"), prompts=Path("/nope/p.npz"), log=lambda *_: None)
        r = g.check(b"x")
        self.assertEqual((r.on, r.person), (False, False))

    def test_a_tall_picture_is_looked_at_top_middle_and_bottom(self):
        from PIL import Image
        from bot.person_gate import views_of
        self.assertEqual(len(views_of(Image.new("RGB", (100, 300)))), 4)   # three crops and the whole picture
        self.assertEqual(len(views_of(Image.new("RGB", (100, 100)))), 2)


class FaceGateTests(unittest.TestCase):
    def test_no_face_and_strayed(self):
        from bot.face_gate import GateResult
        self.assertFalse(GateResult(False).no_face)                       # gate off: nothing is refused
        self.assertFalse(GateResult(False).strayed)                       # and nobody gets roasted
        self.assertTrue(GateResult(True, 0).no_face)                      # a meme, or a back view
        self.assertFalse(GateResult(True, 0).no_person)                   # the person check hasn't said: it searches
        self.assertTrue(GateResult(True, 0, person=False).no_person)      # no face and no person: refused, free
        self.assertFalse(GateResult(True, 0, person=True).no_person)      # a back view or a side profile: 1x
        self.assertTrue(GateResult(True, 0, person=True).no_face)
        self.assertFalse(GateResult(False).no_person)
        self.assertFalse(GateResult(True, 1, "Epsilon", 0.71).strayed)       # one of the five
        self.assertTrue(GateResult(True, 2, None, 0.18).strayed)          # someone else: roasted, same cost

    def test_a_bigger_copy_that_was_turned_down_says_why(self):
        r = C.Result(C.ALREADY, {"old_w": 1086, "old_h": 1563, "new_w": 1260, "new_h": 1662, "new_mb": "0.3",
                                 "site": "twitter", "direct": "https://pbs.twimg.com/media/x?name=orig", "page": "",
                                 "why": "1.35x the pixels but blown up from a small copy (detail 0.89)"})
        block = C.facts_block(r)
        self.assertIn("bigger on paper, but it's just a blown-up copy", block)
        self.assertIn("yours is 1086x1563", block)

    def test_gate_is_off_without_models(self):
        from bot.face_gate import FaceGate
        with tempfile.TemporaryDirectory() as d:
            gate = FaceGate(Path(d), Path(d) / "centroids.npz", log=lambda *_: None)
            self.assertFalse(gate.on)
            self.assertFalse(gate.check(jpeg(scene(200, 200), 80)).on)


class EmptyRequestTests(unittest.TestCase):
    def test_which_line_a_request_with_no_picture_gets(self):
        self.assertEqual(B.empty_case(other=1, asked=True), "not_a_photo")
        self.assertEqual(B.empty_case(other=0, asked=True), "not_yet")     # "@bot upscale this"
        self.assertEqual(B.empty_case(other=0, asked=False), "no_image")   # a bare @


class SpottedMemberTests(unittest.TestCase):
    def test_google_labels_name_one_member_or_none(self):
        ans = lambda *names: {"responses": [{"webDetection": {"webEntities": [{"description": n} for n in names]}}]}
        self.assertEqual(C.member_from_labels(ans("GROUP", "Alpha", "K-pop")), "alpha")
        self.assertIsNone(C.member_from_labels(ans("GROUP", "Alpha", "Gamma")))       # several: no guess
        self.assertIsNone(C.member_from_labels(ans("Maren Morris", "Girl")))
        self.assertIsNone(C.member_from_labels(ans("Australia")))                    # "beta" only as a whole word

    def test_face_beats_labels_beats_post_name(self):
        post = SimpleNamespace(name="Epsilon")
        self.assertEqual(B.spotted_member("Gamma", "alpha", post), "gamma")
        self.assertEqual(B.spotted_member(None, "alpha", post), "alpha")
        self.assertEqual(B.spotted_member(None, None, post), "epsilon")
        self.assertIsNone(B.spotted_member(None, None, SimpleNamespace(name="Community archive")))
        self.assertIsNone(B.spotted_member(None, None, None))


class MemberTests(unittest.TestCase):
    def test_a_members_post_names_her(self):
        for name, m in (("Epsilon", "epsilon"), ("Delta", "delta"), ("beta pics", "beta"), ("gamma-fancams", "gamma")):
            self.assertEqual(B.member_for(SimpleNamespace(name=name)), m, name)

    def test_a_general_post_gets_a_random_member(self):
        rng = random.Random(4)
        got = {B.member_for(SimpleNamespace(name="Community archive"), rng) for _ in range(60)}
        self.assertEqual(got, set(B.MEMBERS))
        self.assertIn(B.member_for(SimpleNamespace(name="alpha and epsilon"), rng), B.MEMBERS)


class TrueRoastTests(unittest.TestCase):
    def test_time_zones(self):
        tz, label = B.parse_tz("+8")
        self.assertEqual(label, "UTC+8")
        self.assertEqual(tz.utcoffset(None), datetime.timedelta(hours=8))
        self.assertEqual(B.parse_tz("utc-5")[1], "UTC-5")
        self.assertEqual(B.parse_tz("+5:30")[0].utcoffset(None), datetime.timedelta(hours=5, minutes=30))
        self.assertEqual(B.parse_tz("UTC+9")[1], "UTC+9")
        self.assertEqual(B.tz_from_label("UTC-3:30").utcoffset(None), -datetime.timedelta(hours=3, minutes=30))
        self.assertEqual(B.parse_tz("+20"), (None, None))
        self.assertEqual(B.parse_tz("banana"), (None, None))

    def test_iana_names_read(self):
        tz, label = B.parse_tz("Asia/Manila")
        self.assertEqual(label, "Asia/Manila")
        self.assertEqual(datetime.datetime(2026, 12, 3, tzinfo=tz).utcoffset(), datetime.timedelta(hours=8))
        self.assertEqual(B.tz_from_label("America/Sao_Paulo").utcoffset(datetime.datetime(2026, 12, 3)),
                         -datetime.timedelta(hours=3))

    def test_ordinals_and_ago(self):
        from bot.history import ordinal, human_ago
        self.assertEqual([ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22)],
                         ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd"])
        now = datetime.datetime(2026, 12, 3, 15, 0).timestamp()
        self.assertEqual(human_ago(now - 3600, now), "earlier today")
        self.assertEqual(human_ago(now - 86400, now), "yesterday")
        self.assertEqual(human_ago(now - 3 * 86400, now), "3 days ago")

    def test_history_counts_repeats_pics_and_the_leaderboard(self):
        from bot.history import History
        with tempfile.TemporaryDirectory() as d:
            now = [datetime.datetime(2026, 12, 3, 15, 0).timestamp()]
            h = History(Path(d) / "h.jsonl", clock=lambda: now[0])
            h.record(5, "user_one", "aaa", "gamma", "bigger")
            h.record(5, "user_one", "bbb", "gamma", "bigger")
            h.record(5, "user_one", "ccc", "epsilon", "no_copies")
            h.record(6, "user_two", "aaa", None, "not_kpop")
            self.assertEqual(h.member_count_today(5, "gamma"), 2)
            self.assertEqual(h.last_asked(5, "aaa"), now[0])
            self.assertIsNone(h.last_asked(5, "zzz"))
            board = h.leaderboard(7)
            self.assertEqual((board[0]["name"], board[0]["count"], board[0]["member"], board[0]["member_count"]),
                             ("user_one", 3, "gamma", 2))
            self.assertEqual(board[1]["member"], None)
            again = History(Path(d) / "h.jsonl", clock=lambda: now[0])     # read back from the file
            self.assertEqual(len(again.rows), 4)
            now[0] += 61 * 86400                                            # older than KEEP_DAYS: trimmed
            self.assertEqual(History(Path(d) / "h.jsonl", clock=lambda: now[0]).rows, [])

    def test_openers_are_ranked_and_capped(self):
        got = B.rank_openers(["cache_hit", ("member_spotted", {"member": "epsilon"}), ("late_night", {"time": "3:12am"})])
        self.assertEqual([o[0] if isinstance(o, tuple) else o for o in got], ["late_night", "member_spotted"])


class PickerTests(unittest.TestCase):
    def test_pick_any_mix_then_search(self):
        import asyncio
        import discord

        async def run():
            bot = B.FinderBot.__new__(B.FinderBot)
            bot.discord = discord
            bot.say = lambda case, u, name=None, **k: case
            got, private = [], []

            async def on_pick(chosen, interaction=None):
                got.append(chosen)

            bot.owner_id = 405
            bot.limits = SimpleNamespace(left_today=lambda uid: 3)
            edits = []
            view = bot.picker(SimpleNamespace(id=1), [f"pic{i}" for i in range(10)], on_pick, "which one")
            b = {c.label: c for c in view.children}

            class Resp:
                async def edit_message(self, **k):
                    edits.append(k.get("content"))

                async def send_message(self, *a, **k):
                    private.append(a)

            def press(btn, uid=1):
                return btn.callback(SimpleNamespace(user=SimpleNamespace(id=uid), response=Resp()))

            for label in ("2", "5", "9", "5"):          # 5 on, then off again
                await press(b[label])
            self.assertEqual(view.children[10].label, "search 2")
            self.assertIn("pick_tally", edits[0])            # 1 picked of 3 left
            self.assertIn("1 picked", edits[0])
            self.assertIn("pick_last", edits[2])             # 3 picked of 3 left
            await press(b["7"])
            await press(b["8"])
            self.assertIn("pick_over", edits[-1])            # 4 picked, 3 left
            self.assertIn("up to 3 of ur 3", edits[-1])
            await press(b["7"])
            await press(b["8"])
            await press(b["3"], uid=99)                  # someone else: a private note, nothing picked
            await press(view.children[10])
            return got, private, all(c.disabled for c in view.children)

        got, private, disabled = asyncio.run(run())
        self.assertEqual(got, [["pic1", "pic8"]])
        self.assertEqual(private, [("not_your_pick",)])
        self.assertTrue(disabled)


class PickButtonTests(unittest.TestCase):
    def test_only_the_asker_opens_the_picker_and_it_opens_privately(self):
        import asyncio
        import discord

        async def run():
            bot = B.FinderBot.__new__(B.FinderBot)
            bot.discord = discord
            bot.cfg = {"results_channel": 123}
            bot.owner_id = 405
            bot.limits = SimpleNamespace(left_today=lambda uid: 5)
            bot.say = lambda case, u, name=None, **k: case
            sent = []

            class Resp:
                async def send_message(self, content, **k):
                    sent.append((content, k.get("ephemeral"), k.get("view")))

            async def on_pick(chosen, interaction=None):
                pass

            view = bot.pick_button(SimpleNamespace(id=1), ["a", "b", "c"], on_pick)
            button = view.children[0]
            await button.callback(SimpleNamespace(user=SimpleNamespace(id=99), response=Resp()))   # someone else
            await button.callback(SimpleNamespace(user=SimpleNamespace(id=1), response=Resp()))    # the asker
            return button.label, sent

        label, sent = asyncio.run(run())
        self.assertEqual(label, "pick from 3")
        self.assertEqual(sent[0][:2], ("not_your_pick", True))          # private, and no picker
        self.assertIsNone(sent[0][2])
        self.assertTrue(sent[1][1])                                       # the picker, private
        self.assertEqual([c.label for c in sent[1][2].children], ["1", "2", "3", "search", "all"])


class ResultsChannelTests(unittest.TestCase):
    def make_bot(self, log, cfg):
        import discord
        results = SimpleNamespace(id=500)

        class Msg:
            def __init__(self, channel_id, mid):
                self.channel = SimpleNamespace(id=channel_id)
                self.id = mid
                self.jump_url = f"https://discord.com/channels/1/{channel_id}/{mid}"

            async def forward(self, dest):
                log.append(("forward", self.id, dest.id))
                return Msg(dest.id, 900)

            async def reply(self, content, **k):
                log.append(("reply", self.id, content, k.get("mention_author")))
                return Msg(self.channel.id, 901)

        bot = B.FinderBot.__new__(B.FinderBot)
        bot.discord = discord
        bot.cfg = cfg
        bot.owner_id = 405
        bot.log = lambda *a: None
        bot.client = SimpleNamespace(get_channel=lambda cid: results if cid == 500 else None)
        return bot, Msg, SimpleNamespace(id=1, mention="<@1>")

    def test_nothing_is_forwarded_until_there_is_a_result(self):
        import asyncio
        log = []
        bot, Msg, user = self.make_bot(log, {"results_channel": 500})

        async def run():
            post = bot.results_sender(user, Msg(222, 10))
            self.assertEqual(log, [])                                   # a search with nothing to show posts nothing
            first = await post("found it")
            await post("and another")
            return first

        first = asyncio.run(run())
        self.assertEqual(log[0], ("forward", 10, 500))                  # forwarded once, on the first result
        self.assertEqual(log[1], ("reply", 900, "<@1> found it", False))
        self.assertEqual(log[2], ("reply", 900, "<@1> and another", False))   # the next result goes under the same forward
        self.assertTrue(first.jump_url.endswith("/500/901"))             # the pointer links to the reply

    def test_asked_inside_the_results_channel_replies_to_their_own_message(self):
        import asyncio
        log = []
        bot, Msg, user = self.make_bot(log, {"results_channel": 500})
        asyncio.run(bot.results_sender(user, Msg(500, 11))("found it again"))
        self.assertEqual(log, [("reply", 11, "<@1> found it again", False)])

    def test_no_results_channel_means_answer_in_place(self):
        bot, Msg, user = self.make_bot([], {})
        self.assertIsNone(bot.results_sender(user, Msg(222, 12)))


class SendResultRoutingTests(unittest.TestCase):
    def run_case(self, case, results_gives):
        import asyncio
        bot = B.FinderBot.__new__(B.FinderBot)
        bot.say = lambda c, u, name=None, **k: c
        bot.call_name = lambda u: "nm"
        bot.quota_footer = lambda u: ""
        bot.limits = SimpleNamespace(until_month_end=lambda: "soon")
        seen = []

        async def results(content, files, owner, view=None):
            seen.append("results")
            return results_gives

        async def here(content, files, owner):
            seen.append("here")

        job = SimpleNamespace(user=SimpleNamespace(id=1), prefixes=[], too_many=0, pictures=[1], results=results,
                              send=here)
        r = C.Result(case, {"old_w": 1, "old_h": 1, "old_mb": "0.1", "new_w": 2, "new_h": 2, "new_mb": "0.2",
                            "times": "4", "site": "x", "direct": "https://x/y", "page": "", "copies": 1})
        sent = asyncio.run(bot.send_result(job, r, first=True))
        return seen, sent

    def test_results_go_to_the_results_channel_and_empties_stay_in_place(self):
        for case in (C.BIGGER, C.CLEANER, C.ALREADY, C.LOCKED):     # anything with a copy online to show
            self.assertEqual(self.run_case(case, "msg")[0], ["results"], case)
        for case in (C.NO_COPIES, C.DEAD, C.TIMEOUT, C.SEARCH_DOWN, C.SEARCH_DEAD, C.UNREADABLE):
            self.assertEqual(self.run_case(case, "msg")[0], ["here"], case)

    def test_a_result_the_channel_couldnt_take_is_answered_in_place(self):
        seen, sent = self.run_case(C.BIGGER, None)
        self.assertEqual(seen, ["results", "here"])
        self.assertIsNone(sent)


class RouletteTests(unittest.TestCase):
    FACTS = {"old_w": 1, "old_h": 1, "old_mb": "0.1", "new_w": 2, "new_h": 2, "new_mb": "0.2", "times": "4",
             "site": "twitter", "direct": "https://pbs.twimg.com/media/x?name=orig", "page": "", "copies": 1}

    def make_bot(self):
        import discord
        bot = B.FinderBot.__new__(B.FinderBot)
        bot.discord = discord
        bot.say = lambda c, u, name=None, **k: c
        bot.call_name = lambda u: "nm"
        bot.name_of = lambda u: "nm"
        bot.quota_footer = lambda u: ""
        bot.log = lambda *a: None
        bot.owner_id = 405
        bot.limits = SimpleNamespace(until_month_end=lambda: "soon", started=lambda uid: None, charged=[], checks=[])
        bot.limits.check = lambda uid, cooldown=True: bot.limits.checks.append(cooldown) or (None, {})
        bot.limits.charge = lambda uid: bot.limits.charged.append(uid)
        bot.finder = SimpleNamespace(months_left=lambda: 100)
        bot.mentions_for = lambda u, owner=False: None
        return bot

    def send(self, private):
        import asyncio

        async def run():
            bot = self.make_bot()
            posted = []

            class Sent:
                jump_url = "https://discord.com/channels/1/500/901"

                async def edit(self, **k):
                    pass

            async def results(content, files, owner, view=None):
                posted.append((content, view))
                return Sent()

            job = B.Job(SimpleNamespace(id=1), ["pic"], None, private=private, results=results)
            r = C.Result(C.BIGGER, dict(self.FACTS, x_unsearched=True), ["x_free"])
            await bot.send_result(job, r, first=True, pic=SimpleNamespace(name="HYj.jpg", source_url=""), data=b"x")
            return posted, job

        return asyncio.run(run())

    def test_an_at_gets_the_button_on_its_public_answer(self):
        posted, job = self.send(private=None)
        content, view = posted[0]
        self.assertIn("roulette_offer", content)
        self.assertEqual([b.label for b in view.children], ["original roulette"])
        self.assertEqual(job.roulettes, [])

    def test_a_right_click_gets_the_button_on_its_private_pointer(self):
        posted, job = self.send(private=SimpleNamespace())
        content, view = posted[0]
        self.assertNotIn("roulette_offer", content)
        self.assertIsNone(view)
        self.assertEqual(len(job.roulettes), 1)                          # run_job puts it on the "peek" message

    def test_searched_answers_get_no_button(self):
        import asyncio
        bot = self.make_bot()
        posted = []

        async def results(content, files, owner, view=None):
            posted.append(view)
            return SimpleNamespace(jump_url="u")

        job = B.Job(SimpleNamespace(id=1), ["pic"], None, results=results)
        asyncio.run(bot.send_result(job, C.Result(C.BIGGER, dict(self.FACTS)), True, pic="p", data=b"x"))
        self.assertEqual(posted, [None])

    def test_only_the_asker_can_spin_and_it_queues_a_spin(self):
        import asyncio

        async def run():
            bot = self.make_bot()
            bot.queue = asyncio.Queue(maxsize=10)
            calls = []

            class Resp:
                def __init__(self):
                    self.done = False

                async def send_message(self, content, **k):
                    calls.append(("private", content))

                async def edit_message(self, **k):
                    calls.append(("grayed", [b.disabled for b in k["view"].children]))

                def is_done(self):
                    return self.done

                async def defer(self):
                    calls.append(("deferred",))

            class Followup:
                async def send(self, content, **k):
                    calls.append(("note", content, k.get("ephemeral")))
                    return SimpleNamespace(edit=None)

            spin = {"pic": SimpleNamespace(name="HYj.jpg"), "data": b"x", "anchor": ["msg"], "x_url": "u"}
            view = bot.roulette_view(SimpleNamespace(id=1), [spin])
            button = view.children[0]
            await button.callback(SimpleNamespace(user=SimpleNamespace(id=9), response=Resp(), followup=Followup()))
            self.assertEqual(calls, [("private", "not_your_pick")])
            self.assertTrue(bot.queue.empty())
            await button.callback(SimpleNamespace(user=SimpleNamespace(id=1), response=Resp(), followup=Followup()))
            self.assertEqual(calls[1:], [("grayed", [True]), ("note", "roulette_spin", True)])
            job = bot.queue.get_nowait()
            self.assertEqual((job.spin["data"], job.spin["anchor"]), (b"x", ["msg"]))
            self.assertEqual(bot.limits.checks, [False])        # no cooldown: his search ran seconds ago
            await button.callback(SimpleNamespace(user=SimpleNamespace(id=1), response=Resp(), followup=Followup()))
            self.assertTrue(bot.queue.empty())                   # a second press doesn't spin again

        asyncio.run(run())

    def spin(self, r):
        import asyncio

        async def run():
            bot = self.make_bot()
            bot.finder.find = lambda data, name, src, spin: seen.append(src) or r
            seen = self.seen = []
            notes, replies = [], []

            class Anchor:
                async def reply(self, content, **k):
                    replies.append(content)
                    return SimpleNamespace(jump_url="https://discord.com/channels/1/500/902")

            async def send(content, files=None, owner=False, view=None):
                notes.append(content)

            job = B.Job(SimpleNamespace(id=1, mention="<@1>"), [], send,
                        spin={"pic": SimpleNamespace(name="image.png", source_url=""), "data": b"x",
                              "anchor": [Anchor()], "note": None, "x_url": "https://pbs.twimg.com/media/HYj?name=orig"})
            await bot.run_job(job)
            return notes, replies, bot.limits.charged

        return asyncio.run(run())

    def test_a_win_posts_under_the_x_answer_and_points_to_it(self):
        r = C.Result(C.BIGGER, dict(self.FACTS, site="weibo", beat_x=True), searched=True)
        notes, replies, charged = self.spin(r)
        self.assertEqual(self.seen, ["https://pbs.twimg.com/media/HYj?name=orig"])   # X's own link, not "image.png"
        self.assertTrue(replies[0].startswith("<@1> roulette_win\n"))
        self.assertEqual(notes, ["peek"])
        self.assertEqual(charged, [1])

    def test_a_loss_is_private_and_still_charged(self):
        r = C.Result(C.BIGGER, dict(self.FACTS, beat_x=False), searched=True)
        notes, replies, charged = self.spin(r)
        self.assertEqual((notes, replies, charged), (["roulette_lose"], [], [1]))

    def test_a_broken_search_is_neither_and_free(self):
        notes, replies, charged = self.spin(C.Result(C.SEARCH_DOWN, searched=True))
        self.assertEqual((notes, replies, charged), (["search_down"], [], []))


class PrivateMessageTests(unittest.TestCase):
    def test_a_right_click_answers_at_once_and_edits_that_same_message(self):
        import asyncio
        import discord
        calls = []

        class Resp:
            async def send_message(self, content, **k):
                calls.append(("respond", content, k.get("ephemeral")))

        async def edit_original_response(**k):
            calls.append(("edit", k.get("content")))

        async def delete_original_response():
            calls.append(("delete",))

        bot = B.FinderBot.__new__(B.FinderBot)
        bot.discord = discord
        bot.cfg = {}
        bot.owner_id = 405
        bot.log = lambda *a: None
        bot.say = lambda c, u, name=None, **k: c
        bot.call_name = lambda u: "nm"
        bot.client = SimpleNamespace(user=SimpleNamespace(id=7))
        class Followup:
            async def send(self, content, **k):
                calls.append(("public" if not k.get("ephemeral") else "private", content))

        interaction = SimpleNamespace(user=SimpleNamespace(id=2, mention="<@2>"), response=Resp(),
                                      channel=SimpleNamespace(id=1, parent_id=None), followup=Followup(),
                                      edit_original_response=edit_original_response,
                                      delete_original_response=delete_original_response)
        bot.channel_mode = lambda ch: "answer"
        bot.mentions_for = lambda u, owner=False: None
        message = SimpleNamespace(author=SimpleNamespace(id=3), attachments=[], embeds=[], message_snapshots=[])
        asyncio.run(bot.on_context_menu(interaction, message))
        self.assertEqual(calls[0], ("respond", "grabbing", True))       # first, privately, before any lookup
        # nothing to search is a public roast, and the private "grabbing..." goes (Charles, 2026-12-04)
        self.assertEqual(calls[1:], [("public", "<@2> no_image"), ("delete",)])

        calls.clear()                                                    # right-clicking the bot's own answer
        asyncio.run(bot.on_context_menu(interaction, SimpleNamespace(author=SimpleNamespace(id=7))))
        self.assertEqual(calls[1:], [("public", "<@2> own_result"), ("delete",)])

        calls.clear()
        asyncio.run(B.Private(interaction).drop())
        self.assertEqual(calls, [("delete",)])


class AliasTests(unittest.TestCase):
    def make_bot(self, aliases_json):
        bot = B.FinderBot.__new__(B.FinderBot)
        d = tempfile.mkdtemp()
        bot.data = Path(d)
        if aliases_json is not None:
            (bot.data / "aliases.json").write_text(json.dumps(aliases_json), encoding="utf-8")
        bot.aliases = bot.preset_aliases()
        bot._alias_mtime = bot._alias_stamp()
        bot.lines = SimpleNamespace(rng=random.Random(2))
        return bot

    def test_editing_the_file_takes_effect_without_a_restart(self):
        bot = self.make_bot({"1": ["Shin"]})
        self.assertEqual(bot.alias_for(1), "Shin")
        path = bot.data / "aliases.json"
        path.write_text(json.dumps({"1": ["Shinnie"], "2": ["Toby"]}), encoding="utf-8")
        import os
        os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))   # an edit is a newer file
        self.assertEqual(bot.alias_for(1), "Shinnie")
        self.assertEqual(bot.alias_for(2), "Toby")

    def test_aliases_replace_the_display_name_in_replies(self):
        bot = self.make_bot({"1": ["Shin"], "2": ["Taffy", "Taff"], "3": "  ", "4": []})
        shin = SimpleNamespace(id=1, display_name=".nihS")
        self.assertEqual(bot.call_name(shin), "Shin")
        self.assertEqual(bot.name_of(shin), ".nihS")                      # the log and history keep the real name
        self.assertIn(bot.call_name(SimpleNamespace(id=2, display_name="TaffyIsHere")), ("Taffy", "Taff"))
        self.assertEqual(bot.call_name(SimpleNamespace(id=3, display_name="blank")), "blank")   # empty alias ignored
        self.assertEqual(bot.call_name(SimpleNamespace(id=9, display_name="Someone New")), "Someone New")

    def test_a_missing_or_broken_file_means_display_names(self):
        self.assertEqual(self.make_bot(None).aliases, {})
        bot = self.make_bot(None)
        (bot.data / "aliases.json").write_text("not json", encoding="utf-8")
        self.assertEqual(bot.preset_aliases(), {})

    def test_several_aliases_all_get_used(self):
        bot = self.make_bot({"5": ["a", "b", "c"]})
        self.assertEqual({bot.alias_for(5) for _ in range(60)}, {"a", "b", "c"})


class OneNamePerReplyTests(unittest.TestCase):
    def test_every_line_in_a_reply_uses_the_same_nickname(self):
        import asyncio
        said, picks = [], iter(["Han", "Hannie", "jefe", "Han", "Hannie", "jefe", "Han"])
        bot = B.FinderBot.__new__(B.FinderBot)
        bot.call_name = lambda u: next(picks)
        bot.say = lambda case, u, name=None, **k: said.append((case, name)) or case
        bot.quota_footer = lambda u: ""
        bot.limits = SimpleNamespace(until_month_end=lambda: "soon")

        async def results(content, files, owner, view=None):
            return "msg"

        job = SimpleNamespace(user=SimpleNamespace(id=1), prefixes=[("back_online", {"down_for": "5s"})],
                              too_many=2, pictures=[1, 2, 3], results=results, send=None)
        r = C.Result(C.BIGGER, {"old_w": 1, "old_h": 1, "old_mb": "0.1", "new_w": 2, "new_h": 2, "new_mb": "0.2",
                                "times": "4", "site": "x", "direct": "https://x/y", "page": "", "copies": 1},
                     prefixes=["x_free", ("member_spotted", {"member": "epsilon"})])
        r.suffixes = [("last_search", {"reset": "soon"})]
        asyncio.run(bot.send_result(job, r, first=True))
        self.assertGreaterEqual(len(said), 5)                       # opener(s), the line, too_many, the suffix
        self.assertEqual({n for _, n in said}, {"Han"})              # one nickname for all of them

    def test_the_picker_header_and_every_roast_share_a_name(self):
        said = []
        bot = B.FinderBot.__new__(B.FinderBot)
        bot.owner_id = 405
        bot.limits = SimpleNamespace(left_today=lambda uid: 5)
        bot.say = lambda case, u, name=None, **k: said.append((case, name)) or case
        for n in (1, 3, 7):
            bot.tally_text(SimpleNamespace(id=1), "header", n, "Tof")
        self.assertEqual({n for _, n in said}, {"Tof"})

    def test_the_leaderboard_names_the_asker_the_same_everywhere(self):
        import asyncio
        for seed in range(12):
            bot = B.FinderBot.__new__(B.FinderBot)
            bot.cfg = {}
            bot.aliases = {"1": ["a", "b", "c", "d"], "2": ["x", "y", "z"]}
            bot._alias_mtime = None
            bot._alias_stamp = lambda: None
            bot.lines = SimpleNamespace(rng=random.Random(seed),
                                        pick=lambda case, uid, **k: f"[{case} {k.get('user')}]")
            bot.say = lambda case, u, name=None, **k: f"[{case} {name}]"
            bot.name_of = lambda u: "real"
            bot.history = SimpleNamespace(leaderboard=lambda days: [
                {"uid": "1", "name": "real", "count": 9, "member": "epsilon", "member_count": 5},
                {"uid": "2", "name": "real2", "count": 4, "member": None, "member_count": 0}])
            sent = []

            async def reply(msg, text, *a, **k):
                sent.append(text)

            bot.reply = reply
            asyncio.run(bot.leaderboard(SimpleNamespace(author=SimpleNamespace(id=1))))
            intro, first_row, roast = sent[0].split("\n")[0], sent[0].split("\n")[1], sent[0].split("\n")[-1]
            name = intro.split()[1].rstrip("]")                         # the asker is also #1
            self.assertIn(f"**{name}**", first_row, seed)
            self.assertEqual(roast, f"[leaderboard_top {name}]", seed)


class QuotaReminderTests(unittest.TestCase):
    def test_the_reminder_line(self):
        line = B.quota_line(7, 10, 22, 30, 561, 900)
        self.assertTrue(line.startswith("-# "))            # Discord's small grey subtext
        self.assertIn("7 of 10 searches left today", line)
        self.assertIn("server 22 of 30", line)
        self.assertIn("month 561 of 900", line)

    def test_counts_after_searches(self):
        with tempfile.TemporaryDirectory() as d:
            lim = Limits(State(Path(d) / "s.json"), {"per_user_per_day": 10, "per_server_per_day": 30}, 1)
            lim.charge(5)
            lim.charge(5)
            lim.charge(6)
            self.assertEqual((lim.left_mine(5), lim.left_mine(6), lim.left_server()), (8, 9, 27))


class LogTests(unittest.TestCase):
    def test_an_emoji_name_never_breaks_logging_on_a_cp1252_console(self):
        import contextlib
        import io
        raw = io.BytesIO()
        console = io.TextIOWrapper(raw, encoding="cp1252")   # what Windows gives a redirected stdout
        with contextlib.redirect_stdout(console):
            B.Log()("finder bot: nodles \U0001f35c (1) pic.jpg: bigger")
        console.flush()
        self.assertIn(b"nodles ?", raw.getvalue())

    def test_utf8_output_switches_a_cp1252_stream(self):
        import io
        stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        old = sys.stdout
        sys.stdout = stream
        try:
            B.utf8_output()
            self.assertEqual(sys.stdout.encoding.lower(), "utf-8")
        finally:
            sys.stdout = old


class CheckModeTests(unittest.TestCase):
    def test_check_prints_a_reply_for_a_local_file(self):
        import contextlib
        import io
        d = Tmp()
        try:
            photo = d.root / "HPxOUhqagAAqz_t.jpg"
            photo.write_bytes(jpeg(resize(scene(1200, 1600), 600, 800), 60))
            out = io.StringIO()
            orig = C.SafeHttp

            class Fake(FakeHttp):
                def __init__(self, *a, **k):
                    super().__init__(web_answer(), {})
            C.SafeHttp = Fake
            try:
                with contextlib.redirect_stdout(out):
                    B.check(photo, {"monthly_stop": 0}, d.data, d.key_file,
                            gate=B.FaceGate(d.root / "no-models", d.root / "none.npz", log=lambda *_: None))
            finally:
                C.SafeHttp = orig
            self.assertIn("case: month_gone", out.getvalue())
        finally:
            d.close()


if __name__ == "__main__":
    unittest.main()

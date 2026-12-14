"""Tests for waiting on the card (bot/gpu_share.py, the protocol in ./upscaler\\docs\\gpu-lock.md): a promise near
enough makes the upscale worker wait and take the card; everything else goes to the CPU at once. A fake clock and sleep
run a 12-minute wait instantly, and nothing here touches the real lock.

    .venv/Scripts/python.exe -I tests/test_gpu_share.py
"""

import datetime
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot import finder_bot as B  # noqa: E402
from bot import gpu_share as G  # noqa: E402
from bot import upscale_worker as W  # noqa: E402

ME, HOLDER = 999, 111


class Env:
    """A temp logs folder, a fake clock, fake processes and a fake card."""

    def __init__(self, test):
        self.t = tempfile.TemporaryDirectory()
        test.addCleanup(self.t.cleanup)
        self.dir = Path(self.t.name)
        self.lock, self.promise, self.wait = self.dir / "gpu.lock", self.dir / "gpu.promise", self.dir / "gpu.wait"
        self.now = datetime.datetime(2026, 12, 4, 12, 0).timestamp()
        self.alive = {ME, HOLDER}
        self.free = 9000
        self.slept = 0.0
        self.on_sleep = None          # called with seconds slept so far, to play the holder's side
        self.sleeps = 0
        self.waiting_file_seen = []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += s
        self.slept += s
        self.sleeps += 1
        self.waiting_file_seen.append((self.wait / f"{ME}.json").exists())
        if self.on_sleep:
            self.on_sleep(self.slept)

    def hold(self, pid=HOLDER, owner="ref lora manual"):
        self.lock.write_text(json.dumps({"owner": owner, "pid": pid, "since": "2026-12-04 11:00:00"}))

    def promise_in(self, seconds, pid=HOLDER):
        self.promise.write_text(json.dumps({"pid": pid, "owner": "ref lora manual",
                                            "gives_way_by": self.now + seconds, "at": "x"}))

    def get(self, **kw):
        kw.setdefault("wait_for_card_s", 720)
        return G.get_card(self.lock, promise_path=self.promise, wait_dir=self.wait, pid=ME, clock=self.clock,
                          sleep=self.sleep, alive=lambda p: p in self.alive, mib=lambda: self.free,
                          log=lambda *a: None, **kw)

    def holder_pid(self):
        try:
            return json.loads(self.lock.read_text())["pid"]
        except (OSError, ValueError):
            return None


class WaitingTests(unittest.TestCase):
    def test_a_near_promise_makes_it_wait_and_take_the_card(self):
        e = Env(self)
        e.hold()
        e.promise_in(120)

        def holder_lets_go(slept):
            if slept >= 40 and e.holder_pid() == HOLDER:   # the holder reaches its checkpoint and gives the lock up
                e.lock.unlink(missing_ok=True)

        e.on_sleep = holder_lets_go
        r = e.get()
        self.assertEqual(r["lane"], "cuda")
        self.assertGreaterEqual(r["waited_s"], 40)
        self.assertIn("waited", r["outcome"])
        self.assertEqual(e.holder_pid(), ME)                      # the lock is ours
        self.assertTrue(e.waiting_file_seen and all(e.waiting_file_seen))   # on the list at every poll
        self.assertFalse((e.wait / f"{ME}.json").exists())        # and off it afterwards

    def test_the_waiting_file_says_what_the_protocol_wants(self):
        e = Env(self)
        e.hold()
        e.promise_in(120)
        seen = {}

        def look(slept):
            if not seen:
                seen.update(json.loads((e.wait / f"{ME}.json").read_text()))
            e.lock.unlink(missing_ok=True)

        e.on_sleep = look
        e.get()
        self.assertEqual((seen["owner"], seen["pid"], seen["request"]), ("finder upscale", ME, True))
        self.assertRegex(seen["since"], r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d$")

    def test_no_promise_goes_straight_to_the_cpu(self):
        e = Env(self)
        e.hold()
        r = e.get()
        self.assertEqual(r["lane"], "cpu")
        self.assertIn("no promise", r["reason"])
        self.assertEqual(e.sleeps, 0)
        self.assertFalse(e.wait.exists())                         # never even got on the list

    def test_a_promise_for_another_pid_counts_as_none(self):
        e = Env(self)
        e.hold()
        e.promise_in(60, pid=424242)
        r = e.get()
        self.assertEqual((r["lane"], e.sleeps), ("cpu", 0))
        self.assertFalse(e.wait.exists())

    def test_a_promise_too_far_away_goes_to_the_cpu_and_the_limit_itself_waits(self):
        e = Env(self)
        e.hold()
        e.promise_in(3600)
        r = e.get()
        self.assertEqual((r["lane"], e.sleeps), ("cpu", 0))
        self.assertIn("too far", r["reason"])
        e.promise_in(719)
        e.on_sleep = lambda slept: e.lock.unlink(missing_ok=True)
        self.assertEqual(e.get()["lane"], "cuda")

    def test_the_waiting_file_is_removed_even_when_something_breaks(self):
        e = Env(self)
        e.hold()
        e.promise_in(120)
        e.on_sleep = lambda slept: (_ for _ in ()).throw(RuntimeError("the worker was stopped"))
        with self.assertRaises(RuntimeError):
            e.get()
        self.assertFalse((e.wait / f"{ME}.json").exists())

    def test_a_promise_that_passes_without_the_card_ends_on_the_cpu(self):
        e = Env(self)
        e.hold()
        e.promise_in(30)                                          # the holder never lets go
        r = e.get()
        self.assertEqual(r["lane"], "cpu")
        self.assertIn("after the promised time", r["reason"])
        self.assertGreaterEqual(r["waited_s"], 30 + G.GRACE_S)    # 90 s past gives_way_by
        self.assertLess(r["waited_s"], 30 + G.GRACE_S + 5)
        self.assertEqual(e.holder_pid(), HOLDER)                  # their lock is untouched
        self.assertFalse((e.wait / f"{ME}.json").exists())

    def test_a_promise_withdrawn_or_moved_far_away_ends_the_wait(self):
        e = Env(self)
        e.hold()
        e.promise_in(300)
        e.on_sleep = lambda slept: e.promise.unlink(missing_ok=True) if slept >= 10 else None
        r = e.get()
        self.assertEqual(r["lane"], "cpu")
        self.assertIn("went away", r["reason"])
        e = Env(self)
        e.hold()
        e.promise_in(300)
        e.on_sleep = lambda slept: e.promise_in(5000) if slept >= 10 else None
        r = e.get()
        self.assertEqual(r["lane"], "cpu")
        self.assertIn("moved", r["reason"])
        self.assertFalse((e.wait / f"{ME}.json").exists())

    def test_a_holder_that_drops_its_promise_and_lock_together_gives_the_card(self):
        # 23:24:29 on 2026-12-04: the worker read the lock (still held), then the promise (already gone), and went to the
        # CPU, while the holder let go of the lock in the same instant
        e = Env(self)
        e.hold()
        e.promise_in(120)
        state = {"n": 0}

        def holder_gives_way(slept):
            if slept >= 10 and e.promise.exists():
                e.promise.unlink()                        # the promise goes first ...
            elif not e.promise.exists() and e.holder_pid() == HOLDER:
                state["n"] += 1
                if state["n"] >= 3:                       # ... and the lock a moment later
                    e.lock.unlink()
                    e.alive.discard(HOLDER)
        e.on_sleep = holder_gives_way
        r = e.get()
        self.assertEqual(r["lane"], "cuda")
        self.assertEqual(e.holder_pid(), ME)
        self.assertFalse((e.wait / f"{ME}.json").exists())

    def test_a_vanished_promise_with_the_lock_kept_ends_on_the_cpu_after_the_grace(self):
        e = Env(self)
        e.hold()
        e.promise_in(300)
        e.on_sleep = lambda slept: e.promise.unlink(missing_ok=True) if slept >= 10 else None
        r = e.get()
        self.assertEqual(r["lane"], "cpu")
        self.assertIn("lock stayed held", r["reason"])
        self.assertLess(e.slept, 10 + G.POLL_S + G.GONE_GRACE_S + 1)     # it doesn't hang around past the grace

    def test_a_promise_that_keeps_moving_cant_hold_it_forever(self):
        e = Env(self)
        e.hold()
        e.promise_in(100)
        e.on_sleep = lambda slept: e.promise_in(100)              # always 100 s away, never lets go
        r = e.get()
        self.assertEqual(r["lane"], "cpu")
        self.assertIn("as long as it will", r["reason"])
        self.assertLess(r["waited_s"], 720 + G.GRACE_S + 5)

    def test_the_night_window_beats_waiting(self):
        e = Env(self)
        e.now = datetime.datetime(2026, 12, 4, 3, 10).timestamp()
        self.assertEqual(e.get()["reason"], "night window")
        e = Env(self)
        e.now = datetime.datetime(2026, 12, 4, 2, 59, 30).timestamp()
        e.hold()
        e.promise_in(300)
        r = e.get()
        self.assertEqual(r["lane"], "cpu")
        self.assertIn("night window", r["reason"])
        self.assertFalse((e.wait / f"{ME}.json").exists())

    def test_a_free_card_is_just_taken(self):
        e = Env(self)
        r = e.get()
        self.assertEqual((r["lane"], r["waited_s"], e.holder_pid()), ("cuda", 0.0, ME))
        self.assertFalse(e.wait.exists())

    def test_low_memory_with_a_free_lock_is_the_cpu(self):
        e = Env(self)
        e.free = 3000
        r = e.get()
        self.assertEqual(r["lane"], "cpu")
        self.assertIn("3000 MiB", r["reason"])
        self.assertIsNone(e.holder_pid())


class AfterTakingTests(unittest.TestCase):
    def wait_then_take(self, e):
        e.hold()
        e.promise_in(60)
        e.on_sleep = lambda slept: e.lock.unlink(missing_ok=True) if e.holder_pid() == HOLDER else None

    def test_it_waits_for_the_memory_the_holder_is_freeing(self):
        e = Env(self)
        self.wait_then_take(e)
        e.free = 1000
        state = {"n": 0}

        def mib():
            state["n"] += 1
            return 9000 if state["n"] > 12 else 1000             # a few polls after the take, it frees up

        r = G.get_card(e.lock, promise_path=e.promise, wait_dir=e.wait, pid=ME, clock=e.clock, sleep=e.sleep,
                       alive=lambda p: p in e.alive, mib=mib, log=lambda *a: None)
        self.assertEqual((r["lane"], e.holder_pid()), ("cuda", ME))

    def test_memory_that_never_comes_free_gives_the_lock_back_and_uses_the_cpu(self):
        e = Env(self)
        self.wait_then_take(e)
        r = G.get_card(e.lock, promise_path=e.promise, wait_dir=e.wait, pid=ME, clock=e.clock, sleep=e.sleep,
                       alive=lambda p: p in e.alive, mib=lambda: 1000 if e.holder_pid() == ME else 9000,
                       log=lambda *a: None)
        self.assertEqual(r["lane"], "cpu")
        self.assertIn("never came free", r["reason"])
        self.assertIsNone(e.holder_pid())                         # the lock went back
        self.assertFalse((e.wait / f"{ME}.json").exists())


class LockSafetyTests(unittest.TestCase):
    def test_an_unreadable_lock_is_held_and_never_deleted(self):
        e = Env(self)
        for body in ("", "not json at all", '{"owner": "x"}', '{"pid": "soon"}'):
            e.lock.write_text(body)
            self.assertEqual(G.read_lock(e.lock, lambda p: False)[0], "held", body)
            self.assertFalse(G.try_take(e.lock, "finder upscale", ME, lambda p: False), body)
            self.assertTrue(e.lock.exists(), body)                # still there, untouched
            self.assertEqual(e.lock.read_text(), body)
            r = e.get()
            self.assertEqual((r["lane"], e.sleeps), ("cpu", 0), body)
            self.assertIn("can't be read", r["reason"])
            self.assertTrue(e.lock.exists(), body)
        self.assertIsNotNone(G.holder(e.lock, lambda p: False))

    def test_a_lock_that_parses_with_a_dead_pid_is_stale_and_taken(self):
        e = Env(self)
        e.hold(pid=77777)
        self.assertEqual(G.read_lock(e.lock, lambda p: p in e.alive)[0], "stale")
        self.assertTrue(G.try_take(e.lock, "finder upscale", ME, lambda p: p in e.alive))
        self.assertEqual(e.holder_pid(), ME)

    def test_release_only_lets_go_of_its_own_lock(self):
        e = Env(self)
        e.hold()
        G.release(e.lock, ME)
        self.assertEqual(e.holder_pid(), HOLDER)
        G.release(e.lock, HOLDER)
        self.assertFalse(e.lock.exists())
        e.lock.write_text("garbage")
        G.release(e.lock, ME)
        self.assertTrue(e.lock.exists())

    def test_stale_waiting_files_of_this_program_are_cleared(self):
        e = Env(self)
        e.wait.mkdir()
        for name, owner, pid in (("1.json", "finder upscale", 55555), ("2.json", "finder upscale", ME),
                                 ("3.json", "request run", 66666)):
            (e.wait / name).write_text(json.dumps({"owner": owner, "pid": pid, "request": True}))
        (e.wait / "4.json").write_text("junk")
        self.assertEqual(G.clear_stale_waits(e.wait, lambda p: p in e.alive), 1)
        self.assertEqual(sorted(p.name for p in e.wait.glob("*.json")), ["2.json", "3.json", "4.json"])


class SmallThingsTests(unittest.TestCase):
    def test_short_spans_are_in_seconds(self):
        self.assertEqual([G.span(x) for x in (0, 12, 89, 90, 300, 600)], ["0 s", "12 s", "89 s", "2 min", "5 min", "10 min"])
        self.assertEqual(G.span(-5), "0 s")

    def test_the_worker_notices_new_code_only_when_it_looks(self):
        import os
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        (Path(t.name) / "bot").mkdir()
        f = Path(t.name) / "bot" / "a.py"
        f.write_text("x = 1")
        first = W.code_stamp(Path(t.name))
        self.assertEqual(W.code_stamp(Path(t.name)), first)
        os.utime(f, (first + 60, first + 60))                         # a deploy rewrote a file
        self.assertGreater(W.code_stamp(Path(t.name)), first)
        self.assertEqual(W.code_stamp(Path(t.name) / "nowhere"), 0.0)


class PlanAndWorkerTests(unittest.TestCase):
    def plan(self, e, **kw):
        return G.plan(e.lock, kw.pop("wait_for_card_s", 720), e.promise, datetime.datetime.fromtimestamp(e.now),
                      lambda p: p in e.alive, lambda: e.free, e.clock)

    def test_the_plan_matches_what_would_happen(self):
        e = Env(self)
        self.assertEqual(self.plan(e), {"lane": "cuda", "wait_max_s": 0.0, "reason": ""})
        e.hold()
        self.assertEqual(self.plan(e)["lane"], "cpu")                       # no promise
        e.promise_in(200)
        p = self.plan(e)
        self.assertEqual((p["lane"], p["wait_max_s"]), ("cuda", 200 + G.GRACE_S))
        e.promise_in(5000)
        self.assertEqual(self.plan(e)["lane"], "cpu")
        e.promise_in(700)
        self.assertEqual(self.plan(e)["wait_max_s"], 700 + G.GRACE_S)

    def test_the_worker_logs_how_long_it_waited_and_what_lane_ran_it(self):
        from bot.upscale_queue import Queue
        from bot import upscale_timings
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        q = Queue(Path(t.name) / "up")
        q.add(1, "x", b"x", ".jpg", "a", "src")
        s = W.settings({"upscale": {"gpu_lock": str(Path(t.name) / "gpu.lock")}})
        real = G.get_card
        G.get_card = lambda *a, **k: {"lane": "cuda", "reason": "", "waited_s": 312.0,
                                      "outcome": "waited 312 s, took the card"}
        try:
            device = W.pick_device(s)
        finally:
            G.get_card = real
        self.assertEqual(device, ("cuda", "", {"card_wait_s": 312.0, "card_outcome": "waited 312 s, took the card"}))
        W.step(q, s, runner=lambda q_, job, d, s_: {"ok": True, "seconds": 30, "device": d}, device_for=lambda s_: device)
        (line,) = upscale_timings.read(upscale_timings.path_for(q.root))
        self.assertEqual((line["lane"], line["card_wait_s"], line["card_outcome"]),
                         ("cuda", 312.0, "waited 312 s, took the card"))

    def test_a_cpu_choice_records_why(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        s = W.settings({"upscale": {"gpu_lock": str(Path(t.name) / "gpu.lock")}})
        real = G.get_card
        G.get_card = lambda *a, **k: {"lane": "cpu", "reason": "held by x, no promise to give way", "waited_s": 0.0,
                                      "outcome": "held by x, no promise to give way"}
        try:
            device, reason, note = W.pick_device(s)
        finally:
            G.get_card = real
        self.assertEqual(device, "cpu")
        self.assertIn("no promise", reason)
        self.assertEqual(note["card_wait_s"], 0.0)
        self.assertEqual(W.pick_device(dict(s, use_gpu=False))[0], "cpu")

    def test_the_eta_says_when_a_job_will_wait_for_the_card(self):
        from bot.upscale_queue import Queue
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        bot = B.FinderBot.__new__(B.FinderBot)
        bot.up_cfg = W.settings({"upscale": {"gpu_lock": str(Path(t.name) / "gpu.lock"), "wait_for_card_s": 720,
                                             "eta_default_s_per_mp": {"cpu": 700, "cuda": 20}}})
        bot.upq = Queue(Path(t.name) / "up")
        real = G.plan
        try:
            G.plan = lambda *a, **k: {"lane": "cuda", "wait_max_s": 600.0, "reason": ""}
            text = bot.upscale_eta(2.0)
            self.assertIn("wait up to 10 min of that for the card", text)
            G.plan = lambda *a, **k: {"lane": "cpu", "wait_max_s": 0.0, "reason": "no promise"}
            self.assertNotIn("card", bot.upscale_eta(2.0))
            G.plan = lambda *a, **k: {"lane": "cuda", "wait_max_s": 0.0, "reason": ""}
            self.assertNotIn("card", bot.upscale_eta(2.0))
        finally:
            G.plan = real


if __name__ == "__main__":
    unittest.main()

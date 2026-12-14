"""The GPU lock: a lock that is being written counts as held, a dead owner's lock counts as free, and requests go first."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import gpu_lock  # noqa: E402


class HolderTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.old = gpu_lock.LOCK
        gpu_lock.LOCK = Path(self.dir.name) / "gpu.lock"

    def tearDown(self):
        gpu_lock.LOCK = self.old
        self.dir.cleanup()

    def test_no_file_is_free(self):
        self.assertIsNone(gpu_lock.holder())

    def test_a_live_owner_holds_it(self):
        gpu_lock.LOCK.write_text(json.dumps({"owner": "me", "pid": os.getpid(), "since": "now"}), encoding="utf-8")
        self.assertEqual(gpu_lock.holder()["owner"], "me")

    def test_a_dead_owner_is_free(self):
        gpu_lock.LOCK.write_text(json.dumps({"owner": "gone", "pid": 2 ** 22 + 12345, "since": "then"}), encoding="utf-8")
        self.assertIsNone(gpu_lock.holder())

    def test_a_fresh_empty_file_counts_as_held(self):
        gpu_lock.LOCK.write_text("", encoding="utf-8")      # created, name not written yet
        h = gpu_lock.holder()
        self.assertIsNotNone(h)
        self.assertEqual(h["pid"], -1)

    def test_an_old_empty_file_is_free(self):
        gpu_lock.LOCK.write_text("", encoding="utf-8")
        old = time.time() - gpu_lock.GRACE_S - 5
        os.utime(gpu_lock.LOCK, (old, old))
        self.assertIsNone(gpu_lock.holder())

    def test_acquire_does_not_take_over_a_lock_being_written(self):
        gpu_lock.LOCK.write_text("", encoding="utf-8")
        seen = []
        orig_sleep = time.sleep

        def fake_sleep(_):                 # the first wait: the other job finishes writing its name
            seen.append(gpu_lock.LOCK.read_text(encoding="utf-8"))
            raise KeyboardInterrupt

        gpu_lock.time.sleep = fake_sleep
        try:
            with self.assertRaises(KeyboardInterrupt):
                gpu_lock.acquire("second job", poll=0.01, log=lambda *_: None)
        finally:
            gpu_lock.time.sleep = orig_sleep
        self.assertEqual(seen, [""])       # it waited; the file was neither deleted nor overwritten
        self.assertTrue(gpu_lock.LOCK.exists())


class RequestsFirstTests(unittest.TestCase):
    """Requests go first (Charles, 2026-12-04): a job that isn't a request stands aside on a free card while a request
    is waiting, a request never stands aside, and nobody stands aside forever."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        self.old = (gpu_lock.LOCK, gpu_lock.REQUEST_QUEUES, gpu_lock.YIELD_MAX_S, gpu_lock.LINGER_S, gpu_lock.time.sleep)
        gpu_lock.LINGER_S = 0.0           # the tests' sleep doesn't move the clock; the linger has its own test
        gpu_lock.LOCK = root / "logs" / "gpu.lock"
        self.queue = root / "queue"
        self.queue.mkdir()
        gpu_lock.REQUEST_QUEUES = [self.queue]
        self.logged = []

    def tearDown(self):
        gpu_lock.LOCK, gpu_lock.REQUEST_QUEUES, gpu_lock.YIELD_MAX_S, gpu_lock.LINGER_S, gpu_lock.time.sleep = self.old
        self.dir.cleanup()

    def sleeps_then(self, action):
        """Replace sleep: each wait is counted, and the first one runs `action` (the request getting served)."""
        calls = []

        def fake_sleep(_):
            calls.append(gpu_lock.LOCK.exists())
            if len(calls) == 1:
                action()
            if len(calls) > 50:
                raise AssertionError("still waiting after 50 polls")

        gpu_lock.time.sleep = fake_sleep
        return calls

    def owner_of_lock(self):
        return json.loads(gpu_lock.LOCK.read_text(encoding="utf-8"))["owner"]

    def test_a_job_stands_aside_for_a_bot_job_in_the_queue(self):
        job = self.queue / "1a2-abc.json"
        job.write_text("{}", encoding="utf-8")
        calls = self.sleeps_then(job.unlink)
        gpu_lock.acquire("onepass", poll=0.01, log=self.logged.append)
        self.assertEqual(calls, [False])                 # one wait, and the card was left free during it
        self.assertEqual(self.owner_of_lock(), "onepass")
        self.assertIn("request(s) go first", self.logged[0])
        self.assertIn("bot job 1a2-abc", self.logged[0])

    def test_the_card_is_left_alone_while_a_picked_up_request_reaches_for_it(self):
        """The worker takes the job out of its queue, then checks the card, then takes the lock. A poll that lands in
        between must not grab the card."""
        job = self.queue / "1a2-abc.json"
        job.write_text("{}", encoding="utf-8")
        gpu_lock.LINGER_S = 20.0
        clock = [1000.0]
        slept = []
        old_time = gpu_lock.time.time

        def fake_sleep(dt):
            slept.append(dt)
            clock[0] += dt
            if len(slept) == 1:
                job.unlink()                              # picked up; the lock is not taken yet
            if len(slept) > 200:
                raise AssertionError("still waiting after 200 polls")

        gpu_lock.time.sleep = fake_sleep
        gpu_lock.time.time = lambda: clock[0]
        try:
            gpu_lock.acquire("onepass", poll=1.0, log=self.logged.append)
        finally:
            gpu_lock.time.time = old_time
        waited_after_pickup = sum(slept[1:])
        self.assertGreaterEqual(waited_after_pickup, gpu_lock.LINGER_S - 1.0)
        self.assertLess(waited_after_pickup, gpu_lock.LINGER_S + 5.0)
        self.assertEqual(self.owner_of_lock(), "onepass")

    def test_a_request_does_not_stand_aside(self):
        (self.queue / "1a2-abc.json").write_text("{}", encoding="utf-8")
        calls = self.sleeps_then(lambda: None)
        gpu_lock.acquire("request rq-1234", poll=0.01, log=self.logged.append)
        self.assertEqual(calls, [])
        self.assertEqual(self.owner_of_lock(), "request rq-1234")

    def test_a_job_stands_aside_for_a_request_waiting_on_the_lock(self):
        waiting = gpu_lock.LOCK.parent / "gpu.wait" / f"{os.getppid()}.json"      # the parent process is alive
        waiting.parent.mkdir(parents=True)
        waiting.write_text(json.dumps({"owner": "request rq-1", "pid": os.getppid(), "request": True}), encoding="utf-8")
        calls = self.sleeps_then(waiting.unlink)
        gpu_lock.acquire("sr h2h", poll=0.01, log=self.logged.append)
        self.assertEqual(calls, [False])
        self.assertIn("request rq-1", self.logged[0])

    def test_a_dead_request_and_a_waiting_experiment_are_ignored(self):
        d = gpu_lock.LOCK.parent / "gpu.wait"
        d.mkdir(parents=True)
        dead = d / "4206649.json"
        dead.write_text(json.dumps({"owner": "request gone", "pid": 2 ** 22 + 12345, "request": True}), encoding="utf-8")
        (d / f"{os.getppid()}.json").write_text(
            json.dumps({"owner": "onepass", "pid": os.getppid(), "request": False}), encoding="utf-8")
        calls = self.sleeps_then(lambda: None)
        gpu_lock.acquire("sr h2h", poll=0.01, log=self.logged.append)
        self.assertEqual(calls, [])
        self.assertFalse(dead.exists())                  # the dead job's waiting file was cleared away

    def test_it_goes_ahead_when_no_request_takes_the_card(self):
        (self.queue / "1a2-abc.json").write_text("{}", encoding="utf-8")
        gpu_lock.YIELD_MAX_S = 0.0
        calls = self.sleeps_then(lambda: None)
        gpu_lock.acquire("onepass", poll=0.01, log=self.logged.append)
        self.assertEqual(calls, [])
        self.assertEqual(self.owner_of_lock(), "onepass")
        self.assertIn("goes ahead", self.logged[-1])

    def test_the_waiting_file_is_gone_after_the_card_is_taken(self):
        gpu_lock.acquire("onepass", poll=0.01, log=self.logged.append)
        self.assertEqual(list((gpu_lock.LOCK.parent / "gpu.wait").glob("*.json")), [])

    def test_a_holder_can_promise_when_it_lets_a_request_in(self):
        self.assertFalse(gpu_lock.promise(1234.0))                      # nobody holds the card
        gpu_lock.acquire("ref lora manual", poll=0.01, log=self.logged.append)
        self.assertIsNone(gpu_lock.promised())
        self.assertTrue(gpu_lock.promise(2000000000.0))
        self.assertEqual(gpu_lock.promised(), 2000000000.0)
        self.assertFalse(gpu_lock.promise(5.0, pid=os.getppid()))       # somebody who isn't the holder
        self.assertEqual(gpu_lock.promised(), 2000000000.0)
        self.assertTrue(gpu_lock.promise(None))                         # taken back
        self.assertIsNone(gpu_lock.promised())

    def test_a_promise_ends_with_the_hold(self):
        gpu_lock.acquire("ref lora manual", poll=0.01, log=self.logged.append)
        gpu_lock.promise(2000000000.0)
        gpu_lock.release()
        self.assertFalse((gpu_lock.LOCK.parent / "gpu.promise").exists())
        self.assertIsNone(gpu_lock.promised())

    def test_release_lets_the_lock_go_before_the_promise(self):
        """A waiting request must never see "the promise is gone" while the lock is still there."""
        gpu_lock.acquire("ref lora manual", poll=0.01, log=self.logged.append)
        gpu_lock.promise(2000000000.0)
        seen = []
        real_unlink = Path.unlink

        def spy(path, *a, **k):
            if path.name == "gpu.promise":
                seen.append(gpu_lock.LOCK.exists())      # is the lock still there when the promise goes?
            return real_unlink(path, *a, **k)

        Path.unlink = spy
        try:
            gpu_lock.release()
        finally:
            Path.unlink = real_unlink
        self.assertEqual(seen, [False])

    def test_an_earlier_holders_promise_does_not_count(self):
        gpu_lock.LOCK.parent.mkdir(parents=True, exist_ok=True)
        (gpu_lock.LOCK.parent / "gpu.promise").write_text(
            json.dumps({"pid": os.getppid(), "gives_way_by": 2000000000.0}), encoding="utf-8")
        gpu_lock.acquire("onepass", poll=0.01, log=self.logged.append)
        self.assertIsNone(gpu_lock.promised())

    def test_is_request(self):
        self.assertTrue(gpu_lock.is_request("request rq-27662612"))
        self.assertTrue(gpu_lock.is_request("finder upscale"))
        self.assertFalse(gpu_lock.is_request("ref lora manual"))
        self.assertFalse(gpu_lock.is_request("onepass"))


if __name__ == "__main__":
    unittest.main()

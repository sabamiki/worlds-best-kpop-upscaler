"""Tests for the upscale line (the Basic tier, Charles 2026-12-04): the job files, the GPU sharing, the worker's loop,
the CPU runner's cleanup choice and file writing, and the bot's side (queueing, the posted message, the 7-day sweep).
No models, no Discord, no card.

    .venv/Scripts/python.exe -I tests/test_upscale.py
"""

import asyncio
import datetime
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from bot import basic, gpu_share, upscale_timings, upscale_worker  # noqa: E402
from bot import finder_bot as B  # noqa: E402
from bot.face_gate import GateResult  # noqa: E402
from bot.upscale_queue import Queue  # noqa: E402

try:
    import pillow_heif  # noqa: F401
    HEIF = True
except ImportError:
    HEIF = False


def jpeg_bytes(w=64, h=48, q=90) -> bytes:
    rng = np.random.default_rng(1)
    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(b, "JPEG", quality=q)
    return b.getvalue()


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.q = Queue(Path(self.t.name) / "up", clock=self.clock)

    def tearDown(self):
        self.t.cleanup()

    def add(self, uid=1, sha="a"):
        self.clock.t += 1
        return self.q.add(uid, "user_one", b"pic", ".jpg", sha, "src", {"url": "u"})

    def test_line_order_claim_and_finish(self):
        a, b = self.add(sha="a"), self.add(sha="b")
        self.assertEqual([self.q.position(a["id"]), self.q.position(b["id"])], [1, 2])
        got = self.q.claim()
        self.assertEqual(got["id"], a["id"])
        self.assertEqual(self.q.position(a["id"]), 1)          # the claimed job still counts as in front
        self.q.finish(got, {"seconds": 10, "device": "cpu"})
        self.assertFalse(self.q.input_of(got).exists())         # the input goes once it's done
        self.assertEqual(self.q.position(b["id"]), 1)
        self.assertEqual([j["id"] for j in self.q.unposted()], [a["id"]])
        self.q.mark_posted(a["id"], "url")
        self.assertEqual(self.q.unposted(), [])

    def test_a_dead_worker_requeues_then_gives_up(self):
        a = self.add()
        self.q.claim()
        self.assertEqual(self.q.requeue_stale(), [a["id"]])     # the worker died mid-job
        self.assertEqual(self.q.position(a["id"]), 1)
        job = self.q.claim()
        self.assertEqual(job["attempts"], 2)
        self.q.fail(job, "boom again")
        done = self.q.unposted()
        self.assertEqual((done[0]["status"], len(done[0]["errors"])), ("failed", 2))

    def test_duplicates_and_expiry(self):
        a = self.add(uid=1, sha="same")
        self.assertIsNotNone(self.q.pending_for(1, "same"))
        self.assertIsNone(self.q.pending_for(2, "same"))        # another guy can ask for the same picture
        self.q.finish(self.q.claim(), {"seconds": 1})
        self.q.mark_posted(a["id"])
        self.assertEqual(self.q.expired(), [])
        self.clock.t += 8 * 86400
        self.assertEqual([j["id"] for j in self.q.expired()], [a["id"]])
        self.q.mark_swept(a["id"])
        self.assertEqual(self.q.expired(), [])

    def test_eta_uses_the_lane_s_own_seconds_per_megapixel(self):
        self.assertEqual(self.q.average_rate("cuda", 15), 15)
        for secs, w, h in ((30, 1000, 1000), (120, 2000, 1000)):        # 30 s/MP and 60 s/MP
            self.add(sha=str(secs))
            self.q.finish(self.q.claim(), {"seconds": secs, "device": "cuda", "enlarged": True, "in_w": w, "in_h": h})
        self.add(sha="clean")
        self.q.finish(self.q.claim(), {"seconds": 9, "device": "cuda", "enlarged": False, "in_w": 3000, "in_h": 3000})
        self.assertEqual(self.q.average_rate("cuda", 15), 45)            # a cleaned-only job doesn't skew it
        self.assertEqual(self.q.average_rate("cpu", 900), 900)

    def test_a_shrunk_picture_counts_as_the_pixels_the_model_saw(self):
        self.add(sha="shrunk")
        self.q.finish(self.q.claim(), {"seconds": 470, "device": "cpu", "enlarged": True, "in_w": 2203, "in_h": 2748,
                                       "shrunk": [734, 916]})                       # an older record
        self.assertAlmostEqual(self.q.average_rate("cpu", 1), 470 / (734 * 916 / 1e6), places=3)
        self.add(sha="new")
        self.q.finish(self.q.claim(), {"seconds": 100, "device": "cuda", "enlarged": True, "in_w": 2203, "in_h": 2748,
                                       "work_w": 1000, "work_h": 1000, "shrunk": [734, 916]})
        self.assertAlmostEqual(self.q.average_rate("cuda", 1), 100.0, places=3)     # work_w wins when it's there


class GpuShareTests(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.lock = Path(self.t.name) / "gpu.lock"

    def tearDown(self):
        self.t.cleanup()

    def test_take_release_and_stale_locks(self):
        alive = {111: True, 222: False}.get
        self.assertTrue(gpu_share.try_take(self.lock, "finder upscale", pid=111, alive=lambda p: alive(p, False)))
        self.assertFalse(gpu_share.try_take(self.lock, "other", pid=333, alive=lambda p: alive(p, False)))
        gpu_share.release(self.lock, pid=333)                   # not ours: stays
        self.assertTrue(self.lock.exists())
        gpu_share.release(self.lock, pid=111)
        self.assertFalse(self.lock.exists())
        self.lock.write_text(json.dumps({"owner": "v7", "pid": 222, "since": "x"}))   # its process is gone
        self.assertTrue(gpu_share.try_take(self.lock, "finder upscale", pid=111, alive=lambda p: alive(p, False)))

    def test_busy_reasons(self):
        noon = datetime.datetime(2026, 12, 4, 12, 0)
        free = dict(alive=lambda p: True, mib=lambda: 9000)
        self.assertIsNone(gpu_share.busy_reason(self.lock, noon, **free))
        self.assertEqual(gpu_share.busy_reason(self.lock, datetime.datetime(2026, 12, 4, 3, 10), **free),
                         "night window")
        self.assertIn("MiB", gpu_share.busy_reason(self.lock, noon, alive=lambda p: True, mib=lambda: 3000))
        self.lock.write_text(json.dumps({"owner": "v7", "pid": 5, "since": "14:23"}))
        self.assertIn("held by v7", gpu_share.busy_reason(self.lock, noon, **free))


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.q = Queue(Path(self.t.name) / "up")
        self.s = upscale_worker.settings({"upscale": {"gpu_lock": str(Path(self.t.name) / "gpu.lock")}})

    def tearDown(self):
        self.t.cleanup()

    def test_a_job_runs_and_the_lock_is_let_go_even_on_failure(self):
        lock = Path(self.s["gpu_lock"])
        self.q.add(1, "user_two", b"x", ".jpg", "a", "src")

        def device_for(s):
            gpu_share.try_take(lock, "finder upscale")
            return "cuda"

        def boom(q, job, device, s):
            raise RuntimeError("the child blew up")

        with self.assertRaises(RuntimeError):
            upscale_worker.step(self.q, self.s, runner=boom, device_for=device_for)
        self.assertFalse(lock.exists())                         # released in the finally
        self.q.requeue_stale()
        ok = upscale_worker.step(self.q, self.s, device_for=device_for,
                                 runner=lambda q, job, device, s: {"ok": True, "seconds": 5, "device": device})
        self.assertTrue(ok)
        done = self.q.unposted()[0]
        self.assertEqual((done["status"], done["result"]["device"]), ("done", "cuda"))
        self.assertFalse(upscale_worker.step(self.q, self.s, runner=None, device_for=None))   # nothing waiting

    def test_the_cpu_child_cant_see_the_card(self):
        seen = {}

        class FakePopen:
            pid, returncode = 1, 1

            def __init__(self, cmd, env, creationflags, **k):
                seen.update(env=env, cmd=cmd, flags=creationflags)

            def poll(self):
                return 1

            def wait(self, timeout=None):
                return 1

        job = self.q.add(1, "user_two", b"x", ".jpg", "a", "src")
        real = upscale_worker.subprocess.Popen
        upscale_worker.subprocess.Popen = FakePopen
        try:
            out = upscale_worker.run_child(self.q, job, "cpu", self.s, python="py")
        finally:
            upscale_worker.subprocess.Popen = real
        self.assertEqual(seen["env"]["CUDA_VISIBLE_DEVICES"], "-1")
        self.assertFalse(seen["flags"] & upscale_worker.BELOW_NORMAL)    # normal priority by default
        self.assertTrue(seen["flags"] & upscale_worker.NORMAL or upscale_worker.os.name != "nt")   # asked for outright
        self.assertEqual(seen["env"]["TT_MODELS"], self.s["models"])
        self.assertIn("--device", seen["cmd"])
        self.assertFalse(out["ok"])


class BasicTests(unittest.TestCase):
    def test_cleanup_choice_follows_the_pipeline_rule(self):
        m = lambda q, block=0.5: SimpleNamespace(jpeg_quality=q, blockiness=block)  # noqa: E731
        self.assertEqual(basic.jpeg_step(m(40)), "fbcnn")
        self.assertEqual(basic.jpeg_step(m(None, 2.0)), "fbcnn")        # a strong 8x8 grid, even in a PNG
        self.assertEqual(basic.jpeg_step(m(60)), "dejpg")
        self.assertEqual(basic.jpeg_step(m(85)), "dejpg_60")
        self.assertIsNone(basic.jpeg_step(m(95)))
        self.assertIsNone(basic.jpeg_step(m(None)))

    @unittest.skipUnless(HEIF, "pillow_heif isn't in this venv (it is on GPU-HOST)")
    def test_a_picture_goes_through_and_comes_out_as_jpg_and_heic(self):
        class Fake:
            device = "cpu"

            def spandrel(self, path, rgb, out_scale=None):
                k = out_scale or 4
                return rgb if "restore" in str(path) else np.repeat(np.repeat(rgb, k, 0), k, 1)

            def gater(self, rgb):
                return rgb

        with tempfile.TemporaryDirectory() as d:
            res = basic.run(jpeg_bytes(64, 48, 60), Path(d), "upscaled", Path("dat2.safetensors"), Fake(),
                            log=lambda *a: None, heic=True, long_edge=256)
            self.assertEqual((res["w"], res["h"], res["enlarged"]), (256, 192, True))
            self.assertEqual(sorted(res["files"]), ["upscaled.heic", "upscaled.jpg"])
            self.assertEqual(Image.open(Path(d) / "upscaled.jpg").size, (256, 192))
            self.assertFalse(list(Path(d).glob(".*part")))
            self.assertIn("upscale", res["stages"])                          # the stage times for the log
            self.assertTrue({"decode_measure", "encode_write"} <= set(res["stages"]))
            self.assertEqual((res["in_mp"], res["work_mp"], res["class"]), (0.003, 0.003, "A"))


class TimingLogTests(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name) / "up"
        self.q = Queue(self.root)
        self.s = upscale_worker.settings({"upscale": {"gpu_lock": str(Path(self.t.name) / "gpu.lock")}})
        self.log = upscale_timings.path_for(self.root)

    def tearDown(self):
        self.t.cleanup()

    def run_job(self, runner, device_for):
        self.q.add(1, "user_two", b"x", ".jpg", "a", "src", {"url": "u"}, mp=1.5)
        upscale_worker.step(self.q, self.s, runner=runner, device_for=device_for)

    def test_a_finished_job_leaves_a_line_with_everything_the_estimate_needs(self):
        result = {"ok": True, "seconds": 480.2, "device": "cpu", "enlarged": True, "in_w": 2203, "in_h": 2748,
                  "in_mp": 6.054, "work_w": 734, "work_h": 916, "work_mp": 0.672, "shrink_factor": 3.0, "tile_scale": 4,
                  "upscale_tiles": 25, "stages": {"gater": 60.1, "upscale": 400.0}, "class": "C", "w": 2936, "h": 3664}
        self.run_job(lambda q, job, device, s: result, lambda s: ("cpu", "card busy (held by v7 since 16:09)"))
        (line,) = upscale_timings.read(self.log)
        self.assertEqual((line["status"], line["lane"], line["lane_reason"], line["threads"]),
                         ("done", "cpu", "card busy (held by v7 since 16:09)", 4))
        self.assertEqual((line["result"]["upscale_tiles"], line["result"]["stages"]["upscale"]), (25, 400.0))
        self.assertGreaterEqual(line["queue_wait_s"], 0)
        self.assertIsNotNone(line["wall_s"])
        self.assertNotIn("ok", line["result"])
        self.assertNotIn("name", line)                                        # no names or ids in the log
        self.assertNotIn("uid", line)
        self.assertFalse(line["backfilled"])

    def test_a_failed_attempt_is_logged_too(self):
        self.run_job(lambda q, job, device, s: {"ok": False, "error": "RuntimeError: out of memory", "trace": "..."},
                     lambda s: "cuda")                                        # a plain device name still works
        (line,) = upscale_timings.read(self.log)
        self.assertEqual((line["status"], line["lane"], line["error"]), ("failed", "cuda", "RuntimeError: out of memory"))
        self.assertIsNone(line["threads"])
        self.assertEqual(line["result"], {"error": "RuntimeError: out of memory"})

    def test_a_log_that_cant_be_written_costs_nobody_their_picture(self):
        real = upscale_timings.append
        upscale_timings.append = lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
        try:
            self.run_job(lambda q, job, device, s: {"ok": True, "seconds": 1, "device": "cpu"}, lambda s: ("cpu", ""))
        finally:
            upscale_timings.append = real
        self.assertEqual(self.q.unposted()[0]["status"], "done")

    def test_the_backfill_adds_earlier_jobs_once(self):
        for sha, secs in (("a", 472.1), ("b", 9.6)):
            self.q.add(1, "x", b"x", ".jpg", sha, "src")
            job = self.q.claim()
            self.q.finish(job, {"seconds": secs, "device": "cpu", "enlarged": secs > 100, "in_w": 2203, "in_h": 2748,
                                "sizes": {"upscaled.jpg": 2000}})
        self.assertEqual(upscale_timings.backfill(self.q), 2)
        self.assertEqual(upscale_timings.backfill(self.q), 0)                 # once
        lines = upscale_timings.read(self.log)
        self.assertEqual(sorted(l["wall_s"] for l in lines), [9.6, 472.1])
        self.assertTrue(all(l["backfilled"] for l in lines))
        self.assertEqual(lines[0]["result"]["in_mp"], 6.054)
        self.assertEqual(lines[0]["result"]["out_bytes"], 2000)

    def test_a_half_written_line_is_skipped_on_read(self):
        upscale_timings.append(self.log, {"job": "a"})
        with open(self.log, "ab") as fh:
            fh.write(b'{"job": "b", "lane"')                                  # the writer died mid-line
        self.assertEqual([l["job"] for l in upscale_timings.read(self.log)], ["a"])

    def test_machine_load_between_two_snapshots(self):
        self.assertEqual(upscale_worker.cpu_percent((100, 1000, 1000), (300, 2000, 2000)), 90.0)   # 200 of 2000 idle
        self.assertEqual(upscale_worker.cpu_percent((100, 1000, 1000), (1100, 2000, 2000)), 50.0)  # 1000 of 2000 idle
        self.assertEqual(upscale_worker.cpu_percent((100, 1000, 1000), (2100, 2000, 2000)), 0.0)   # all of it idle
        self.assertIsNone(upscale_worker.cpu_percent(None, (1, 2, 3)))
        self.assertIsNone(upscale_worker.cpu_percent((1, 2, 3), (1, 2, 3)))                         # no time passed

    def test_the_stage_clock(self):
        lap = basic.Lap()
        lap.mark("a")
        lap.mark("b")
        self.assertEqual(list(lap.stages), ["a", "b"])
        self.assertTrue(all(v >= 0 for v in lap.stages.values()))


class PlanTests(unittest.TestCase):
    def test_the_4k_plan(self):
        P = basic.plan_output
        self.assertEqual(P(2203, 2748, 2203, 2748), (2, (3078, 3840)))      # 2x would be 5496 long: shrunk to 4K
        self.assertEqual(P(600, 750, 600, 750), (4, (2400, 3000)))          # small: the full 4x, under 4K
        self.assertEqual(P(1200, 1600, 1200, 1600), (3, (2880, 3840)))      # 3x would be 4800 long: shrunk to 4K
        self.assertEqual(P(4000, 3000, 4000, 3000), (2, (4000, 3000)))      # already 4K: kept at its size, never shrunk
        self.assertEqual(P(734, 916, 2203, 2748), (4, (2936, 3664)))        # shrunk to its real detail: 4x as made, 4K-ish
        self.assertEqual(P(1000, 800, 1000, 800), (4, (4000, 3200)))        # 4000 is within 15% of 4K: no resampling
        self.assertEqual(P(8000, 6000, 8000, 6000), (1, (8000, 6000)))      # too big to enlarge: only cleaned

    def test_low_memory_lowers_the_scale_or_stops(self):
        P = basic.plan_output
        self.assertEqual(P(2203, 2748, 2203, 2748, free_bytes=1_800_000_000)[0], 1)
        self.assertEqual(P(2203, 2748, 2203, 2748, free_bytes=20_000_000_000)[0], 2)
        self.assertEqual(P(1200, 1600, 1200, 1600, free_bytes=2_000_000_000)[0], 2)    # 3x wouldn't fit, 2x does

    def test_the_smear_and_grain_rule_follows_the_pipeline(self):
        m = lambda route, nr: SimpleNamespace(route=route, noise_route=nr)  # noqa: E731
        self.assertTrue(basic.needs_gater(m("C", 0.335), 0.32)[0])          # the Beta copy: smeared phone photo
        self.assertIn("phone smear", basic.needs_gater(m("C", 0.335), 0.32)[1])
        self.assertTrue(basic.needs_gater(m("C", 0.865), 0.32)[0])
        self.assertFalse(basic.needs_gater(m("C", 0.10), 0.32)[0])          # soft but clean: Epsilon's slides, zoom detail
        self.assertFalse(basic.needs_gater(m("D", 0.30), 0.32)[0])          # a sharp photo isn't smeared
        self.assertEqual(basic.needs_gater(m("D", 1.6), 0.32), (True, "grain 1.6"))
        self.assertTrue(basic.needs_gater(m("D", 0.1), 3.5)[0])             # the old full-size reading still counts

    def test_the_jpeg_steps_down_to_fit_the_cap(self):
        from PIL import Image
        rng = np.random.default_rng(4)
        im = Image.fromarray(rng.integers(0, 255, (600, 800, 3), dtype=np.uint8))
        big, q95, _ = basic.encode_jpeg(im, None)
        self.assertEqual(q95, 95)
        data, q, size = basic.encode_jpeg(im, int(len(big) * 0.6))
        self.assertLess(q, 95)
        self.assertLessEqual(len(data), int(len(big) * 0.6))
        self.assertEqual(size, (800, 600))
        data, q, size = basic.encode_jpeg(im, int(len(big) * 0.05))              # nothing helps but a smaller picture
        self.assertLessEqual(len(data), int(len(big) * 0.05))
        self.assertLess(size[0], 800)

    def test_sharpening_touches_brightness_only(self):
        from PIL import Image
        rng = np.random.default_rng(5)
        flat = Image.fromarray(np.full((200, 200, 3), (120, 90, 70), dtype=np.uint8))
        self.assertEqual(basic.sharpen(flat, 0.8).getpixel((100, 100)), flat.getpixel((100, 100)))   # flat stays flat
        edge = np.zeros((200, 200, 3), dtype=np.uint8)
        edge[:, 100:] = (200, 120, 80)
        sharp = np.asarray(basic.sharpen(Image.fromarray(edge), 1.0), dtype=int)
        self.assertGreater(sharp[:, 101:104].max(), 200)                                              # the edge got crisper
        self.assertTrue(np.array_equal(np.asarray(basic.sharpen(Image.fromarray(edge), 0.0)), edge))


class QuietTests(unittest.TestCase):
    """Holding off while owner games or uses the card (Charles, 2026-12-05)."""

    def gate(self, d, **kw):
        from bot import quiet
        self.now = 1000.0
        kw.setdefault("game", lambda: None)
        kw.setdefault("front", lambda: None)
        kw.setdefault("gpu", lambda: 5.0)
        return quiet.Quiet(Path(d), clock=lambda: self.now, log=lambda *a: None, **kw)

    def test_a_game_a_full_screen_window_a_busy_card_or_the_switch_holds_it(self):
        from bot import quiet
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(self.gate(d).why_wait())
            self.assertIn("eldenring.exe", self.gate(d, game=lambda: "eldenring.exe").why_wait())
            self.assertIn("full screen", self.gate(d, front=lambda: "vlc.exe").why_wait())
            self.assertIn("80% busy", self.gate(d, gpu=lambda: 80.0).why_wait())
            # the experiments holding the lock: the card's use is theirs, and the lock protocol handles them
            self.assertIsNone(self.gate(d, gpu=lambda: 99.0, lock_held=lambda: True).why_wait())
            (Path(d) / "quiet").write_text("x")
            self.assertIn("switched upscales off", self.gate(d).why_wait())
            self.assertIn("switched", quiet.paused_note(Path(d), now=1000.0))        # the bot's ETA can say so

    def test_it_waits_for_a_calm_stretch_after_the_game_closes(self):
        from bot import quiet
        with tempfile.TemporaryDirectory() as d:
            playing = {"on": True}
            g = self.gate(d, game=lambda: "game.exe" if playing["on"] else None)
            self.assertTrue(g.why_wait())
            playing["on"] = False
            self.now += 60
            self.assertIn("calm", g.why_wait())                    # tabbed out for a minute: still waiting
            self.now += quiet.CALM_S
            self.assertIsNone(g.why_wait())
            self.assertFalse((Path(d) / "paused.json").exists())

    def test_the_games_are_found_by_their_folder(self):
        from bot import quiet
        self.assertEqual(quiet.game_running([(r"C:\Program Files (x86)\Steam\steamapps\common\Elden Ring\eldenring.exe",
                                              "eldenring.exe")]), "eldenring.exe")
        self.assertIsNone(quiet.game_running([(r"C:\Program Files (x86)\Steam\steam.exe", "steam.exe"),
                                              (r"C:\Windows\explorer.exe", "explorer.exe")]))   # the launcher alone isn't a game

    def test_nothing_starts_while_held_and_a_running_cpu_job_pauses(self):
        with tempfile.TemporaryDirectory() as d:
            q = Queue(Path(d) / "up")
            q.add(1, "x", jpeg_bytes(), "jpg", "sha", "src", {}, 0.5)
            ran = []
            held = SimpleNamespace(why_wait=lambda: "game.exe is running")
            s = upscale_worker.settings({})
            self.assertFalse(upscale_worker.step(q, s, runner=lambda *a, **k: ran.append(1),
                                                 device_for=lambda s: ("cpu", "", {}), gate=held))
            self.assertEqual((ran, len(q.waiting())), ([], 1))

            # the watcher: busy for two looks, then calm; running time excludes the paused stretch
            events, looks = [], iter(["game", "game", None, None])
            clock = {"t": 0.0}

            class Proc:
                pid, n = 1, 0

                def poll(self):
                    Proc.n += 1
                    return 0 if Proc.n > 5 else None

                def kill(self):
                    events.append("kill")

            ok = upscale_worker.watch_child(Proc(), SimpleNamespace(why_wait=lambda: next(looks, None)),
                                            clock=lambda: clock["t"], sleep=lambda x: clock.__setitem__("t", clock["t"] + x),
                                            suspend=lambda: events.append("suspend"), resume=lambda: events.append("resume"))
            self.assertTrue(ok)
            self.assertEqual(events, ["suspend", "resume"])


class BotUpscaleTests(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        root = Path(self.t.name)
        bot = B.FinderBot.__new__(B.FinderBot)
        bot.owner_id = 405
        bot.up_cfg = upscale_worker.settings({"upscale": {
            "owner_only": False, "per_day": 2, "queue_max": 3, "queue_dir": str(root / "up"),
            "out_dir": str(root / "out"), "use_gpu": False, "eta_default_s_per_mp": {"cpu": 900}}})   # the tests' own rate
        bot.upq = Queue(root / "up")
        bot.say = lambda c, u, name=None, **k: c + "|" + ",".join(f"{a}={b}" for a, b in sorted(k.items()))
        bot.name_of = lambda u: "nm"
        bot.alias_for = lambda uid: "Tof"
        bot.log = lambda *a: None
        used = {}
        bot.limits = SimpleNamespace(upscales_used=lambda uid: used.get(uid, 0), until_midnight=lambda: "at midnight",
                                     charge_upscale=lambda uid: used.__setitem__(uid, used.get(uid, 0) + 1))
        self.bot, self.root = bot, root

    def tearDown(self):
        self.t.cleanup()

    def ask(self, uid, data=None):
        return asyncio.run(self.bot.queue_upscale(SimpleNamespace(id=uid), data or jpeg_bytes(), "src", {"url": "u"}))

    def test_queueing_rules(self):
        self.assertEqual(self.ask(1), ("upscale_queued", {"pos": 1, "eta": "about 10 min"}))   # 0.5 MP x 900 s
        self.assertEqual(self.ask(1)[0], "upscale_dupe")                       # the same picture again
        self.assertEqual(self.ask(1, jpeg_bytes(65))[1]["eta"], "about 15 min")
        self.assertEqual(self.ask(1, jpeg_bytes(66)), ("upscale_cap", {"used": 2, "reset": "at midnight"}))
        self.assertEqual(self.ask(405, jpeg_bytes(67))[0], "upscale_queued")    # Charles has no cap
        self.assertEqual(self.ask(405, jpeg_bytes(68))[0], "upscale_full")      # the line holds 3
        self.assertEqual(self.ask(2, b"not a picture")[0], "upscale_full")
        self.bot.upq.claim()
        self.assertEqual(self.ask(2, b"not a picture")[0], "upscale_full")      # the claimed one still counts
        self.bot.up_cfg["owner_only"] = True
        self.assertEqual(self.ask(3)[0], "not_yet")

    def finished(self, enlarged=True, sizes=(3_000_000, 6_000_000), status="done"):
        job = self.bot.upq.add(9, "user_one", b"x", ".jpg", "s", "src", {"url": "https://discord.com/channels/1/2/3"})
        job = self.bot.upq.claim()
        folder = self.root / "out" / job["token"]
        folder.mkdir(parents=True)
        for name, n in zip(("upscaled.heic", "upscaled.jpg"), sizes):
            (folder / name).write_bytes(b"x" * 10)
        res = {"in_w": 600, "in_h": 800, "w": 2400, "h": 3200, "enlarged": enlarged, "steps": ["dejpg_60 (q 85)"],
               "seconds": 60, "device": "cpu", "files": ["upscaled.jpg", "upscaled.heic"],
               "sizes": {"upscaled.heic": sizes[0], "upscaled.jpg": sizes[1]}}
        if status == "done":
            self.bot.upq.finish(job, res)
        else:
            job["attempts"] = 2
            self.bot.upq.fail(job, "boom")
        return next(j for j in self.bot.upq.unposted() if j["id"] == job["id"])

    def test_the_posted_message_with_links(self):
        self.bot.up_cfg["public_base_url"] = "https://grabbed.example.ts.net/"
        job = self.finished()
        text, files = self.bot.upscale_message(job, 10 * 1024 * 1024)
        self.assertTrue(text.startswith("upscale_done|"))
        self.assertIn("600x800 → 2400x3200 (scrubbed: jpeg crust)", text)
        self.assertIn(f"heic: <https://grabbed.example.ts.net/{job['token']}/upscaled.heic>", text)
        self.assertIn("-# links die in 7 days", text)
        self.assertEqual([f.name for f in files], ["upscaled.jpg"])              # the jpg shows inline
        self.assertEqual([f.name for f in self.bot.upscale_message(job, 4_000_000)[1]], ["upscaled.heic"])
        self.assertEqual(self.bot.upscale_message(job, 1_000_000)[1], [])        # both over the server's upload cap

    def test_without_links_the_jpg_goes_up_or_the_heic_when_the_jpg_is_too_big(self):
        job = self.finished(enlarged=False, sizes=(3_000_000, 4_000_000))
        text, files = self.bot.upscale_message(job, 10 * 1024 * 1024)
        self.assertTrue(text.startswith("upscale_cleaned|"))
        self.assertNotIn("links", text)
        self.assertEqual([f.name for f in files], ["upscaled.jpg"])              # the jpg shows inline
        job = self.finished(sizes=(8_000_000, 12_000_000))
        self.assertEqual([f.name for f in self.bot.upscale_message(job, 10 * 1024 * 1024)[1]], ["upscaled.heic"])
        text, files = self.bot.upscale_message(job, 2_000_000)
        self.assertEqual(files, [])
        self.assertIn("too big for discord", text)

    def test_posting_drops_the_files_discord_now_has(self):
        job = self.finished()
        sent = []

        class Channel:
            guild = SimpleNamespace(filesize_limit=10 * 1024 * 1024)

            async def send(self, text, files, allowed_mentions):
                sent.append((text, [f.filename for f in files]))
                return SimpleNamespace(jump_url="https://discord.com/channels/1/2/9")

        import discord
        self.bot.discord = discord
        self.bot.limits.refund_upscale = lambda uid: None
        asyncio.run(self.bot.post_upscale(Channel(), job))
        self.assertTrue(sent[0][0].startswith("<@9> upscale_done|"))
        self.assertEqual(sent[0][1], ["upscaled.jpg"])
        self.assertEqual(self.bot.upq.unposted(), [])
        folder = self.root / "out" / job["token"]
        self.bot.sweep_upscales()
        self.assertTrue(folder.exists())                                  # kept for a minute after posting
        now = self.bot.upq.clock()
        self.bot.upq.clock = lambda: now + 61
        self.bot.sweep_upscales()
        self.assertFalse(folder.exists())                                 # then gone: Discord has it

    def test_the_search_before_an_upscale(self):
        from bot import finder_core as C
        big = jpeg_bytes(120, 90)
        bot = self.bot
        bot.gate = SimpleNamespace(check=lambda data: GateResult(True, 1, "Beta", 0.7))
        bot.history = SimpleNamespace(record=lambda *a: None)
        bot.limits.check = lambda uid, cooldown=True: (None, {})
        bot.limits.charge = lambda uid, n=1: None
        bot.finder = SimpleNamespace(months_left=lambda: 100, http=None, find=lambda d, n, l: C.Result(
            C.BIGGER, {"direct": "https://x/big.jpg", "site": "weibo", "new_w": 120, "new_h": 90}, searched=True))
        real = C.W.download
        C.W.download = lambda http, url: big
        try:
            data, note, stop = asyncio.run(bot.best_copy(SimpleNamespace(id=1), jpeg_bytes(), None))
            self.assertEqual((data, stop), (big, None))
            self.assertIn("bigger copy on weibo", note)
            bot.finder.find = lambda d, n, l: C.Result(C.ALREADY, {}, searched=True)
            mine = jpeg_bytes(30, 20)
            self.assertEqual(asyncio.run(bot.best_copy(SimpleNamespace(id=1), mine, None))[0], mine)
            bot.limits.check = lambda uid, cooldown=True: ("user_cap", {})
            self.assertIn("out of searches", asyncio.run(bot.best_copy(SimpleNamespace(id=1), mine, None))[1])
            # no face: searched at 1x when the person check finds someone or can't say, refused when it finds nobody
            bot.gate = SimpleNamespace(check=lambda data: GateResult(True, 0))
            charged = []
            bot.limits.check = lambda uid, cooldown=True: (None, {})
            bot.limits.charge = lambda uid, n=1: charged.append(n)
            bot.person_gate = SimpleNamespace(check=lambda data: SimpleNamespace(on=True, person=True))
            out = asyncio.run(bot.best_copy(SimpleNamespace(id=1), mine, None))
            self.assertEqual((out[2], charged), (None, [1]))
            bot.person_gate = SimpleNamespace(check=lambda data: SimpleNamespace(on=False, person=False))
            out = asyncio.run(bot.best_copy(SimpleNamespace(id=1), mine, None))
            self.assertEqual((out[2], charged), (None, [1, 1]))              # the check couldn't say: it searches
            bot.person_gate = SimpleNamespace(check=lambda data: SimpleNamespace(on=True, person=False))
            out = asyncio.run(bot.best_copy(SimpleNamespace(id=1), mine, None))
            self.assertEqual((out[2], charged), ("not_kpop", [1, 1]))        # nothing in it: no search, nothing spent
        finally:
            C.W.download = real

    def test_an_upscale_keeps_his_picture_when_only_another_frame_is_bigger(self):
        from bot import finder_core as C
        mine = jpeg_bytes(30, 20)
        bot = self.bot
        bot.gate = SimpleNamespace(check=lambda data: GateResult(True, 1, "Beta", 0.7))
        bot.history = SimpleNamespace(record=lambda *a: None)
        bot.limits.check = lambda uid, cooldown=True: (None, {})
        bot.limits.charge = lambda uid, n=1: None
        near = C.Result(C.BIGGER, {"direct": "https://x/other-frame.jpg", "site": "weibo", "near": True,
                                   "new_w": 120, "new_h": 90}, searched=True)
        bot.finder = SimpleNamespace(months_left=lambda: 100, http=None, find=lambda d, n, l: near)
        data, note, stop = asyncio.run(bot.best_copy(SimpleNamespace(id=1), mine, None))
        self.assertEqual((data, stop), (mine, None))                      # his own picture, never the other frame
        self.assertIn("isn't your exact picture", note)
        self.assertIn("https://x/other-frame.jpg", note)

    def test_no_upscale_button_under_a_near_copy(self):
        from bot import finder_core as C
        import discord
        bot = self.bot
        bot.discord = discord
        near = C.Result(C.BIGGER, {"direct": "https://x/other-frame.jpg", "near": True})
        self.assertIsNone(bot.add_upscale_button(None, near))
        exact = C.Result(C.BIGGER, {"direct": "https://x/real.jpg"})
        self.assertEqual([b.label for b in bot.add_upscale_button(None, exact).children], ["upscale"])

    def test_the_help_message(self):
        bot = self.bot
        bot.cfg = {"results_channel": 500}
        bot.up_cfg["channel"] = 600
        bot.limits.per_user = 10
        bot.limits.left_today = lambda uid: 8
        bot.finder = SimpleNamespace(months_left=lambda: 300)
        bot.client = SimpleNamespace(user=SimpleNamespace(id=777))
        text = bot.help_text(SimpleNamespace(id=1))
        self.assertLessEqual(len(text), 2000)
        self.assertNotIn("@ me", text)                                   # the real tag, for the less techy ones
        for bit in ("<#500>", "<#600>", "<@777> upscale basic", "<@777> left", "Original roulette", "Find biggest copy",
                    "8 searches left"):
            self.assertIn(bit, text)
        self.assertNotRegex(text, "[\u2013\u2014{}]|half|gpu-host|GPU-HOST|charles")
        bot.limits.uncapped = True                                        # no daily caps: it says so, and no count
        bot.up_cfg["per_day"] = 0
        text = bot.help_text(SimpleNamespace(id=1))
        self.assertIn("no daily cap rn", text)
        self.assertIn("no daily cap rn either", text)
        self.assertNotIn("searches left for you today", text)
        self.assertNotRegex(text, "[{}]|1000000000")

    def test_the_scrub_words_name_only_what_was_cleaned(self):
        steps = ["gaterv3 (phone smear: class C, shadow noise 0.335)", "shrunk to its real detail (734x916, blown up about 3x)"]
        self.assertEqual(B.scrubbed_words(steps), ["phone smear"])
        self.assertEqual(B.scrubbed_words(["fbcnn (JPEG quality 40, blockiness 2)", "gaterv3 (grain 1.6)"]),
                         ["jpeg crust", "grain"])
        self.assertEqual(B.scrubbed_words([]), [])

    def test_a_failure_says_so(self):
        job = self.finished(status="failed")
        self.assertEqual(self.bot.upscale_message(job, 10_000_000), ("upscale_failed|", []))

    def test_the_sweep_only_deletes_a_job_s_own_folder(self):
        job = self.finished()
        self.bot.upq.mark_posted(job["id"])
        keep = self.root / "out" / "someone-elses"
        keep.mkdir()
        (keep / "a.jpg").write_bytes(b"x")
        self.bot.sweep_upscales()                                                # not 7 days yet
        self.assertTrue((self.root / "out" / job["token"]).exists())
        self.bot.upq.clock = lambda: 4_000_000_000.0
        self.bot.sweep_upscales()
        self.assertFalse((self.root / "out" / job["token"]).exists())
        self.assertTrue((keep / "a.jpg").exists())                               # nothing by age alone

    def test_the_eta_follows_the_pixels_the_model_will_see(self):
        from unittest import mock
        from pipeline import measure
        data = jpeg_bytes(1000, 1000)
        sharp = SimpleNamespace(route="D", blown_up=1.0)
        enlarged = SimpleNamespace(route="C", blown_up=3.0)
        with mock.patch.object(measure, "measure", return_value=sharp):
            self.assertAlmostEqual(B.work_megapixels(data), 1.0, places=3)
        with mock.patch.object(measure, "measure", return_value=enlarged):
            self.assertAlmostEqual(B.work_megapixels(data), 1.0 / 9, places=3)      # shrunk 3x each way first
        with mock.patch.object(measure, "measure", side_effect=RuntimeError("no cv2")):
            self.assertAlmostEqual(B.work_megapixels(data), 1.0, places=3)          # unmeasurable: the plain size

    def status_bot(self, order):
        """The bot with its replies recorded: a reply returns a message whose edits are recorded too."""
        bot = self.bot
        bot.up_cfg["owner_only"] = False
        bot.up_cfg["channel"] = 0               # no #zoom-and-enhance here: the status message is a reply in place
        bot.command_of = lambda msg: "upscale basic"
        bot.react_msg = lambda *a, **k: asyncio.sleep(0)
        bot.client = SimpleNamespace(user=SimpleNamespace(id=777))

        class Sent:
            async def edit(self, content=None, **k):
                order.append("edit: " + content)

        async def reply(msg, content, **k):
            order.append("reply: " + content)
            return Sent()

        bot.reply = reply
        return bot

    def test_the_eta_reply_comes_before_the_search(self):
        # Charles, 2026-12-04: "i sent a test request, no eta response though?" The search took minutes
        order = []
        bot = self.status_bot(order)
        pic = SimpleNamespace(name="a.jpg", source_url="")
        bigger = jpeg_bytes(90, 70)

        async def source(msg):
            return [(pic, False, jpeg_bytes())]

        async def best(user, data, p):
            order.append("search")
            return bigger, "found a bigger copy on weibo first", None

        bot.upscale_sources, bot.best_copy = source, best
        msg = SimpleNamespace(author=SimpleNamespace(id=1), jump_url="u")
        asyncio.run(bot.request_upscale(msg))
        self.assertTrue(order[0].startswith("reply: upscale_queued|eta=about 10 min,pos=1"))   # first, with the ETA
        self.assertIn("checking for a bigger copy", order[0])
        self.assertEqual(order[1], "search")
        self.assertTrue(order[2].startswith("edit: upscale_queued"))                          # the same message,
        self.assertTrue(order[2].endswith("found a bigger copy on weibo first"))             # with the finding
        self.assertEqual(len(order), 3)
        self.assertEqual(len(bot.upq.waiting()), 1)

        order.clear()                                       # a search that stops the upscale: its line, same message
        async def stopped(user, data, p):
            return None, "", "not_kpop"
        bot.best_copy = stopped
        asyncio.run(bot.request_upscale(SimpleNamespace(author=SimpleNamespace(id=2), jump_url="u")))
        self.assertEqual([o.split("|")[0] for o in order], ["reply: upscale_queued", "edit: upscale_queued"])
        self.assertTrue(order[1].endswith("not_kpop|"))

        order.clear()                                       # a duplicate is turned away before any search
        bot.best_copy = best
        asyncio.run(bot.request_upscale(SimpleNamespace(author=SimpleNamespace(id=1), jump_url="u")))
        self.assertEqual(order, ["reply: upscale_dupe|"])

    def test_several_pictures_are_one_status_message(self):
        # Charles, 2026-12-05: up to 10 with the search's picker, and one message edited instead of one per picture
        order = []
        bot = self.status_bot(order)
        bot.up_cfg["per_day"] = 10
        pics = [SimpleNamespace(name=f"{n}.jpg", source_url="") for n in range(3)]
        msg = SimpleNamespace(author=SimpleNamespace(id=1), jump_url="u")

        def items(base):
            return [(p, True, jpeg_bytes(base + n, 20)) for n, p in enumerate(pics)]

        asyncio.run(bot.run_upscales(msg.author, msg, items(30), bot.upscale_status(msg.author, msg)))
        self.assertEqual(sum(o.startswith("reply: ") for o in order), 1)       # one message ...
        self.assertIn("3 pictures", order[0])
        final = order[-1]
        for n in (1, 2, 3):                                                      # ... saying where each one is
            self.assertIn(f"**{n}** \u00b7 in the line at #{n}", final)
        self.assertEqual(len(bot.upq.waiting()), 3)

        bot.up_cfg["per_day"], bot.up_cfg["queue_max"] = 4, 20   # a cap hit part way through says so and stops
        order.clear()
        asyncio.run(bot.run_upscales(msg.author, msg, items(50), bot.upscale_status(msg.author, msg)))
        self.assertEqual(len(bot.upq.waiting()), 4)
        self.assertIn("**2** \u00b7 upscale_cap", order[-1])
        self.assertIn("the other 1 didn't get in", order[-1])

        order.clear()                                       # a picture the search turns away doesn't stop the rest
        bot.up_cfg["per_day"] = 20
        turned = {"n": 0}

        async def best(user, data, p):
            turned["n"] += 1
            return (None, "", "not_kpop") if turned["n"] == 1 else (data, "", None)

        bot.best_copy = best
        fresh = [(p, False, jpeg_bytes(70 + n, 20)) for n, p in enumerate(pics)]
        asyncio.run(bot.run_upscales(msg.author, msg, fresh, bot.upscale_status(msg.author, msg)))
        self.assertIn("**1** \u00b7 not_kpop", order[-1])
        self.assertIn("**3** \u00b7 in the line", order[-1])
        self.assertEqual(len(bot.upq.waiting()), 6)

    def test_several_pictures_get_the_picker(self):
        import discord
        order = []
        bot = self.status_bot(order)
        bot.discord = discord
        bot.call_name = lambda u: "nm"
        views = []

        async def reply(msg, content, view=None, **k):
            order.append("reply: " + content)
            views.append(view)

        bot.reply = reply
        pics = [SimpleNamespace(name=f"{n}.jpg", source_url="") for n in range(10)]

        async def source(msg):
            return [(p, False, None) for p in pics]

        bot.upscale_sources = source

        async def run():
            await bot.request_upscale(SimpleNamespace(author=SimpleNamespace(id=1), jump_url="u"))

        asyncio.run(run())
        self.assertEqual(order, ["reply: pick_which|count=10"])                # nothing read or queued yet
        self.assertEqual(views[0].children[0].label, "pick from 10")
        self.assertEqual(len(bot.upq.waiting()), 0)

    def test_help_goes_out_privately(self):
        import discord

        async def run():
            bot = self.bot
            bot.discord = discord
            bot.cfg = {"results_channel": 500}
            bot.limits.per_user = 10
            bot.limits.left_today = lambda uid: 8
            bot.finder = SimpleNamespace(months_left=lambda: 300)
            bot.client = SimpleNamespace(user=SimpleNamespace(id=777))
            sent = []

            async def reply(msg, content, files=None, owner=False, view=None):
                sent.append(("public", content, view))

            bot.reply = reply
            await bot.command(SimpleNamespace(author=SimpleNamespace(id=1)), "help")
            kind, content, view = sent[0]
            self.assertEqual(content, B.HELP_STUB)                          # only the stub is public

            class Resp:
                async def send_message(self, content, ephemeral=False):
                    sent.append(("private" if ephemeral else "public", content, None))

            await view.children[0].callback(SimpleNamespace(user=SimpleNamespace(id=2), response=Resp()))
            self.assertEqual(sent[1][0], "private")
            self.assertIn("<@777> upscale basic", sent[1][1])

        asyncio.run(run())

    def test_human_eta(self):
        self.assertEqual([B.human_eta(s) for s in (60, 600, 2400, 3500, 3700, 9000)],
                         ["a few minutes", "about 10 min", "about 40 min", "about an hour", "about an hour",
                          "about 2 hours"])


if __name__ == "__main__":
    unittest.main()

"""Run queued upscale jobs one at a time in isolated child processes.

For each job, acquire the card through `bot/gpu_share.py` (protocol in
`./upscaler\\docs\\gpu-lock.md`). When the card is free or its holder promises to yield
within `wait_for_card_s`, take the lock and run on GPU; otherwise run immediately on CPU
in a child process at normal priority with `CUDA_VISIBLE_DEVICES=-1`. Never talks to Discord.

    python -I bot/upscale_worker.py            runs until data/finder/upscales/stop exists
    python -I bot/upscale_worker.py --once     one job, if there is one (testing)
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bot import basic, gpu_share, quiet, upscale_timings  # noqa: E402
from bot.upscale_queue import Queue  # noqa: E402

BELOW_NORMAL = 0x00004000
# Asked for outright so a child never inherits a below-normal parent's priority.
NORMAL = 0x00000020
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CHILD_TIMEOUT_S = 4 * 3600
WATCH_S = 15
IDLE_POLL_S = 20
STEM = "upscaled"
LOCK_OWNER = "finder upscale"

DEFAULTS = {
    "queue_dir": str(ROOT / "data" / "finder" / "upscales"),
    "out_dir": str(ROOT / "data" / "finder" / "upscales" / "out"),
    "models": r"./upscaler\models",
    "upscaler": (
        r"./workspace\src\traiNNer-redux\experiments"
        r"\4x_group_DAT2_ft\models\net_g_ema_65000.safetensors"
    ),
    "gpu_lock": r"./upscaler\logs\gpu.lock",
    "cpu_threads": 4,
    # Normal priority keeps CPU jobs moving while other CPU workloads fill the machine.
    "cpu_priority": "normal",
    "use_gpu": True,
    # Maximum wait for a lock holder that has promised to give way.
    "wait_for_card_s": 720,
    "max_file_mb": 9.5,
    # Export target long edge (4K).
    "long_edge": 3840,
    "sharpen": 1.0,
    # Downscale previously enlarged inputs back to their real detail before upscaling.
    "shrink_blown_up": True,
    "heic": False,
    # Default seconds per model megapixel before real jobs have been timed.
    "eta_default_s_per_mp": {"cpu": 700, "cuda": 20},
}


def settings(config: dict) -> dict:
    """Merge the upscale section of `config` over `DEFAULTS`."""
    return {**DEFAULTS, **(config.get("upscale") or {})}


def log(message: str) -> None:
    """Print a timestamped worker log line, replacing unencodable characters."""
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} upscale worker: {message}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", "replace").decode(), flush=True)


def pick_device(worker_settings: dict) -> tuple[str, str, dict]:
    """Choose CUDA or CPU for one job and return `(device, reason, note)`.

    When `"cuda"` is returned, the GPU lock is held and the caller must release it. `note`
    carries `card_wait_s` and `card_outcome` for the timing log.
    """
    if not worker_settings["use_gpu"]:
        note = {"card_wait_s": 0.0, "card_outcome": "switched off"}
        return "cpu", "the card is switched off in the config", note
    card_choice = gpu_share.get_card(
        Path(worker_settings["gpu_lock"]),
        owner=LOCK_OWNER,
        wait_for_card_s=float(worker_settings["wait_for_card_s"]),
        log=log,
    )
    note = {"card_wait_s": card_choice["waited_s"], "card_outcome": card_choice["outcome"]}
    if card_choice["lane"] == "cpu":
        reason = card_choice["reason"]
        log(f"card busy ({reason}), so this one runs on the CPU")
        return "cpu", f"card busy ({reason})", note
    if card_choice["waited_s"]:
        log(f"got the card after waiting {card_choice['waited_s']:.0f} s")
    return "cuda", "", note


def cpu_snapshot():
    """Return `(idle, kernel, user)` Windows system times, or None elsewhere.

    Used to compute overall machine busy percentage across a job's runtime.
    """
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    parts = [wintypes.FILETIME() for _ in range(3)]
    if not ctypes.windll.kernel32.GetSystemTimes(*[ctypes.byref(item) for item in parts]):
        return None
    return tuple((item.dwHighDateTime << 32) | item.dwLowDateTime for item in parts)


def cpu_percent(before, after) -> float | None:
    """Return whole-machine busy percentage between two snapshots, or None."""
    if not before or not after:
        return None
    # Kernel time already includes idle time.
    total = (after[1] - before[1]) + (after[2] - before[2])
    return round(100.0 * (1 - (after[0] - before[0]) / total), 1) if total > 0 else None


def watch_child(proc, gate=None, timeout_s: float = CHILD_TIMEOUT_S, **options) -> bool:
    """Wait for `proc`, suspending it while `gate` requests quiet time.

    Returns False and kills `proc` if active running time exceeds `timeout_s`.
    """
    allowed = {"clock", "sleep", "suspend", "resume"}
    unknown = set(options) - allowed
    if unknown:
        raise TypeError(f"watch_child() got unexpected keyword argument {sorted(unknown)[0]!r}")
    clock = options.get("clock", time.monotonic)
    sleep = options.get("sleep", time.sleep)
    suspend = options.get("suspend") or (lambda: _each(proc.pid, "suspend"))
    resume = options.get("resume") or (lambda: _each(proc.pid, "resume"))
    ran, last, held = 0.0, clock(), False
    while proc.poll() is None:
        sleep(WATCH_S if gate is not None else 2)
        now = clock()
        if not held:
            ran += now - last
        last = now
        if ran > timeout_s:
            if held:
                resume()
            proc.kill()
            return False
        if gate is None:
            continue
        why = gate.why_wait()
        if why and not held:
            log(f"pausing the running job: {why}")
            suspend()
            held = True
        elif not why and held:
            log("calm again, the job goes on")
            resume()
            held = False
    return True


def _each(pid: int, what: str) -> None:
    """Suspend or resume a process and its children via psutil."""
    try:
        import psutil

        process = psutil.Process(pid)
        for child in [process] + process.children(recursive=True):
            try:
                getattr(child, what)()
            except psutil.Error:
                pass
    except Exception as error:  # noqa: BLE001
        log(f"couldn't {what} the job: {error}")


def _build_child_env(device: str, worker_settings: dict) -> tuple[dict, int]:
    """Build environment variables and Windows creation flags for the child process."""
    env = dict(os.environ, TT_MODELS=worker_settings["models"])
    flags = NO_WINDOW
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        if os.name == "nt":
            priority = worker_settings.get("cpu_priority")
            flags |= BELOW_NORMAL if priority == "below_normal" else NORMAL
    return env, flags


def _build_child_args(
    input_path: Path,
    out_dir: str,
    device: str,
    worker_settings: dict,
    result_path: Path,
) -> list[str]:
    """Build CLI flags for `bot/basic.py` from job paths and settings."""
    args = [
        "-I", str(ROOT / "bot" / "basic.py"),
        "--input", str(input_path),
        "--out", out_dir,
        "--stem", STEM,
        "--upscaler", worker_settings["upscaler"],
        "--device", device,
        "--threads", str(worker_settings["cpu_threads"]),
        "--result", str(result_path),
        "--max-mb", str(worker_settings["max_file_mb"]),
        "--long-edge", str(worker_settings["long_edge"]),
        "--sharpen", str(worker_settings["sharpen"]),
    ]
    if not worker_settings.get("shrink_blown_up", True):
        args.append("--keep-size")
    if worker_settings.get("heic"):
        args.append("--heic")
    return args


def _read_child_result(talk: Path, proc, result_path: Path, timed_out: bool) -> dict:
    """Read the child's output tail and result JSON, cleaning up temp files."""
    try:
        tail = talk.read_text(encoding="utf-8", errors="replace")[-800:]
        talk.unlink()
    except OSError:
        tail = ""
    if timed_out:
        return {"ok": False, "error": f"took over {CHILD_TIMEOUT_S // 3600} hours"}
    try:
        out = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        out = {"ok": False, "error": f"exit {proc.returncode} with no result: {tail}"}
    result_path.unlink(missing_ok=True)
    return out


def run_child(queue: Queue, job: dict, device: str, worker_settings: dict, **options) -> dict:
    """Run one upscale job in an isolated child process and return its result dict."""
    allowed = {"python", "gate"}
    unknown = set(options) - allowed
    if unknown:
        raise TypeError(f"run_child() got unexpected keyword argument {sorted(unknown)[0]!r}")
    python = options.get("python", sys.executable)
    gate = options.get("gate")
    result_path = queue.root / "work" / f"{job['id']}.result.json"
    result_path.unlink(missing_ok=True)
    env, flags = _build_child_env(device, worker_settings)
    out_dir = str(Path(worker_settings["out_dir"]) / job["token"])
    args = _build_child_args(queue.input_of(job), out_dir, device, worker_settings, result_path)
    cmd = [python, *args]
    # Write child output to a file instead of a pipe so a suspended child cannot block.
    talk = queue.root / "work" / f"{job['id']}.out.txt"
    with open(talk, "w", encoding="utf-8", errors="replace") as out_file:
        proc = subprocess.Popen(
            cmd, env=env, creationflags=flags, stdout=out_file, stderr=subprocess.STDOUT
        )
        timed_out = not watch_child(proc, gate if device == "cpu" else None)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return _read_child_result(talk, proc, result_path, timed_out)


def _gate_allows(queue: Queue, gate) -> bool:
    """Return whether the quiet gate allows claiming a waiting job."""
    if gate is None or not queue.waiting():
        return True
    why = gate.why_wait()
    if why:
        if why != getattr(gate, "_said", None):
            log(f"holding the line: {why}")
            gate._said = why
        return False
    gate._said = None
    return True


def _record_step_timing(queue: Queue, job: dict, out: dict, note: dict) -> bool:
    """Append the job's timing entry and return whether the job succeeded."""
    succeeded = bool(out.get("ok"))
    result = {key: value for key, value in out.items() if key not in ("ok", "trace")}
    status = "done" if succeeded else "failed"
    error_text = "" if succeeded else str(out.get("error") or "")
    try:
        record = upscale_timings.record_of(job, result, status=status, error=error_text, **note)
        upscale_timings.append(upscale_timings.path_for(queue.root), record)
    except OSError as error:
        # Logging failure must never cost a finished picture.
        log(f"couldn't write the time log: {error}")
    return succeeded


def _unpack_device(picked) -> tuple[str, str, dict]:
    """Normalize `pick_device` output into `(device, reason, card_note)`."""
    if isinstance(picked, tuple):
        device, reason, card = (tuple(picked) + ("", {}))[:3]
        return device, reason, card or {}
    return picked, "", {}


def step(
    queue: Queue,
    worker_settings: dict,
    runner=run_child,
    device_for=pick_device,
    gate=None,
) -> bool:
    """Claim and run one waiting job unless the gate holds the line.

    Returns True when a job was processed.
    """
    if not _gate_allows(queue, gate):
        return False
    job = queue.claim()
    if job is None:
        return False
    device, reason, card = _unpack_device(device_for(worker_settings))
    log(f"job {job['id']} for {job.get('name')} on the {device.upper()} (try {job['attempts']})")
    ram = basic.free_ram_bytes()
    before, began = cpu_snapshot(), time.time()
    try:
        if gate is not None:
            out = runner(queue, job, device, worker_settings, gate=gate)
        else:
            out = runner(queue, job, device, worker_settings)
    finally:
        if device == "cuda":
            gpu_share.release(Path(worker_settings["gpu_lock"]))
    note = {
        "lane": device,
        "lane_reason": reason,
        "threads": worker_settings["cpu_threads"] if device == "cpu" else None,
        "wall_s": time.time() - began,
        "system_cpu_pct": cpu_percent(before, cpu_snapshot()),
        "free_ram_gb": None if ram is None else round(ram / 1e9, 1),
        "card_wait_s": card.get("card_wait_s"),
        "card_outcome": card.get("card_outcome", ""),
    }
    if _record_step_timing(queue, job, out, note):
        out.pop("ok", None)
        queue.finish(job, out)
        in_size = f"{out.get('in_w')}x{out.get('in_h')}"
        out_size = f"{out.get('w')}x{out.get('h')}"
        log(f"job {job['id']} done in {out.get('seconds')} s: {in_size} -> {out_size}")
    else:
        queue.fail(job, out.get("error") or "unknown error")
        log(f"job {job['id']} failed: {out.get('error')}")
    return True


def code_stamp(root: Path = ROOT) -> float:
    """Return the newest modification time among the bot's Python files."""
    return max((path.stat().st_mtime for path in (Path(root) / "bot").glob("*.py")), default=0.0)


def main(argv=None) -> int:
    """Run the upscale worker loop until the stop file appears or code changes."""
    argv = sys.argv[1:] if argv is None else argv
    config = json.loads((ROOT / "bot" / "config.json").read_text(encoding="utf-8"))
    worker_settings = settings(config)
    queue = Queue(Path(worker_settings["queue_dir"]))
    back = queue.requeue_stale()
    if back:
        log(f"back in line after a stop: {', '.join(back)}")
    gone = gpu_share.clear_stale_waits(Path(worker_settings["gpu_lock"]).with_name("gpu.wait"))
    if gone:
        log(f"cleared {gone} waiting file(s) left by an earlier worker")
    added = upscale_timings.backfill(queue)
    if added:
        log(f"time log: added {added} earlier job(s) from their records")
    gpu_state = "allowed" if worker_settings["use_gpu"] else "off"
    models_dir, out_dir = worker_settings["models"], worker_settings["out_dir"]
    log(f"started; models {models_dir}, out {out_dir}, gpu {gpu_state}")
    stop = queue.root / "stop"
    seen = code_stamp()
    lock = Path(worker_settings["gpu_lock"])

    def lock_held() -> bool:
        """Return whether the GPU lock file currently counts as held."""
        return gpu_share.read_lock(lock)[0] == "held"

    gate = quiet.Quiet(queue.root, lock_held=lock_held, log=log)
    while not stop.exists():
        did = step(queue, worker_settings, gate=gate)
        if "--once" in argv:
            return 0
        if not did:
            # Restart only when idle so an active job is never interrupted.
            if code_stamp() > seen:
                log("the worker's code changed on disk, restarting to load it")
                return 0
            time.sleep(IDLE_POLL_S)
    log("stop file found, exiting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Share the GPU card with background experiments, falling back to CPU when busy.

The protocol is ./upscaler\\docs\\gpu-lock.md, using three files in ./upscaler\\logs\\:

  gpu.lock            {"owner", "pid", "since"}: active card holder. Free when missing or
                      when its parsed PID is dead. Unreadable locks count as held.
  gpu.wait\\<pid>.json {"owner": "finder upscale", "pid", "request": true, "since"}:
                      waiting request entry inspected by holders at checkpoints.
  gpu.promise         {"pid", "owner", "gives_way_by": unix seconds, "at"}: when the
                      holder next yields to a request. Valid only while its PID holds lock.

`get_card()` takes a free lock, polls while a near promise exists (giving up 90 s past the
promised time, when the promise moves too far or vanishes, or at the night window), or routes
immediately to CPU otherwise. The card also counts as busy during the night window (03:00 to
03:50) or when free VRAM is below NEED_FREE_MIB.
"""

from dataclasses import dataclass
import datetime
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Callable

NIGHT = (datetime.time(3, 0), datetime.time(3, 50))
NEED_FREE_MIB = 5000
POLL_S = 2.0
GRACE_S = 90.0
# Wait time after taking the lock for the yielding job to free GPU memory.
FREE_WAIT_S = 30.0
# Extra polling window if a promise disappears while the lock is still held, because a holder
# giving way removes its promise and lock in the same instant.
GONE_GRACE_S = 10.0
GONE_POLL_S = 0.5
WAIT_OWNER = "finder upscale"
UNREADABLE = {"owner": "?", "pid": 0, "since": "?", "unreadable": True}


def span(seconds: float) -> str:
    """Format `seconds` as whole seconds under 90 s, otherwise whole minutes."""
    seconds = max(float(seconds), 0.0)
    return f"{round(seconds)} s" if seconds < 90 else f"{round(seconds / 60)} min"


def _pid_alive(pid: int) -> bool:
    """Return whether a process with `pid` is currently running."""
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return str(pid) in out.stdout


def read_lock(lock: Path, alive=_pid_alive) -> tuple[str, dict]:
    """Read `lock` and return `("free", {})`, `("stale", info)`, or `("held", info)`.

    A lock file that exists but cannot be opened or parsed counts as held; only a parsed lock
    whose PID is dead counts as stale and may be deleted.
    """
    try:
        text = Path(lock).read_text(encoding="utf-8")
    except FileNotFoundError:
        return "free", {}
    except OSError:
        return "held", dict(UNREADABLE)
    try:
        info = json.loads(text)
        pid = int(info["pid"])
    except (ValueError, TypeError, KeyError, AttributeError):
        return "held", dict(UNREADABLE)
    return ("held", info) if alive(pid) else ("stale", info)


def holder(lock: Path, alive=_pid_alive) -> dict | None:
    """Return the active lock holder dict, or None when free or stale."""
    state, info = read_lock(lock, alive)
    return info if state == "held" else None


def free_mib() -> int | None:
    """Return free GPU memory in MiB from nvidia-smi, or None on failure."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return int(out.stdout.split()[0])
    except Exception:  # noqa: BLE001  (no nvidia-smi or no card: treat as busy)
        return None


def in_night(now: datetime.datetime) -> bool:
    """Return whether `now` falls inside the scheduled night window."""
    return NIGHT[0] <= now.time() < NIGHT[1]


def status(
    lock: Path,
    now: datetime.datetime | None = None,
    alive=_pid_alive,
    mib=free_mib,
) -> tuple[str, str]:
    """Return `(kind, text)` describing whether the card is free or why it is busy.

    `kind` is `"free"`, `"night"`, `"held"`, or `"memory"`.
    """
    now = now or datetime.datetime.now()
    if in_night(now):
        return "night", "night window"
    state, info = read_lock(lock, alive)
    if state == "held":
        if info.get("unreadable"):
            return "held", "the lock file can't be read, so a job is taking the card"
        return "held", f"held by {info.get('owner')} since {info.get('since')}"
    free = mib()
    if free is None or free < NEED_FREE_MIB:
        return "memory", f"only {free} MiB free"
    return "free", ""


def busy_reason(
    lock: Path,
    now: datetime.datetime | None = None,
    alive=_pid_alive,
    mib=free_mib,
) -> str | None:
    """Return why the card cannot take a job right now, or None when it is free."""
    kind, text = status(lock, now, alive, mib)
    return None if kind == "free" else text


def try_take(lock: Path, owner: str, pid: int | None = None, alive=_pid_alive) -> bool:
    """Take `lock` immediately if free or stale, returning whether it succeeded.

    Only a parsed lock with a dead PID is deleted; an unreadable lock is left untouched.
    """
    lock = Path(lock)
    if holder(lock, alive) is not None:
        return False
    lock.unlink(missing_ok=True)
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except (FileExistsError, PermissionError):
        return False
    payload = {
        "owner": owner,
        "pid": pid or os.getpid(),
        "since": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with os.fdopen(lock_fd, "w", encoding="utf-8") as lock_file:
        json.dump(payload, lock_file)
    return True


def release(lock: Path, pid: int | None = None) -> None:
    """Release `lock` if it is currently held by `pid`."""
    lock = Path(lock)
    target_pid = pid or os.getpid()
    try:
        info = json.loads(lock.read_text(encoding="utf-8"))
        if int(info.get("pid") or 0) == target_pid:
            lock.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError, AttributeError):
        pass


# -- promise and waiting list -----------------------------------------------------------------


def read_promise(path: Path, lock_pid: int | None) -> dict | None:
    """Return the holder's promise dict if its PID matches `lock_pid`, else None.

    Returns `{"gives_way_by": unix seconds, "owner", "pid", ...}` for valid promises.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        gives_way_by, pid = float(payload["gives_way_by"]), int(payload["pid"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    return dict(payload, gives_way_by=gives_way_by) if lock_pid and pid == int(lock_pid) else None


def write_wait(wait_dir: Path, pid: int, owner: str = WAIT_OWNER) -> Path:
    """Write a waiting-list file named after `pid` and return its path."""
    wait_dir = Path(wait_dir)
    wait_dir.mkdir(parents=True, exist_ok=True)
    path = wait_dir / f"{pid}.json"
    tmp = path.with_name(f".{path.name}.part")
    payload = {
        "owner": owner,
        "pid": pid,
        "request": True,
        "since": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)
    return path


def remove_wait(path: Path | None) -> None:
    """Delete a waiting-list file if it exists, ignoring OS errors."""
    try:
        if path:
            Path(path).unlink(missing_ok=True)
    except OSError:
        pass


def clear_stale_waits(wait_dir: Path, alive=_pid_alive, owner: str = WAIT_OWNER) -> int:
    """Delete waiting files owned by `owner` whose PID is gone, leaving others alone."""
    removed = 0
    try:
        files = list(Path(wait_dir).glob("*.json"))
    except OSError:
        return 0
    for wait_file in files:
        try:
            info = json.loads(wait_file.read_text(encoding="utf-8"))
            if info.get("owner") == owner and not alive(int(info.get("pid") or 0)):
                wait_file.unlink(missing_ok=True)
                removed += 1
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return removed


# -- getting the card -------------------------------------------------------------------------


@dataclass(frozen=True)
class _CardContext:
    """Hold paths, identity, and callbacks for a single `get_card()` call."""

    lock: Path
    owner: str
    wait_for_card_s: float
    promise_path: Path
    wait_dir: Path
    pid: int
    clock: Callable[[], float]
    sleep: Callable[[float], None]
    alive: Callable[[int], bool]
    mib: Callable[[], int | None]
    log: Callable[..., None]


def _parse_plan_options(extra_args: tuple, options: dict) -> tuple:
    """Validate and extract optional `now`, `alive`, `mib`, and `clock` for `plan()`."""
    names = ("now", "alive", "mib", "clock")
    if len(extra_args) > len(names):
        raise TypeError(f"plan() takes at most {3 + len(names)} positional arguments")
    bound = dict(zip(names, extra_args))
    for key in bound:
        if key in options:
            raise TypeError(f"plan() got multiple values for argument {key!r}")
    merged = {**bound, **options}
    unknown = set(merged) - set(names)
    if unknown:
        raise TypeError(f"plan() got unexpected keyword argument {sorted(unknown)[0]!r}")
    return (
        merged.get("now"),
        merged.get("alive", _pid_alive),
        merged.get("mib", free_mib),
        merged.get("clock", time.time),
    )


def plan(
    lock: Path,
    wait_for_card_s: float = 720.0,
    promise_path: Path | None = None,
    *extra_args,
    **options,
) -> dict:
    """Predict what a queued job would do now without touching the lock.

    Returns `{"lane": "cuda" or "cpu", "wait_max_s", "reason"}` for ETA estimation.
    """
    now, alive, mib, clock = _parse_plan_options(extra_args, options)
    lock = Path(lock)
    kind, text = status(lock, now, alive, mib)
    if kind == "free":
        return {"lane": "cuda", "wait_max_s": 0.0, "reason": ""}
    if kind != "held":
        return {"lane": "cpu", "wait_max_s": 0.0, "reason": text}
    state, info = read_lock(lock, alive)
    held_pid = info.get("pid") if state == "held" else None
    promise = read_promise(promise_path or lock.with_name("gpu.promise"), held_pid)
    if promise is None:
        return {"lane": "cpu", "wait_max_s": 0.0, "reason": f"{text}, no promise to give way"}
    ahead = promise["gives_way_by"] - clock()
    if ahead > wait_for_card_s:
        wait_text = span(ahead)
        reason = f"{text}, it gives way in about {wait_text}"
        return {"lane": "cpu", "wait_max_s": 0.0, "reason": reason}
    wait_max_s = min(max(ahead, 0.0) + GRACE_S, wait_for_card_s + GRACE_S)
    return {"lane": "cuda", "wait_max_s": wait_max_s, "reason": text}


def _card_result(lane: str, reason: str, outcome: str, waited: float = 0.0) -> dict:
    """Build the standardized result dictionary returned by `get_card()`."""
    return {"lane": lane, "reason": reason, "waited_s": round(waited, 1), "outcome": outcome}


def _gave_up(why: str, waited: float) -> dict:
    """Build a CPU fallback result after waiting `waited` seconds."""
    return _card_result("cpu", why, f"gave up after {waited:.0f} s: {why}", waited)


def _wait_for_free_memory(context: _CardContext, waited: float = 0.0) -> dict:
    """Wait briefly after taking the lock for the yielding job to free VRAM."""
    started = context.clock()
    while True:
        free = context.mib()
        if free is not None and free >= NEED_FREE_MIB:
            if waited == 0:
                outcome = "took the free card"
            else:
                outcome = f"waited {waited:.0f} s, took the card"
            return _card_result("cuda", "", outcome, waited)
        if context.clock() - started >= FREE_WAIT_S:
            release(context.lock, context.pid)
            why = f"the card's memory never came free ({free} MiB after {FREE_WAIT_S:.0f} s)"
            return _card_result("cpu", why, f"{why}, gave the lock back", waited)
        context.sleep(1.0)


def _wait_when_promise_vanished(context: _CardContext, started: float) -> tuple[str, dict | None]:
    """Keep polling briefly after a promise disappears in case the lock is dropping too."""
    gone = context.clock()
    while context.clock() - gone < GONE_GRACE_S:
        context.sleep(GONE_POLL_S)
        if try_take(context.lock, context.owner, context.pid, context.alive):
            return "return", _wait_for_free_memory(context, context.clock() - started)
        state, info = read_lock(context.lock, context.alive)
        if state == "held" and read_promise(context.promise_path, info.get("pid")) is not None:
            return "continue", None
    why = "the promise went away and the lock stayed held"
    return "return", _gave_up(why, context.clock() - started)


def _check_held_promise(
    context: _CardContext,
    info: dict,
    now: float,
    started: float,
) -> tuple[str, dict | None]:
    """Evaluate the holder's promise during waiting and decide whether to keep polling."""
    waited = now - started
    promise = read_promise(context.promise_path, info.get("pid"))
    if promise is None and not info.get("unreadable"):
        return _wait_when_promise_vanished(context, started)
    if promise is None:
        return "return", _gave_up("the lock can't be read", waited)
    ahead = promise["gives_way_by"] - now
    if ahead > context.wait_for_card_s:
        return "return", _gave_up(f"the promise moved to about {span(ahead)} away", waited)
    if now > promise["gives_way_by"] + GRACE_S:
        return "return", _gave_up("the card didn't come free after the promised time", waited)
    return "ok", None


def _poll_until_card_free(context: _CardContext, started: float) -> dict:
    """Poll until the lock is taken, the promise fails, or the wait limit expires."""
    while True:
        now = context.clock()
        waited = now - started
        if in_night(datetime.datetime.fromtimestamp(now)):
            return _gave_up("the night window began", waited)
        if try_take(context.lock, context.owner, context.pid, context.alive):
            return _wait_for_free_memory(context, waited)
        state, info = read_lock(context.lock, context.alive)
        if state == "held":
            action, outcome = _check_held_promise(context, info, now, started)
            if action == "return" and outcome is not None:
                return outcome
            if action == "continue":
                continue
        if waited > context.wait_for_card_s + GRACE_S:
            return _gave_up("it has waited as long as it will", waited)
        context.sleep(POLL_S)


def _build_card_context(
    lock: Path,
    owner: str,
    wait_for_card_s: float,
    options: dict,
) -> _CardContext:
    """Validate optional keyword overrides and build a `_CardContext`."""
    allowed = {"promise_path", "wait_dir", "pid", "clock", "sleep", "alive", "mib", "log"}
    unknown = set(options) - allowed
    if unknown:
        raise TypeError(f"get_card() got unexpected keyword argument {sorted(unknown)[0]!r}")
    lock = Path(lock)
    promise_path = options.get("promise_path")
    wait_dir = options.get("wait_dir")
    return _CardContext(
        lock=lock,
        owner=owner,
        wait_for_card_s=wait_for_card_s,
        promise_path=Path(promise_path) if promise_path else lock.with_name("gpu.promise"),
        wait_dir=Path(wait_dir) if wait_dir else lock.with_name("gpu.wait"),
        pid=options.get("pid") or os.getpid(),
        clock=options.get("clock", time.time),
        sleep=options.get("sleep", time.sleep),
        alive=options.get("alive", _pid_alive),
        mib=options.get("mib", free_mib),
        log=options.get("log", print),
    )


def get_card(
    lock: Path,
    *,
    owner: str = WAIT_OWNER,
    wait_for_card_s: float = 720.0,
    **options,
) -> dict:
    """Take the card for one job, waiting only when a holder promises to yield soon.

    Returns `{"lane": "cuda" or "cpu", "reason", "waited_s", "outcome"}`. When `"cuda"` is
    returned, the caller holds the lock and must release it when finished.
    """
    context = _build_card_context(lock, owner, wait_for_card_s, options)
    now_dt = datetime.datetime.fromtimestamp(context.clock())
    kind, text = status(context.lock, now_dt, context.alive, context.mib)
    if kind in ("night", "memory"):
        return _card_result("cpu", text, text)
    if kind == "free":
        if try_take(context.lock, context.owner, context.pid, context.alive):
            return _wait_for_free_memory(context)
        kind, text = "held", "taken by someone else just now"
    state, info = read_lock(context.lock, context.alive)
    promise = read_promise(context.promise_path, info.get("pid")) if state == "held" else None
    if promise is None:
        why = f"{text}, no promise to give way"
        return _card_result("cpu", why, why)
    ahead = promise["gives_way_by"] - context.clock()
    if ahead > context.wait_for_card_s:
        why = f"{text}, it gives way in about {span(ahead)}, too far to wait"
        return _card_result("cpu", why, why)

    started = context.clock()
    wait_path = write_wait(context.wait_dir, context.pid, context.owner)
    context.log(f"waiting for the card: {text}, it promises to give way in about {span(ahead)}")
    try:
        return _poll_until_card_free(context, started)
    finally:
        remove_wait(wait_path)

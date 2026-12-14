"""One GPU job at a time: a lock file that every GPU job takes before touching the card.

Usage:
    from pipeline.gpu_lock import gpu_lock
    with gpu_lock("issue-7 rerun"):
        ...GPU work...

Or from a shell (for scheduled tasks and other venvs):
    python -I pipeline\\gpu_lock.py status
    python -I pipeline\\gpu_lock.py wait "training" -- <command ...>
        Waits, then runs the command while holding the lock.
    python -I pipeline\\gpu_lock.py hold "owner" STOPFILE [MINUTES]
        Waits, then holds the lock until STOPFILE exists or MINUTES pass (default 60).
        Used by multi-process jobs that check holder() instead of acquiring.

The lock is logs\\gpu.lock holding the owner's name, PID, and start time. A lock whose PID
no longer exists is stale and gets taken over. Waiting polls every 30 s and logs who holds
the lock.

When the card comes free, a job that is not a request stands aside while a request wants the
card: a job waiting under a request owner name (REQUEST_OWNERS), or a job file in one of the
queue folders (REQUEST_QUEUES). If no request takes the card within YIELD_MAX_S, the job goes
ahead. Once the last waiting request is gone, the card stays free for LINGER_S more so a
worker moving a job out of its queue can take the lock. A holder can promise when it will next
let a request in with promise() (logs\\gpu.promise); see docs\\gpu-lock.md for the protocol.
"""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

LOCK = Path(__file__).resolve().parent.parent / "logs" / "gpu.lock"

# A lock file younger than this that cannot be read yet is a job still writing its name.
GRACE_S = 10.0
# Lock owners starting with these prefixes are treated as prioritized requests.
REQUEST_OWNERS = ("request", "finder")
# Pending upscale job folders (one JSON file per job).
REQUEST_QUEUES = [Path(r"./finder-service\data\finder\upscales\queue")]
# Maximum time a non-request stands aside on a free card while requests wait (CPU jobs can
# take up to 24 minutes before the worker picks up the next request).
YIELD_MAX_S = 30 * 60.0
# Extra time to leave the card free after the last waiting request disappears, while the
# worker moves the job out of its queue and checks card memory before taking the lock.
LINGER_S = 20.0


def _pid_alive(pid: int) -> bool:
    """Return whether a process with `pid` is currently running."""
    if pid <= 0:
        return False
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_request(owner: str) -> bool:
    """Return whether `owner` names a prioritized request job."""
    return owner.strip().lower().startswith(REQUEST_OWNERS)


def _waiters() -> Path:
    """Return the directory holding per-waiter status files."""
    return LOCK.parent / "gpu.wait"


def requests_waiting(exclude_pid: int = 0) -> list[str]:
    """Return descriptions of requests currently waiting for the card.

    Includes live waiting files under a request owner other than `exclude_pid` and pending
    job files in `REQUEST_QUEUES`. Dead waiting files are removed.
    """
    out = []
    wait_files = sorted(_waiters().glob("*.json")) if _waiters().is_dir() else []
    for wait_file in wait_files:
        try:
            info = json.loads(wait_file.read_text(encoding="utf-8"))
            pid = int(info.get("pid", 0))
        except (OSError, ValueError):
            continue
        if pid == exclude_pid or not info.get("request"):
            continue
        if _pid_alive(pid):
            out.append(str(info.get("owner")))
        else:
            wait_file.unlink(missing_ok=True)
    for queue_dir in REQUEST_QUEUES:
        try:
            files = sorted(Path(queue_dir).glob("*.json"))
            out += [f"bot job {job_file.stem}" for job_file in files]
        except OSError:
            pass
    return out


def holder() -> dict | None:
    """Return the current lock holder dict, or None when the card is free.

    A stale lock counts as free. A lock file that exists but cannot be parsed yet counts as
    held while younger than GRACE_S, because a job creates the file before writing its name.
    """
    try:
        text = LOCK.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        # The file exists and cannot be opened right now, so another job is touching it.
        return {"owner": "a lock that can't be read right now", "pid": -1, "since": ""}
    try:
        info = json.loads(text)
    except json.JSONDecodeError:
        try:
            young = time.time() - LOCK.stat().st_mtime < GRACE_S
        except FileNotFoundError:
            return None
        return {"owner": "a job still writing its lock", "pid": -1, "since": ""} if young else None
    return info if _pid_alive(int(info.get("pid", 0))) else None


def _promise_file() -> Path:
    """Return the path to the holder's give-way promise file."""
    return LOCK.parent / "gpu.promise"


def promise(gives_way_by: float | None, pid: int | None = None) -> bool:
    """Write or clear the lock holder's promise to yield by `gives_way_by`.

    Passing None withdraws the promise. Writes to `logs/gpu.promise` beside the lock so the
    lock file is never rewritten, and returns False if `pid` does not hold the lock.
    """
    pid = pid or os.getpid()
    promise_path = _promise_file()
    current = holder()
    if current is None or int(current.get("pid", 0)) != pid:
        return False
    if gives_way_by is None:
        promise_path.unlink(missing_ok=True)
        return True
    part = promise_path.with_name(promise_path.name + f".{pid}.part")
    payload = {
        "pid": pid,
        "owner": current.get("owner"),
        "gives_way_by": float(gives_way_by),
        "at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(gives_way_by)),
    }
    part.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(part, promise_path)
    return True


def promised() -> float | None:
    """Return the unix timestamp when the current holder promised to yield, or None.

    Returns None when there is no holder, no promise, an earlier holder's promise, or an
    unreadable promise file.
    """
    current = holder()
    if current is None:
        return None
    try:
        info = json.loads(_promise_file().read_text(encoding="utf-8"))
        if int(info.get("pid", 0)) != int(current.get("pid", -1)):
            return None
        return float(info["gives_way_by"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write_waiter_file(owner: str, pid: int, request: bool) -> Path:
    """Write this job's waiting entry so other jobs can see queued requests."""
    mine = _waiters() / f"{pid}.json"
    try:
        mine.parent.mkdir(exist_ok=True)
        payload = {
            "owner": owner,
            "pid": pid,
            "request": request,
            "since": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        mine.write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        # The waiting list only orders the queue; the lock still works without it.
        pass
    return mine


def _try_take_lock_file(owner: str, pid: int) -> bool:
    """Atomically create the lock file and write the owner metadata."""
    LOCK.unlink(missing_ok=True)
    try:
        lock_fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    payload = {"owner": owner, "pid": pid, "since": time.strftime("%Y-%m-%d %H:%M:%S")}
    with os.fdopen(lock_fd, "w", encoding="utf-8") as lock_file:
        json.dump(payload, lock_file)
    return True


def _maybe_yield_to_requests(
    ahead: list[str],
    free_since: float | None,
    last_seen,
    poll: float,
    log,
) -> tuple[float, float, object] | None:
    """Stand aside when a request is waiting, returning updated state or None to proceed."""
    request_seen = time.time()
    free_since = free_since or request_seen
    if request_seen - free_since >= YIELD_MAX_S:
        return None
    if last_seen != ahead:
        joined = ", ".join(ahead[:3])
        log(f"gpu lock: the card is free and {len(ahead)} request(s) go first ({joined})")
        last_seen = ahead
    time.sleep(min(poll, 5.0))
    return request_seen, free_since, last_seen


def _acquire_loop(owner: str, pid: int, request: bool, poll: float, logger) -> None:
    """Poll until the card is free and no prioritized requests should go first."""
    last_seen = None
    free_since = None
    request_seen = None
    while True:
        current = holder()
        if current is not None:
            # Somebody has the card, so the next free moment starts a new yield window.
            free_since = None
            if current != last_seen:
                since = current.get("since")
                held_by = f"{current.get('owner')} (pid {current.get('pid')}, since {since})"
                logger(f"gpu lock: waiting for {held_by}")
                last_seen = current
            time.sleep(poll)
            continue
        ahead = [] if request else requests_waiting(pid)
        if ahead:
            yielded = _maybe_yield_to_requests(ahead, free_since, last_seen, poll, logger)
            if yielded is not None:
                request_seen, free_since, last_seen = yielded
                continue
            mins = YIELD_MAX_S / 60
            logger(
                f"gpu lock: no request took the card in {mins:.0f} minutes, so {owner!r} goes ahead"
            )
        elif request_seen is not None and time.time() - request_seen < LINGER_S:
            # A request was just picked up and is about to take the lock.
            time.sleep(min(poll, 2.0))
            continue
        if _try_take_lock_file(owner, pid):
            return


def acquire(owner: str, pid: int | None = None, poll: float = 30.0, log=print) -> None:
    """Wait for the card and take the lock.

    A non-request stands aside while waiting requests want a free card; requests never stand
    aside.
    """
    LOCK.parent.mkdir(exist_ok=True)
    pid = pid or os.getpid()
    request = is_request(owner)
    mine = _write_waiter_file(owner, pid, request)
    try:
        _acquire_loop(owner, pid, request, poll, log)
    finally:
        mine.unlink(missing_ok=True)


def _remove_own_promise(pid: int) -> None:
    """Delete the promise file if it belongs to `pid`."""
    try:
        info = json.loads(_promise_file().read_text(encoding="utf-8"))
        if int(info.get("pid", 0)) == pid:
            _promise_file().unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def release(pid: int | None = None) -> None:
    """Release the lock and any matching promise held by `pid`."""
    pid = pid or os.getpid()
    try:
        info = json.loads(LOCK.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return
    if int(info.get("pid", 0)) != pid:
        return
    # Remove the lock before the promise so a waiting request never sees the promise disappear
    # while the lock is still present.
    LOCK.unlink(missing_ok=True)
    _remove_own_promise(pid)


@contextmanager
def gpu_lock(owner: str, poll: float = 30.0, log=print):
    """Acquire the GPU lock on entry and release it on exit."""
    acquire(owner, poll=poll, log=log)
    try:
        yield
    finally:
        release()


def main() -> int:
    """Run the GPU lock CLI for status, wait, and hold commands."""
    if len(sys.argv) >= 2 and sys.argv[1] == "status":
        current = holder()
        print(json.dumps(current) if current else "free")
        when = promised()
        if when is not None:
            print("lets a request in by " + time.strftime("%H:%M:%S", time.localtime(when)))
        waiting = requests_waiting()
        if waiting:
            print("requests waiting: " + ", ".join(waiting))
        return 0
    if len(sys.argv) >= 4 and sys.argv[1] == "wait" and "--" in sys.argv:
        owner = sys.argv[2]
        cmd = sys.argv[sys.argv.index("--") + 1:]
        with gpu_lock(owner):
            return subprocess.call(cmd)
    if len(sys.argv) >= 4 and sys.argv[1] == "hold":
        owner, stop = sys.argv[2], Path(sys.argv[3])
        minutes = float(sys.argv[4]) if len(sys.argv) >= 5 else 60.0
        with gpu_lock(owner, poll=2):
            stamp = time.strftime("%H:%M:%S")
            print(f"{stamp} holding the lock as {owner!r} until {stop} exists", flush=True)
            end = time.time() + minutes * 60
            while not stop.exists() and time.time() < end:
                time.sleep(2)
            reason = "stop file" if stop.exists() else "time limit"
            print(f"{time.strftime('%H:%M:%S')} released ({reason})", flush=True)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())

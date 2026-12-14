"""The upscale time log (Charles, 2026-12-04: "let's log our times and then build a better estimate later").

One JSON line per finished or failed attempt, appended to <queue root>/timings.jsonl, which nothing deletes. The worker
writes a line when a job ends (bot/upscale_worker.py); at start it also backfills the jobs that finished before the log
existed from their records in done/. It's local data (data/ is gitignored) and holds no names, no user ids and no
picture content: a job id, sizes, timings and the machine's state.

A line holds, for building an estimate:
  job, ts, status ("done" or "failed"), attempt, backfilled
  lane            "cpu" or "cuda", and lane_reason (why the card wasn't used)
  card_wait_s     how long the job waited for the card first (0 when it didn't wait), and card_outcome in words
  threads         the CPU threads the job was allowed
  queue_wait_s    from asking to the worker claiming the job
  wall_s          the worker's own time for the attempt, start of the child to its result
  system_cpu_pct  how busy the whole machine was over the attempt (the experiments share it), None where unreadable
  free_ram_gb     free memory when the attempt started
  result          what basic.run reported: in/work/out sizes and megapixels, shrink_factor, tile_scale, upscale_tiles,
                  stages {decode_measure, jpeg_fix, gater, shrink, upscale, encode_write} in seconds, steps, the
                  measured class, noise_route, blown_up, jpeg_quality, blockiness, out_bytes, seconds
  error           the failure, when it failed
"""

import json
import os
import time
from pathlib import Path


def path_for(queue_root) -> Path:
    return Path(queue_root) / "timings.jsonl"


def append(path, record: dict) -> None:
    """Add one line. A reader never sees half a line: the line goes down in a single write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with open(path, "ab") as fh:
        fh.write(line.encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())


def read(path) -> list[dict]:
    out = []
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue    # a line that never finished writing
    except OSError:
        pass
    return out


def stamp(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t if t is not None else time.time()))


def record_of(job: dict, result: dict | None, *, status: str, lane: str, lane_reason: str = "", threads: int | None = None,
              wall_s: float | None = None, system_cpu_pct: float | None = None, free_ram_gb: float | None = None,
              card_wait_s: float | None = None, card_outcome: str = "", error: str = "",
              backfilled: bool = False) -> dict:
    """The log line for one attempt of a job."""
    started = job.get("started")
    return {"job": job["id"], "ts": stamp(), "status": status, "attempt": job.get("attempts"),
            "backfilled": backfilled, "lane": lane, "lane_reason": lane_reason, "threads": threads,
            "card_wait_s": card_wait_s, "card_outcome": card_outcome,
            "queue_wait_s": round(float(started) - float(job["created"]), 1) if started else None,
            "wall_s": None if wall_s is None else round(wall_s, 1), "system_cpu_pct": system_cpu_pct,
            "free_ram_gb": free_ram_gb, "result": result or {}, "error": error[:300]}


def backfill(q, path=None) -> int:
    """Log the finished jobs that have no line yet, from their records in done/. Returns how many were added. What a
    record doesn't have (stage times, machine load) is left out, and the line says backfilled."""
    path = Path(path) if path else path_for(q.root)
    have = {r.get("job") for r in read(path)}
    added = 0
    for job in q._all("done"):
        if job["id"] in have or job.get("status") not in ("done", "failed"):
            continue
        res = dict(job.get("result") or {})
        if res:
            res.setdefault("in_mp", round(float(res.get("in_w", 0)) * float(res.get("in_h", 0)) / 1e6, 3))
            res.setdefault("out_bytes", sum((res.get("sizes") or {}).values()) or None)
        rec = record_of(job, res, status=job["status"], lane=res.get("device") or "?", wall_s=res.get("seconds"),
                        error="; ".join(job.get("errors") or []), backfilled=True)
        rec["ts"] = stamp(job.get("finished"))
        append(path, rec)
        added += 1
    return added

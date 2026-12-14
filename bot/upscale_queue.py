"""The upscale line, as files the bot and the worker share (Charles, 2026-12-04: batch the requests, tag them when
they're ready). The bot adds jobs and posts finished ones; bot/upscale_worker.py claims them one at a time.

    <root>/queue/<id>.json   waiting, oldest first
    <root>/work/<id>.json    claimed by the worker (moved there by rename, so two workers can't both get it)
    <root>/done/<id>.json    finished or given up on, until the bot has posted it and the files have expired
    <root>/inputs/<id>.<ext> the picture to work on, deleted once the job is finished

Every write goes to a temporary name first and is renamed into place, so a reader never sees half a job. A job the
worker was on when it died goes back in line, up to MAX_ATTEMPTS times. "posted" is set only after the post succeeded,
so a restart never tags anyone twice.
"""

import json
import os
import secrets
import time
from pathlib import Path

MAX_ATTEMPTS = 2
MIN_MP = 0.5             # a job counts as at least this many megapixels in the ETA, for the model's load time
KEEP_DAYS = 7            # the files' 7-day timer (Charles, 2026-12-04)


class Queue:
    def __init__(self, root: Path, clock=time.time):
        self.root = Path(root)
        self.clock = clock
        for d in ("queue", "work", "done", "inputs"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    # -- files --------------------------------------------------------------------------------------
    def _path(self, state: str, jid: str) -> Path:
        return self.root / state / f"{jid}.json"

    def _write(self, path: Path, job: dict) -> None:
        tmp = path.with_name(f".{path.name}.part")
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    def _read(self, path: Path) -> dict | None:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _all(self, state: str) -> list[dict]:
        jobs = [j for j in (self._read(p) for p in (self.root / state).glob("*.json")) if j]
        return sorted(jobs, key=lambda j: (j.get("created", 0), j["id"]))

    # -- the bot's side -------------------------------------------------------------------------------
    def add(self, uid, name: str, data: bytes, ext: str, sha: str, source: str, request: dict | None = None,
            mp: float = 0.0) -> dict:
        jid = f"{int(self.clock() * 1000):x}-{secrets.token_hex(3)}"
        inp = self.root / "inputs" / f"{jid}{ext}"
        tmp = inp.with_name(f".{inp.name}.part")
        tmp.write_bytes(data)
        os.replace(tmp, inp)
        job = {"id": jid, "uid": str(uid), "name": name, "sha": sha, "source": source, "input": inp.name,
               "token": secrets.token_urlsafe(12), "created": self.clock(), "attempts": 0, "status": "queued",
               "request": request or {}, "posted": False, "mp": mp}
        self._write(self._path("queue", jid), job)
        return job

    def waiting(self) -> list[dict]:
        """Waiting jobs, oldest first, with the claimed one (if any) in front."""
        return self._all("work") + self._all("queue")

    def position(self, jid: str) -> int | None:
        for n, job in enumerate(self.waiting(), 1):
            if job["id"] == jid:
                return n
        return None

    def pending_for(self, uid, sha: str) -> dict | None:
        """His waiting job for this picture: the file it works on, or the one he first sent (request["orig_sha"],
        when the search swapped in a bigger copy)."""
        return next((j for j in self.waiting() if j["uid"] == str(uid)
                     and sha in (j["sha"], (j.get("request") or {}).get("orig_sha"))), None)

    def unposted(self) -> list[dict]:
        return [j for j in self._all("done") if not j.get("posted")]

    def update(self, jid: str, **fields) -> None:
        """Change a finished job's record (the bot marks a refund before it posts)."""
        path = self._path("done", jid)
        job = self._read(path)
        if job is not None:
            job.update(fields)
            self._write(path, job)

    def mark_posted(self, jid: str, message_url: str = "") -> None:
        path = self._path("done", jid)
        job = self._read(path)
        if job is not None:
            job.update(posted=True, posted_at=self.clock(), message_url=message_url)
            self._write(path, job)

    def expired(self) -> list[dict]:
        """Posted jobs whose files are past the 7-day timer and not swept yet."""
        cutoff = self.clock() - KEEP_DAYS * 86400
        return [j for j in self._all("done")
                if j.get("posted") and not j.get("swept") and float(j.get("finished") or 0) < cutoff]

    def due_to_drop(self) -> list[dict]:
        """Posted jobs whose files are past their drop_after time (a minute after posting, with no NAS links)."""
        now = self.clock()
        return [j for j in self._all("done") if j.get("drop_after") and not j.get("swept")
                and float(j["drop_after"]) <= now]

    def mark_swept(self, jid: str) -> None:
        path = self._path("done", jid)
        job = self._read(path)
        if job is not None:
            job["swept"] = self.clock()
            self._write(path, job)

    # -- the worker's side -----------------------------------------------------------------------------
    def claim(self) -> dict | None:
        """The oldest waiting job, moved to work/ by rename so it's ours alone."""
        for job in self._all("queue"):
            src, dst = self._path("queue", job["id"]), self._path("work", job["id"])
            try:
                os.replace(src, dst)
            except OSError:      # gone already: claimed or removed between the listing and here
                continue
            job = self._read(dst)
            if job is None:
                continue
            job.update(status="working", started=self.clock(), attempts=int(job.get("attempts") or 0) + 1)
            self._write(dst, job)
            return job
        return None

    def input_of(self, job: dict) -> Path:
        return self.root / "inputs" / job["input"]

    def _finish(self, job: dict) -> None:
        job["finished"] = self.clock()
        self._write(self._path("done", job["id"]), job)
        self._path("work", job["id"]).unlink(missing_ok=True)
        self.input_of(job).unlink(missing_ok=True)

    def finish(self, job: dict, result: dict) -> None:
        job.update(status="done", result=result)
        self._finish(job)

    def fail(self, job: dict, why: str) -> None:
        """Back in line, or given up on after MAX_ATTEMPTS."""
        job.setdefault("errors", []).append(why[:500])
        if int(job.get("attempts") or 0) < MAX_ATTEMPTS:
            job["status"] = "queued"
            self._write(self._path("queue", job["id"]), job)
            self._path("work", job["id"]).unlink(missing_ok=True)
        else:
            job["status"] = "failed"
            self._finish(job)

    def requeue_stale(self) -> list[str]:
        """At worker start: anything left in work/ was being worked on when the worker died."""
        back = []
        for job in self._all("work"):
            self.fail(job, "the worker stopped while this job was running")
            back.append(job["id"])
        return back

    # -- timing, for the ETA ------------------------------------------------------------------------------
    def average_rate(self, device: str, default: float) -> float:
        """Seconds per megapixel the model saw: the mean of the last 10 enlarged jobs on this device, or the default
        before there are any. Time follows the tiles, which follow the pixels the model gets: a picture that was shrunk
        back to its real detail first is a ninth of the work (older records have only "shrunk")."""
        rates = []
        for j in self._all("done"):
            r = j.get("result") or {}
            if j.get("status") == "done" and r.get("device") == device and r.get("enlarged") and r.get("seconds"):
                w, h = ((r["work_w"], r["work_h"]) if r.get("work_w") else (r.get("shrunk") or (r["in_w"], r["in_h"])))
                rates.append(float(r["seconds"]) / max(float(w) * float(h) / 1e6, MIN_MP))
        rates = rates[-10:]
        return sum(rates) / len(rates) if rates else default

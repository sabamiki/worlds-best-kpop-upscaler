"""The finder bot's state file and rate limits (issue #18).

One JSON file, data\\finder\\state.json, written through a temp file after every change:

- "day": the local date the day counts belong to, "server": searches today, "users": {id: {"count", "last"}}
- "paused": Charles's pause switch
- "bags", "last_line": bot/lines.py's shuffle bags
- "answered", "channels", "last_seen": what the catch-up after a restart needs

Only a search that actually calls Vision counts against the day caps (cache hits and the X fast path are free).
A Vision error gives the day counts back; the shared monthly counter keeps it, because Google may bill it.
Charles skips the cooldown and both day caps, never the monthly stop.
"""

import datetime
import json
import os
import time
from pathlib import Path


def human_wait(seconds: float) -> str:
    s = max(1, int(round(seconds)))
    if s < 60:
        return f"{s}s"
    m = s // 60
    if m < 60:
        return f"{m} min"
    h, m = divmod(m, 60)
    return f"{h}h {m}m" if m else f"{h}h"


class State:
    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(self.data, dict):
                self.data = {}
        except (OSError, ValueError):
            self.data = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def section(self, name: str, default):
        return self.data.setdefault(name, default)


UNCAPPED = 10 ** 9   # a day cap of 0 in the config means none (Charles, 2026-12-05: "uncapped for now"); the monthly stop still holds


def day_cap(value, default: int) -> int:
    """A daily cap from the config: 0 (or less) means no cap."""
    n = int(default if value is None else value)
    return UNCAPPED if n <= 0 else n


class Limits:
    def __init__(self, state: State, cfg: dict, owner_id: int, clock=time.time, tz=None):
        self.state = state
        self.cooldown = float(cfg.get("cooldown_s", 30))
        self.per_user = day_cap(cfg.get("per_user_per_day"), 10)
        self.per_server = day_cap(cfg.get("per_server_per_day"), 30)
        self.owner_id = str(owner_id)
        self.clock = clock
        self.tz = tz   # None: the computer's own time zone

    def _now(self) -> datetime.datetime:
        return datetime.datetime.fromtimestamp(self.clock(), self.tz).astimezone(self.tz)

    def _today(self) -> dict:
        d = self.state.data
        today = self._now().date().isoformat()
        if d.get("day") != today:
            d["day"] = today
            d["server"] = 0
            for u in d.get("users", {}).values():
                u["count"] = 0
                u["up"] = 0
        d.setdefault("server", 0)
        return d.setdefault("users", {})

    def until_midnight(self) -> str:
        now = self._now()
        tomorrow = datetime.datetime.combine(now.date() + datetime.timedelta(days=1), datetime.time(), now.tzinfo)
        return "in " + human_wait((tomorrow - now).total_seconds())

    def until_month_end(self) -> str:
        now = datetime.datetime.fromtimestamp(self.clock(), datetime.timezone.utc)
        first = datetime.datetime(now.year + (now.month == 12), now.month % 12 + 1, 1, tzinfo=datetime.timezone.utc)
        return "on the 1st (" + human_wait((first - now).total_seconds()) + ")"

    @property
    def uncapped(self) -> bool:
        return self.per_user >= UNCAPPED and self.per_server >= UNCAPPED

    @property
    def paused(self) -> bool:
        return bool(self.state.data.get("paused"))

    def set_paused(self, on: bool) -> None:
        self.state.data["paused"] = bool(on)
        self.state.save()

    def check(self, user_id, cooldown: bool = True) -> tuple[str | None, dict]:
        """(case, fields) when the request has to wait, or (None, {}) when it can go ahead. A original roulette spin
        skips the cooldown, because it comes seconds after the search that offered it."""
        uid = str(user_id)
        users = self._today()
        if self.paused and uid != self.owner_id:
            return "paused", {}
        if uid == self.owner_id:
            return None, {}
        u = users.get(uid) or {}
        since = self.clock() - float(u.get("last") or 0)
        if cooldown and since < self.cooldown:
            return "cooldown", {"wait": human_wait(self.cooldown - since)}
        if int(u.get("count") or 0) >= self.per_user:
            return "user_cap", {"used": u.get("count"), "reset": self.until_midnight()}
        if int(self.state.data.get("server") or 0) >= self.per_server:
            return "server_cap", {"reset": self.until_midnight()}
        return None, {}

    def started(self, user_id) -> None:
        users = self._today()
        users.setdefault(str(user_id), {"count": 0})["last"] = self.clock()
        self.state.save()

    def charge(self, user_id, n: int = 1) -> None:
        """A search that called Vision: n is 1, or 2 for a face that isn't one of the five (bot/face_gate.py).
        The server count goes up by one either way, since only one Google search was spent."""
        users = self._today()
        u = users.setdefault(str(user_id), {"count": 0})
        if str(user_id) != self.owner_id:
            u["count"] = int(u.get("count") or 0) + n
            self.state.data["server"] = int(self.state.data.get("server") or 0) + 1
        self.state.save()

    def refund(self, user_id) -> None:
        """Vision errored, so the day counts give the search back."""
        users = self._today()
        u = users.get(str(user_id))
        if u and str(user_id) != self.owner_id:
            u["count"] = max(0, int(u.get("count") or 0) - 1)
            self.state.data["server"] = max(0, int(self.state.data.get("server") or 0) - 1)
        self.state.save()

    # -- upscales: their own daily count, apart from searches (Charles, 2026-12-04) ------------------------
    def upscales_used(self, user_id) -> int:
        return int((self._today().get(str(user_id)) or {}).get("up") or 0)

    def charge_upscale(self, user_id) -> None:
        users = self._today()
        if str(user_id) != self.owner_id:
            u = users.setdefault(str(user_id), {"count": 0})
            u["up"] = int(u.get("up") or 0) + 1
        self.state.save()

    def refund_upscale(self, user_id) -> None:
        u = self._today().get(str(user_id))
        if u and str(user_id) != self.owner_id:
            u["up"] = max(0, int(u.get("up") or 0) - 1)
        self.state.save()

    def left_mine(self, user_id) -> int:
        """This person's own searches left today (the server's cap is separate)."""
        users = self._today()
        return max(0, self.per_user - int((users.get(str(user_id)) or {}).get("count") or 0))

    def left_server(self) -> int:
        self._today()
        return max(0, self.per_server - int(self.state.data.get("server") or 0))

    def left_today(self, user_id) -> int:
        users = self._today()
        if str(user_id) == self.owner_id:
            return max(0, self.per_server - int(self.state.data.get("server") or 0))
        mine = self.per_user - int((users.get(str(user_id)) or {}).get("count") or 0)
        return max(0, min(mine, self.per_server - int(self.state.data.get("server") or 0)))

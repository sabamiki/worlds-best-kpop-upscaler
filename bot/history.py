"""What the finder bot has been asked, for the roasts that know something true (issue #18).

One JSON line per picture handled, in data/finder/history.jsonl:
{"ts", "uid", "name", "sha", "member", "case"}. It backs:

- repeat_member: this person's how-many-th picture of the same member today;
- same_pic_again: when this person last asked about these exact bytes;
- the weekly leaderboard (`@bot leaderboard`).

Lines older than KEEP_DAYS are dropped when the bot starts. The file holds display names and picture hashes,
never pictures or message text, and stays in data/ (gitignored).
"""

import datetime
import json
import os
import time
from collections import Counter
from pathlib import Path

KEEP_DAYS = 60


def ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def human_ago(then: float, now: float, tz=None) -> str:
    """"earlier today", "yesterday" or "N days ago", by calendar day in the bot's own time zone."""
    a = datetime.datetime.fromtimestamp(then, tz).date()
    b = datetime.datetime.fromtimestamp(now, tz).date()
    days = (b - a).days
    if days <= 0:
        return "earlier today"
    if days == 1:
        return "yesterday"
    return f"{days} days ago"


class History:
    def __init__(self, path: Path, clock=time.time, tz=None):
        self.path = Path(path)
        self.clock = clock
        self.tz = tz
        self.rows: list[dict] = []
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    self.rows.append(json.loads(line))
                except ValueError:
                    continue
        except OSError:
            pass
        self.trim()

    def trim(self) -> None:
        cutoff = self.clock() - KEEP_DAYS * 86400
        kept = [r for r in self.rows if float(r.get("ts") or 0) >= cutoff]
        if len(kept) != len(self.rows):
            self.rows = kept
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
            os.replace(tmp, self.path)

    def record(self, uid, name: str, sha: str, member: str | None, case: str) -> None:
        row = {"ts": self.clock(), "uid": str(uid), "name": name, "sha": sha, "member": member, "case": case}
        self.rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _today_start(self) -> float:
        now = datetime.datetime.fromtimestamp(self.clock(), self.tz).astimezone(self.tz)
        return now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()

    def member_count_today(self, uid, member: str) -> int:
        """How many pictures of this member this person has asked about today (before the current one)."""
        start, uid = self._today_start(), str(uid)
        return sum(1 for r in self.rows if r["uid"] == uid and r.get("member") == member and r["ts"] >= start)

    def last_asked(self, uid, sha: str) -> float | None:
        """When this person last asked about these exact bytes, or None."""
        uid = str(uid)
        times = [r["ts"] for r in self.rows if r["uid"] == uid and r.get("sha") == sha]
        return max(times) if times else None

    def leaderboard(self, days: int = 7, top: int = 5) -> list[dict]:
        """[{"uid", "name", "count", "member", "member_count"}], most pictures first, over the last `days`."""
        cutoff = self.clock() - days * 86400
        by_user: dict[str, list[dict]] = {}
        for r in self.rows:
            if r["ts"] >= cutoff:
                by_user.setdefault(r["uid"], []).append(r)
        out = []
        for uid, rows in by_user.items():
            members = Counter(r["member"] for r in rows if r.get("member"))
            member, n = members.most_common(1)[0] if members else (None, 0)
            out.append({"uid": uid, "name": rows[-1].get("name") or "someone", "count": len(rows),
                        "member": member, "member_count": n})
        out.sort(key=lambda x: (-x["count"], x["name"]))
        return out[:top]

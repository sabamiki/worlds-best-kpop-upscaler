"""The finder bot: @ it with a picture and it replies with the biggest copy online, plus a roast (issue #18).

    .venv\\Scripts\\python.exe -I bot\\finder_bot.py                    run the bot (tools\\finder-bot.cmd does this)
    .venv\\Scripts\\python.exe -I bot\\finder_bot.py --check PHOTO.jpg  search one local file, print the reply, no Discord

It holds one live connection to Discord, so it must only run in one place at a time: two copies on the same
token both answer every mention. On GPU-HOST it's the scheduled task "upscaler finder bot".

Settings are in bot/config.json. The token comes from DISCORD_BOT_TOKEN, else the file named by
TT_FINDER_TOKEN_FILE (a test bot's token), else ~/.config/upscaler/discord-token, the grabber's.
Its files go in data\\finder\\ (TT_FINDER_DATA overrides): state.json, cache\\, responses\\, heartbeat.json.

Pictures only ever come from Discord's own CDN (attachments, and Discord's previews of pasted links) and from
pbs.twimg.com in finder_core's X fast path. A link a friend typed is never fetched as given.
"""

import argparse
import asyncio
import datetime
import hashlib
import re
import json
import math
import os
import random
import sys
import tempfile
import time
import traceback
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot import finder_core as core  # noqa: E402
from bot.face_gate import FaceGate, GateResult  # noqa: E402
from bot.person_gate import PersonGate  # noqa: E402
from bot import quiet  # noqa: E402
from bot.limits import UNCAPPED, day_cap, Limits, State, human_wait  # noqa: E402
from bot import gpu_share, upscale_worker  # noqa: E402
from bot.upscale_queue import Queue as UpscaleQueue  # noqa: E402
from bot.lines import Lines, load_bank  # noqa: E402
from bot.history import History, human_ago, ordinal  # noqa: E402

CONFIG = ROOT / "bot" / "config.json"
DATA = Path(os.environ.get("TT_FINDER_DATA") or ROOT / "data" / "finder")
TOKEN_FILE = Path.home() / ".config" / "upscaler" / "discord-token"
IMAGE_EXTS = (".jpg", ".jpeg", ".jfif", ".png", ".webp", ".heic", ".heif", ".gif", ".bmp", ".tif", ".tiff")
DISCORD_CDN = ("cdn.discordapp.com", "media.discordapp.net")
OWNER_DM_EVERY_S = 3600       # the same kind of alert reaches Charles at most once an hour
HEARTBEAT_S = 60
DOWN_ALERT_S = 600            # a gap longer than this between heartbeats gets a DM to Charles
ANSWERED_KEEP = 500
MAX_PICK = 10                 # Discord's own cap on attachments in one message
PICK_TIMEOUT_S = 300          # the picker's buttons stop working after this long
ROULETTE_TIMEOUT_S = 840      # original roulette's button goes gray after this, inside Discord's 15 minutes to edit it
UPSCALE_WORDS = ("upscale", "up", "basic", "enhance")   # `@bot upscale` (as a reply to a picture, or with one)
UPSCALE_POLL_S = 30           # how often finished upscales are looked for
DROP_AFTER_S = 60             # posted upscales are deleted here this long after Discord has them
HELP_STUB = "hit the button, i'll show you privately so nobody sees how lost you are. or type /help next time"


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_token() -> str:
    tok = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
    if tok:
        return tok
    path = Path(os.environ.get("TT_FINDER_TOKEN_FILE") or TOKEN_FILE).expanduser()
    tok = path.read_text(encoding="utf-8").strip()
    if not tok:
        raise SystemExit(f"{path} is empty")
    return tok


def day_tz(cfg: dict):
    name = (cfg.get("day_reset_tz") or "").strip()
    if not name:
        return None
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001  (Windows has no zone database without tzdata: use local time)
        return None


class Log:
    def __init__(self, secrets=()):
        self.secrets = [s for s in secrets if s]

    def __call__(self, msg: str) -> None:
        msg = str(msg)
        for s in self.secrets:
            msg = msg.replace(s, "[secret]")
        msg = core.W.scrub(msg, None)
        line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}"
        try:
            print(line, flush=True)
        except Exception:  # noqa: BLE001  (a log line must never break a job: write what the console can take)
            enc = getattr(sys.stdout, "encoding", None) or "ascii"
            print(line.encode(enc, "replace").decode(enc, "replace"), flush=True)


def utf8_output() -> None:
    """Windows writes a redirected stdout in cp1252, which has no emoji, so a display name like "user 🍜"
    crashed the job that logged it (2026-12-01). -I ignores PYTHONIOENCODING, so switch here."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


# -- pictures in a message ----------------------------------------------------------------------------------

@dataclass
class Picture:
    name: str
    url: str                  # where the bytes come from: always a Discord CDN or proxy link
    source_url: str = ""      # the original link behind a preview (lets a pbs.twimg.com link use the X fast path)
    attachment: object = None


def discord_cdn(url: str) -> bool:
    host = (urllib.parse.urlsplit(url or "").hostname or "").lower()
    return host in DISCORD_CDN or (host.startswith("images-ext-") and host.endswith(".discordapp.net"))


def pictures_in(msg) -> tuple[list[Picture], int]:
    """(pictures, how many attachments or previews weren't photos) in a message and its forwarded copies."""
    pics, other = [], 0
    sources = [msg] + list(getattr(msg, "message_snapshots", None) or [])
    for src in sources:
        for a in getattr(src, "attachments", None) or []:
            ct = (a.content_type or "").lower()
            ext = os.path.splitext(a.filename or "")[1].lower()
            if (ct.startswith("image/") and "svg" not in ct) or (not ct and ext in IMAGE_EXTS):
                pics.append(Picture(a.filename or "image", a.url, attachment=a))
            else:
                other += 1
        for e in getattr(src, "embeds", None) or []:
            kind = getattr(e, "type", "")
            if kind in ("video", "gifv"):
                other += 1
                continue
            img = e.image if getattr(e.image, "proxy_url", None) else None
            if img is None and kind == "image" and getattr(e.thumbnail, "proxy_url", None):
                img = e.thumbnail
            if img is None or not discord_cdn(img.proxy_url):
                continue
            original = img.url or e.url or ""
            name = os.path.basename(urllib.parse.urlsplit(original).path) or "image"
            pics.append(Picture(name, img.proxy_url, source_url=original))
    return pics, other


def channel_mode(cfg: dict, channel) -> str:
    """"temple" in skip_channels (the upscaler forum and its posts), "ignore" outside allowed_channels
    when that list is set, else "answer"."""
    ids = {getattr(channel, "id", 0) or 0, getattr(channel, "parent_id", 0) or 0}
    if ids & {int(c) for c in cfg.get("skip_channels") or []}:
        return "temple"
    allowed = {int(c) for c in cfg.get("allowed_channels") or []}
    return "answer" if not allowed or ids & allowed else "ignore"


def empty_case(other: int, asked: bool) -> str:
    """The line for a request with no picture: a video or file, words asking for something else, or nothing."""
    return "not_a_photo" if other else "not_yet" if asked else "no_image"


def picture_ext(data: bytes) -> str | None:
    """The file extension for picture bytes, or None when Pillow can't read them as a picture."""
    import io
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = (im.format or "").upper()
    except (UnidentifiedImageError, OSError, ValueError):
        return None
    return {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif", "BMP": ".bmp", "TIFF": ".tif",
            "HEIF": ".heic", "MPO": ".jpg"}.get(fmt, ".img")


def scrubbed_words(steps: list[str]) -> list[str]:
    """What the cleanup steps in a job's record took off, in plain words. Steps that only resize aren't cleaning."""
    out = []
    for step in steps:
        head = step.split(" ")[0]
        if head in ("fbcnn", "dejpg", "dejpg_60"):
            out.append("jpeg crust")
        elif head == "gaterv3":
            out.append("phone smear" if "smear" in step else "grain")
    return out


def work_megapixels(data: bytes) -> float:
    """The megapixels the upscaler will actually be given: the picture's own, or its real detail when it was enlarged
    before it got here (it's shrunk back first, so the model has far less to do). That's what the time follows. Falls
    back to the picture's own size when it can't be measured."""
    import io
    try:
        from bot import basic
        from pipeline import measure
        rgb = basic.decode(data)
        m = measure.measure(rgb, io.BytesIO(data), nbytes=len(data))
        return rgb.shape[0] * rgb.shape[1] / 1e6 / basic.shrink_factor(m) ** 2
    except Exception:  # noqa: BLE001
        return picture_mp(data)


def picture_mp(data: bytes) -> float:
    """The picture's size in megapixels, 0 when Pillow can't read it."""
    import io
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            return im.width * im.height / 1e6
    except Exception:  # noqa: BLE001
        return 0.0


def human_eta(seconds: float) -> str:
    """"a few minutes", "about 40 min", "about an hour", "about 3 hours"."""
    minutes = seconds / 60
    if minutes < 5:
        return "a few minutes"
    if minutes < 55:
        return f"about {int(round(minutes / 5) * 5)} min"
    hours = round(minutes / 60)
    return "about an hour" if hours <= 1 else f"about {hours} hours"


def parse_tz(text: str):
    """A time zone from "+8", "-5", "+5:30", "utc+9", "gmt-3" or an IANA name like "Asia/Seoul".
    Returns (tzinfo, label) or (None, None). Discord never tells a bot anyone's time zone, so people set their own."""
    t = (text or "").strip()
    m = re.fullmatch(r"(?:utc|gmt)?\s*([+-])\s*(\d{1,2})(?::?(\d{2}))?", t, re.I)
    if m:
        hours, mins = int(m.group(2)), int(m.group(3) or 0)
        if hours > 14 or mins >= 60:
            return None, None
        sign = 1 if m.group(1) == "+" else -1
        delta = datetime.timedelta(hours=hours, minutes=mins) * sign
        label = f"UTC{m.group(1)}{hours}" + (f":{mins:02d}" if mins else "")
        return datetime.timezone(delta), label
    if "/" in t:
        try:
            from zoneinfo import ZoneInfo
            return ZoneInfo(t), t
        except Exception:  # noqa: BLE001  (unknown name, or Windows without tzdata)
            return None, None
    return None, None


def tz_from_label(label: str | None):
    """The tzinfo for a saved label ("UTC+8", "UTC-3:30", "Asia/Seoul"); parse_tz reads all three."""
    return parse_tz(label or "")[0]


# Openers, highest priority first; a reply keeps at most MAX_OPENERS of them so it stays one glance long.
OPENER_RANK = ("back_online", "no_face_person", "late_night", "same_pic_again", "repeat_member", "off_gallery", "member_spotted",
               "cache_hit", "x_free")
MAX_OPENERS = 2


def rank_openers(openers: list) -> list:
    """Keep the MAX_OPENERS most important openers, in rank order. Each opener is a case name or (case, fields)."""
    def case(o):
        return o[0] if isinstance(o, tuple) else o
    ranked = sorted(openers, key=lambda o: OPENER_RANK.index(case(o)) if case(o) in OPENER_RANK else len(OPENER_RANK))
    return ranked[:MAX_OPENERS]


def quota_line(mine: int, per_user: int, server: int, per_server: int, month: int, stop: int) -> str:
    """Discord's subtext ("-# "), so the reminder sits small and grey under the roast."""
    return (f"-# {mine} of {per_user} searches left today \u00b7 server {server} of {per_server} "
            f"\u00b7 month {month} of {stop}")


MEMBERS = ("alpha", "beta", "gamma", "delta", "epsilon")


def member_in_name(channel) -> str | None:
    """The member a forum post is named after, or None (no random pick, unlike member_for)."""
    name = (getattr(channel, "name", "") or "").lower()
    found = [m for m in MEMBERS if m in name.replace("-", " ").split() or name == m]
    return found[0] if len(found) == 1 else None


def spotted_member(gate_member: str | None, label_member: str | None, channel) -> str | None:
    """Who the bot thinks is in the picture: the face model first, then Google's labels, then the post's name."""
    m = gate_member or label_member or member_in_name(channel)
    return m.lower() if m else None


def member_for(channel, rng=random) -> str:
    """The member a forum post belongs to, from its name ("Epsilon", "epsilon pics"), or a random one for a
    general post (unsorted, Upscaled, community archive)."""
    name = (getattr(channel, "name", "") or "").lower()
    found = [m for m in MEMBERS if m in name.replace("-", " ").split() or name == m]
    return found[0] if len(found) == 1 else rng.choice(MEMBERS)


# -- jobs -------------------------------------------------------------------------------------------------

@dataclass
class Job:
    user: object
    pictures: list
    send: object              # async (content, files) -> None
    message: object = None    # the message to react on, when there is one
    prefixes: list = field(default_factory=list)
    too_many: int = 0
    channel_id: int = 0
    channel: object = None
    results: object = None    # async (content, files, owner) -> the posted message, or None (see results_sender)
    private: object = None    # a Private, when this request has a message only the asker sees
    roulettes: list = field(default_factory=list)   # free X answers offered original roulette on the private pointer
    spin: dict | None = None  # a original roulette spin: {"pic", "data", "anchor", "note"} (run_spin)
    status: object = None     # the request's one status message (Status)


class Private:
    """A request's one private (ephemeral) message: shown the instant they ask, edited as things happen, and either
    turned into the "peek 'em" pointer or deleted when the answer went somewhere else. Discord lets a bot edit it for
    about 15 minutes."""

    def __init__(self, interaction, log=print):
        self.interaction = interaction
        self.log = log

    async def note(self, text: str, view=None) -> bool:
        """False when Discord won't take the edit (the 15 minutes ran out, or he dismissed it)."""
        try:
            kw = {"view": view} if view is not None else {}
            await self.interaction.edit_original_response(content=text[:2000], **kw)
            return True
        except Exception as e:  # noqa: BLE001
            self.log(f"finder bot: couldn't edit the private message: {type(e).__name__}: {e}")
            return False

    async def drop(self) -> None:
        try:
            await self.interaction.delete_original_response()
        except Exception:  # noqa: BLE001
            pass


STATUS_LINE_MAX = 300       # one picture's line in a status message
URL_RE = re.compile(r"<?https?://\S+>?")


class Status:
    """A request's one status message (Charles, 2026-12-05: "the processing messages are spamming the channels"): each
    picture's outcome is a line in it, edited in place, instead of a message each. Where it lives, in order: the
    asker's private message when a button press or a right-click gave one; else the feature's own channel
    (#upscaler-grabbed for searches, #zoom-and-enhance for upscales), through `post`; else a reply in place,
    through `here`. A private message Discord stops taking edits on (after about 15 minutes) moves to the channel with
    everything it said.

    `head` is the passing state (queued, still digging, the upscale ETA) and `tail` the pointer at the end. In a channel
    the head alone never makes a message, because that message pings him and the 🔍 on his own message already says
    it's working; `flush(force=True)` does (the upscale's ETA, which he asked to see at once)."""

    def __init__(self, private=None, post=None, here=None, log=print):
        self.private, self.post, self.here, self.log = private, post, here, log
        self.msg = None
        self.head = self.tail = self.footer = ""
        self.lines: dict = {}
        self.multi = False
        self.view = None

    def line(self, key, text: str, keep_links: bool = False) -> None:
        text = (text or "").strip()
        if self.multi and not keep_links:
            text = URL_RE.sub("", text).rstrip(" :")     # links stay out of the collapsed view, for the length
        if len(text) > STATUS_LINE_MAX:
            text = text[:STATUS_LINE_MAX - 1].rstrip() + "\u2026"
        self.lines[key] = text

    async def put(self, key, text: str) -> None:
        self.line(key, text)
        await self.flush(force=True)

    def render(self) -> str:
        def label(k):
            return f"**{k}** \u00b7 " if self.multi and isinstance(k, int) else ""
        body = [label(k) + self.lines[k] for k in sorted(self.lines, key=lambda k: (not isinstance(k, int), str(k).zfill(3)))]
        parts = [self.head] + body + [self.tail]
        text = "\n".join(p for p in parts if p)
        if text and self.footer:
            text += self.footer
        while len(text) > 2000 and body:               # too long: the oldest lines go, and it says how many
            body.pop(0)
            text = "\n".join(p for p in [self.head, f"-# (+ earlier ones)"] + body + [self.tail] if p) + self.footer
        return text[:2000]

    @property
    def has_news(self) -> bool:
        return bool(self.lines or self.tail)

    async def flush(self, force: bool = False) -> None:
        text = self.render()
        if not text:
            return
        if self.private is not None:
            if await self.private.note(text, self.view):
                return
            self.private = None                         # expired: the channel gets the lot
            force = True
        if self.msg is not None:
            try:
                kw = {"view": self.view} if self.view is not None else {}
                await self.msg.edit(content=text, **kw)
                return
            except Exception as e:  # noqa: BLE001  (deleted: a new one)
                self.log(f"finder bot: couldn't edit the status message: {type(e).__name__}: {e}")
                self.msg = None
        if not (force or self.has_news):
            return
        for send in (self.post, self.here):
            if send is None:
                continue
            try:
                self.msg = await send(text, self.view)
            except Exception as e:  # noqa: BLE001
                self.log(f"finder bot: couldn't post the status message: {type(e).__name__}: {e}")
                self.msg = None
            if self.msg is not None:
                return

    async def finish(self) -> None:
        """The work is over: the passing state goes, and a private message with nothing to say is deleted."""
        self.head = ""
        if self.private is not None and not self.has_news:
            await self.private.drop()
            return
        if self.msg is not None or self.private is not None:
            await self.flush()


# What goes to the results channel: anything with a copy online to show, "yours is already the biggest" included
# (Charles, 2026-12-02). Everything else (no copies online, dead links, no face, a timeout, an error) is a line in the
# request's one status message (Status: private, else the results channel; Charles, 2026-12-05).
RESULT_CASES = (core.BIGGER, core.CLEANER, core.ALREADY, core.LOCKED)


class FinderBot:
    def __init__(self, cfg: dict, data: Path = DATA, log=print):
        import discord
        from discord import app_commands
        self.discord = discord
        self.cfg = cfg
        self.data = Path(data)
        self.log = log
        self.owner_id = int(cfg["owner_id"])
        self.guild_id = int(cfg["guild_id"])
        self.state = State(self.data / "state.json")
        self.limits = Limits(self.state, cfg, self.owner_id, tz=day_tz(cfg))
        self.lines = Lines(load_bank(), self.state)
        self.finder = core.Finder(self.data, stop=int(cfg.get("monthly_stop", core.W.FREE_STOP)),
                                  deadline_s=float(cfg.get("deadline_s", core.DEADLINE_S)), log=log)
        self.gate = FaceGate(log=log)
        self.person_gate = PersonGate(log=log)
        self.history = History(self.data / "history.jsonl", tz=day_tz(cfg))
        self.zones = self.preset_zones()
        self.aliases = self.preset_aliases()
        self._alias_mtime = self._alias_stamp()
        self.up_cfg = upscale_worker.settings(cfg)
        self.upq = UpscaleQueue(Path(self.up_cfg["queue_dir"]))
        self._held_note = 0
        self.queue: asyncio.Queue | None = None
        self.busy = False
        self.last_dm: dict[str, float] = {}
        self.ready_once = False
        intents = discord.Intents.default()   # guilds, guild and DM messages, reactions
        intents.message_content = True
        self.client = discord.Client(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self.tree = app_commands.CommandTree(self.client)
        self.client.setup_hook = self.setup_hook
        self.client.event(self.on_ready)
        self.client.event(self.on_message)

    # -- startup -------------------------------------------------------------------------------------------
    async def setup_hook(self):
        discord = self.discord
        guild = discord.Object(self.guild_id)

        async def find_biggest(interaction: discord.Interaction, message: discord.Message):
            await self.on_context_menu(interaction, message)

        name = self.cfg.get("context_menu") or "Find biggest copy"
        self.tree.add_command(discord.app_commands.ContextMenu(name=name, callback=find_biggest), guild=guild)

        async def slash_help(interaction: discord.Interaction):
            await interaction.response.send_message(self.help_text(interaction.user), ephemeral=True)

        # /help answers privately; an @ can't (Charles, 2026-12-04: "help should be a private response")
        self.tree.add_command(discord.app_commands.Command(
            name="help", description="how to use upscaler-bot (only you see it)", callback=slash_help),
            guild=guild)
        synced = f"{self.client.application_id}:{name}:help"   # per bot app and command set, so a change resyncs
        if self.state.data.get("synced_menu") != synced:
            await self.tree.sync(guild=guild)
            self.state.data["synced_menu"] = synced
            self.state.save()
        self.queue = asyncio.Queue(maxsize=int(self.cfg.get("queue_max", 10)))
        self.client.loop.create_task(self.worker())
        self.client.loop.create_task(self.heartbeat())
        self.client.loop.create_task(self.upscale_poster())

    async def on_ready(self):
        self.log(f"finder bot: connected as {self.client.user} ({self.client.user.id})")
        await self.update_presence()
        if self.ready_once:
            return
        self.ready_once = True
        down = self.downtime()
        if down > DOWN_ALERT_S:
            await self.dm_owner("down", f"finder bot is back after about {human_wait(down)} without a heartbeat. "
                                        f"The reason, if it crashed, is in logs\\finder-bot.log.")
        await self.catch_up(down)

    def downtime(self) -> float:
        """Seconds since the last heartbeat before this start, or 0 when there's no heartbeat to go by."""
        try:
            beat = json.loads((self.data / "heartbeat.json").read_text(encoding="utf-8"))
            return max(0.0, time.time() - float(beat["ts"]))
        except (OSError, ValueError, KeyError, TypeError):
            return 0.0

    async def heartbeat(self):
        while True:
            try:
                core.W.save_json(self.data / "heartbeat.json", {"ts": time.time(), "pid": os.getpid()})
            except OSError as e:
                self.log(f"finder bot: heartbeat not written: {e}")
            await asyncio.sleep(HEARTBEAT_S)

    async def catch_up(self, down: float):
        """Answer mentions it missed while it was down, from the channels it has answered in before."""
        hours = float(self.cfg.get("catch_up_hours", 12))
        since = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=hours)
        answered = set(self.state.data.get("answered") or [])
        found = 0
        for cid in list(self.state.data.get("channels") or []):
            try:
                ch = self.client.get_channel(int(cid)) or await self.client.fetch_channel(int(cid))
                async for m in ch.history(after=since, limit=200, oldest_first=True):
                    if m.author.bot or str(m.id) in answered or not self.mentioned(m):
                        continue
                    found += 1
                    opener = [("back_online", {"down_for": human_wait(down)})] if down else []
                    await self.handle_mention(m, prefixes=opener)
            except Exception as e:  # noqa: BLE001  (a deleted or unreadable channel: skip it)
                self.log(f"finder bot: catch-up skipped channel {cid}: {type(e).__name__}: {e}")
        if found:
            self.log(f"finder bot: catch-up queued {found} missed mentions")

    # -- helpers -----------------------------------------------------------------------------------------
    def mentioned(self, msg) -> bool:
        uid = self.client.user.id
        return f"<@{uid}>" in (msg.content or "") or f"<@!{uid}>" in (msg.content or "")

    def channel_mode(self, channel) -> str:
        return channel_mode(self.cfg, channel)

    def name_of(self, user) -> str:
        """Their real Discord display name: what the log and the request history keep."""
        return getattr(user, "display_name", None) or getattr(user, "name", "you")

    def preset_aliases(self) -> dict:
        """data/finder/aliases.json, {user id: a name or a list of names}. Kept out of git, like timezones.json: they're
        what Charles calls his friends. A person with several gets one picked at random for each reply."""
        try:
            data = json.loads((self.data / "aliases.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        out = {}
        for uid, names in (data.items() if isinstance(data, dict) else []):
            names = [names] if isinstance(names, str) else list(names or [])
            names = [str(n).strip() for n in names if str(n).strip()]
            if names:
                out[str(uid)] = names
        return out

    def _alias_stamp(self):
        try:
            return (self.data / "aliases.json").stat().st_mtime
        except OSError:
            return None

    def alias_for(self, user_id) -> str | None:
        stamp = self._alias_stamp()
        if stamp != self._alias_mtime:    # the file was edited: read it again, no restart needed
            self._alias_mtime = stamp
            self.aliases = self.preset_aliases()
        names = self.aliases.get(str(user_id))
        return self.lines.rng.choice(names) if names else None

    def call_name(self, user) -> str:
        """What the bot calls someone in a reply: one of their aliases, else their display name."""
        return self.alias_for(getattr(user, "id", None)) or self.name_of(user)

    def say(self, case: str, user, name: str | None = None, **fields) -> str:
        """One line for a case. `name` pins what the line calls the person, so every line in one reply or message uses
        the same nickname; without it, a nickname is picked per line."""
        return self.lines.pick(case, getattr(user, "id", None), user=name or self.call_name(user),
                               owner=f"<@{self.owner_id}>", **fields)

    def mentions_for(self, user, owner: bool = False):
        users = [user] + ([self.discord.Object(self.owner_id)] if owner else [])
        return self.discord.AllowedMentions(everyone=False, roles=False, users=users, replied_user=True)

    async def reply(self, msg, content: str, files=None, owner: bool = False, view=None):
        # "typing..." first, scaled to the joke line's length, so replies don't land in 50 ms like a bot's
        delay = min(3.0, 0.6 + len(content.split("\n")[0]) / 70) * random.uniform(0.8, 1.25)
        try:
            async with msg.channel.typing():
                await asyncio.sleep(delay)
        except Exception:  # noqa: BLE001  (no typing permission or a hiccup: just send)
            pass
        kw = {"view": view} if view is not None else {}
        return await msg.reply(content[:2000], files=files or [], allowed_mentions=self.mentions_for(msg.author, owner),
                               mention_author=True, **kw)

    def remember(self, msg_id, channel_id) -> None:
        answered = self.state.data.setdefault("answered", [])
        answered.append(str(msg_id))
        del answered[:-ANSWERED_KEEP]
        chans = self.state.data.setdefault("channels", [])
        if channel_id and str(channel_id) not in chans:
            chans.append(str(channel_id))
        self.state.save()

    async def dm_owner(self, kind: str, text: str):
        if time.time() - self.last_dm.get(kind, 0) < OWNER_DM_EVERY_S:
            return
        self.last_dm[kind] = time.time()
        try:
            owner = await self.client.fetch_user(self.owner_id)
            await owner.send(text[:2000])
        except Exception as e:  # noqa: BLE001
            self.log(f"finder bot: couldn't DM Charles ({kind}): {type(e).__name__}: {e}")

    async def update_presence(self):
        left = self.finder.months_left()
        text = f"{left} searches left this month" if left else "out of searches till the 1st"
        if self.limits.paused:
            text = "paused by owner"
        try:
            await self.client.change_presence(activity=self.discord.Activity(
                type=self.discord.ActivityType.watching, name=text))
        except Exception:  # noqa: BLE001
            pass

    # -- incoming ----------------------------------------------------------------------------------------
    async def on_message(self, msg):
        if msg.author.bot:
            return
        if msg.guild is None:
            await self.reply(msg, self.say("dm", msg.author))
            return
        if msg.guild.id != self.guild_id or not self.mentioned(msg):
            return
        mode = self.channel_mode(msg.channel)
        if mode == "temple":
            # text only: the grabber copies pictures and link previews from this forum, never plain text
            await self.reply(msg, self.say("temple", msg.author, member=member_for(msg.channel, self.lines.rng)))
        elif mode == "answer":
            await self.handle_mention(msg)

    def command_of(self, msg, lower: bool = True) -> str:
        text = (msg.content or "").replace(f"<@{self.client.user.id}>", "").replace(f"<@!{self.client.user.id}>", "")
        return text.strip().lower() if lower else text.strip()

    async def handle_mention(self, msg, prefixes=None):
        self.remember(msg.id, msg.channel.id)
        user = msg.author
        cmd = self.command_of(msg)
        if await self.command(msg, cmd):
            return
        pics, other = pictures_in(msg)
        pic_msg = msg
        if not pics and msg.reference and msg.reference.message_id:
            ref = msg.reference.resolved
            if ref is None or not hasattr(ref, "author"):
                try:
                    ref = await msg.channel.fetch_message(msg.reference.message_id)
                except Exception:  # noqa: BLE001
                    ref = None
            if ref is not None:
                if ref.author.id == self.client.user.id:
                    await self.reply(msg, self.say("own_result", user))
                    return
                pics, other = pictures_in(ref)
                pic_msg = ref

        async def ask(content, files=None, owner=False, view=None):
            return await self.reply(msg, content, files, owner, view)

        await self.start(user, pics, other, ask=ask, here=ask, pic_msg=pic_msg, message=msg, prefixes=prefixes,
                         asked=bool(cmd))

    async def on_context_menu(self, interaction, message):
        user = interaction.user
        # the very first thing, before anything is looked up: the private "grabbing..." (Charles, 2026-12-02)
        await interaction.response.send_message(self.say("grabbing", user), ephemeral=True)
        private = Private(interaction, self.log)
        quiet = self.channel_mode(interaction.channel) != "answer"    # in the temple nothing is ever public

        async def ask(content, files=None, owner=False, view=None):
            await private.note(content, view)

        async def here(content, files=None, owner=False, view=None):
            kw = {"view": view} if view is not None else {}
            text = content if quiet else f"{user.mention} {content}"
            return await interaction.followup.send(text[:2000], files=files or [], ephemeral=quiet, wait=True,
                                                   allowed_mentions=self.mentions_for(user, owner), **kw)

        if message.author.id == self.client.user.id:
            await here(self.say("own_result", user))    # public, like the rest of the "nothing to search" roasts
            await private.drop()
            return
        pics, other = pictures_in(message)
        await self.start(user, pics, other, ask=ask, here=here, pic_msg=message, message=None, private=private)

    def help_button(self):
        """Under the public stub an @ help gets: opens the help privately for whoever presses it."""
        view = self.discord.ui.View(timeout=None)
        button = self.discord.ui.Button(label="show me (only you see it)", emoji="\U0001f4d6",
                                        style=self.discord.ButtonStyle.primary)

        async def pressed(interaction):
            await interaction.response.send_message(self.help_text(interaction.user), ephemeral=True)

        button.callback = pressed
        view.add_item(button)
        return view

    def help_text(self, user) -> str:
        """The one help message (Charles, 2026-12-04: "just 1 needed"), from bot/help.txt."""
        up = getattr(self, "up_cfg", None) or {}
        text = (Path(__file__).resolve().parent / "help.txt").read_text(encoding="utf-8")
        note = "-# upscales are owner-only while he breaks them in\n" if up.get("owner_only", True) else ""
        uncapped = getattr(self.limits, "uncapped", False)
        search_cap = ("no daily cap rn, owner is feeling generous" if uncapped
                      else f"everything else eats one of your {self.limits.per_user} searches a day")
        per_day = self.upscale_cap()
        upscale_cap = "no daily cap rn either" if per_day >= UNCAPPED else f"{per_day} a day, don't be greedy"
        today = ("" if uncapped else f"{self.left_today(user.id)} searches left for you today, ")
        return text.format(bot=f"<@{self.client.user.id}>", results=f"<#{self.cfg.get('results_channel') or ''}>",
                           upscales=f"<#{up.get('channel') or ''}>", search_cap=search_cap,
                           upscale_cap=upscale_cap, upscale_note=note, today=today,
                           left_month=self.finder.months_left()).strip()[:2000]

    def left_today(self, user_id) -> int:
        """Searches he can still make today, which with no daily cap is what's left of the month."""
        left = self.limits.left_today(user_id)
        finder = getattr(self, "finder", None)
        return min(left, finder.months_left()) if finder is not None else left

    def upscale_cap(self) -> int:
        return day_cap((getattr(self, "up_cfg", None) or {}).get("per_day"), 3)

    async def command(self, msg, cmd: str) -> bool:
        user = msg.author
        owner = user.id == self.owner_id
        if cmd in ("help", "?", "commands", "how"):
            await self.reply(msg, HELP_STUB, view=self.help_button())
            return True
        if cmd in ("left", "quota"):
            await self.reply(msg, self.say("quota", user, left_today=self.left_today(user.id),
                                           left_month=self.finder.months_left(), reset=self.limits.until_midnight()))
            return True
        if cmd.split(" ", 1)[0] in UPSCALE_WORDS:
            await self.request_upscale(msg)
            return True
        if cmd in ("leaderboard", "lb", "top", "gooners", "rankings"):
            await self.leaderboard(msg)
            return True
        if cmd == "tz" or cmd.startswith(("tz ", "timezone")):
            raw = self.command_of(msg, lower=False)   # IANA names are case-sensitive ("Asia/Seoul")
            await self.set_tz(msg, raw.split(None, 1)[1] if " " in raw else "")
            return True
        if owner and cmd in ("quiet on", "quiet off", "quiet"):
            switch = self.upq.root / "quiet"
            if cmd == "quiet off":
                switch.unlink(missing_ok=True)
                await self.reply(msg, "upscales back on, they start once the pc's been calm for a couple of minutes.")
            elif cmd == "quiet on":
                switch.write_text("owner switched upscales off", encoding="utf-8")
                await self.reply(msg, "upscales held. a running one pauses, `@ me quiet off` to let them go again.")
            else:
                why = quiet.paused_note(self.upq.root)
                await self.reply(msg, f"holding: {why}" if why else "not holding anything, upscales run as they come.")
            return True
        if owner and cmd in ("pause", "resume"):
            self.limits.set_paused(cmd == "pause")
            await self.update_presence()
            await self.reply(msg, "paused. `@ me resume` to turn it back on." if cmd == "pause" else "back on.")
            return True
        if owner and cmd == "stats":
            d = self.state.data
            cap = "no cap" if self.limits.per_server >= UNCAPPED else f"cap {self.limits.per_server}"
            await self.reply(msg, f"today: {d.get('server', 0)} searches by friends ({cap}). this month: {self.finder.months_left()} of "
                                  f"{self.finder.stop} left on the shared counter. queue: "
                                  f"{self.queue.qsize() if self.queue else 0} waiting. paused: {self.limits.paused}.")
            return True
        return False

    async def start(self, user, pics, other, ask, here, pic_msg, message=None, prefixes=None, asked=False,
                    private=None):
        """A search request. `ask` is where the picker goes (private for a right-click, a reply for an @), `here` is a
        reply in place (the "nothing to search" roast, and the status message's last resort), `private` is the asker's
        own message when they have one. Results go to the results channel (results_sender); everything else about the
        request is one status message (Status), private when a right-click or the picker gave one, else in the results
        channel (Charles, 2026-12-05)."""
        if not pics:
            # nothing to search is a public roast, even from a right-click (Charles, 2026-12-04)
            await here(self.say(empty_case(other, asked), user))
            if private is not None:
                await private.drop()
            return
        results = self.results_sender(user, pic_msg)

        def status_for(pv):
            async def post(text, view=None):
                return await results(text, None, False, view) if results is not None else None

            async def in_place(text, view=None):
                return await here(text, None, False, view)

            return Status(pv, post, in_place, self.log)

        status = status_for(private)
        if not await self.may_search(user, status):
            return
        if message is not None:
            await self.react_msg(message, "\U0001f50d")   # an @ has no private message: the reaction is the instant ack
        pics = pics[:MAX_PICK]

        async def go(chosen, st):
            if await self.may_search(user, st):
                await self.enqueue(user, chosen, st, here, pic_msg, message, prefixes, results)

        if len(pics) == 1:
            await go(pics, status)
            return

        button = {}

        async def picked(chosen, interaction=None):
            if button.get("msg") is not None:      # the public "pick from N" has done its job
                try:
                    await button["msg"].delete()
                except Exception:  # noqa: BLE001
                    pass
            await go(chosen, status_for(Private(interaction, self.log)) if interaction is not None else status)

        name = self.call_name(user)    # the header, "grabbing..." and every tap's roast call them the same thing
        header = self.say("pick_which", user, name, count=len(pics))
        if private is not None:
            await ask(header, None, False,
                      self.picker(user, pics, picked, header, self.say("grabbing", user, name), name))
        else:
            button["msg"] = await ask(header, None, False, self.pick_button(user, pics, picked, name))

    def pick_button(self, user, pics, on_pick, name: str | None = None, verb: str = "search", tally=None):
        """The public "pick from N" button under an @ with several pictures. Only the asker can press it (anyone else
        gets a private "not ur pick"), and it opens the picker privately, so nobody else sees the numbers."""
        inner = f"pick any, then hit {verb} \u00b7 only u can see this"
        view = self.discord.ui.View(timeout=PICK_TIMEOUT_S)
        button = self.discord.ui.Button(label=f"pick from {len(pics)}", style=self.discord.ButtonStyle.primary)

        async def open_picker(interaction):
            if interaction.user.id != user.id:
                await interaction.response.send_message(self.say("not_your_pick", interaction.user), ephemeral=True)
                return
            await interaction.response.send_message(
                inner, ephemeral=True,
                view=self.picker(user, pics, on_pick, inner, self.say("grabbing", user, name), name, verb, tally))

        button.callback = open_picker
        view.add_item(button)
        return view

    def results_sender(self, user, pic_msg):
        """Where a search's results go: a forward of the message holding the pictures in the results channel, each
        result a reply to it that @s the asker (Charles, 2026-12-02). Nothing is forwarded until there is a result to
        post, so searches with nothing to show never touch the channel. Asked inside the results channel, it replies
        to their own message. Returns an async post(content, files, owner) that gives back the posted message, or
        None when there's no results channel or it can't be reached (the caller then answers in place)."""
        rid = int(self.cfg.get("results_channel") or 0)
        if not rid:
            return None
        state = {"ready": False, "channel": None, "anchor": None}

        async def post(content, files=None, owner=False, view=None):
            if not state["ready"]:
                state["ready"] = True
                try:
                    state["channel"] = self.client.get_channel(rid) or await self.client.fetch_channel(rid)
                except Exception as e:  # noqa: BLE001
                    self.log(f"finder bot: results channel {rid} unreachable: {type(e).__name__}: {e}")
                if state["channel"] is not None and pic_msg is not None:
                    if getattr(pic_msg.channel, "id", None) == rid:
                        state["anchor"] = pic_msg
                    else:
                        try:
                            state["anchor"] = await pic_msg.forward(state["channel"])
                        except Exception as e:  # noqa: BLE001  (the result still posts, just not under a forward)
                            self.log(f"finder bot: couldn't forward {pic_msg.id}: {type(e).__name__}: {e}")
            if state["channel"] is None:
                return None
            text = f"{user.mention} {content}"[:2000]
            kw = {"view": view} if view is not None else {}
            mentions = self.mentions_for(user, owner)
            if state["anchor"] is not None:
                return await state["anchor"].reply(text, files=files or [], allowed_mentions=mentions,
                                                   mention_author=False, **kw)
            return await state["channel"].send(text, files=files or [], allowed_mentions=mentions, **kw)

        return post

    async def may_search(self, user, status) -> bool:
        case, fields = self.limits.check(user.id)
        if case:
            await status.put("limit", self.say(case, user, **fields))
            return False
        if self.finder.months_left() <= 0:
            await status.put("limit", self.say("month_gone", user, reset=self.limits.until_month_end()))
            return False
        return True

    async def enqueue(self, user, pics, status, here, pic_msg, message, prefixes, results=None):
        origin = getattr(pic_msg, "channel", None)
        job = Job(user, list(pics), here, message, list(prefixes or []), 0, getattr(origin, "id", 0), origin,
                  results if results is not None else self.results_sender(user, pic_msg), status.private,
                  status=status)
        ahead = self.queue.qsize() + (1 if self.busy else 0)
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull:
            await status.put("full", self.say("queue_full", user))
            return
        self.limits.started(user.id)
        if ahead:
            status.head = self.say("queued", user, pos=ahead + 1)
            await status.flush()

    def tally_text(self, user, header: str, n: int, name: str | None = None) -> str:
        """The picker message as it reads after a tap: the "which one" line, a live roast of the picks against the
        searches left today, and the plain numbers. Charles just gets the count."""
        if not n:
            return header
        if getattr(user, "id", None) == self.owner_id:
            return f"{header}\n-# {n} picked"
        left = self.left_today(user.id)
        case = "pick_tally" if n < left else "pick_last" if n == left else "pick_over"
        roast = self.say(case, user, name, picked=n, left=left, over=max(0, n - left))
        facts = (f"-# {n} picked \u00b7 up to {min(n, left)} of ur {left} searches left today "
                 f"\u00b7 free ones don't count")
        return "\n".join(x for x in (header, roast, facts) if x)

    def picker(self, user, pics, on_pick, header: str = "", done: str | None = None, name: str | None = None,
               verb: str = "search", tally=None):
        """Numbered buttons that toggle (any mix, in the order the pictures appear), a "search N" button that runs
        the picked ones, and "all". Only the asker can press them (Charles, 2026-12-01: one choice wasn't enough)."""
        discord = self.discord
        view = discord.ui.View(timeout=PICK_TIMEOUT_S)
        picked: set[int] = set()
        numbers: list = []

        async def not_theirs(interaction) -> bool:
            if interaction.user.id != user.id:
                await interaction.response.send_message(self.say("not_your_pick", interaction.user), ephemeral=True)
                return True
            return False

        async def finish(interaction, chosen):
            for item in view.children:
                item.disabled = True
            view.stop()
            try:
                if done:
                    await interaction.response.edit_message(content=done, view=view)
                else:
                    await interaction.response.edit_message(view=view)
            except Exception:  # noqa: BLE001
                pass
            await on_pick(chosen, interaction)

        go = discord.ui.Button(label=verb, style=discord.ButtonStyle.success, disabled=True, row=2)

        def number(i):
            b = discord.ui.Button(label=str(i + 1), style=discord.ButtonStyle.secondary, row=i // 5)

            async def pressed(interaction):
                if await not_theirs(interaction):
                    return
                picked.symmetric_difference_update({i})
                b.style = discord.ButtonStyle.success if i in picked else discord.ButtonStyle.secondary
                go.disabled = not picked
                go.label = f"{verb} {len(picked)}" if picked else verb
                text = tally(header, len(picked)) if tally else self.tally_text(user, header, len(picked), name)
                await interaction.response.edit_message(content=text[:2000], view=view)

            b.callback = pressed
            return b

        async def go_pressed(interaction):
            if not await not_theirs(interaction):
                await finish(interaction, [pics[i] for i in sorted(picked)])

        go.callback = go_pressed
        everything = discord.ui.Button(label="all", style=discord.ButtonStyle.primary, row=2)

        async def all_pressed(interaction):
            if not await not_theirs(interaction):
                await finish(interaction, list(pics))

        everything.callback = all_pressed
        for i in range(len(pics)):
            numbers.append(number(i))
            view.add_item(numbers[-1])
        view.add_item(go)
        view.add_item(everything)
        return view

    # -- the worker ---------------------------------------------------------------------------------------
    async def worker(self):
        while True:
            job = await self.queue.get()
            self.busy = True
            try:
                await self.run_job(job)
            except Exception as e:  # noqa: BLE001
                self.log("finder bot: job crashed:\n" + traceback.format_exc())
                try:
                    if job.status is not None:
                        await job.status.put("crash", self.say("crash", job.user))
                    else:
                        await job.send(self.say("crash", job.user), None)
                except Exception:  # noqa: BLE001
                    pass
                await self.dm_owner("crash", f"finder bot hit an error: {type(e).__name__}: {e}")
            finally:
                self.busy = False
                self.queue.task_done()
                await self.update_presence()

    async def react_msg(self, msg, emoji: str, remove: str | None = None):
        try:
            if remove:
                await msg.remove_reaction(remove, self.client.user)
            await msg.add_reaction(emoji)
        except Exception:  # noqa: BLE001  (no Add Reactions permission: carry on)
            pass

    async def react(self, job, emoji: str, remove: str | None = None):
        if job.message is not None:
            await self.react_msg(job.message, emoji, remove)

    async def run_job(self, job: Job):
        if job.spin is not None:
            await self.run_spin(job)
            return
        await self.react(job, "🔍")
        slow_after = float(self.cfg.get("slow_after_s", 60))
        ok = True
        posted = []    # results posted to the results channel
        st = job.status
        if st is None:      # a job made without one (tests, old callers): its lines go wherever job.send goes
            async def in_place(text, view=None):
                return await job.send(text, None)
            st = job.status = Status(job.private, None, in_place, self.log)
        many = len(job.pictures) > 1
        st.multi = many
        st.footer = self.quota_footer(job.user)
        for n, pic in enumerate(job.pictures):
            if n and job.user.id != self.owner_id and self.left_today(job.user.id) <= 0:
                await st.put("cap", self.say("user_cap", job.user, used=self.limits.per_user,
                                             reset=self.limits.until_midnight()))
                break
            if many:
                st.head = f"-# on {n + 1} of {len(job.pictures)}"
                await st.flush()
            try:
                if pic.attachment is not None:
                    data = await pic.attachment.read()
                else:
                    data = await self.client.http.get_from_cdn(pic.url)
            except Exception as e:  # noqa: BLE001
                self.log(f"finder bot: couldn't read {pic.url}: {type(e).__name__}: {e}")
                await st.put(n + 1, self.say("unreadable", job.user))
                ok = False
                continue

            try:
                g = await self.gate_of(data)
            except Exception as e:  # noqa: BLE001  (an image the gate can't read: the finder says so)
                self.log(f"finder bot: face gate skipped {pic.name}: {type(e).__name__}: {e}")
                g = GateResult(False)
            if g.no_person:
                # no face and no person (food, a meme, a screenshot): refused for free. A back view or a side profile has a
                # person in it and goes through at the normal price (Charles, 2026-12-04)
                self.log(f"finder bot: {self.name_of(job.user)} ({job.user.id}) {pic.name}: no face or person, not searched")
                await st.put(n + 1, self.say("not_kpop", job.user))
                self.history.record(job.user.id, self.name_of(job.user), hashlib.sha256(data).hexdigest(), None,
                                    "not_kpop")
                continue
            if g.no_face:
                self.log(f"finder bot: {self.name_of(job.user)} ({job.user.id}) {pic.name}: no face, "
                         f"{'a person is in it' if g.person else 'the person check could not say'}, searching at 1x")

            async def slow_notice():
                await asyncio.sleep(slow_after)
                st.head = self.say("slow", job.user)
                await st.flush()

            timer = asyncio.create_task(slow_notice())
            try:
                r = await asyncio.to_thread(self.finder.find, data, pic.name, pic.source_url)
            finally:
                timer.cancel()
            self.log(f"finder bot: {self.name_of(job.user)} ({job.user.id}) {pic.name}: {r.case} "
                     f"{'(searched) ' if r.searched else ''}{r.detail}")
            charged = r.searched and r.case not in (core.SEARCH_DOWN, core.SEARCH_DEAD)
            if charged:
                self.limits.charge(job.user.id)
            sha = hashlib.sha256(data).hexdigest()
            who = spotted_member(g.member, r.facts.get("label_member"), job.channel) if not g.strayed else None
            if r.case in core.CACHEABLE:
                self.add_openers(job, r, g, sha, who)
            if charged and job.user.id != self.owner_id:
                if self.limits.left_server() <= 0:
                    r.suffixes = [("server_last", {"reset": self.limits.until_midnight()})]
                elif self.limits.left_mine(job.user.id) <= 0:
                    r.suffixes = [("last_search", {"reset": self.limits.until_midnight()})]
            if g.on:
                self.log(f"finder bot:   face {g.member or 'not GROUP'} ({g.score})")
            self.history.record(job.user.id, self.name_of(job.user), sha, who, r.case)
            sent = await self.send_result(job, r, first=(n == 0), pic=pic, data=data, key=n + 1)
            if sent is not None:
                posted.append(sent)
                if many:
                    st.line(n + 1, f"posted: {getattr(sent, 'jump_url', '')}", keep_links=True)
                    await st.flush()
            if r.case in (core.SEARCH_DEAD, core.UNREADABLE, core.TIMEOUT, core.SEARCH_DOWN, core.DEAD):
                ok = False
            if r.case == core.SEARCH_DEAD:
                await self.dm_owner("search_dead", f"finder bot: search is broken: {r.detail}")
        st.head = ""
        if st.private is not None and posted:    # the private message ends on the pointer to what was posted
            rid = int(self.cfg.get("results_channel") or 0)
            where = getattr(posted[0], "jump_url", None) or f"<#{rid}>"
            name = self.call_name(job.user)
            st.tail = self.say("peek", job.user, name, where=where)
            if job.roulettes:
                st.tail += "\n" + self.say("roulette_offer", job.user, name)
                st.view = self.roulette_view(job.user, job.roulettes)
                self.gray_out_later(st.view, st.private.interaction.edit_original_response)
        await st.finish()
        await self.react(job, "✅" if ok else "💀", remove="🔍")

    def preset_zones(self) -> dict:
        """data/finder/timezones.json, {user id: IANA zone}, written by Charles's list (2026-12-01). It stays out of
        git because it says where people live. Someone's own `@bot tz` beats it."""
        try:
            data = json.loads((self.data / "timezones.json").read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def user_tz(self, user_id):
        label = (self.state.data.get("tz") or {}).get(str(user_id)) or self.zones.get(str(user_id))
        return tz_from_label(label) if label else None

    async def gate_of(self, data: bytes) -> GateResult:
        """The face check, and when it finds no face, the person check (the second only needs the CPU, for a fraction of a second)."""
        g = await asyncio.to_thread(self.gate.check, data)
        if g.no_face:
            seen = await asyncio.to_thread(self.person_gate.check, data)
            g.person = seen.person if seen.on else None
        return g

    def add_openers(self, job, r, g, sha: str, who: str | None) -> None:
        """The openers that know something true about this request, ranked and capped (rank_openers)."""
        rng = self.lines.rng
        openers = list(r.prefixes)
        if g.no_face:
            openers.append("no_face_person")      # a back view or a side profile: searched at the normal price
        if g.strayed:
            openers.append("off_gallery")
        tz = self.user_tz(job.user.id)
        if tz is not None:
            local = datetime.datetime.now(tz)
            if 1 <= local.hour < 5 and rng.random() < 0.8:
                openers.append(("late_night", {"time": local.strftime("%I:%M%p").lstrip("0").lower()}))
        before = self.history.last_asked(job.user.id, sha)
        if before is not None:
            openers = [o for o in openers if o != "cache_hit"]
            openers.append(("same_pic_again", {"when": human_ago(before, time.time(), self.history.tz)}))
        if who:
            nth = self.history.member_count_today(job.user.id, who) + 1
            if nth >= 3:
                openers.append(("repeat_member", {"member": who, "nth": ordinal(nth)}))
            elif rng.random() < float(self.cfg.get("member_line_chance", 0.6)):
                openers.append(("member_spotted", {"member": who}))
        r.prefixes = rank_openers(openers)

    async def leaderboard(self, msg):
        user = msg.author
        days = int(self.cfg.get("leaderboard_days", 7))
        rows = self.history.leaderboard(days)
        if not rows:
            await self.reply(msg, self.say("leaderboard_empty", user))
            return
        pinned = {}

        def nm(uid, fallback):    # one nickname per person for the whole board, the asker included
            if str(uid) not in pinned:
                pinned[str(uid)] = self.alias_for(uid) or fallback
            return pinned[str(uid)]

        lines = [self.say("leaderboard_intro", user, nm(user.id, self.name_of(user)), days=days)]
        for row in rows:
            row["name"] = nm(row["uid"], row["name"])
        for i, row in enumerate(rows, 1):
            fav = f", mostly {row['member']} ({row['member_count']})" if row["member"] else ""
            lines.append(f"{i}. **{row['name']}**: {row['count']} pics{fav}")
        top = rows[0]
        roast = self.lines.pick("leaderboard_top", top["uid"], user=top["name"], count=top["count"],
                                member=top["member"])
        if roast:
            lines.append(roast)
        await self.reply(msg, "\n".join(lines))

    async def set_tz(self, msg, arg: str):
        user = msg.author
        tzs = self.state.data.setdefault("tz", {})
        if not arg:
            label = tzs.get(str(user.id)) or self.zones.get(str(user.id))
            await self.reply(msg, (f"ur time zone is {label}. " if label else "no time zone set. ")
                             + "set it with `@bot tz +8` (ur offset from UTC) or `@bot tz Asia/Seoul`")
            return
        tz, label = parse_tz(arg)
        if tz is None:
            await self.reply(msg, self.say("tz_help", user))
            return
        tzs[str(user.id)] = label
        self.state.save()
        await self.reply(msg, self.say("tz_set", user, tz=label))

    def quota_footer(self, user) -> str:
        """A small grey line under every reply to a search, for everyone but Charles (Charles, 2026-12-01)."""
        if getattr(user, "id", None) == self.owner_id:
            return ""
        if getattr(self.limits, "uncapped", False):
            return f"\n-# no daily cap rn \u00b7 month {self.finder.months_left()} of {self.finder.stop}"
        return "\n" + quota_line(self.limits.left_mine(user.id), self.limits.per_user,
                                 self.limits.left_server(), self.limits.per_server,
                                 self.finder.months_left(), self.finder.stop)

    async def send_result(self, job: Job, r: core.Result, first: bool, pic=None, data: bytes | None = None, key=1):
        user = job.user
        name = self.call_name(user)    # one nickname for every line in this reply
        parts = []
        result_openers = list(r.prefixes)
        if first:
            for case, fields in job.prefixes:
                parts.append(self.say(case, user, name, **fields))
            result_openers = result_openers[:max(0, MAX_OPENERS - len(job.prefixes))]
        for p in result_openers:
            case, fields = p if isinstance(p, tuple) else (p, {})
            parts.append(self.say(case, user, name, **fields))
        copies = r.facts.get("copies")
        fields = {"times": r.facts.get("times"), "site": r.facts.get("site"),
                  "copies": copies if isinstance(copies, int) and copies > 1 else None}
        if r.case == core.MONTH_GONE:
            fields["reset"] = self.limits.until_month_end()
        parts.append(self.say(r.case, user, name, **fields))
        if first and job.too_many:
            parts.append(self.say("too_many", user, name, max=len(job.pictures)))
        for case, fields in getattr(r, "suffixes", None) or []:
            parts.append(self.say(case, user, name, **fields))
        facts = core.facts_block(r)
        body = "\n".join(p for p in parts if p) + (("\n" + facts) if facts else "")
        footer = self.quota_footer(user)
        files = self.result_files(r)
        if r.case in RESULT_CASES and job.results is not None:
            # original roulette, under a free X answer nobody searched past (Charles, 2026-12-04)
            spin = ({"pic": pic, "data": data, "anchor": [], "x_url": r.facts.get("direct") or ""}
                    if pic is not None and r.case == core.BIGGER and r.facts.get("x_unsearched") else None)
            post, view = body, None
            if spin is not None and job.private is None:     # an @: the button sits on the result itself
                post += "\n" + self.say("roulette_offer", user, name)
                view = self.roulette_view(user, [spin])
            view = self.add_upscale_button(view, r)
            sent = await job.results(post + footer, files, False, view)
            if sent is not None:
                if spin is not None:
                    spin["anchor"].append(sent)
                    if job.private is not None:               # a right-click: the button goes on the private pointer
                        job.roulettes.append(spin)
                if view is not None:
                    self.gray_out_later(view, sent.edit)
                return sent
            files = self.result_files(r)                      # the first ones were spent on the failed post
        if files or getattr(job, "status", None) is None:     # a file to hand over (the results channel couldn't take it): in place
            await job.send(body + footer, files, r.case == core.SEARCH_DEAD)
        else:
            await job.status.put(key, body)
        return None

    def result_files(self, r: core.Result) -> list:
        if not r.attach:
            return []
        import io
        return [self.discord.File(io.BytesIO(r.attach), filename=r.attach_name or "biggest.jpg")]

    # -- upscales (the Basic tier) -------------------------------------------------------------------------
    def add_upscale_button(self, view, r: core.Result):
        """A 🧼 button under a result with a copy to show: anyone can press it to put that copy in the upscale line,
        charged to whoever pressed. It goes gray with the rest of the buttons."""
        up = getattr(self, "up_cfg", None)
        url = r.facts.get("direct")
        if not up or not url or r.case not in (core.BIGGER, core.CLEANER, core.ALREADY) or r.facts.get("near"):
            return view
        discord = self.discord
        view = view or discord.ui.View(timeout=ROULETTE_TIMEOUT_S)
        button = discord.ui.Button(label="upscale", emoji="\U0001f9fc", style=discord.ButtonStyle.secondary)

        async def pressed(interaction):
            await interaction.response.defer(ephemeral=True, thinking=True)
            try:
                data = await asyncio.to_thread(core.W.download, self.finder.http, url)
            except Exception as e:  # noqa: BLE001  (the copy's gone since the search)
                self.log(f"finder bot: upscale button couldn't fetch {url}: {type(e).__name__}: {e}")
                await interaction.followup.send(self.say("downloads_dead", interaction.user), ephemeral=True)
                return
            where = getattr(interaction.message, "jump_url", "") if interaction.message else ""
            case, fields = await self.queue_upscale(interaction.user, data, url, {"url": where})
            await interaction.followup.send(self.say(case, interaction.user, **fields), ephemeral=True)

        button.callback = pressed
        view.add_item(button)
        return view

    async def read_picture(self, pic) -> bytes:
        if pic.attachment is not None:
            return await pic.attachment.read()
        return await self.client.http.get_from_cdn(pic.url)

    async def upscale_sources(self, msg) -> list[tuple[object, bool, bytes | None]]:
        """The pictures an `@bot upscale` means, unread: every one in the message (up to MAX_PICK, Discord's own cap),
        else the ones in the message it replies to, as (the Picture, False, None). A reply to the bot's own search
        answer means the biggest copy it found (its "direct:" link), already fetched: [(the link, True, its bytes)],
        which needs no second search."""
        pics, _ = pictures_in(msg)
        if pics:
            return [(p, False, None) for p in pics[:MAX_PICK]]
        if not (msg.reference and msg.reference.message_id):
            return []
        ref = msg.reference.resolved
        if ref is None or not hasattr(ref, "author"):
            try:
                ref = await msg.channel.fetch_message(msg.reference.message_id)
            except Exception:  # noqa: BLE001
                return []
        if ref.author.id == self.client.user.id and not ref.attachments:
            m = re.search(r"direct: <?(https?://[^\s>]+)", ref.content or "")
            if m:
                try:
                    return [(m.group(1), True, await asyncio.to_thread(core.W.download, self.finder.http, m.group(1)))]
                except Exception as e:  # noqa: BLE001
                    self.log(f"finder bot: upscale couldn't fetch {m.group(1)}: {type(e).__name__}: {e}")
                    return []
        pics, _ = pictures_in(ref)
        return [(p, False, None) for p in pics[:MAX_PICK]]

    def upscale_status(self, user, msg, private=None) -> Status:
        """An upscale request's one status message: private after the picker, else in #zoom-and-enhance (Charles,
        2026-12-05), else a reply in place."""
        cid = int(self.up_cfg.get("channel") or 0)

        async def post(text, view=None):
            if not cid:
                return None
            channel = self.client.get_channel(cid) or await self.client.fetch_channel(cid)
            where = getattr(msg, "jump_url", "")
            if getattr(getattr(msg, "channel", None), "id", None) == cid:
                return await msg.reply(text[:2000], allowed_mentions=self.mentions_for(user), mention_author=True)
            return await channel.send(f"{user.mention} {text}\n-# asked here: {where}"[:2000],
                                      allowed_mentions=self.mentions_for(user))

        async def here(text, view=None):
            return await self.reply(msg, text)

        return Status(private, post, here, self.log)

    async def best_copy(self, user, data: bytes, pic) -> tuple[bytes | None, str, str | None]:
        """The search before an upscale (Charles, 2026-12-04: "upscale basic ... also does an internal search for the
        best version"). Returns (the bytes to upscale, a note for the reply, a case that stops it), the bytes being
        the bigger copy when the search found one and his own otherwise. A picture with no face is searched anyway and
        costs double, like a search does. The search counts like any other; with no searches left it just upscales his
        copy."""
        try:
            g = await self.gate_of(data)
        except Exception:  # noqa: BLE001
            g = GateResult(False)
        if g.no_person:
            return None, "", "not_kpop"
        case, _ = self.limits.check(user.id, cooldown=False)
        if case is not None or self.finder.months_left() <= 0:
            return data, "out of searches, so i upscaled your copy as it is", None
        name = getattr(pic, "name", "") or ""
        link = getattr(pic, "source_url", "") or ""
        self.log(f"finder bot: {self.name_of(user)} ({user.id}) upscale: searching for a bigger copy first")
        r = await asyncio.to_thread(self.finder.find, data, name, link)
        self.log(f"finder bot: {self.name_of(user)} ({user.id}) upscale search: {r.case} "
                 f"{'(searched) ' if r.searched else ''}{r.detail}")
        if r.searched and r.case not in (core.SEARCH_DOWN, core.SEARCH_DEAD):
            self.limits.charge(user.id)
        self.history.record(user.id, self.name_of(user), hashlib.sha256(data).hexdigest(),
                            None if g.strayed else g.member, r.case)
        url = r.facts.get("direct")
        if r.facts.get("near") and url:
            # another frame of the shoot or an edited version is bigger: his own picture is what gets upscaled
            return data, (f"found a bigger shot on {r.facts.get('site')} but it isn't your exact picture (another "
                           f"frame or an edit), so i upscaled yours: <{url}>"), None
        if r.case in (core.BIGGER, core.CLEANER) and url:
            try:
                got = r.attach or await asyncio.to_thread(core.W.download, self.finder.http, url)
                return got, (f"found a bigger copy on {r.facts.get('site')} first ({r.facts.get('new_w')}x"
                             f"{r.facts.get('new_h')}), upscaling that one"), None
            except Exception as e:  # noqa: BLE001
                self.log(f"finder bot: upscale couldn't fetch the bigger copy {url}: {type(e).__name__}: {e}")
        return data, ("yours was already the biggest copy around" if r.case in core.CACHEABLE else ""), None

    async def request_upscale(self, msg):
        """`@bot upscale basic` (or just `@bot upscale`). The other tiers aren't built yet. One picture goes straight
        in; several get the search's picker (Charles, 2026-12-05: "up to 10, the message limit")."""
        user = msg.author
        words = self.command_of(msg).split()
        tier = words[1] if len(words) > 1 else "basic"
        if tier in ("portrait", "super", "remaster"):
            await self.reply(msg, self.say("not_yet", user))
            return
        if self.up_cfg.get("owner_only", True) and user.id != self.owner_id:
            await self.reply(msg, self.say("not_yet", user))
            return
        items = await self.upscale_sources(msg)
        if not items:
            await self.reply(msg, self.say("upscale_nothing", user))
            return
        await self.react_msg(msg, "\U0001f9fc")
        if len(items) == 1:
            await self.run_upscales(user, msg, items, self.upscale_status(user, msg))
            return
        button = {}

        async def picked(chosen, interaction=None):
            if button.get("msg") is not None:
                try:
                    await button["msg"].delete()
                except Exception:  # noqa: BLE001
                    pass
            private = Private(interaction, self.log) if interaction is not None else None
            await self.run_upscales(user, msg, chosen, self.upscale_status(user, msg, private))

        name = self.call_name(user)
        header = self.say("pick_which", user, name, count=len(items))
        button["msg"] = await self.reply(msg, header, view=self.pick_button(
            user, items, picked, name, verb="upscale", tally=lambda head, n: f"{head}\n-# {n} picked" if n else head))

    async def run_upscales(self, user, msg, items, st: Status):
        """Queue the chosen pictures, each as a line in the one status message. The ETA goes out first, before the
        search for a bigger copy (Charles, 2026-12-04: "no eta response"). A picture the search turns away is its own
        line and the rest carry on; a full line or a used-up cap stops the lot, with one line saying so."""
        many = len(items) > 1
        st.multi = many
        loaded = []
        for n, (pic, best, data) in enumerate(items, 1):
            if data is None:
                try:
                    data = await self.read_picture(pic)
                except Exception as e:  # noqa: BLE001  (a picture that won't download is its own line)
                    self.log(f"finder bot: upscale couldn't read {getattr(pic, 'name', '?')}: {type(e).__name__}: {e}")
                    st.line(n, self.say("unreadable", user))
                    continue
            loaded.append((n, pic, best, data))
        if not loaded:
            await st.flush(force=True)
            return
        blocked = self.upscale_blocked(user, loaded[0][3])
        if blocked and (blocked[0] != "upscale_dupe" or not many):     # before anything slow happens
            await st.put("stop", self.say(blocked[0], user, **blocked[1]))
            return
        pos = len(self.upq.waiting()) + 1
        mps = [await self.work_mp(d) for _, _, _, d in loaded]
        eta = await asyncio.to_thread(self.upscale_eta, sum(mps))
        head = [self.say("upscale_queued", user, pos=pos, eta=eta)]
        if many:
            head.append(f"-# {len(loaded)} pictures, they come out one at a time, the time above is for the last one")
        if not all(best for _, _, best, _ in loaded):
            head.append("-# checking for a bigger copy first, the search is slow while owner' rig is busy")
        st.head = "\n".join(head)
        await st.flush(force=True)
        for i, (n, pic, best, data) in enumerate(loaded):
            orig_sha = hashlib.sha256(data).hexdigest()    # the picture he sent, so asking again is caught up front
            note = ""
            if not best:
                data, note, stop = await self.best_copy(user, data, pic)
                if stop:
                    await st.put(n, self.say(stop, user))
                    continue
            source = pic if isinstance(pic, str) else getattr(pic, "url", "") or getattr(pic, "name", "")
            case, fields = await self.queue_upscale(user, data, source, {"url": msg.jump_url, "orig_sha": orig_sha})
            if case != "upscale_queued":     # the line filled up, or the bigger copy was already waiting
                await st.put(n, self.say(case, user, **fields))
                if case in ("upscale_cap", "upscale_full", "not_yet"):
                    left = len(loaded) - i - 1
                    if left:
                        await st.put("stop", f"-# the other {left} didn't get in")
                    return      # nothing after this one would get in either
            else:
                await st.put(n, note or (f"in the line at #{fields['pos']}" if many else ""))

    def upscale_blocked(self, user, data: bytes) -> tuple[str, dict] | None:
        """The (case, fields) that stops this request before it's queued, or None."""
        up = self.up_cfg
        owner = user.id == self.owner_id
        if up.get("owner_only", True) and not owner:
            return "not_yet", {}     # Charles tries it first (2026-12-04)
        used = self.limits.upscales_used(user.id)
        if not owner and used >= self.upscale_cap():
            return "upscale_cap", {"used": used, "reset": self.limits.until_midnight()}
        if len(self.upq.waiting()) >= int(up.get("queue_max", 20)):
            return "upscale_full", {}
        if self.upq.pending_for(user.id, hashlib.sha256(data).hexdigest()):
            return "upscale_dupe", {}
        return None

    async def queue_upscale(self, user, data: bytes, source: str, request: dict) -> tuple[str, dict]:
        """Put a picture in the upscale line. Returns the reply's (case, fields)."""
        blocked = self.upscale_blocked(user, data)
        if blocked:
            return blocked
        sha = hashlib.sha256(data).hexdigest()
        ext = picture_ext(data)
        if ext is None:
            return "not_a_photo", {}
        mp = await self.work_mp(data)
        job = self.upq.add(user.id, self.name_of(user), data, ext, sha, source, request, mp)
        self.limits.charge_upscale(user.id)
        pos = self.upq.position(job["id"]) or 1
        eta = await asyncio.to_thread(self.upscale_eta, mp, job["id"])
        self.log(f"finder bot: {self.name_of(user)} ({user.id}) queued upscale {job['id']} at #{pos}, eta {eta}")
        return "upscale_queued", {"pos": pos, "eta": eta}

    async def work_mp(self, data: bytes) -> float:
        """work_megapixels in a thread, remembered by the picture's hash so the ETA and the queue don't measure twice."""
        key = hashlib.sha256(data).hexdigest()
        cache = self.__dict__.setdefault("_work_mp", {})
        if key not in cache:
            if len(cache) > 50:
                cache.clear()
            cache[key] = await asyncio.to_thread(work_megapixels, data)
        return cache[key]

    def upscale_eta(self, mp: float, skip: str | None = None) -> str:
        """How long until a picture at the back of the line is done: the megapixels the upscaler will be given for the
        jobs waiting ahead plus this one's `mp`, at the measured seconds per megapixel of the lane the next jobs will take.
        The lane comes from gpu_share.plan: the card when it's free, the card after a wait when the job holding it has
        promised to give way soon (the text says so, with the longest the wait can be), the CPU otherwise. `skip` leaves
        out a job already counted as `mp`."""
        from bot.upscale_queue import MIN_MP
        up = self.up_cfg
        if up.get("use_gpu", True):
            plan = gpu_share.plan(Path(up["gpu_lock"]), float(up.get("wait_for_card_s", 720)))
        else:
            plan = {"lane": "cpu", "wait_max_s": 0.0}
        lane, wait = plan["lane"], float(plan["wait_max_s"])
        default = float((up.get("eta_default_s_per_mp") or {}).get(lane) or (700 if lane == "cpu" else 20))
        ahead = sum(max(float(j.get("mp") or 1.0), MIN_MP) for j in self.upq.waiting() if j["id"] != skip)
        text = human_eta(self.upq.average_rate(lane, default) * (ahead + max(mp, MIN_MP)) + wait)
        if wait >= 60:
            text += f" (it may wait up to {math.ceil(wait / 60)} min of that for the card)"
        if quiet.paused_note(self.upq.root):     # the worker is holding off while owner uses his pc
            text += ", once owner is done using his pc"
        return text

    async def upscale_poster(self):
        """Tags people in the upscales channel as their jobs finish, and deletes files past the 7-day timer."""
        await self.client.wait_until_ready()
        while True:
            try:
                await self.post_upscales()
                await asyncio.to_thread(self.sweep_upscales)
            except Exception:  # noqa: BLE001
                self.log("finder bot: upscale poster:\n" + traceback.format_exc())
            await asyncio.sleep(UPSCALE_POLL_S)

    async def post_upscales(self):
        jobs = self.upq.unposted()
        if not jobs:
            return
        cid = int(self.up_cfg.get("channel") or 0)
        if not cid:     # held until Charles makes the channel and its id is in the config
            if time.time() - self._held_note > 3600:
                self._held_note = time.time()
                self.log(f"finder bot: {len(jobs)} finished upscale(s) held until upscale.channel is set")
            return
        channel = self.client.get_channel(cid) or await self.client.fetch_channel(cid)
        for job in jobs:
            await self.post_upscale(channel, job)

    def upscale_message(self, job: dict, limit: int) -> tuple[str, list[Path]]:
        """The text and the files to attach for one finished job."""
        uid = int(job["uid"])
        who = SimpleNamespace(id=uid)
        name = self.alias_for(uid) or job.get("name") or "you"
        res = job.get("result") or {}
        if job.get("status") != "done":
            return self.say("upscale_failed", who, name), []
        lines = [self.say("upscale_done" if res.get("enlarged") else "upscale_cleaned", who, name)]
        size = f"{res.get('in_w')}x{res.get('in_h')} \u2192 {res.get('w')}x{res.get('h')}"
        cleaned = ", ".join(dict.fromkeys(scrubbed_words(res.get("steps") or [])))
        lines.append(size + (f" (scrubbed: {cleaned})" if cleaned else ""))
        folder = Path(self.up_cfg["out_dir"]) / job["token"]
        base = (self.up_cfg.get("public_base_url") or "").rstrip("/")
        if base:
            lines.append(" \u00b7 ".join(f"{Path(f).suffix[1:]}: <{base}/{job['token']}/{f}>"
                                          for f in sorted(res.get("files") or [], reverse=True)))
            lines.append("-# links die in 7 days")
        if job.get("request", {}).get("url"):
            lines.append(f"-# asked for here: {job['request']['url']}")
        # the JPG, which Discord shows inline, or the HEIC when the JPG is over the server's upload cap (Charles,
        # 2026-12-04: the heic showed up as a bare file)
        attach = []
        for ext in (".jpg", ".heic"):
            f = next((f for f in res.get("files") or [] if f.endswith(ext)), None)
            n = int((res.get("sizes") or {}).get(f) or 0) if f else 0
            if f and (folder / f).is_file() and 0 < n <= limit:
                attach.append(folder / f)
                break
        if not attach and not base:
            lines.append("-# came out too big for discord's upload cap, owner has to sort that one out")
        return "\n".join(lines), attach

    async def post_upscale(self, channel, job: dict):
        uid = int(job["uid"])
        if job.get("status") != "done" and not job.get("refunded"):
            self.limits.refund_upscale(uid)            # a failed job doesn't count against him
            self.upq.update(job["id"], refunded=True)
        limit = int(getattr(getattr(channel, "guild", None), "filesize_limit", 0) or 10 * 1024 * 1024)
        text, paths = self.upscale_message(job, limit)
        files = [self.discord.File(str(p), filename=p.name) for p in paths]
        try:
            sent = await channel.send(f"<@{uid}> {text}"[:2000], files=files,
                                      allowed_mentions=self.discord.AllowedMentions(
                                          everyone=False, roles=False, users=[self.discord.Object(uid)]))
        finally:
            for f in files:     # Windows won't delete a file something still has open
                f.close()
        self.upq.mark_posted(job["id"], getattr(sent, "jump_url", ""))
        self.log(f"finder bot: posted upscale {job['id']} for {job.get('name')}")
        if not self.up_cfg.get("public_base_url") and job.get("status") == "done" and paths:
            # Discord keeps the posted copy, so ours goes a minute later (Charles, 2026-12-04), by the poster's loop
            self.upq.update(job["id"], drop_after=self.upq.clock() + DROP_AFTER_S)

    def drop_upscale_files(self, job: dict) -> bool:
        """Delete one job's own folder. False when Windows still has a file open, so the next round tries again."""
        out = Path(self.up_cfg["out_dir"]).resolve()
        folder = (out / job["token"]).resolve()
        try:
            if folder.parent == out and folder.name == job["token"] and folder.is_dir():
                for f in folder.iterdir():
                    if f.is_file():
                        f.unlink()
                folder.rmdir()
        except OSError as e:
            self.log(f"finder bot: couldn't delete upscale {job['id']}'s files yet: {e}")
            return False
        self.upq.mark_swept(job["id"])
        return True

    def sweep_upscales(self) -> None:
        """Delete the files of posted jobs past the 7-day timer. Only a job's own folder, by its token, directly
        inside the output folder, and never anything by age alone."""
        for job in self.upq.due_to_drop():
            self.drop_upscale_files(job)
        for job in self.upq.expired():
            if self.drop_upscale_files(job):
                self.log(f"finder bot: upscale {job['id']}'s files are past 7 days, deleted")

    # -- original roulette ----------------------------------------------------------------------------------
    def roulette_view(self, user, spins: list, view=None):
        """The 🎰 button under a free X answer: he bets one of his searches that something online beats X's copy
        (Charles, 2026-12-04). Only he can press it; anyone else gets "not ur pick". A loss keeps the charge."""
        discord = self.discord
        view = view or discord.ui.View(timeout=ROULETTE_TIMEOUT_S)
        for n, spin in enumerate(spins):
            label = "original roulette" if len(spins) == 1 else f"original roulette #{n + 1}"
            button = discord.ui.Button(label=label, emoji="\U0001f3b0", style=discord.ButtonStyle.danger)
            button.callback = self.spin_pressed(user, spin, button, view)
            view.add_item(button)
        return view

    def gray_out_later(self, view, edit) -> None:
        """When the button times out, gray it out on the message, so nobody presses a dead button."""
        async def on_timeout():
            for item in view.children:
                item.disabled = True
            try:
                await edit(view=view)
            except Exception:  # noqa: BLE001  (deleted, or too late to edit)
                pass

        view.on_timeout = on_timeout

    def spin_pressed(self, user, spin: dict, button, view):
        async def pressed(interaction):
            if interaction.user.id != user.id:
                await interaction.response.send_message(self.say("not_your_pick", interaction.user), ephemeral=True)
                return
            if button.disabled:          # a second press while the first was on its way: one spin only
                try:
                    await interaction.response.defer()
                except Exception:  # noqa: BLE001
                    pass
                return
            case, fields = self.limits.check(user.id, cooldown=False)
            if case is None and self.finder.months_left() <= 0:
                case, fields = "month_gone", {"reset": self.limits.until_month_end()}
            if case is None and self.queue.full():
                case, fields = "queue_full", {}
            if case:
                await interaction.response.send_message(self.say(case, user, **fields), ephemeral=True)
                return
            button.disabled = True
            if all(item.disabled for item in view.children):
                view.stop()
            try:
                await interaction.response.edit_message(view=view)
            except Exception as e:  # noqa: BLE001
                self.log(f"finder bot: couldn't gray out the roulette button: {type(e).__name__}: {e}")
                if not interaction.response.is_done():
                    await interaction.response.defer()
            note = await interaction.followup.send(self.say("roulette_spin", user), ephemeral=True, wait=True)

            async def send(content, files=None, owner=False, view=None):
                await note.edit(content=content[:2000])

            self.limits.started(user.id)
            job = Job(user, [spin["pic"]], send, spin=dict(spin, note=note))
            self.queue.put_nowait(job)
            self.log(f"finder bot: {self.name_of(user)} ({user.id}) spun original roulette on {spin['pic'].name}")

        return pressed

    async def run_spin(self, job: Job):
        user, spin = job.user, job.spin
        pic = spin["pic"]
        r = await asyncio.to_thread(self.finder.find, spin["data"], pic.name, spin.get("x_url") or pic.source_url, True)
        won = r.case in (core.BIGGER, core.CLEANER) and bool(r.facts.get("beat_x"))
        self.log(f"finder bot: {self.name_of(user)} ({user.id}) original roulette {pic.name}: "
                 f"{'WON' if won else r.case} {'(searched) ' if r.searched else ''}{r.detail}")
        if r.searched and r.case not in (core.SEARCH_DOWN, core.SEARCH_DEAD):
            self.limits.charge(user.id)
        name = self.call_name(user)
        footer = self.quota_footer(user)
        if won:
            content = self.say("roulette_win", user, name, site=r.facts.get("site")) + "\n" + core.facts_block(r)
            sent = None
            anchor = (spin.get("anchor") or [None])[0]
            if anchor is not None:
                try:
                    sent = await anchor.reply(f"{user.mention} {content}{footer}"[:2000], files=self.result_files(r),
                                              allowed_mentions=self.mentions_for(user), mention_author=False)
                except Exception as e:  # noqa: BLE001  (the X answer was deleted: he gets it privately)
                    self.log(f"finder bot: couldn't post the roulette win: {type(e).__name__}: {e}")
            await job.send(self.say("peek", user, name, where=sent.jump_url) if sent is not None else content + footer)
        elif r.case in core.CACHEABLE:
            await job.send(self.say("roulette_lose", user, name) + footer)
        else:    # the search itself broke, so nothing was won or lost (and he isn't charged)
            fields = {"reset": self.limits.until_month_end()} if r.case == core.MONTH_GONE else {}
            await job.send(self.say(r.case, user, name, **fields))
            if r.case == core.SEARCH_DEAD:
                await self.dm_owner("search_dead", f"finder bot: search is broken: {r.detail}")

    def run(self, token: str):
        self.client.run(token, log_handler=None)


# -- the offline check -------------------------------------------------------------------------------------

def check(path: Path, cfg: dict, data: Path, key_file: Path = core.W.KEY_FILE, gate: FaceGate | None = None) -> int:
    """Run the search on a local file and print the reply the bot would send."""
    with tempfile.TemporaryDirectory() as d:
        state = State(Path(d) / "state.json")
        lines = Lines(load_bank(), state, random.Random(1))
        finder = core.Finder(data, key_file, stop=int(cfg.get("monthly_stop", core.W.FREE_STOP)),
                             deadline_s=float(cfg.get("deadline_s", core.DEADLINE_S)))
        data = Path(path).read_bytes()
        g = (gate or FaceGate(log=lambda *_: None)).check(data)
        if g.on:
            print(f"face gate: {g.faces} faces, best {g.member or 'not GROUP'} ({g.score})")
        else:
            print("face gate: off")
        if g.no_face:
            seen = PersonGate(log=lambda *_: None).check(data)
            g.person = seen.person if seen.on else None
            if g.no_person:
                print("case: not_kpop (no face or person, not searched)")
                return 0
            print("no face in it, but a person is: searched at the normal price" if g.person
                  else "no face in it and the person check is off here: searched")
        r = finder.find(data, Path(path).name)
        parts = [lines.pick(p, 0, user="you") for p in r.prefixes if isinstance(p, str)]
        who = spotted_member(g.member if g.on else None, r.facts.get("label_member"), None)
        if who:
            parts.insert(0, lines.pick("member_spotted", 0, user="you", member=who))
        parts.append(lines.pick(r.case, 0, user="you", owner="@owner", times=r.facts.get("times"),
                                site=r.facts.get("site"), copies=r.facts.get("copies"), reset="on the 1st"))
        print(f"case: {r.case}{' (a Vision search was used)' if r.searched else ''}  [{r.detail}]")
        print("---")
        print("\n".join(p for p in parts if p))
        facts = core.facts_block(r)
        if facts:
            print(facts)
        if r.attach:
            print(f"(would attach {r.attach_name}, {len(r.attach)} bytes)")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", type=Path, help="search one local file and print the reply, without Discord")
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--data", type=Path, default=DATA)
    args = p.parse_args(argv)
    utf8_output()
    cfg = load_config(args.config)
    if args.check:
        return check(args.check, cfg, args.data)
    token = load_token()
    log = Log([token])
    log(f"finder bot: starting, data in {args.data}")
    FinderBot(cfg, args.data, log).run(token)
    return 0


if __name__ == "__main__":
    sys.exit(main())

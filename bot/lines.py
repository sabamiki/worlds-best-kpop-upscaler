"""The finder bot's line bank: what it says in each case, picked so it feels random (issue #18).

bot/lines.json holds {"cases": {case: [line, ...]}}. CASES below is the one list of cases and the placeholders
each may use; tests/test_finder_lines.py checks the bank against it, so a line can't mention a size or a site
its case doesn't have. Facts (sizes, links) never come from a line: finder_core.facts_block writes them.

Each case has a shuffle bag kept in the state file: every line comes up once before any repeats, and the same
person never gets the same line twice in a row.
"""

import json
import random
import re
import string
from pathlib import Path

BANK = Path(__file__).resolve().parent / "lines.json"

# case: (placeholders it may use, when it fires)
CASES = {
    "bigger": ({"user", "times", "site"}, "found a bigger copy"),
    "cleaner": ({"user", "site"}, "same size, much less squashed"),
    "already_biggest": ({"user", "copies"}, "copies exist online, none bigger than theirs"),
    "locked": ({"user", "site"}, "only on Instagram, Facebook, TikTok or Threads, which need a login"),
    "no_copies": ({"user"}, "the picture isn't anywhere else online"),
    "downloads_dead": ({"user"}, "found links, every one dead"),
    "cache_hit": ({"user"}, "prefix: someone asked about this exact picture before"),
    "x_free": ({"user"}, "prefix: got it straight from X without spending a search"),
    "no_image": ({"user"}, "@ with no picture, and not a reply to one"),
    "not_a_photo": ({"user"}, "a video, a file or a sticker"),
    "unreadable": ({"user"}, "a broken or enormous file"),
    "too_many": ({"user", "max"}, "more pictures than the limit; it does the first ones"),
    "dm": ({"user"}, "someone DM'd the bot"),
    "own_result": ({"user"}, "someone @'d the bot on the bot's own reply"),
    "cooldown": ({"user", "wait"}, "asked again too fast"),
    "user_cap": ({"user", "used", "reset"}, "that person's searches for today are used up"),
    "server_cap": ({"user", "reset"}, "the whole server's searches for today are used up"),
    "month_gone": ({"user", "reset"}, "the free searches for the month are used up"),
    "paused": ({"user"}, "owner (Charles) paused the bot"),
    "queued": ({"user", "pos"}, "waiting behind other searches"),
    "queue_full": ({"user"}, "too many searches waiting"),
    "slow": ({"user"}, "still searching after a minute"),
    "back_online": ({"user", "down_for"}, "prefix: answering a mention it missed while it was down"),
    "search_down": ({"user"}, "Google's search is erroring or slow; doesn't count against them"),
    "search_dead": ({"user", "owner"}, "the search key or billing is broken; Charles gets a DM"),
    "timeout": ({"user"}, "the search took too long"),
    "crash": ({"user"}, "the bot hit an error it didn't expect"),
    "temple": ({"user", "member"}, "@ in the upscaler forum, the GROUP temple, where the bot only tells them off; "
               "{member} is the member whose post it is, or a random one in a general post"),
    "no_face_person": ({"user"}, "prefix: no face but a person (back view, side profile), searched at the normal price"),
    "not_kpop": ({"user"}, "the picture has no human face (meme, food, car, game, anime, text): no search, nothing spent"),
    "off_gallery": ({"user"}, "prefix: the face doesn't look like one of the five (same cost, just a roast)"),
    "member_spotted": ({"user", "member"}, "prefix: the bot thinks it's this member (face model, Google's labels or the post name); asked as a question"),
    "grabbing": ({"user"}, "private, the instant a right-click or picker search starts"),
    "peek": ({"user", "where"}, "private, after something was posted to the results channel; {where} is a link to it"),
    "pick_which": ({"user", "count"}, "a message with several pictures: the asker picks one, or all, from buttons"),
    "pick_tally": ({"user", "picked", "left"}, "picker, live on each tap: fewer picked than searches left today"),
    "pick_last": ({"user", "picked", "left"}, "picker, live: the picks would use up their whole day"),
    "pick_over": ({"user", "picked", "left", "over"}, "picker, live: more picked than left; {over} won't run"),
    "not_your_pick": ({"user"}, "someone pressed another person's picker buttons (only they see this)"),
    "not_yet": ({"user"}, "@ with words but no picture: asking for something the bot can't do, or just talking to it"),
    "late_night": ({"user", "time"}, "prefix: the request came between 1 and 5 am in the person's own time zone"),
    "repeat_member": ({"user", "member", "nth"}, "prefix: their 3rd or later picture of this member today"),
    "same_pic_again": ({"user", "when"}, "prefix: this person already asked about these exact bytes"),
    "last_search": ({"user", "reset"}, "after the result: that was their last search today"),
    "server_last": ({"user", "reset"}, "after the result: that was the whole server's last search today"),
    "leaderboard_intro": ({"user", "days"}, "header of `@bot leaderboard` (the code prints the list)"),
    "leaderboard_top": ({"user", "count", "member"}, "roast of the week's #1; {user} is THEIR name"),
    "leaderboard_empty": ({"user"}, "nobody asked for anything this week"),
    "tz_set": ({"user", "tz"}, "someone set their time zone"),
    "tz_help": ({"user"}, "someone typed a time zone the bot can't read"),
    "roulette_offer": ({"user"}, "original roulette: above the button under a free X answer; one search for a shot at a bigger copy than X's"),
    "roulette_spin": ({"user"}, "original roulette: private, the instant he presses it, while the search runs"),
    "roulette_win": ({"user", "site"}, "original roulette: public, under the X answer; something online beat X's copy"),
    "roulette_lose": ({"user"}, "original roulette: private; X's copy was already the biggest, his search is gone"),
    "upscale_queued": ({"user", "pos", "eta"}, "upscale: he's in the line at {pos}, done in about {eta}"),
    "upscale_done": ({"user"}, "upscale: posted in the upscales channel with the finished picture; links printed below"),
    "upscale_cleaned": ({"user"}, "upscale: his picture was already big, so it was cleaned at its own size"),
    "upscale_failed": ({"user"}, "upscale: it broke on his picture; his daily count was given back"),
    "upscale_cap": ({"user", "used", "reset"}, "upscale: he's used today's upscales"),
    "upscale_full": ({"user"}, "upscale: the line is full"),
    "upscale_nothing": ({"user"}, "upscale: asked with no picture attached and not replying to one"),
    "upscale_dupe": ({"user"}, "upscale: he asked for the same picture that's already waiting in line for him"),
    "help": ({"user", "left_today", "left_month"}, "@ with 'help'"),
    "quota": ({"user", "left_today", "left_month", "reset"}, "@ with 'left'"),
}


def placeholders(line: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(line) if name}


class _Blank(dict):
    def __missing__(self, key):
        return ""


def load_bank(path: Path = BANK) -> dict[str, list[str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {case: list(lines) for case, lines in (data.get("cases") or {}).items()}


RECENT_REPLIES = 20     # catchphrases from this many recent replies count as used
LOOKAHEAD = 8           # how far into the bag the picker looks for a line that doesn't repeat them
SEEN_KEEP = 10          # a person doesn't get a line again until they've had this many others in that case
CATCHPHRASE_MAX = 60    # a word in more lines than this is ordinary vocabulary, not a catchphrase
WORD = re.compile(r"[a-z][a-z']{3,}")
STOP = {"that", "this", "with", "your", "you're", "just", "what", "have", "from", "they", "there", "here",
        "been", "were", "when", "then", "than", "them", "into", "only", "even", "still", "again", "some",
        "like", "really", "about", "would", "could", "should", "it's", "don't", "can't", "ain't", "i'm"}
LAUGHS = ("lmao", "lmfao", "LMAO", "lol", "lmfaooo", "LMFAO")


def words(line: str) -> set[str]:
    bare = re.sub(r"\{[a-z_]+\}", " ", line.lower())
    return {w for w in WORD.findall(bare) if w not in STOP}


def humanize(line: str, rng: random.Random) -> str:
    """Small changes the way a person types the same thing differently each time. Runs on the line before its
    placeholders are filled, so names, sites and numbers are never touched, and it never touches the facts block."""
    out = line
    if rng.random() < 0.5:
        out = re.sub(r"\b(lmao|lmfao|lmfaooo|LMAO|LMFAO|lol)\b", lambda m: rng.choice(LAUGHS), out)
    if rng.random() < 0.3:   # he types both "you" and "u"
        out = re.sub(r"\byou're\b", "ur", out)
        out = re.sub(r"\byour\b", "ur", out)
        out = re.sub(r"\byou\b", "u", out)
    emoji = re.search(r"\s*[\U0001F300-\U0001FAFF\u2600-\u27BF]+\s*$", out)
    if emoji and rng.random() < 0.35:
        out = out[:emoji.start()]
    elif not emoji and not re.search(r"\b(lmao|lmfao|lol)\w*\b", out, re.I) and rng.random() < 0.12:
        out += " " + rng.choice(("lmao", "lol", "lmfao"))
    if out[:1].isalpha() and rng.random() < 0.1:
        out = out[0].upper() + out[1:]
    return out


class Lines:
    def __init__(self, bank: dict[str, list[str]], state, rng: random.Random | None = None, jitter: bool = True):
        self.bank = bank
        self.state = state   # bot/limits.State
        self.rng = rng or random.Random()
        self.jitter = jitter
        df = {}
        for lines in bank.values():
            for line in lines:
                for w in words(line):
                    df[w] = df.get(w, 0) + 1
        # catchphrases: words that turn up in a few lines across the bank, like "politburo" or "skill"
        self.catch = {w for w, n in df.items() if 2 <= n <= CATCHPHRASE_MAX}

    def _refill(self, n: int) -> dict:
        left = list(range(n))
        self.rng.shuffle(left)
        return {"n": n, "left": left}

    def pick(self, case: str, user_id=None, **fields) -> str:
        """A line for the case, from a shuffle bag so every line comes up before any repeats.

        Lines that need a value passed as None (or not passed) are skipped, so a reply with one copy found never
        reads "checked 1 copies". Within the next few lines of the bag it prefers one whose catchphrases weren't
        in the last RECENT_REPLIES replies and that this person hasn't had in their last SEEN_KEEP for the case."""
        everything = self.bank.get(case) or []
        if not everything:
            return ""
        have = {k for k, v in fields.items() if v is not None}
        ok = {i for i, l in enumerate(everything) if placeholders(l) <= have} or set(range(len(everything)))
        bags = self.state.section("bags", {})
        bag = bags.get(case)
        if not bag or bag.get("n") != len(everything) or not bag.get("left"):
            bag = self._refill(len(everything))
        seen_by = self.state.section("seen", {}).setdefault(str(user_id), {})
        seen = seen_by.get(case, [])
        recent = self.state.section("recent_words", [])
        used = {w for ws in recent for w in ws}
        last = seen[-1] if seen else None
        best = None
        for attempt in range(2):
            left = bag["left"]
            for pos in range(len(left) - 1, max(-1, len(left) - 1 - LOOKAHEAD), -1):
                i = left[pos]
                if i not in ok:
                    continue
                score = ((100 if i == last and len(ok) > 1 else 0) + (10 if i in seen else 0)
                         + len(words(everything[i]) & self.catch & used))
                if best is None or score < best[0]:
                    best = (score, pos, i)
                if score == 0:
                    break
            if best is not None and best[0] < 100:
                break
            # only lines this reply can't use, or only the person's last line, were left: start a fresh bag
            bag = self._refill(len(everything))
            best = None
        if best is None:
            i = self.rng.choice(sorted(ok - {last}) or sorted(ok))
        else:
            i = bag["left"].pop(best[1])
        bags[case] = bag
        seen_by[case] = (seen + [i])[-SEEN_KEEP:]
        recent.append(sorted(words(everything[i]) & self.catch))
        del recent[:-RECENT_REPLIES]
        self.state.save()
        line = humanize(everything[i], self.rng) if self.jitter else everything[i]
        text = line.format_map(_Blank({k: v for k, v in fields.items() if v is not None}))
        return re.sub(r"[ \t]{2,}", " ", text).strip()

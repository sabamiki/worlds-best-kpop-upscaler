r"""Compare two or three versions of the same photo with a blind vision-model judge.

Charles's own test (docs/taste.md): "if you were zooming in all the way which would you ENJOY
better?", looked at the way a fan looks at her. This module asks a vision model that question
about patches cut from the same place in each version, and it keeps the answer only when two
askings agree.

How one comparison runs
- Patches are picked automatically (pick_patches): where the versions differ most, one per kind
  of thing in the photo (face, skin, hair, clothing, background) when a body parse exists, else by
  difference alone. Nobody picks a box.
- Each patch becomes one picture: the same patch in every version side by side under letters,
  100% on the top row and the middle of the patch at 200% on the bottom row. The letters are
  shuffled from picture to picture.
- Every picture is asked twice with the letters moved (letter_keys: a cyclic shift, so no
  version keeps its letter). A patch verdict counts only when both askings name the same version,
  otherwise it is "no call".
- The request carries only pictures and the question (build_body): no names, no paths, no
  project name.
- Spend is added up in data/judge/spend.json and a request that could take it over the cap is
  refused (Spend).

Two question variants: "neutral" names no fault; "rubric" is the same question plus the faults
the coordinator had already found (plastic, leathery, pebbly), kept so the two can be compared.
Network access goes through `post`, which tests replace.

    from pipeline import judge
    rec = judge.compare_images("run-name", {"A": path_a, "B": path_b}, variant="neutral")
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "data" / "judge"
ROUTER = "http://127.0.0.1:5577/v1/messages"
MODEL = "claude-gemini-4-neon"
LETTERS = "ABC"
KINDS = ("face", "skin", "hair", "clothing", "background")
DEFAULT_CAP = 5.0          # dollars for the whole job (data/judge/spend.json)
RESERVE = 0.15             # what one request is assumed to cost before its real cost is known
MAX_TOKENS = 8000          # the model thinks before it answers, and that counts against this
_REQUIRED = object()

_INTRO = (
    "These are close-up crops from an enlarged photo of an adult woman, a pop singer. Each "
    "picture shows the SAME patch in {count} versions under the letters {letters}. The letters are "
    "shuffled from picture to picture, so judge every picture on its own. The top row is 100% "
    "zoom and the bottom row is the middle of the same patch at 200%.\n\n"
)
_ASK = {
    "neutral": (
        "Imagine you are zooming in all the way and looking at her the way a fan does. {which}\n\n"
    ),
    "rubric": (
        "Imagine you are zooming in all the way and looking at her the way a fan does. {which} "
        "Natural detail that looks real, warm and touchable is the goal. Plastic or airbrushed "
        "smoothness, leathery or pebbly 'chicken skin' texture, scratchy marks, streaks and "
        "anything that looks machine-made all spoil it.\n\n"
    ),
}
_WHICH = {
    2: "Which version would you ENJOY better?",
    3: "Which version would you ENJOY most, and which least?",
}
_FORMAT = {
    2: (
        'Answer with JSON only, no other text: {{"pictures": [{{"n": 1, "best": "A", '
        '"why": "one plain sentence"}}, ...]}}. If you truly cannot tell them apart, '
        'use "best": "same".'
    ),
    3: (
        'Answer with JSON only, no other text: {{"pictures": [{{"n": 1, "best": "A", '
        '"worst": "C", "why": "one plain sentence"}}, ...]}}. If you truly cannot tell them '
        'apart, use "best": "same".'
    ),
}
VARIANTS = tuple(_ASK) + ("reference",)
_REF_INTRO = (
    "These are close-up crops from an enlarged photo of an adult woman, a pop singer. Each "
    "picture starts with a panel labelled original: the same small patch from the source photo, "
    "enlarged to match. The other panels, under the letters {letters}, are {count} versions made "
    "from that source. The letters are shuffled from picture to picture, so judge every picture "
    "on its own. The top row is 100% zoom and the bottom row is the middle of the same patch at "
    "200%.\n\n"
)
_REF_ASK = (
    "Imagine you are zooming in all the way and looking at her the way a fan does. {which} Count "
    "it as the better restoration when it shows detail the original supports and invents nothing "
    "the original does not show, edges included.\n\n"
)
_REF_WHICH = {
    2: "Which version is the better restoration of the original?",
    3: "Which version is the best restoration of the original, and which the worst?",
}


class JudgeError(RuntimeError):
    """The router failed or the answer could not be read."""


class BudgetExceeded(JudgeError):
    """The next request could take the job over its dollar cap."""


def _bind_args(
    func_name: str,
    positional: tuple,
    options: dict,
    specs: tuple[tuple[str, object], ...],
) -> dict[str, object]:
    """Bind optional positional and keyword arguments against ordered `(name, default)` specs."""
    if len(positional) > len(specs):
        raise TypeError(f"{func_name}() takes at most {len(specs)} extra positional arguments")
    values = {name: default for name, default in specs}
    assigned = set()
    for (name, _), value in zip(specs, positional):
        values[name] = value
        assigned.add(name)
    for key, value in options.items():
        if key not in values:
            raise TypeError(f"{func_name}() got an unexpected keyword argument {key!r}")
        if key in assigned:
            raise TypeError(f"{func_name}() got multiple values for argument {key!r}")
        values[key] = value
    missing = [name for name, val in values.items() if val is _REQUIRED]
    if missing:
        raise TypeError(f"{func_name}() missing required argument(s): {', '.join(missing)}")
    return values


def question(variant: str, n_versions: int) -> str:
    """Build the prompt text for the given question variant and version count."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")
    if n_versions not in _WHICH:
        raise ValueError("a comparison needs 2 or 3 versions")
    if n_versions == 2:
        letters = " and ".join(LETTERS[:n_versions])
    else:
        letters = ", ".join(LETTERS[:2]) + " and " + LETTERS[2]
    count_word = "two" if n_versions == 2 else "three"
    if variant == "reference":
        return (
            _REF_INTRO.format(count=count_word, letters=letters)
            + _REF_ASK.format(which=_REF_WHICH[n_versions])
            + _FORMAT[n_versions].format()
        )
    return (
        _INTRO.format(count=count_word, letters=letters)
        + _ASK[variant].format(which=_WHICH[n_versions])
        + _FORMAT[n_versions].format()
    )


# -- letters ---------------------------------------------------------------------------------------

def letter_keys(versions, seed) -> tuple[dict, dict]:
    """Return two letter-to-version maps for one picture across both askings.

    The first map is shuffled from `seed`; the second shifts every version one place along so no
    version keeps its letter.
    """
    order = list(versions)
    random.Random(str(seed)).shuffle(order)
    shifted = order[1:] + order[:1]
    return dict(zip(LETTERS, order)), dict(zip(LETTERS, shifted))


# -- pictures --------------------------------------------------------------------------------------

def _font(size: int):
    """Load the label font at the requested pixel size."""
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def _panel(rgb: numpy.ndarray, text: str, bar: int = 64) -> Image.Image:
    """Render a labelled dark bar above an RGB patch array."""
    out = Image.new("RGB", (rgb.shape[1], rgb.shape[0] + bar), (18, 18, 18))
    out.paste(Image.fromarray(rgb), (0, bar))
    ImageDraw.Draw(out).text((20, 8), text, fill=(240, 240, 240), font=_font(bar - 16))
    return out


def _row(panels: list[Image.Image], gap: int = 10) -> Image.Image:
    """Join panel images horizontally with a fixed dark gap."""
    height = max(panel.height for panel in panels)
    total_width = sum(panel.width for panel in panels) + gap * (len(panels) - 1)
    out = Image.new("RGB", (total_width, height), (18, 18, 18))
    x = 0
    for panel in panels:
        out.paste(panel, (x, 0))
        x += panel.width + gap
    return out


def _middle(patch: numpy.ndarray, size: int) -> numpy.ndarray:
    """Crop the center quarter of a square patch and resize it back to `size`."""
    quarter = size // 4
    mid = size // 2
    crop = numpy.ascontiguousarray(patch[mid - quarter:mid + quarter, mid - quarter:mid + quarter])
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LANCZOS4)


def sheet_jpeg(
    patches: dict,
    key: dict,
    quality: int = 93,
    reference: numpy.ndarray | None = None,
) -> bytes:
    """Render one blind picture with 100% zoom on top and 200% center zoom below.

    `patches` maps version to an RGB uint8 square; `key` maps letter to version. With `reference`
    (the same patch cut from the input photo and enlarged to match) an "original" panel comes first.
    """
    patch_size = next(iter(patches.values())).shape[0]
    top = [_panel(patches[version], letter) for letter, version in key.items()]
    bot = [
        _panel(_middle(patches[version], patch_size), f"{letter}  200%")
        for letter, version in key.items()
    ]
    if reference is not None:
        top.insert(0, _panel(reference, "original"))
        bot.insert(0, _panel(_middle(reference, patch_size), "original  200%"))
    top_row, bot_row = _row(top), _row(bot)
    img = Image.new("RGB", (top_row.width, top_row.height + bot_row.height + 10), (18, 18, 18))
    img.paste(top_row, (0, 0))
    img.paste(bot_row, (0, top_row.height + 10))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


# -- the request -----------------------------------------------------------------------------------

def build_body(text: str, pictures: list[bytes]) -> dict:
    """Build the router message payload from prompt text and JPEG pictures."""
    content = [{"type": "text", "text": text}]
    for index, jpg in enumerate(pictures, 1):
        content.append({"type": "text", "text": f"Picture {index}:"})
        encoded = base64.b64encode(jpg).decode()
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": encoded},
        })
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": content}],
    }


def post(body: dict, timeout: float = 300.0, tries: int = 3) -> dict:
    """POST to the local router (Anthropic format, no key), retrying dropped calls and 5xx."""
    last = None
    headers = {
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
        "user-agent": "judge-script",
    }
    for attempt in range(tries):
        outbound = urllib.request.Request(
            ROUTER,
            data=json.dumps(body).encode(),
            method="POST",
            headers=headers,
        )
        try:
            with urllib.request.urlopen(outbound, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as err:
            last = err
            if err.code < 500:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            last = err
        time.sleep(3 * (attempt + 1))
    raise JudgeError(f"the router did not answer: {last}")


def reply_text(resp: dict) -> str:
    """Extract and concatenate text blocks from a router response."""
    blocks = resp.get("content", [])
    return "".join(blk.get("text", "") for blk in blocks if blk.get("type") == "text").strip()


def parse_answer(text: str, n_pictures: int, n_versions: int) -> dict:
    """Parse model JSON text into per-picture best, worst, and reason dicts.

    `best` and `worst` are letters, `"same"` (best only), or None when missing or invalid.
    """
    letters = LETTERS[:n_versions]
    out = {idx: {"best": None, "worst": None, "why": ""} for idx in range(1, n_pictures + 1)}
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return out
    for entry in data.get("pictures", []) if isinstance(data, dict) else []:
        try:
            pic_num = int(entry["n"])
        except (KeyError, TypeError, ValueError):
            continue
        if pic_num not in out:
            continue
        best = str(entry.get("best", "")).strip().upper()[:4]
        worst = str(entry.get("worst", "")).strip().upper()[:1]
        best_val = best if best in letters else ("same" if best == "SAME" else None)
        out[pic_num] = {
            "best": best_val,
            "worst": worst if worst in letters else None,
            "why": str(entry.get("why", ""))[:300],
        }
    return out


# -- money -----------------------------------------------------------------------------------------

class Spend:
    """Track cumulative dollars spent in a JSON file and refuse calls past the cap.

    A request that could cross `cap` with its reserve is rejected before sending.
    """

    def __init__(
        self,
        path: Path | None = None,
        cap: float = DEFAULT_CAP,
        reserve: float = RESERVE,
    ):
        """Load existing spend totals from `path`, or initialize counters to zero."""
        self.path = Path(path) if path else WORK / "spend.json"
        self.cap, self.reserve = float(cap), float(reserve)
        self.total = 0.0
        self.requests = 0
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.total = float(data.get("total", 0.0))
            self.requests = int(data.get("requests", 0))

    def check(self) -> None:
        """Raise BudgetExceeded when adding one reserved request would exceed `cap`."""
        if self.total + self.reserve > self.cap:
            notice = (
                f"spent ${self.total:.3f} of ${self.cap:.2f}; "
                "the next request could cross the cap"
            )
            raise BudgetExceeded(notice)

    def add(self, cost: float | None) -> float:
        """Add `cost` (or the reserve amount when None) and write the spend file."""
        cost = self.reserve if cost is None else float(cost)
        self.total += cost
        self.requests += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"total": round(self.total, 6), "requests": self.requests})
        self.path.write_text(payload, encoding="utf-8")
        return cost


def ask_pictures(
    jpgs: list[bytes],
    n_versions: int,
    *positional,
    **options,
) -> tuple[list[dict], list[dict]]:
    """Ask about pictures in batches of up to `per_request`.

    Returns `(one answer per picture, one usage record per request)`.
    """
    specs = (("variant", _REQUIRED), ("spend", _REQUIRED), ("post_fn", post), ("per_request", 4))
    args = _bind_args("ask_pictures", positional, options, specs)
    variant, spend = args["variant"], args["spend"]
    post_fn, per_request = args["post_fn"], args["per_request"]
    answers: list[dict] = []
    usage: list[dict] = []
    text = question(variant, n_versions)
    for start in range(0, len(jpgs), per_request):
        group = jpgs[start:start + per_request]
        got = None
        for _ in range(2):
            spend.check()
            started = time.time()
            resp = post_fn(build_body(text, group))
            usage_info = resp.get("usage") or {}
            cost = spend.add(usage_info.get("cost"))
            usage.append({
                "pictures": len(group),
                "cost": round(cost, 6),
                "input_tokens": usage_info.get("input_tokens"),
                "output_tokens": usage_info.get("output_tokens"),
                "seconds": round(time.time() - started, 1),
            })
            got = parse_answer(reply_text(resp), len(group), n_versions)
            if any(answer["best"] for answer in got.values()):
                break
        answers.extend(got[idx] for idx in range(1, len(group) + 1))
    return answers, usage


# -- one comparison --------------------------------------------------------------------------------

def verdict(key1: dict, ans1: dict, key2: dict, ans2: dict) -> dict:
    """Compute a patch verdict requiring both askings to name the same version.

    Worst is judged the same way when the question asked for it.
    """
    best_one = key1.get(ans1["best"]) if ans1["best"] in key1 else None
    best_two = key2.get(ans2["best"]) if ans2["best"] in key2 else None
    worst_one = key1.get(ans1["worst"]) if ans1.get("worst") in key1 else None
    worst_two = key2.get(ans2["worst"]) if ans2.get("worst") in key2 else None
    best = best_one if best_one is not None and best_one == best_two else None
    worst = worst_one if worst_one is not None and worst_one == worst_two else None
    if best:
        reason = ""
    elif ans1["best"] == ans2["best"] == "same":
        reason = "both askings said same"
    elif best_one and best_two:
        reason = "the askings named different versions"
    else:
        reason = "no usable answer"
    return {"best": best, "worst": worst, "no_call": best is None, "reason": reason}


# The judge rewards crispness and Charles doesn't (2026-12-04: on a Christmas shoulder he took the
# approved final, "more natural with its random bumps and diffuse lighting, whereas 4.0 looks like
# a carpet", where the judge took the crisper one on 15 of 20 patches; sheet 31 showed the same
# bias). So its tally covers only these kinds. Skin, face and patches with no class (no parse) are
# shown on the sheet with no tally.
TALLY_KINDS = ("hair", "clothing", "hardware", "background")


def tally(patches: list[dict], versions) -> dict:
    """Count wins per version across `TALLY_KINDS`.

    Other patches are counted in `not_tallied` and keep their answers in the record, without ever
    making a lead.
    """
    all_patches = patches
    patches = [patch for patch in patches if patch["kind"] in TALLY_KINDS]
    wins = {version: sum(patch["verdict"]["best"] == version for patch in patches)
            for version in versions}
    no_call = sum(patch["verdict"]["no_call"] for patch in patches)
    top = max(wins.values()) if wins else 0
    leaders = [version for version, count in wins.items() if count == top and top > 0]
    by_kind: dict = {}
    for patch in patches:
        kind_row = by_kind.setdefault(patch["kind"], {"no_call": 0, **{ver: 0 for ver in versions}})
        if patch["verdict"]["best"]:
            kind_row[patch["verdict"]["best"]] += 1
        else:
            kind_row["no_call"] += 1
    return {
        "wins": wins,
        "no_call": no_call,
        "patches": len(patches),
        "not_tallied": len(all_patches) - len(patches),
        "leader": leaders[0] if len(leaders) == 1 else None,
        "by_kind": by_kind,
    }


def _write_blind_sheets(pics: list[list[bytes]], out_dir: Path | None) -> None:
    """Write blind JPEG sheets to `out_dir` when an output directory is configured."""
    if not out_dir:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for order in (0, 1):
        for idx, jpg in enumerate(pics[order], 1):
            (out_dir / f"p{idx}_o{order + 1}.jpg").write_bytes(jpg)


def _assemble_patch_records(meta: list[dict], keys: list[tuple], answers: list[list[dict]]):
    """Combine patch metadata, letter keys, and two-order model answers into verdict records."""
    patches = []
    for idx, item in enumerate(meta):
        key_one, key_two = keys[idx]
        patches.append({
            "idx": idx + 1,
            **item,
            "orders": [
                {"key": key_one, "answer": answers[0][idx], "picture": f"p{idx + 1}_o1.jpg"},
                {"key": key_two, "answer": answers[1][idx], "picture": f"p{idx + 1}_o2.jpg"},
            ],
            "verdict": verdict(key_one, answers[0][idx], key_two, answers[1][idx]),
        })
    return patches


def _empty_comparison_record(name: str, variant: str, paths: dict | None, spend: Spend) -> dict:
    """Build an empty comparison record when no patches differed enough to judge."""
    return {
        "name": name, "variant": variant, "model": MODEL, "versions": paths or {},
        "patches": [], "time": time.strftime("%Y-%m-%d %H:%M:%S"), "pictures_dir": None,
        "requests": [], "cost": 0.0, "spent_total": round(spend.total, 6),
        "tally": {"wins": {}, "no_call": 0, "patches": 0, "leader": None, "by_kind": {}},
    }


def compare_patches(name: str, crops: list[dict], meta: list[dict], *positional, **options) -> dict:
    """Judge pre-cut patches across two letter orders and return the comparison record.

    `crops[i]` maps version to an RGB uint8 square; `meta[i]` holds its kind and box. The
    "reference" question needs `refs[i]`, the same patch from the input photo at the same size.
    """
    specs = (
        ("variant", "neutral"), ("spend", None), ("post_fn", post), ("per_request", 4),
        ("out_dir", None), ("seed", None), ("paths", None), ("refs", None),
    )
    args = _bind_args("compare_patches", positional, options, specs)
    variant, spend, refs = args["variant"], args["spend"] or Spend(), args["refs"]
    if (variant == "reference") != (refs is not None):
        raise ValueError("the reference question needs refs, and only the reference takes them")
    if not crops:
        return _empty_comparison_record(name, variant, args["paths"], spend)
    versions = list(crops[0])
    seed = args["seed"] or hashlib.sha1(f"{name}|{'|'.join(versions)}".encode()).hexdigest()[:12]
    keys = [letter_keys(versions, f"{seed}:{idx}") for idx in range(len(crops))]
    refs_i = refs or [None] * len(crops)
    pics = [[sheet_jpeg(crop, key_pair[order], reference=ref)
             for crop, key_pair, ref in zip(crops, keys, refs_i)] for order in (0, 1)]
    out_dir = Path(args["out_dir"]) if args["out_dir"] else None
    _write_blind_sheets(pics, out_dir)
    answers, usage = [], []
    for order in (0, 1):
        order_ans, order_use = ask_pictures(
            pics[order], len(versions), variant, spend, args["post_fn"], args["per_request"]
        )
        answers.append(order_ans)
        usage += order_use
    patches = _assemble_patch_records(meta, keys, answers)
    return {
        "name": name, "variant": variant, "model": MODEL,
        "versions": args["paths"] or {ver: None for ver in versions},
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pictures_dir": str(out_dir) if out_dir else None, "patches": patches,
        "tally": tally(patches, versions), "requests": usage,
        "cost": round(sum(entry["cost"] for entry in usage), 6),
        "spent_total": round(spend.total, 6),
    }


# -- picking patches -------------------------------------------------------------------------------

def read_rgb8(path) -> numpy.ndarray:
    """Read an image file as a contiguous RGB uint8 array through `imgio`."""
    from . import imgio

    bgr = imgio.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return numpy.ascontiguousarray(bgr[..., ::-1])


def align_sizes(images: dict) -> tuple[dict, list]:
    """Resize all version images to match the first image's dimensions using bicubic.

    Returns the aligned image mapping and the list of version keys that were resized.
    """
    first = next(iter(images.values()))
    h, w = first.shape[:2]
    out, resized = {}, []
    for k, image in images.items():
        if image.shape[:2] != (h, w):
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_CUBIC)
            resized.append(k)
        out[k] = image
    return out, resized


def difference_map(images: dict, *positional, **options) -> numpy.ndarray:
    """Compute the largest pairwise high-pass luma difference across versions at `1/f` scale.

    Taking out a blur of `sigma` stops a color shift across the frame from counting as a difference.
    """
    args = _bind_args("difference_map", positional, options, (("f", 4), ("sigma", 6.0)))
    factor, sigma = args["f"], args["sigma"]
    highpass = []
    for image in images.values():
        y = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(numpy.float32)
        highpass.append(y - cv2.GaussianBlur(y, (0, 0), sigma))
    diff = numpy.zeros_like(highpass[0])
    for first_idx in range(len(highpass)):
        for second_idx in range(first_idx + 1, len(highpass)):
            numpy.maximum(diff, numpy.abs(highpass[first_idx] - highpass[second_idx]), out=diff)
    h, w = diff.shape
    return cv2.resize(diff, (w // factor, h // factor), interpolation=cv2.INTER_AREA)


def find_parse(name: str) -> Path | None:
    """Locate the body `parse.npz` file for a named photo or request.

    Checks `data/v7/NAME/body`, `data/judge/parse/rq-NAME`, and `data/request/rq-NAME...`.
    """
    for candidate in [ROOT / "data" / "v7" / name / "body" / "parse.npz"]:
        if candidate.exists():
            return candidate
    mine = WORK / "parse" / f"rq-{name}" / "body" / "parse.npz"      # made by tools/judge.py parse
    if mine.exists():
        return mine
    req_root = ROOT / "data" / "request"
    hits = sorted(req_root.glob(f"rq-{name}*/**/parse.npz")) if req_root.is_dir() else []
    return hits[0] if hits else None


def load_parse(path, shape: tuple[int, int]) -> dict | None:
    """Load per-kind float masks resized to `shape` from a body `parse.npz` file.

    Returns None when the file is missing or its picture aspect ratio differs from the frame.
    """
    parse_file = Path(path) if path else None
    if parse_file is None or not parse_file.exists():
        return None
    with numpy.load(parse_file) as archive:
        have = {k: archive[k] for k in archive.files}
    if "person" not in have:
        return None
    parse_h, parse_w = have["person"].shape[:2]
    if abs(parse_h / parse_w - shape[0] / shape[1]) > 0.02:
        return None

    def merge_mask(*keys):
        """Combine and resize named binary masks to the target shape."""
        mask = numpy.zeros((parse_h, parse_w), numpy.uint8)
        for k in keys:
            if k in have:
                mask = numpy.maximum(mask, (have[k] > 0).astype(numpy.uint8))
        return cv2.resize(
            mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
        ).astype(numpy.float32)

    person, text = merge_mask("person"), merge_mask("text")
    skin = numpy.maximum(merge_mask("body_skin"), merge_mask("hands")) * (1 - merge_mask("face"))
    return {
        "face": merge_mask("face"),
        "skin": skin,
        "hair": merge_mask("hair"),
        "clothing": merge_mask("clothing"),
        "background": (1 - person) * (1 - text),
    }


def _integral(array: numpy.ndarray) -> numpy.ndarray:
    """Compute a 2D summed-area table padded with one leading zero row and column."""
    return numpy.pad(array.astype(numpy.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def _window_sums(integral_img: numpy.ndarray, win: int) -> numpy.ndarray:
    """Compute sums over every `win x win` window from a summed-area table."""
    return (
        integral_img[win:, win:]
        - integral_img[:-win, win:]
        - integral_img[win:, :-win]
        + integral_img[:-win, :-win]
    )


def _blocked(shape, taken, win: int) -> numpy.ndarray:
    """Mark candidate top-left corners that overlap already picked boxes past one quarter."""
    blocked = numpy.zeros(shape, bool)
    margin = int(win * 0.75)
    for taken_y, taken_x in taken:
        y_lo, y_hi = max(0, taken_y - margin), taken_y + margin + 1
        x_lo, x_hi = max(0, taken_x - margin), taken_x + margin + 1
        blocked[y_lo:y_hi, x_lo:x_hi] = True
    return blocked


def _best(score: numpy.ndarray, cover: numpy.ndarray, taken, win: int, covs=(0.5, 0.3, 0.1)):
    """Return the top-scoring unblocked window meeting the first feasible coverage threshold."""
    free = ~_blocked(score.shape, taken, win)
    for min_cover in covs:
        ok = free & (cover >= min_cover)
        if ok.any():
            masked = numpy.where(ok, score, -numpy.inf)
            y, x = numpy.unravel_index(int(numpy.argmax(masked)), masked.shape)
            return int(y), int(x), min_cover
    return None


def _pick_kind_patches(masks: dict, diff_map: numpy.ndarray, taken: list, state: dict) -> None:
    """Pick at most one highest-difference patch for each body/background kind."""
    win, count = state["win"], state["count"]
    out = state["out"]
    for kind in KINDS:
        if len(out) >= count or kind not in masks or masks[kind].sum() < win * win * 0.1:
            continue
        integral_mask = _integral(masks[kind])
        cover = _window_sums(integral_mask, win) / (win * win)
        score = _window_sums(_integral(diff_map * masks[kind]), win)
        hit = _best(score, cover, taken, win)
        if hit:
            state["append"](hit[0], hit[1], kind, cover[hit[0], hit[1]])


def pick_patches(images: dict, parse: dict | None = None, *positional, **options) -> list[dict]:
    """Select deterministic patch boxes `(x, y, size)` where versions differ most.

    With a body parse, one window per kind (`face`, `skin`, `hair`, `clothing`, `background`)
    takes the largest difference inside that kind; remaining slots go to largest differences
    anywhere. Windows with mean high-pass luma difference under `min_diff` are skipped.
    """
    specs = (("n", 6), ("size", 512), ("f", 4), ("min_diff", 0.5))
    args = _bind_args("pick_patches", positional, options, specs)
    count, size, factor, min_diff = args["n"], args["size"], args["f"], args["min_diff"]
    images, _ = align_sizes(images)
    height, width = next(iter(images.values())).shape[:2]
    size = min(size, height, width) // factor * factor
    diff_map = difference_map(images, f=factor)
    win = size // factor
    cov_all = _window_sums(_integral(numpy.ones_like(diff_map)), win) / (win * win)
    dsum_all = _window_sums(_integral(diff_map), win)
    taken: list[tuple[int, int]] = []
    out: list[dict] = []

    def append_patch(y, x, kind, cover):
        """Record a non-overlapping patch box when its mean difference meets `min_diff`."""
        taken.append((y, x))
        mean_diff = dsum_all[y, x] / (win * win)
        if mean_diff < min_diff:
            return
        out.append({
            "box": [x * factor, y * factor, size],
            "kind": kind,
            "diff": round(float(mean_diff), 4),
            "cover": round(float(cover), 2),
        })

    if parse is not None:
        masks = {
            k: cv2.resize(mask, (diff_map.shape[1], diff_map.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
            for k, mask in parse.items()
        }
        _pick_kind_patches(masks, diff_map, taken, {"win": win, "count": count, "out": out,
                                                   "append": append_patch})
    while len(out) < count:
        hit = _best(dsum_all, cov_all, taken, win, covs=(0.0,))
        if hit is None or dsum_all[hit[0], hit[1]] / (win * win) < min_diff:
            break
        append_patch(hit[0], hit[1], "difference", 1.0)
    return out


def enlarge(image: numpy.ndarray, target_size: tuple[int, int]) -> numpy.ndarray:
    """Resize the input photo to frame size using nearest-neighbor interpolation.

    Matches `tools/vlm_iqa_eval.py` so the original panel shows the input's own pixels.
    """
    h, w = target_size
    if image.shape[:2] == (h, w):
        return image
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_NEAREST)


def cut(images: dict, boxes: list[dict]) -> list[dict]:
    """Crop every version image to each box in `boxes`."""
    return [
        {
            k: numpy.ascontiguousarray(
                image[box["box"][1]:box["box"][1] + box["box"][2],
                      box["box"][0]:box["box"][0] + box["box"][2]]
            )
            for k, image in images.items()
        }
        for box in boxes
    ]


def _cut_reference_crops(variant: str, original, boxes: list[dict], shape: tuple[int, int]):
    """Build enlarged reference crops for the `reference` question variant, or return None."""
    if variant != "reference":
        return None
    if original is None:
        raise ValueError("the reference question needs the original photo")
    orig_arr = original if isinstance(original, numpy.ndarray) else read_rgb8(original)
    refs = cut({"orig": enlarge(orig_arr, shape)}, boxes)
    return [ref["orig"] for ref in refs]


def compare_images(name: str, versions: dict, *positional, **options) -> dict:
    """Pick patches from full images, judge both orders, and write the comparison record.

    `versions` maps a label to an image path or an RGB uint8 array. Writes
    `data/judge/records/<name>__<variant>__<stamp>.json` and the blind pictures beside it.
    """
    specs = (
        ("variant", "neutral"), ("n", 6), ("size", 512), ("parse_path", None), ("spend", None),
        ("post_fn", post), ("per_request", 4), ("work", None), ("f", 4), ("original", None),
    )
    args = _bind_args("compare_images", positional, options, specs)
    work = Path(args["work"]) if args["work"] else WORK
    imgs = {
        k: (read_rgb8(val) if not isinstance(val, numpy.ndarray) else val)
        for k, val in versions.items()
    }
    imgs, resized = align_sizes(imgs)
    height, width = next(iter(imgs.values())).shape[:2]
    factor = args["f"]
    parse = load_parse(args["parse_path"] or find_parse(name), (height // factor, width // factor))
    boxes = pick_patches(imgs, parse, n=args["n"], size=args["size"], f=factor)
    refs = _cut_reference_crops(args["variant"], args["original"], boxes, (height, width))
    tag = f"{name}__{args['variant']}__{time.strftime('%Y%m%d-%H%M%S')}"
    paths = {k: (str(val) if not isinstance(val, numpy.ndarray) else None)
             for k, val in versions.items()}
    rec = compare_patches(
        name, cut(imgs, boxes), boxes, args["variant"], args["spend"], args["post_fn"],
        args["per_request"], out_dir=work / "pictures" / tag, refs=refs, paths=paths,
    )
    rec.update({
        "frame": [width, height],
        "resized": resized,
        "parse": parse is not None,
        "patch_size": boxes[0]["box"][2] if boxes else args["size"],
    })
    (work / "records").mkdir(parents=True, exist_ok=True)
    (work / "records" / f"{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


# -- report ----------------------------------------------------------------------------------------

def _record_detail_lines(record: dict) -> list[str]:
    """Format per-patch detail lines for one comparison record in the Markdown report."""
    lines = [f"## {record['name']} ({record['variant']}, {record['time']})", ""]
    for patch in record["patches"]:
        patch_verdict = patch["verdict"]
        why = (patch["orders"][0]["answer"].get("why") or "")[:140]
        if patch["kind"] not in TALLY_KINDS:
            lines.append(f"- patch {patch['idx']} ({patch['kind']}, box {patch['box']}): "
                         "shown, no tally")
            continue
        outcome = (
            str(patch_verdict["best"])
            if patch_verdict["best"]
            else f"no call ({patch_verdict['reason']})"
        )
        suffix = f" - {why}" if why else ""
        lines.append(f"- patch {patch['idx']} ({patch['kind']}, box {patch['box']}): "
                     f"{outcome}{suffix}")
    lines.append(f"- blind pictures: {record.get('pictures_dir')}")
    lines.append("")
    return lines


def report(records: list[dict]) -> str:
    """Format comparison records as a short Markdown summary."""
    lines = ["# Judge report", ""]
    if not records:
        return "\n".join(lines + ["No comparisons yet."]) + "\n"
    lines += [
        "| photo | question | versions | patches | wins | no call | leader | cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rec in records:
        tally_data = rec["tally"]
        wins = ", ".join(f"{ver} {cnt}" for ver, cnt in tally_data["wins"].items())
        not_tallied = tally_data.get("not_tallied", 0)
        lines.append(
            f"| {rec['name']} | {rec['variant']} | {', '.join(rec['versions'])} | "
            f"{tally_data['patches']} (+{not_tallied} shown, no tally) | {wins} | "
            f"{tally_data['no_call']} | {tally_data['leader'] or 'none'} | ${rec['cost']:.3f} |"
        )
    lines += [
        "",
        'A patch counts only when both letter orders name the same version. A leader needs more '
        'patch wins than every other version; otherwise it is "none". The tally covers hair, '
        'clothing, hardware and background patches only: the judge rewards crispness, so skin, '
        'face and unclassified patches are shown on the sheet with no tally (docs/judge.md).',
        "",
    ]
    for rec in records:
        lines.extend(_record_detail_lines(rec))
    return "\n".join(lines)


def load_records(work: Path | None = None, name: str | None = None) -> list[dict]:
    """Load saved comparison JSON records from `work`, optionally filtered by photo name."""
    records_dir = Path(work or WORK) / "records"
    recs = (
        [
            json.loads(item.read_text(encoding="utf-8"))
            for item in sorted(records_dir.glob("*.json"))
        ]
        if records_dir.is_dir()
        else []
    )
    return [rec for rec in recs if name is None or rec["name"] == name]


# -- the test set ----------------------------------------------------------------------------------

MEMBERS = ("Delta", "Beta", "Gamma", "Alpha", "Epsilon")
# Face height divided by photo height for each framing tier.
FRAMING = (("close-up", 0.22), ("upper body", 0.13), ("full body", 0.0))


def framing(face_ratio: float) -> str:
    """Classify shot framing as close-up, upper body, or full body from `face_ratio`.

    The thresholds were read against a contact sheet of the candidates: selfies sit at 0.23 and up,
    seated and waist-up shots at 0.13 to 0.17, standing and crouching full-length shots under 0.13.
    """
    for name, threshold in FRAMING:
        if face_ratio >= threshold:
            return name
    return FRAMING[-1][0]


NEAR = 10          # perceptual hashes this many bits apart or fewer count as the same picture


def near(first_hash, second_hash) -> bool:
    """Return whether two perceptual hashes (hex strings or ints) differ by at most NEAR bits."""
    if first_hash is None or second_hash is None:
        return False
    int_one = int(first_hash, 16) if isinstance(first_hash, str) else first_hash
    int_two = int(second_hash, 16) if isinstance(second_hash, str) else second_hash
    return bin(int_one ^ int_two).count("1") <= NEAR


def _order_key(candidate: dict):
    """Sort held-out photos first, then by a fixed hash of the candidate id."""
    return (not candidate["holdout"], hashlib.sha1(candidate["short"].encode()).hexdigest())


def _describe_pick(member: str, shot_framing: str, best: dict, added: list[str]) -> str:
    """Build a plain-English reason string explaining why a candidate was picked."""
    detail = (
        f", adds a new {' and '.join(added)} for her"
        if added
        else ", fills her third slot by the fixed order"
    )
    holdout_note = (
        ", in the face LoRA's hold-out list"
        if best["holdout"]
        else ", not in the hold-out list"
    )
    return f"{member}: {shot_framing}, damage class {best['damage']}{detail}{holdout_note}"


def select_evalset(cands: list[dict], per_member: int = 3) -> list[dict]:
    """Select a balanced evaluation set of candidates per member by a fixed rule.

    `cands` hold short, member, damage, face_ratio, and holdout. Per member, pick `per_member`
    photos one at a time: each pick adds the most new classes (one point for a new framing class,
    one for a new damage class), breaking ties by `_order_key`.
    """
    picks = []
    for member in MEMBERS:
        pool = sorted((cand for cand in cands if cand["member"] == member), key=_order_key)
        have_f, have_d = set(), set()
        for _ in range(per_member):
            pool = [
                cand for cand in pool
                if not any(near(cand.get("phash"), picked.get("phash")) for picked in picks)
            ]
            if not pool:
                break
            best = max(
                pool,
                key=lambda cand: (
                    (framing(cand["face_ratio"]) not in have_f) + (cand["damage"] not in have_d),
                    -pool.index(cand),
                ),
            )
            pool.remove(best)
            shot_framing = framing(best["face_ratio"])
            added = [
                label for label, seen, val in (
                    ("framing", have_f, shot_framing),
                    ("damage class", have_d, best["damage"]),
                )
                if val not in seen
            ]
            have_f.add(shot_framing)
            have_d.add(best["damage"])
            picks.append({
                **best,
                "framing": shot_framing,
                "why": _describe_pick(member, shot_framing, best, added),
            })
    return picks

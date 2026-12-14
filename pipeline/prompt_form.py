r"""The prompt form: one fixed description of a photo, and the one function that turns it into a tile's prompt.

Charles, 2026-12-04: "better intermediate prompting for the flux model (hair wetness, clothing material and details - i
want this GENERALIZED, so we have a nice structured detailed prompt that pushes for both fidelity and faithfulness)".
docs/prompt-form.md has the whole scheme; the short version:

1. PhotoForm is the same fields for every photo (lighting, place, hair, each clothing item with its material, surface,
   finish, edges, hardware and ties, which body parts show bare skin, accessories, what lies behind the person). A
   tagger (tools/prompt_form.py: Qwen3.5-9B on the CPU, SAM 3 for the crops) fills it by narrow questions, asked in
   batches: nearly every one is a multiple choice or yes/no scored on the options, never free text. A detail the model
   could invent (hardware, a pattern, knotted ties) is kept only when its yes/no check on the item's crop says yes: the
   prompt describes only what the photo shows.
2. tile_prompt(holds, form) builds the prompt in a fixed order: the opener, the main thing in the tile with its details,
   what lies over or in front of it, the background word when background shows through, the quality words for that
   kind. Every describing word comes from the form; the opener and the quality words are the same for every photo.

Nothing here loads a model or an image library, so the drawing loop and the tests import it on any machine.
holds_from_masks needs numpy only.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Mapping

ROOT = Path(__file__).resolve().parent.parent
FORM_DIR = ROOT / "data" / "prompt_form"
VERSION = 3

NONE = "none"
CANT = "can't tell"
UNSURE = (NONE, CANT, "other", "")

# ------------------------------------------------------------------ allowed answers (the form's vocabulary)

PERSON = ("young woman", "woman", "man", CANT)
HAIR_COLOR = ("black", "dark brown", "brown", "light brown", "blonde", "red", "gray", "other")
HAIR_LENGTH = ("short", "chin-length", "shoulder-length", "long", "very long", CANT)
WETNESS = ("wet", "damp", "dry", CANT)
HAIR_LIES = ("straight", "wavy", "curly", "tied up", CANT)
# how the hair lies at the crown and roots, the phrase the prompt uses being the option itself
HAIR_CROWN = ("swept back from the hairline", "parted in the middle", "parted to the side",
              "with a fringe across the forehead", "tied up", CANT)
HAIR_ZONES = ("crown", "lengths", "ends")      # where on the head a tile of hair sits
LIGHTING = ("bright sunlight", "soft daylight", "overcast daylight", "warm indoor light", "stage lighting",
            "camera flash", "dim light", CANT)
PLACE = ("outdoors", "indoors", "on a stage", CANT)
SKIN_TONE = ("very fair", "fair", "light", "tan", "dark", CANT)
SKIN_SMOOTH = ("smooth", "finely textured", "visibly textured", CANT)
# body parts a skin tile can be named after ("skin" is the fallback for a skin pixel no part reaches)
PARTS = ("face", "neck", "chest", "shoulder", "upper arm", "elbow", "forearm", "hand", "midriff", "hip", "thigh", "leg",
         "back", "skin")
# the parts the tagger is asked about (face, elbow and the fallback are never asked)
ASKED_PARTS = ("neck", "chest", "shoulder", "upper arm", "forearm", "hand", "midriff", "hip", "thigh", "leg", "back")

COLORS = ("black", "white", "red", "blue", "navy", "green", "yellow", "pink", "purple", "brown", "beige", "gray",
          "gold", "silver", "orange")
MATERIALS = ("swimsuit fabric", "velvet", "satin", "silk", "cotton", "denim", "knit", "leather", "lace", "mesh",
             "sequins", "faux fur", "metal", "plastic", "rubber", "other", CANT)
ACCESSORY_MATERIALS = ("metal", "plastic", "faux fur", "pearl", "mesh", "rubber", "other", CANT)
# what each kind of accessory can be made of (a microphone is not faux fur, a ring is not mesh; a pom-pom earring is faux fur)
ACCESSORY_MATERIALS_BY_KIND = {
    "microphone": ("metal", "plastic", "mesh", "rubber", "other", CANT), "earpiece": ("metal", "plastic", "rubber", "other", CANT),
    "ring": ("metal", "pearl", "plastic", "other", CANT), "watch": ("metal", "plastic", "rubber", "other", CANT),
    "bracelet": ("metal", "pearl", "plastic", "other", CANT), "necklace": ("metal", "pearl", "plastic", "other", CANT),
    "choker": ("metal", "plastic", "other", CANT), "glasses": ("metal", "plastic", "other", CANT),
}
SURFACE = ("smooth", "plush", "fluffy", "ribbed", "coarse woven", "sparkly", CANT)
FINISH = ("matte", "faint sheen", "glossy", CANT)
EDGES = ("plain hem", "gathered ruched elastic", "fur trim", "ribbed band", "lace trim", "frayed", "piped binding", CANT)
EDGE_ASKED = ("fur trim", "gathered ruched elastic", "ribbed band", "lace trim")     # each gets its own yes/no
PATTERNS = ("gingham", "stripes", "floral print", "polka dots", "plaid", "logo or text", "other")
TIES = (NONE, "thin round string ties", "flat ribbon ties", "wide straps", "thin straps", CANT)
TIE_WHERE = ("at the hip", "at the neck", "at the back", "at the shoulder", CANT)
# which hardware is clearly visible on an item: (the answer's text, the kind it names)
HARDWARE_WHICH = (("small metal studs, rivets or beads", "studs"), ("buttons", "buttons"), ("a zip", "zip"),
                  ("a buckle or clasp", "buckle"), ("none of these", NONE))
HW_SIZE = ("small", "medium", "large", CANT)
HW_SHAPE = ("round", "square", "flat", "star", CANT)
HW_SHINE = ("polished", "matte", CANT)     # asked as shiny and reflective / dull
HW_COLOR = ("silver", "gold", "black", "other", CANT)
HW_MATERIAL = {"studs": ("metal", "plastic", CANT), "buttons": ("metal", "plastic", "pearl", "fabric", CANT),
               "zip": ("metal", "plastic", CANT), "buckle": ("metal", "plastic", CANT)}
HW_SIZED = ("studs", "buttons")      # only these have a size and a shape worth asking

# the garments and accessories the tagger asks about, one yes/no each (a name here is a word the form can carry)
CLOTHING_VOCAB = ("santa hat", "hat", "bikini top", "top", "bikini bottoms", "dress", "skirt", "shorts", "trousers",
                  "jacket", "collar", "scarf", "wrist cuffs", "gloves", "stockings", "shoes")
ACCESSORY_VOCAB = ("microphone", "earpiece", "earrings", "necklace", "choker", "bracelet", "ring", "watch", "glasses",
                   "bag", "phone")
# a specific name makes the general one of the same garment redundant
GENERIC_OF = {"santa hat": "hat", "bikini top": "top"}
ITEM_ASK = {"top": "a top (a shirt, tank or crop top)", "collar": "a collar around her neck",
            "wrist cuffs": "cuffs or bands at her wrists", "stockings": "stockings or tights",
            "bikini bottoms": "bikini bottoms (swimsuit bottoms)", "scarf": "a scarf"}
# what can lie behind the person: noun -> its article ("" for plurals and mass nouns)
ZONE_VOCAB = {"sea": "a", "sky": "a", "clouds": "", "wall": "a", "curtain": "a", "stage backdrop": "a",
              "building": "a", "trees": "", "water": "", "railing": "a", "snow": ""}
ZONE_COLORS = ("pale blue", "blue", "dark blue", "white", "gray", "green", "beige", "brown", "black", "purple", "pink",
               "red", "yellow", "orange")

CLOTHING_KINDS = ("hat", "top", "bottoms", "dress", "skirt", "shorts", "trousers", "jacket", "collar", "cuffs", "scarf",
                  "gloves", "stockings", "shoes", "clothing")
ACCESSORY_KINDS = ("microphone", "earpiece", "earring", "ring", "necklace", "choker", "bracelet", "watch", "glasses",
                   "bag", "phone", "accessory")
HARDWARE_ON = ("top", "bottoms", "dress", "skirt", "shorts", "trousers", "jacket", "clothing")
TIES_ON = ("top", "bottoms", "dress", "skirt", "clothing")
# an item name is sorted into a kind by these words, first match wins (matched on whole words, so "ring" misses "string")
_KIND_WORDS = (
    ("microphone", ("microphone", "mic", "mike")), ("earpiece", ("earpiece", "in-ear", "headset")),
    ("earring", ("earring",)), ("necklace", ("necklace", "pendant", "chain")), ("choker", ("choker",)),
    ("bracelet", ("bracelet", "bangle")), ("watch", ("watch",)), ("glasses", ("glasses", "sunglasses")),
    ("bag", ("bag", "purse")), ("phone", ("phone",)), ("ring", ("ring",)),
    ("hat", ("hat", "cap", "beanie", "beret", "bonnet")), ("collar", ("collar",)),
    ("cuffs", ("cuff", "wristband")), ("scarf", ("scarf",)), ("gloves", ("glove",)),
    ("stockings", ("stocking", "tights")), ("shoes", ("shoe", "boot", "sneaker", "heel", "sandal")),
    ("dress", ("dress", "gown", "jumpsuit", "romper", "bodysuit")),
    ("bottoms", ("bikini bottom", "bottoms", "briefs", "swim bottom", "underwear")),
    ("shorts", ("shorts",)), ("skirt", ("skirt",)), ("trousers", ("trouser", "pants", "jeans", "leggings")),
    ("jacket", ("jacket", "coat", "cardigan", "hoodie", "blazer", "sweater", "jumper")),
    ("top", ("top", "bikini", "bra", "shirt", "blouse", "tee", "t-shirt", "tank", "camisole", "bustier", "corset",
             "vest", "halter")),
)


def kind_of(name: str) -> str:
    n = name.lower().strip()
    for kind, words in _KIND_WORDS:
        for w in words:
            if re.search(rf"(?<![a-z]){re.escape(w)}(s|es)?(?![a-z])", n):
                return kind
    return "clothing"


def is_accessory(name: str) -> bool:
    return kind_of(name) in ACCESSORY_KINDS


# what a lister (a bigger model, or a person) is asked, and how its free-text names become the form's fixed names
LIST_QUESTION = ("This is a photo of an adult woman. List every piece of clothing she is wearing, every accessory she wears "
                 "(jewelry, hair pins, earpieces, nails) and anything she is holding, including anything only partly visible "
                 "or pulled aside. Answer with a JSON list of short names only, "
                 "for example [\"striped scarf\", \"leather boots\", \"silver ring\"].")
_VOCAB_OF_KIND = {"hat": "hat", "top": "top", "bottoms": "bikini bottoms", "dress": "dress", "skirt": "skirt",
                  "shorts": "shorts", "trousers": "trousers", "jacket": "jacket", "collar": "collar", "cuffs": "wrist cuffs",
                  "scarf": "scarf", "gloves": "gloves", "stockings": "stockings", "shoes": "shoes",
                  "microphone": "microphone", "earpiece": "earpiece", "earring": "earrings", "necklace": "necklace",
                  "choker": "choker", "bracelet": "bracelet", "watch": "watch", "glasses": "glasses", "bag": "bag",
                  "phone": "phone", "ring": "ring"}


def normalize_listed(texts) -> list:
    """The form's fixed names (CLOTHING_VOCAB and ACCESSORY_VOCAB) for a lister's free-text names, in the order given,
    without repeats; a name that is none of them ("tag", "belt loops") is dropped. 'denim shorts or pants (partly
    visible)' is shorts; any 'bikini' top is the bikini top; any santa hat is the santa hat."""
    out: list = []
    for t in texts:
        t = str(t).lower()
        kind = kind_of(re.sub(r"\(.*?\)", "", t))
        name = _VOCAB_OF_KIND.get(kind)
        if name == "hat" and "santa" in t:
            name = "santa hat"
        if name == "top" and "bikini" in t:
            name = "bikini top"
        if name and name not in out:
            out.append(name)
    return out


def parse_listed(answer: str) -> list:
    """The names in a lister's answer: a JSON list (alone or inside text), a JSON object with an "items" list of names or of
    objects with a "name", or one name per line."""
    import json as _json
    txt = (answer or "").strip()
    for cand in (txt, txt[txt.find("["):txt.rfind("]") + 1], txt[txt.find("{"):txt.rfind("}") + 1]):
        try:
            d = _json.loads(cand)
        except ValueError:
            continue
        if isinstance(d, dict):
            d = d.get("items", [])
        if isinstance(d, list):
            return [str(x.get("name", "")) if isinstance(x, dict) else str(x) for x in d]
    return [re.sub(r"^[\s\-\*\d\.\)]+", "", ln).strip() for ln in txt.splitlines() if ln.strip()]


# ------------------------------------------------------------------ the form

@dataclass
class Hardware:
    kind: str = "studs"             # studs, buttons, zip, buckle
    visible: bool = False           # the confirming check's answer; nothing below is used unless this is True
    p_yes: float = 0.0              # the check's probability of yes (kept to see how close a call was)
    size: str = CANT
    shape: str = CANT
    shine: str = CANT
    color: str = CANT
    material: str = CANT
    # what the tagger saw, kept so a check after the draw can compare it with what got drawn
    p_kind: float = 0.0             # probability of this kind among the which-question's options
    pieces: int = 0                 # how many separate pieces of it SAM 3 finds on this item
    pixels: int = 0                 # their size in parse pixels
    measured: str = ""              # the color of the pieces' own bright pixels: gold, silver, black or "" (see metal_color)
    probs: dict = field(default_factory=dict)    # per question ("size", "shape", "shine", "color", "material"): option -> p


@dataclass
class Tie:
    type: str = NONE                # TIES
    where: str = CANT               # TIE_WHERE
    knotted: bool = False           # True only when the knot check said yes
    p_knot: float = 0.0


@dataclass
class Item:
    name: str                       # a CLOTHING_VOCAB or ACCESSORY_VOCAB word ("bikini top"); also its key
    kind: str = "clothing"          # from name by kind_of
    color: str = ""                 # COLORS word, "" when the tagger couldn't tell
    material: str = CANT
    surface: str = CANT
    finish: str = CANT
    edges: str = CANT
    pattern: str = NONE             # a PATTERNS entry, only when the pattern check said yes
    p_pattern: float = 0.0
    hardware: list[Hardware] = field(default_factory=list)
    ties: Tie = field(default_factory=Tie)
    located: bool = True            # False when SAM 3 found no mask and the item was tagged on the whole photo
    source: str = ""                # with a lister: "listed", "parse only" or "cut from pixels"; "cut from pixels" without one too

    @property
    def key(self) -> str:
        return self.name


@dataclass
class Scene:
    lighting: str = CANT            # LIGHTING
    place: str = CANT               # PLACE
    behind: list[str] = field(default_factory=list)   # what lies behind her, largest first: "a pale blue sea"

    @property
    def setting(self) -> str:
        return ", ".join(x for x in [self.place if self.place != CANT else "", *self.behind] if x)


@dataclass
class Hair:
    color: str = "other"            # HAIR_COLOR
    length: str = CANT              # HAIR_LENGTH
    wetness: str = CANT             # WETNESS
    lies: str = CANT                # HAIR_LIES
    crown: str = CANT               # HAIR_CROWN: how it lies at the top, near the hairline


@dataclass
class Skin:
    person: str = "young woman"     # PERSON
    tone: str = CANT                # SKIN_TONE
    smoothness: str = CANT          # SKIN_SMOOTH
    bare: dict = field(default_factory=dict)     # ASKED_PARTS -> "yes" / "no" / "can't tell"


@dataclass
class PhotoForm:
    photo: str
    scene: Scene = field(default_factory=Scene)
    hair: Hair = field(default_factory=Hair)
    skin: Skin = field(default_factory=Skin)
    items: list[Item] = field(default_factory=list)     # clothing and accessories, vocabulary order
    raw: list = field(default_factory=list)             # every question with its options and answer
    meta: dict = field(default_factory=dict)            # model, seconds, version, when
    version: int = VERSION

    # ---- views
    @property
    def clothing(self) -> list[Item]:
        return [i for i in self.items if i.kind not in ACCESSORY_KINDS]

    @property
    def accessories(self) -> list[Item]:
        return [i for i in self.items if i.kind in ACCESSORY_KINDS]

    def item_keys(self) -> list[str]:
        return [i.key for i in self.items]

    def item(self, key: str) -> Item:
        for i in self.items:
            if i.key == key:
                return i
        raise KeyError(f"no item {key!r} in the form of {self.photo}; items are {self.item_keys()}")

    # ---- files
    def to_dict(self) -> dict:
        d = asdict(self)
        d["scene"]["setting"] = self.scene.setting      # derived; written for the reader of the json
        return d

    def save(self, path: Path | str | None = None) -> Path:
        p = Path(path) if path else form_path(self.photo)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")
        return p

    @staticmethod
    def from_dict(d: dict) -> "PhotoForm":
        def mk(cls, v):
            names = {f.name for f in fields(cls)}
            return cls(**{k: x for k, x in v.items() if k in names})
        items = []
        for it in d.get("items", []):
            it = dict(it)
            it["hardware"] = [mk(Hardware, h) for h in it.get("hardware", [])]
            it["ties"] = mk(Tie, it.get("ties", {}))
            items.append(mk(Item, it))
        return PhotoForm(photo=d["photo"], scene=mk(Scene, d.get("scene", {})), hair=mk(Hair, d.get("hair", {})),
                         skin=mk(Skin, d.get("skin", {})), items=items, raw=d.get("raw", []), meta=d.get("meta", {}),
                         version=d.get("version", VERSION))

    @staticmethod
    def load(photo_or_path: str | Path) -> "PhotoForm":
        p = Path(photo_or_path)
        if p.suffix != ".json":
            p = form_path(str(photo_or_path))
        return PhotoForm.from_dict(json.loads(p.read_text(encoding="utf-8")))


def form_path(photo: str) -> Path:
    return FORM_DIR / photo / "form.json"


# ------------------------------------------------------------------ what a tile holds

MIN_SHARE = 0.05           # a thing under this share of the tile isn't named
SECOND_SHARE = 0.15        # a second subject (another body part, another item) is named from this share
BACKGROUND_SHARE = 0.15    # the background word is added from this share


@dataclass(frozen=True)
class Holds:
    """What one tile contains. skin, hand, hair and items are shares (0 to 1) of the pixels the tile is there to draw;
    background is the share of the whole tile that is background. holds_from_masks fills all of it."""
    skin: Mapping[str, float] = field(default_factory=dict)    # bare skin by body part (PARTS)
    hand: float = 0.0
    hair: float = 0.0
    items: Mapping[str, float] = field(default_factory=dict)   # form item key -> share
    background: float = 0.0
    behind: str = ""        # what lies behind in this tile ("a pale blue sea"); "" uses the form's first behind phrase
    hardware: Mapping[str, float] | None = None   # item key -> its hardware's share of the tile; None = unknown (named)
    hair_zone: str = ""     # "crown", "lengths" or "ends": where on the head the tile's hair sits ("" is the lengths)


HW_MIN_PX = 20     # a garment's hardware counts as in the tile from this many mask pixels


def holds_from_masks(masks: Mapping[str, "object"], x: int, y: int, size: int, scale: float | None = None,
                     draw: "object | None" = None) -> Holds:
    """Holds of the tile at frame pixels (x, y, size x size) from label masks.

    masks: name -> 2-D bool array at 1/scale of the frame, as tools/prompt_form.py masks writes them (np.load of its
    masks.npz gives the same dict; its "scale" entry is read when scale is None). Names: "part:<body part>", "hand",
    "hair", "item:<key>", "hw:<item key>" (that garment's hardware pieces), "zone:<phrase>", "background".

    The people-and-clothes shares (skin, hand, hair, items) are shares of the pixels the tile is there to draw: the
    pixels of `draw` (a bool mask at the masks' size, such as the paste mask) or, when none is given, the union of
    those classes' pixels in the tile. So a tile that exists for a sliver of hair over the sea is "hair, 1.0" and not
    "hair, 0.003". The background share stays a share of the whole tile (it says how much of the tile the background
    word is for), and `behind` is the zone with the most background pixels in it. A pixel can sit in several masks
    (hair over an item): each share counts its own mask. The window is clipped to the masks, so a tile that hangs over
    the frame's edge is judged on the part inside. hardware is {item key: share} for the garments whose pieces sit in
    the tile (None when the masks have no hardware layer, which means "unknown": the template then names it)."""
    import numpy as np
    if scale is None:
        scale = float(masks["scale"]) if "scale" in masks else 1.0
    arrays = {k: v for k, v in masks.items() if k != "scale"}
    some = next(iter(arrays.values()))
    H, W = some.shape[:2]
    x0, y0 = max(0, int(round(x / scale))), max(0, int(round(y / scale)))
    x1, y1 = min(W, int(round((x + size) / scale))), min(H, int(round((y + size) / scale)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"tile {x},{y},{size} is outside the masks ({W} x {H} at scale {scale})")
    area = float((x1 - x0) * (y1 - y0))
    win = lambda n: arrays[n][y0:y1, x0:x1].astype(bool)   # noqa: E731
    fg_names = [n for n in arrays if n.startswith(("part:", "item:")) or n in ("hand", "hair")]
    if draw is not None:
        d = np.asarray(draw)[y0:y1, x0:x1].astype(bool)
    else:
        d = np.zeros((y1 - y0, x1 - x0), bool)
        for n in fg_names:
            d |= win(n)
    dn = float(np.count_nonzero(d))

    def share(n: str) -> float:
        return round(float(np.count_nonzero(win(n) & d)) / dn, 4) if dn and n in arrays else 0.0

    skin = {n[5:]: share(n) for n in fg_names if n.startswith("part:") and share(n) > 0}
    items = {n[5:]: share(n) for n in fg_names if n.startswith("item:") and share(n) > 0}
    zones = {}
    bg = win("background") if "background" in arrays else np.zeros_like(d)
    for n in arrays:
        if n.startswith("zone:"):
            both = int(np.count_nonzero(win(n) & bg))
            if both:
                zones[n[5:]] = both
    zc = {z: int(np.count_nonzero(win(f"hairzone:{z}") & d)) for z in HAIR_ZONES if f"hairzone:{z}" in arrays}
    zone = max(zc, key=lambda z: (zc[z], z)) if any(zc.values()) else ""
    hw = {n[3:]: float(np.count_nonzero(win(n))) / area for n in arrays
          if n.startswith("hw:") and np.count_nonzero(win(n)) >= HW_MIN_PX}
    has_hw = any(n.startswith("hw:") for n in arrays)
    return Holds(skin=skin, hand=share("hand"), hair=share("hair"), items=items,
                 background=round(float(np.count_nonzero(bg)) / area, 4),
                 behind=max(zones, key=lambda z: (zones[z], z)) if zones else "",
                 hardware=hw if has_hw else None, hair_zone=zone)


# ------------------------------------------------------------------ the template

OPENER = "restore a high quality photo of"       # the stock LoRA's own restoration phrase, first in every prompt
# skin: the bar's wording (Charles, Discord 2026-12-09, on all five Christmas pictures drawn with it at CFG 3.2: "this is good.
# will be the new bar from now on. let's make it part of the workflow."). hand: the hand prompt he approved on 2026-12-04
# keeps its own words, because no hand has been drawn with the new ones.
QUALITY = {"skin": "natural skin texture with very fine pores and faint peach fuzz", "hand": "natural skin texture",
           "hair": "fine sharp individual strands", "hair_wet": "sharp detail in every wet lock",
           "item": "sharp fine detail",
           "background": "sharp natural detail"}
HANG = {"straight": "hanging", "wavy": "falling in waves", "curly": "falling in curls", "tied up": "pulled back"}
LIES_ADJ = {"wavy": "wavy", "curly": "curly", "tied up": "tied-up"}
FINISH_TEXT = {"matte": "a matte finish", "faint sheen": "a faint sheen", "glossy": "a glossy shine"}
EDGE_TEXT = {"gathered ruched elastic": "gathered ruched elastic edges", "fur trim": "fur trim along the edges",
             "ribbed band": "ribbed band edges", "lace trim": "lace trim along the edges",
             "frayed": "frayed raw edges", "piped binding": "piped binding along the edges"}
SMOOTH_WORD = {"smooth": "smooth", "finely textured": "finely textured", "visibly textured": "textured"}


def _known(v: str) -> bool:
    return v not in UNSURE


PLURAL_NAMES = ("bottoms", "shorts", "trousers", "cuffs", "earrings", "gloves", "stockings", "glasses", "shoes", "jeans",
                "pants", "clouds", "trees")


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _with_article(name: str) -> str:
    """'a black bikini top', 'black bikini bottoms' (a pair or a plural takes no article)."""
    return name if name.endswith(PLURAL_NAMES) else f"{_article(name)} {name}"


def _poss(person: str) -> str:
    p = person if _known(person) else "person"
    return f"{_article(p)} {p}'s"


def hair_is_wet(form: PhotoForm) -> bool:
    return form.hair.wetness in ("wet", "damp")


def hair_phrase(form: PhotoForm, zone: str = "lengths", lie: bool = True) -> str:
    """The hair as a noun phrase for a place on the head. Lengths and ends: 'long dark brown wavy wet hair' (length, color,
    lies, wetness). The crown: 'dark brown wet hair swept back from the hairline', with no length and no waves, because
    the roots lie as the hair is parted or swept, not as the lengths fall. "can't tell", "straight" and "dry" are left out
    (a word for dry only gives a redraw a reason to add shine)."""
    h = form.hair
    color = h.color if _known(h.color) else ""
    wet = h.wetness if h.wetness in ("wet", "damp") else ""
    if zone == "crown":
        base = " ".join(x for x in (color, wet, "hair") if x)
        return f"{base} {h.crown if _known(h.crown) and lie else 'at the crown'}"
    w = [h.length if _known(h.length) else "", color, LIES_ADJ.get(h.lies, ""), wet]
    return " ".join(x for x in (*w, "hair") if x)


def hair_clause(form: PhotoForm, zone: str, behind: str = "") -> str:
    """What a tile of hair alone says. Dry hair is 'strands' that hang or fall as it lies; wet hair is clumped into locks,
    so the wet phrase says "clumped locks" and never "strands" (the crown also keeps clear of "waves"). behind: the
    background word when it shows through, 'in front of ...'."""
    zone = zone if zone in HAIR_ZONES else "lengths"
    phrase = hair_phrase(form, zone)
    if hair_is_wet(form):
        core = f"{phrase} in clumped locks" + (" with loose tapered ends" if zone == "ends" else "")
        return f"{core} in front of {behind}" if behind else core
    if zone == "crown":
        return f"{phrase} in front of {behind}" if behind else phrase
    return f"{phrase} strands {HANG.get(form.hair.lies, 'hanging')} in front of {behind}" if behind else phrase


def hair_over_clause(form: PhotoForm, zone: str) -> str:
    """Hair lying over another subject: 'strands of long black hair falling over it', or for wet hair 'long black wet hair
    in clumped locks falling over it'."""
    zone = zone if zone in HAIR_ZONES else "lengths"
    phrase = hair_phrase(form, zone, lie=False)     # how it lies at the roots says nothing about hair over another subject
    if hair_is_wet(form):
        return f"{phrase} in clumped locks falling over it"
    return f"strands of {phrase} falling over it"


def hair_quality(form: PhotoForm) -> str:
    return QUALITY["hair_wet"] if hair_is_wet(form) else QUALITY["hair"]


def hardware_phrase(h: Hardware) -> str:
    """'small round polished metal studs' from a hardware record, or '' when its check didn't say yes. Every word is
    a form field: size, shape, shine, material (and color only when gold or black; silver is what polished metal
    already says)."""
    if not h.visible:
        return ""
    bits = [h.size if _known(h.size) else "", h.shape if _known(h.shape) else "", h.shine if _known(h.shine) else "",
            h.color if h.color in ("gold", "black") else "", h.material if _known(h.material) else "", h.kind]
    return " ".join(b for b in bits if b)


def tie_phrase(t: Tie) -> str:
    if t.type in UNSURE:
        return ""
    s = t.type
    if t.knotted:
        s += " knotted"
    if _known(t.where):
        s += f" {t.where}"
    return s


def fabric_phrase(it: Item) -> str:
    """'smooth black swimsuit fabric with a faint sheen'."""
    mat = it.material if _known(it.material) else ""
    surf = it.surface if _known(it.surface) else ""
    fin = FINISH_TEXT.get(it.finish, "")
    if not (mat or surf or fin):
        return ""
    core = " ".join(x for x in (surf, it.color.strip(), mat or "fabric") if x)
    return f"{core} with {fin}" if fin else core


def item_parts(it: Item, hardware: bool = True) -> tuple[str, list[str]]:
    """('a black bikini top', ['smooth black swimsuit fabric with a faint sheen', 'gathered ruched elastic edges',
    'small round polished metal studs', ...]): the item's name with its color, and its details in the fixed order
    fabric, edges, hardware, ties, pattern. A detail the form doesn't have isn't in the list, and hardware=False leaves the
    hardware out (a tile with none of that garment's studs or buttons in it)."""
    color = it.color.strip()
    name = it.name if (not color or color.lower() in it.name.lower()) else f"{color} {it.name}"
    det = [fabric_phrase(it), EDGE_TEXT.get(it.edges, "")]
    if hardware:
        det += [hardware_phrase(h) for h in it.hardware]
    if it.kind in TIES_ON:
        det.append(tie_phrase(it.ties))
    if _known(it.pattern):
        det.append("a printed logo or text" if it.pattern == "logo or text" else f"a {it.pattern}")
    return _with_article(name), [d for d in det if d]


def skin_parts(parts: list[str], form: PhotoForm) -> tuple[str, list[str]]:
    """("a young woman's bare forearm", ["smooth youthful skin"]); two parts read "bare forearm and midriff"."""
    sk = form.skin
    names = [("hand" if p == "hand" else f"bare {p}") for p in parts]
    what = names[0] if len(parts) == 1 else f"{names[0]} and {parts[1]}"
    youth = "youthful " if sk.person == "young woman" else ""
    smooth = SMOOTH_WORD.get(sk.smoothness, "")
    return f"{_poss(sk.person)} {what}", [f"{smooth + ' ' if smooth else ''}{youth}skin"]


def hand_leads(parts: list[str], body: Mapping[str, float]) -> bool:
    """Is the hand the largest skin in the tile? Then the tile is a hand tile and says the hand prompt."""
    return "hand" in parts and body.get("hand", 0.0) >= max(body.get(p, 0.0) for p in parts)


def part_label(parts: list[str]) -> str:
    """The words for the body part a skin tile names: its largest part, and "neck and chest" when those are its two
    largest (the bar's draws had that one label for both). A skin pixel no body part reached is just "skin"."""
    if len(parts) > 1 and {parts[0], parts[1]} == {"neck", "chest"}:
        return "neck and chest"
    return parts[0]


def skin_prompt(part: str, person: str = "young woman") -> str:
    """The whole prompt of a plain skin tile: "restore a high quality photo of a young woman's shoulder, natural skin
    texture with very fine pores and faint peach fuzz". The one place the bar's skin wording is put together, for the
    skin-only plan (pipeline.onepass.tile_spec) and for a skin tile of the whole-person plan (tile_prompt)."""
    return f"{OPENER} {_poss(person)} {part}, {QUALITY['skin']}"


def skin_tile_parts(parts: list[str], body: Mapping[str, float], form: PhotoForm, brief: bool = False) -> tuple[str, list[str]]:
    """What a skin tile says. Since 2026-12-09 it names the body part it holds: "a young woman's shoulder". Naming the
    part is what took the scales off a shoulder (with "a person's skin" on every tile the same draw came out leathery
    there), and the bar was drawn this way. When the hand is the largest skin in the tile it is the hand prompt he
    approved on 2026-12-04 after a hand came out too old: "a young woman's hand, smooth youthful skin"."""
    who = _poss(form.skin.person)
    if hand_leads(parts, body):
        if brief:
            return f"{who} hand", []
        return f"{who} hand", ["smooth youthful skin"] if form.skin.person == "young woman" else []
    return ("bare skin", []) if brief else (f"{who} {part_label(parts)}", [])


def skin_phrase(parts: list[str], form: PhotoForm) -> str:
    head, det = skin_parts(parts, form)
    return ", ".join([head, *det])


def tile_prompt(holds: Holds, form: PhotoForm) -> str:
    """The prompt for one tile (docs/prompt-form.md): opener, main thing with its details, what lies over it, the
    background word, the quality words. Same holds and same form always give the same text."""
    skin = {p: s for p, s in holds.skin.items() if s >= MIN_SHARE}
    hand = holds.hand + skin.pop("hand", 0.0)       # a hand named inside skin is the hand
    for p in skin:
        if p not in PARTS:
            raise ValueError(f"unknown body part {p!r}; allowed: {PARTS}")
    items = {k: s for k, s in holds.items.items() if s >= MIN_SHARE}
    for k in items:
        form.item(k)                                # a KeyError names the form's items
    hair = holds.hair if holds.hair >= MIN_SHARE else 0.0
    bg = holds.background
    behind = holds.behind or (form.scene.behind[0] if form.scene.behind else "")
    show_bg = bg >= BACKGROUND_SHARE and bool(behind)

    # the non-hair subjects, largest first: (share, kind, key or parts)
    subs: list[tuple[float, str, object]] = [(s, "item", k) for k, s in items.items()]
    body = dict(skin)
    if hand >= MIN_SHARE:
        body["hand"] = hand
    parts = [p for p, _ in sorted(body.items(), key=lambda kv: (-kv[1], kv[0]))][:2]
    if parts:
        subs.append((sum(body[p] for p in parts), "skin", parts))
    subs.sort(key=lambda t: (-t[0], t[1] != "item", str(t[2])))

    if not subs and not hair:
        if bg >= MIN_SHARE and behind:
            return f"{OPENER} {behind}, {QUALITY['background']}"
        raise ValueError("the tile holds nothing above the minimum share")

    def parts_of(sub, brief: bool = False) -> tuple[str, list[str]]:
        if sub[1] != "item":
            return skin_tile_parts(sub[2], body, form, brief)
        hw = holds.hardware is None or holds.hardware.get(sub[2], 0.0) > 0
        return item_parts(form.item(sub[2]), hw)

    zone = holds.hair_zone if holds.hair_zone in HAIR_ZONES else "lengths"
    hair_main = bool(hair) and (not subs or hair > subs[0][0])
    skin_main = bool(subs) and not hair_main and subs[0][1] == "skin"
    pieces: list[str] = []
    bg_done = False
    if not subs:                                    # hair alone, in front of the background when it shows
        pieces.append(hair_clause(form, zone, behind if show_bg else ""))
        bg_done = show_bg
    else:
        head, det = parts_of(subs[0], brief=hair_main)
        if hair_main:                               # hair is the larger share: it comes first, over the subject
            lead = hair_phrase(form, zone, lie=False) + (" in clumped locks" if hair_is_wet(form) else "")
            pieces += [f"{lead} falling over {head}", *det]
        else:
            pieces += [head, *det]
    for sub in subs[1:]:
        if sub[0] >= SECOND_SHARE:
            pieces.append(f"next to {parts_of(sub, brief=True)[0]}")
    if not skin_main:                               # a skin tile is the approved skin prompt: nothing but "next to"
        if hair and subs and not hair_main:
            pieces.append(hair_over_clause(form, zone))
        if show_bg and not bg_done:
            pieces.append(f"with {behind} behind it")
    main = "hair" if hair_main else subs[0][1]
    if main == "skin" and hand_leads(subs[0][2], body):
        main = "hand"
    pieces.append(hair_quality(form) if main == "hair" else QUALITY[main if main in QUALITY else "item"])
    return f"{OPENER} " + ", ".join(p for p in pieces if p)


def skin_caption(form: PhotoForm, part: str, girl: str | None = None) -> str:
    """A training caption for a skin LoRA example of this body part (docs/prompt-form.md). It starts with the same
    clause a skin tile's prompt uses, so a tile prompt is a part of its caption, then adds the skin tone and the
    lighting, and the girl's name first when given."""
    if part not in PARTS:
        raise ValueError(f"unknown body part {part!r}; allowed: {PARTS}")
    bits = [skin_phrase([part], form)]
    if _known(form.skin.tone):
        bits.append(f"{form.skin.tone} skin tone")
    if _known(form.scene.lighting):
        bits.append(f"lit by {form.scene.lighting}")
    cap = ", ".join(bits)
    return f"{girl}, {cap}" if girl else cap


# ------------------------------------------------------------------ token count

TOKEN_LIMIT = 512     # ComfyUI's FLUX.2 text encoder pads every prompt to 512 tokens (min_length) and never cuts one
_TOK = None


def token_count(text: str) -> int:
    """Approximate tokens of the FLUX.2 text encoder (Qwen3-4B's byte-level BPE: ComfyUI's vocab.json and merges.txt,
    which can differ by a few tokens from the encoder's own tokenizer on odd text). Falls back to a safe over-estimate
    (two tokens a word) when the tokenizer files or library aren't there."""
    global _TOK
    if _TOK is None:
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers
            d = ROOT / "ComfyUI" / "ComfyUI_windows_portable" / "ComfyUI" / "comfy" / "text_encoders" / "qwen25_tokenizer"
            t = Tokenizer(models.BPE.from_file(str(d / "vocab.json"), str(d / "merges.txt")))
            t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            t.decoder = decoders.ByteLevel()
            _TOK = t
        except Exception:    # noqa: BLE001 - no tokenizer files or library: use the estimate
            _TOK = False
    if _TOK:
        return len(_TOK.encode(text).ids)
    return 2 * len(re.findall(r"\w+|[^\w\s]", text))


# ------------------------------------------------------------------ the tagger's questions

# Turning the tagger's probabilities into answers. A choice takes its best option when that has CHOICE_MIN of the
# probability, or has CHOICE_LOW and at least twice the runner-up (so a list of 17 materials can still say velvet);
# otherwise the answer is "can't tell". A check says yes only at YES_MIN: a coin flip never puts a detail in the prompt.
CHOICE_MIN = 0.45
CHOICE_LOW = 0.25
YES_MIN = 0.65
EDGE_YES = 0.75         # an edge style is a detail the model likes to invent, so its check must be surer
ITEM_CANDIDATE = 0.15   # a garment or accessory the whole-photo check gives at least this much gets SAM 3 and a check on its crop
ITEM_SURE = 0.75        # a whole-photo check this sure counts on its own (a crop check misses a plain red skirt or a collar)
ZONE_YES = 0.65
ZONE_MIN_SHARE = 0.08    # a zone is named when it covers this share of the background
MAX_ZONES = 3
SAME_THING = 0.7         # two item names whose masks overlap this much (of the smaller) are one thing
SAME_ZONE = {"water": "sea"}     # a zone's synonym: dropped when the main name is already in


@dataclass(frozen=True)
class Req:
    """One question for the tagger. image is whatever the asker takes (a PIL image or any hashable stand-in)."""
    qid: str
    image: object
    kind: str                           # "choice" or "yesno"
    text: str
    options: tuple = ()


class Asker:
    """What the tagger offers: answers to a batch of Reqs, in order. choice -> {option: probability}; yesno ->
    probability of yes. tools/prompt_form.py's Qwen asker and the tests' canned one have this shape."""

    def ask(self, reqs: list[Req]) -> list:      # pragma: no cover - interface
        raise NotImplementedError


class Views:
    """The images the questions are asked on. tools/prompt_form.py builds them from the photo and its masks."""
    photo: object
    hair: object            # the hair mask's crop (the photo when there's no hair mask)

    def item(self, name: str) -> object | None:     # pragma: no cover - interface
        """The crop of one item, or None when it has no mask."""
        raise NotImplementedError

    def zone(self, noun: str) -> object | None:     # pragma: no cover - interface
        raise NotImplementedError

    def zone_share(self, noun: str) -> float:       # pragma: no cover - interface
        """The share of the background this zone covers."""
        raise NotImplementedError

    def area(self, name: str) -> float:             # pragma: no cover - interface
        """The size of the item's mask in pixels."""
        raise NotImplementedError

    def overlap(self, a: str, b: str) -> float:     # pragma: no cover - interface
        """The share of the smaller of the two items' masks that the other one covers."""
        raise NotImplementedError

    def color_split(self, name: str, color: str) -> list:     # pragma: no cover - interface
        """[(piece id, crop)] for each large part of the item's mask whose real pixels disagree with the color the form
        gave it (pipeline.prompt_form.color_agreement). Nothing changes until accept()."""
        raise NotImplementedError

    def pieces(self, known: list) -> list:          # pragma: no cover - interface
        """[(piece id, crop)] for each large piece of the parse's clothing that none of the known items' masks covers."""
        raise NotImplementedError

    def hardware_pixels(self, name: str, kind: str, names: list) -> tuple:     # pragma: no cover - interface
        """(pieces, pixels, rgb) of the item's own hardware: SAM 3's pieces of `kind` that overlap this item's mask more than
        any other item in names, and the mean color of their brightest 30 percent of pixels (None when there are none)."""
        raise NotImplementedError

    def accept(self, pid: str, name: str) -> None:  # pragma: no cover - interface
        """The piece is `name`: its pixels join that item's mask and leave the item it was cut from."""
        raise NotImplementedError


def pick(probs: Mapping[str, float]) -> str:
    """The best option, or "can't tell" when it isn't clear. Taken: an option with CHOICE_MIN of the probability; or
    one with 0.40 that is 1.6 times the runner-up; or one with CHOICE_LOW that is twice the runner-up (a long list of materials spreads its probability thin); or, with
    "can't tell" left out of the count, one that holds 0.6 of what the real options share and at least CHOICE_LOW
    itself (the model parks a lot of probability on "can't tell" when a detail is small)."""
    order = sorted(probs, key=lambda k: (-probs[k], k))
    best = order[0]
    second = probs[order[1]] if len(order) > 1 else 0.0
    if best != CANT and (probs[best] >= CHOICE_MIN or (probs[best] >= CHOICE_LOW and probs[best] >= 2 * second)
                         or (probs[best] >= 0.40 and probs[best] >= 1.6 * second)):
        return best
    real = {k: v for k, v in probs.items() if k != CANT}
    if CANT in probs and real:
        top = max(real, key=lambda k: (real[k], k))
        if real[top] >= CHOICE_LOW and real[top] / sum(real.values()) >= 0.6:
            return top
    return CANT


def hardware_kind(probs: Mapping[str, float]) -> str:
    """The kind of hardware the which-question points at: when the options other than "none of these" and "can't tell"
    hold half the probability together, the larger of them (studs and buttons look alike on a small fastener, so
    neither reaches 0.45 alone); the confirming check on that kind decides whether it goes in the form."""
    kinds = {k: probs.get(t, 0.0) for t, k in HARDWARE_WHICH if k != NONE}
    if sum(kinds.values()) < 0.5:
        return NONE
    return max(kinds, key=lambda k: (kinds[k], k))


def pick_wetness(probs: Mapping[str, float]) -> str:
    """Wet or damp hair look alike from a distance, so they are counted together against dry: wet-ish at 0.6 or more
    takes the larger of the two; dry needs CHOICE_MIN; otherwise "can't tell"."""
    wet, damp, dry = probs.get("wet", 0.0), probs.get("damp", 0.0), probs.get("dry", 0.0)
    if wet + damp >= 0.6:
        return "wet" if wet >= damp else "damp"
    return "dry" if dry >= CHOICE_MIN else CANT


# what a material's surface looks like, whatever the crop's other fabrics (a Santa hat's fur trim made its velvet "fluffy")
MATERIAL_SURFACE = {"velvet": "plush", "satin": "smooth", "silk": "smooth", "swimsuit fabric": "smooth",
                    "faux fur": "fluffy", "leather": "smooth", "knit": "ribbed", "lace": "smooth", "denim": "coarse woven"}
MATERIAL_FINISH = {"denim": "matte"}      # denim has no sheen, whatever its studs and wash read as

SWIM_WORDS = ("bikini", "swimsuit", "swimwear", "bathing suit")


def swimwear_fix(it: "Item") -> None:
    """Swimwear is smooth swimsuit fabric whatever the tagger reads from its studs and shine (tools/body_material.py's
    rule, Charles 2026-12-03/04: "swimsuit material with the faint sheen"); only its name decides, and only
    "other" or "can't tell" or a wrong fabric is replaced, never the finish."""
    if any(w in it.name for w in SWIM_WORDS):
        it.material, it.surface = "swimsuit fabric", "smooth"


# ---- the form's color against the real pixels (no model)

# which pixel color names agree with a color the form gave (a velvet's shaded folds go dark and a lit fold goes pale, a
# swimsuit's sheen goes gray, so the agreeing sets are wider than the name)
COLOR_ACCEPT = {
    "black": {"black", "navy", "gray"}, "white": {"white", "gray", "beige", "pink"}, "gray": {"gray", "black", "white"},
    "red": {"red", "pink", "brown", "black"}, "pink": {"pink", "red", "white", "beige"},
    "blue": {"blue", "navy", "purple", "black"}, "navy": {"navy", "blue", "black"}, "green": {"green", "black"},
    "yellow": {"yellow", "beige", "orange"}, "purple": {"purple", "navy", "blue", "black", "pink"},
    "brown": {"brown", "orange", "black", "beige", "red"}, "beige": {"beige", "white", "yellow", "orange", "pink", "brown"},
    "gold": {"yellow", "orange", "beige", "brown"}, "silver": {"gray", "white"},
    "orange": {"orange", "brown", "yellow", "red"},
}
DARK_COLORS = ("black", "navy")
DARK_MAX = 0.45          # the brightest (max of r, g, b, 0 to 1) a pixel of a black or navy item may have
PIXEL_NAMES = ("black", "white", "gray", "red", "pink", "orange", "brown", "beige", "yellow", "green", "blue", "navy",
               "purple")


def pixel_color_names(rgb8) -> list:
    """The color name (PIXEL_NAMES) of each pixel of an (N, 3) uint8 array, by hue, saturation and value."""
    import numpy as np
    x = np.asarray(rgb8, np.float32).reshape(-1, 3) / 255.0
    mx, mn = x.max(1), x.min(1)
    v, d = mx, mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0.0)
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    h = np.zeros_like(v)
    nz = d > 1e-6
    h[nz & (mx == r)] = (60 * ((g - b) / np.maximum(d, 1e-6)) % 360)[nz & (mx == r)]
    h[nz & (mx == g)] = (60 * ((b - r) / np.maximum(d, 1e-6) + 2))[nz & (mx == g)]
    h[nz & (mx == b)] = (60 * ((r - g) / np.maximum(d, 1e-6) + 4))[nz & (mx == b)]
    h = h % 360
    out = np.full(len(v), "gray", dtype=object)
    achro = (s < 0.20) | (v < 0.15)
    out[achro & (v < 0.28)] = "black"
    out[achro & (v >= 0.28) & (v <= 0.78)] = "gray"
    out[achro & (v > 0.78)] = "white"
    c = ~achro
    red = c & ((h < 12) | (h >= 340))
    out[red] = "red"
    out[red & (s < 0.55) & (v > 0.75)] = "pink"
    out[c & (h >= 300) & (h < 340)] = "pink"
    ora = c & (h >= 12) & (h < 38)
    out[ora] = "orange"
    out[ora & (v < 0.55)] = "brown"
    out[(ora | (c & (h >= 38) & (h < 70))) & (s < 0.40) & (v > 0.60)] = "beige"
    out[c & (h >= 38) & (h < 70) & ~((s < 0.40) & (v > 0.60))] = "yellow"
    out[c & (h >= 70) & (h < 165)] = "green"
    blue = c & (h >= 165) & (h < 255)
    out[blue] = "blue"
    out[blue & (v < 0.40)] = "navy"
    out[c & (h >= 255) & (h < 300)] = "purple"
    return list(out)


def color_agreement(rgb8, color: str):
    """A bool array for an (N, 3) uint8 array of pixels: True where the pixel's color agrees with the form's color word
    (everything agrees when the form has no color or one this table doesn't know)."""
    import numpy as np
    px = np.asarray(rgb8).reshape(-1, 3)
    ok = COLOR_ACCEPT.get(color)
    if not ok:
        return np.ones(len(px), bool)
    if color in DARK_COLORS:                    # a black item's pixels are dark, whatever tint the photo's color cast gives them
        return px.max(1) / 255.0 <= DARK_MAX
    return np.array([c in ok for c in pixel_color_names(px)], bool)


HW_MIN_PIECES = {"studs": 3}      # a row of studs is three or more; one rivet or two is not "studs" (any other kind: one piece)


def metal_color(rgb) -> str:
    """"gold", "silver" or "black" from the mean color (0..255) of a piece of hardware's brightest pixels, or "" when it
    is neither: near neutral is silver or chrome, a warm yellow is gold, dark is black."""
    import colorsys
    r, g, b = (float(x) / 255.0 for x in rgb)
    h, sat, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.25:
        return "black"
    if sat < 0.22:
        return "silver"
    if 25 <= h * 360 <= 70 and sat >= 0.30:
        return "gold"
    return ""


def assign_shared(masks: dict, colors: dict, rgb8) -> dict:
    """The item masks with the pixels two of them share given to ONE of them (a per-item draw would paint the shared denim
    as swimsuit fabric). masks: item name -> bool array; colors: item name -> the form's color; rgb8: the photo's pixels at the
    masks' size. Per pixel: the item whose form color agrees with it and the other's does not; when both or neither agree, a
    dark pixel goes to the item named black or navy, and any other goes to the smaller mask (the more specific item)."""
    import numpy as np
    out = {k: v.copy() for k, v in masks.items()}
    names = sorted(out)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = out[a] & out[b]
            if not both.any():
                continue
            ys, xs = np.nonzero(both)
            px = rgb8[ys, xs]
            ga = color_agreement(px, colors.get(a, ""))
            gb = color_agreement(px, colors.get(b, ""))
            dark = px.max(1) / 255.0 <= DARK_MAX
            small_is_a = out[a].sum() <= out[b].sum()
            to_a = (ga & ~gb)
            to_b = (gb & ~ga)
            tie = ~(to_a | to_b)
            if colors.get(a) in DARK_COLORS and colors.get(b) not in DARK_COLORS:
                to_a |= tie & dark
                tie &= ~dark
            elif colors.get(b) in DARK_COLORS and colors.get(a) not in DARK_COLORS:
                to_b |= tie & dark
                tie &= ~dark
            if small_is_a:
                to_a |= tie
            else:
                to_b |= tie
            out[b][ys[to_a], xs[to_a]] = False       # a keeps these
            out[a][ys[to_b], xs[to_b]] = False       # b keeps these
    return out


SPLIT_SHARE = 0.08       # a part of an item's mask that disagrees with its color is cut off from this share of the mask
PIECE_MIN = 0.0015       # and from this share of the frame (the smallest piece of clothing worth a name)


# a few options get a short explanation in the question, so look-alikes can be told apart (the answer is still the option)
HINTS = {
    "swimsuit fabric": "smooth stretchy lycra",
    "velvet": "a plush cloth with a soft fuzzy nap and a deep rich color, glowing softly where it bends, with no visible weave or stitching",
    "satin": "smooth fabric with sharp bright shiny highlights", "knit": "visible rows of stitches",
    "faux fur": "long fluffy fibres that look like soft hair, usually white or cream", "mesh": "net with small holes", "sequins": "small glittering discs",
    "fur trim": "a band of fluffy fur along the edge",
    "gathered ruched elastic": "small even gathers or ruffles pulled in by elastic along the edge",
    "ribbed band": "a knitted band with vertical ribs", "piped binding": "a thin folded strip sewn over the edge",
    "lace trim": "a strip of lace along the edge",
    "denim": "woven jeans cloth, usually blue, with a visible weave, stitched seams and faded patches",
    "red": "a strong red, including deep, dark or dull red and red under stage light",
    "pink": "a light pale pinkish color, not red",
}


def choice_text(question: str, options: tuple) -> str:
    """The prompt for a lettered multiple choice (A, B, C ...)."""
    lines = "\n".join(f"{chr(65 + i)}) {o}" + (f" ({HINTS[o]})" if o in HINTS else "") for i, o in enumerate(options))
    return f"{question}\n{lines}\nAnswer with one letter."


YN_TAIL = " Answer yes or no."


def _noun(name: str, ask: Mapping[str, str]) -> str:
    return ask.get(name) or f"{_article(name)} {name}"


def stage_one(photo_view, hair_view) -> list[Req]:
    """The questions on the whole photo and on the hair: scene, hair, skin, bare parts, which items, which zones."""
    P = photo_view
    r = [
        Req("person", P, "choice", "What does the person in this photo look like?", PERSON),
        Req("hair_color", hair_view, "choice", "What color is her hair?", HAIR_COLOR),
        Req("hair_length", P, "choice", "How long is her hair?", HAIR_LENGTH),
        Req("hair_wet", hair_view, "choice", "Is her hair wet, damp or dry? Wet hair clumps into dark, separate strands "
            "that cling together and look shiny.", WETNESS),
        Req("hair_lies", P, "choice", "How does her hair lie?", HAIR_LIES),
        Req("hair_crown", hair_view, "choice", "How does her hair lie at the top of her head, near the hairline?", HAIR_CROWN),
        Req("lighting", P, "choice", "What is the light in this photo?", LIGHTING),
        Req("place", P, "choice", "Where was this photo taken?", PLACE),
        Req("skin_tone", P, "choice", "How light or dark is her skin?", SKIN_TONE),
        Req("skin_smooth", P, "choice", "How does the skin of her arms and shoulders look?", SKIN_SMOOTH),
    ]
    for part in ASKED_PARTS:
        r.append(Req(f"bare_{part}", P, "yesno", f"Can you see her bare {part}, meaning skin with no clothing or hair "
                     f"over it?" + YN_TAIL))
    for n in CLOTHING_VOCAB:
        r.append(Req(f"item_{n}", P, "yesno", f"Is she wearing {_noun(n, ITEM_ASK)}?" + YN_TAIL))
    for n in ACCESSORY_VOCAB:
        r.append(Req(f"acc_{n}", P, "yesno", f"Is she wearing or holding {_noun(n, {})}?" + YN_TAIL))
    for z in ZONE_VOCAB:
        r.append(Req(f"zone_{z}", P, "yesno", f"Can you see {_noun(z, {})} behind or beside her?" + YN_TAIL))
    return r


def stage_two_item(name: str, image, kind: str) -> list[Req]:
    """The independent questions on one item's crop."""
    it = f"the {name}"
    r = [
        Req(f"{name}|color", image, "choice", f"What color is {it}?", COLORS),
        Req(f"{name}|material", image, "choice", f"What is {it} made of, judging by its surface?",
            ACCESSORY_MATERIALS_BY_KIND.get(kind, ACCESSORY_MATERIALS) if kind in ACCESSORY_KINDS else MATERIALS),
        Req(f"{name}|surface", image, "choice", f"What does the surface of {it} look like?", SURFACE),
        Req(f"{name}|finish", image, "choice", f"How shiny is {it}?", FINISH),
    ]
    if kind in ACCESSORY_KINDS:
        return r[:2]
    r += [
        *[Req(f"{name}|edge_{e}", image, "yesno", f"Does {it} have {EDGE_TEXT[e]}? Answer no if you are not sure." + YN_TAIL)
          for e in EDGE_ASKED],
        Req(f"{name}|pattern", image, "yesno", f"Does {it} have a printed or woven pattern, such as checks, stripes, "
            f"flowers, dots, a logo or text?" + YN_TAIL),
    ]
    if kind in HARDWARE_ON:
        r.append(Req(f"{name}|hw_which", image, "choice", f"Which of these can you clearly see on {it}?",
                     tuple(t for t, _ in HARDWARE_WHICH)))
    if kind in TIES_ON:
        r.append(Req(f"{name}|ties", image, "choice", f"What strings, ties or straps does {it} have?", TIES))
    return r


def stage_three_item(name: str, image, kind: str, first: Mapping[str, object]) -> list[Req]:
    """The questions that depend on stage two's answers: what the pattern is, the hardware's details and its
    confirming check, where the ties are and whether they're knotted."""
    it = f"the {name}"
    r: list[Req] = []
    if first.get("pattern_yes"):
        r.append(Req(f"{name}|pattern_what", image, "choice", f"What is the pattern on {it}?", PATTERNS))
    hw = first.get("hw_kind")
    if hw and hw != NONE:
        what = next(t for t, k in HARDWARE_WHICH if k == hw)
        r += [
            Req(f"{name}|hw_check", image, "yesno", f"Are there clearly visible {what} on {it}? Answer no if you are "
                f"not sure." + YN_TAIL),
            *([Req(f"{name}|hw_size", image, "choice", f"How big are the {what} on {it}?", HW_SIZE),
               Req(f"{name}|hw_shape", image, "choice", f"What shape are the {what} on {it}?", HW_SHAPE)]
              if hw in HW_SIZED else []),
            Req(f"{name}|hw_shine", image, "choice", f"Do the {what} on {it} look shiny and reflective, or dull?", HW_SHINE),
            Req(f"{name}|hw_color", image, "choice", f"What color are the {what} on {it}?", HW_COLOR),
            Req(f"{name}|hw_material", image, "choice", f"What are the {what} on {it} made of?", HW_MATERIAL[hw]),
        ]
    if first.get("ties") not in (None, NONE, CANT):
        r += [
            Req(f"{name}|ties_where", image, "choice", f"Where are the ties or straps of {it}?", TIE_WHERE),
            Req(f"{name}|ties_knot", image, "yesno", f"Is there a knot or a bow in the strings of {it}?"
                + YN_TAIL),
        ]
    return r


def _run(asker: Asker, reqs: list[Req], form: PhotoForm, store: dict) -> None:
    """Ask a batch, record every question in form.raw, keep each answer in store[qid] as ("choice", answer, probs) or
    ("yesno", bool, p)."""
    if not reqs:
        return
    for q, res in zip(reqs, asker.ask(reqs)):
        if q.kind == "choice":
            ans = pick(res)
            store[q.qid] = (ans, dict(res))
            form.raw.append({"id": q.qid, "kind": "choice", "question": q.text, "options": list(q.options),
                             "probs": {k: round(v, 3) for k, v in res.items()}, "answer": ans})
        else:
            p = float(res)
            store[q.qid] = (p, p)
            form.raw.append({"id": q.qid, "kind": "yesno", "question": q.text, "p_yes": round(p, 3),
                             "answer": "yes" if p >= YES_MIN else "no"})


def _color(a: str) -> str:
    return "" if a in UNSURE else a


def tag_photo(photo: str, asker: Asker, views: Views, progress: Callable[[str], None] | None = None,
              listed: list | None = None) -> PhotoForm:
    """Fill a PhotoForm for one photo by asking the fixed questions in three rounds: the whole photo (and its hair
    crop), then each item's crop, then the questions that depend on those answers. views gives the images."""
    form = PhotoForm(photo=photo)
    say = progress or (lambda s: None)
    a: dict = {}
    _run(asker, stage_one(views.photo, views.hair), form, a)
    form.skin.person = a["person"][0]
    form.hair.color, form.hair.length = a["hair_color"][0], a["hair_length"][0]
    form.hair.wetness, form.hair.lies = pick_wetness(a["hair_wet"][1]), a["hair_lies"][0]
    form.hair.crown = a["hair_crown"][0]
    form.scene.lighting, form.scene.place = a["lighting"][0], a["place"][0]
    form.skin.tone, form.skin.smoothness = a["skin_tone"][0], a["skin_smooth"][0]
    for part in ASKED_PARTS:
        p = a[f"bare_{part}"][1]
        form.skin.bare[part] = "yes" if p >= YES_MIN else ("no" if p < 0.35 else CANT)
    say("scene, hair, skin, parts done")

    # which items are there: the whole-photo check gives them at least ITEM_CANDIDATE, SAM 3 finds each one (or the check
    # is very sure), and a check on the item's own crop says yes
    cand = [n for n in CLOTHING_VOCAB + ACCESSORY_VOCAB
            if a[f"{'item' if n in CLOTHING_VOCAB else 'acc'}_{n}"][1] >= ITEM_CANDIDATE]
    for specific, general in GENERIC_OF.items():      # the general name goes when its specific one is clearly there
        if specific in cand and general in cand and a[f"item_{specific}"][1] >= YES_MIN:
            cand.remove(general)
    crops: dict[str, object] = {}
    check: list[Req] = []
    for n in cand:
        p = a[f"{'item' if n in CLOTHING_VOCAB else 'acc'}_{n}"][1]
        crop = views.item(n)
        if crop is None:
            if p >= ITEM_SURE:
                crops[n] = None
            continue
        crops[n] = crop
        check.append(Req(f"verify_{n}", crop, "yesno", f"Does this picture show {_noun(n, ITEM_ASK) if n in ITEM_ASK else _noun(n, {})} "
                         f"that she is wearing or holding?" + YN_TAIL))
    _run(asker, check, form, a)
    own = [n for n in cand if n in crops and (crops[n] is None or a[f"verify_{n}"][1] >= YES_MIN
                                              or a[f"{'item' if n in CLOTHING_VOCAB else 'acc'}_{n}"][1] >= ITEM_SURE)]
    source: dict[str, str] = {}
    if listed is None:
        names = list(own)
    else:
        # a lister named the items: its list is the list. Each name gets its crop (None when SAM 3 found no mask: tagged
        # on the whole photo) and the crop checks fill it in. An item the photo's own checks found that the lister didn't
        # name stays in, flagged "parse only"; the two lists' differences go in form.meta for the audit.
        listed_norm = normalize_listed(listed)
        for n in listed_norm:
            if n not in crops:
                crops[n] = views.item(n)
        names = listed_norm + [n for n in own if n not in listed_norm]
        source = {n: ("listed" if n in listed_norm else "parse only") for n in names}
        form.meta["lister"] = {"names": list(listed), "normalized": listed_norm,
                               "dropped": [t for t in listed if not normalize_listed([t])],
                               "lister_only": [n for n in listed_norm if n not in own],
                               "parse_only": [n for n in own if n not in listed_norm]}
    listed_set = set(source) and {n for n, src in source.items() if src == "listed"}
    for specific, general in GENERIC_OF.items():     # a specific name replaces the general one of the same garment
        if specific in names and general in names:
            # with a lister, the name it gave stays and the parse-only one goes
            names.remove(specific if (general in listed_set and specific not in listed_set) else general)
    for n in sorted(names, key=lambda m: views.area(m)):     # two names on one thing (a dress and its top): the larger stays
        for m in names:
            if m != n and n in names and m in names and crops.get(n) is not None and crops.get(m) is not None \
                    and views.overlap(n, m) >= SAME_THING and views.area(n) <= views.area(m):
                names.remove(m if (n in listed_set and m not in listed_set) else n)
                break
    share = {z: views.zone_share(z) for z in ZONE_VOCAB if a[f"zone_{z}"][1] >= ZONE_YES}
    zones = [z for z in sorted(share, key=lambda z: (-share[z], z)) if share[z] >= ZONE_MIN_SHARE
             and not (SAME_ZONE.get(z) in share and share[SAME_ZONE[z]] >= ZONE_MIN_SHARE)][:MAX_ZONES]
    zone_crops = {z: views.zone(z) for z in zones}
    zones = [(z, 1.0) for z in zones if zone_crops[z] is not None]
    say(f"items {names}, zones {[z for z, _ in zones]}")

    zone_reqs = [Req(f"zone|{z}|color", zone_crops[z], "choice", f"What color is the {z}?", ZONE_COLORS) for z, _ in zones]
    items_by_name: dict[str, Item] = {}
    _build_items(names, crops, views, asker, form, a, items_by_name, zone_reqs)
    for z, _ in zones:
        color = _color(a[f"zone|{z}|color"][0])
        form.scene.behind.append(" ".join(x for x in (ZONE_VOCAB[z], color, z) if x))

    _check_hardware(list(items_by_name.values()), views)

    # a second look at the clothing, from the clothing itself (Charles, 2026-12-04: a garment the whole-photo checks
    # missed was painted as another one). Two sources of extra pieces: the body parse's clothing that no item's mask
    # covers, and the part of an item's mask whose real pixels disagree with the color the form gave it.
    clothing = [i for i in items_by_name.values() if i.kind not in ACCESSORY_KINDS and i.located]
    asks: list[Req] = []
    where: dict[str, str] = {}                  # piece id -> the item it was cut from ("" for clothing nothing covers)
    for it in clothing:
        for pid, crop in views.color_split(it.name, it.color):
            where[pid] = it.name
            asks += _piece_asks(pid, crop)
    for pid, crop in views.pieces(list(items_by_name)):
        where[pid] = ""
        asks += _piece_asks(pid, crop)
    _run(asker, asks, form, a)
    added: list[str] = []
    recut: list[str] = []
    for pid, orig in where.items():
        ans = name_piece({n: a[f"piece|{pid}|{n}"][1] for n in CLOTHING_VOCAB}, orig)
        if ans is None:
            continue                            # trim, lining, shadow or nothing sure: nothing is cut
        views.accept(pid, ans)
        if ans in items_by_name:                # the piece is more of an item the form already has
            recut.append(ans)
        elif ans not in added:
            added.append(ans)
        if orig and orig not in recut:
            recut.append(orig)
    recut = [n for n in recut if n not in added]
    for n in recut:                             # an item whose mask changed is asked again on its new crop
        form.items.remove(items_by_name.pop(n))
    todo = [n for n in recut + added if views.item(n) is not None]
    new_crops = {n: views.item(n) for n in todo}
    _build_items(todo, new_crops, views, asker, form, a, items_by_name, [])
    _check_hardware([items_by_name[n] for n in todo if n in items_by_name], views, [i.name for i in form.clothing])
    if todo:
        say(f"cut from the clothing's own pixels: {added}; asked again: {recut}")
    for it in form.items:                       # where each item came from, after the cuts and the second looks
        if source:
            it.source = source.get(it.name, "")
        if it.name in added:
            it.source = "cut from pixels"
    form.items.sort(key=lambda i: (CLOTHING_VOCAB + ACCESSORY_VOCAB).index(i.name) if i.name in CLOTHING_VOCAB + ACCESSORY_VOCAB else 99)
    say("form done")
    return form


UPPER_GARMENTS = ("top", "dress", "jacket")
PIECE_YES = 0.5          # a piece of clothing is named when its best name has this much of a yes ...
PIECE_MARGIN = 0.05      # ... and leads the runner-up by this much


def _piece_asks(pid: str, crop) -> list[Req]:
    """One yes/no per garment name on a piece's crop (the piece grown, with its surroundings)."""
    return [Req(f"piece|{pid}|{n}", crop, "yesno", f"Is the piece of clothing in the middle of this picture {_noun(n, ITEM_ASK)}?"
                + YN_TAIL) for n in CLOTHING_VOCAB]


def name_piece(p: Mapping[str, float], orig: str = "") -> str | None:
    """The garment name for a piece cut from item `orig` (or from clothing no item covers): the best yes/no when it has
    PIECE_YES and leads by PIECE_MARGIN. None when the best is the item's own kind (it is the item's own trim, band or
    shadow, not another garment) or nothing is sure."""
    order = sorted(p, key=lambda n: (-p[n], n))
    best, second = order[0], p[order[1]]
    if p[best] < PIECE_YES or p[best] - second < PIECE_MARGIN:
        return None
    if orig and kind_of(best) == kind_of(orig):
        return None
    if orig and kind_of(best) in UPPER_GARMENTS and kind_of(orig) in UPPER_GARMENTS:
        return None             # a dress, top or jacket cut from a top: its trim seen against the rest of the outfit
    return best


def _check_hardware(items: list, views: Views, names: list | None = None) -> None:
    """Hardware the tagger says an item has has to show in the item's own pixels: SAM 3 finds pieces of that kind on
    this item (three for studs, one for the rest), or the hardware is dropped. The color named is the tagger's only when
    the pieces' own pixels give the same one (Charles/coordinator, 2026-12-04: one swimsuit's studs were gold on the top
    and silver on the bottoms by a coin flip; near-neutral pixels are silver or chrome); otherwise it has no color."""
    names = names or [i.name for i in items]
    for it in items:
        for h in list(it.hardware):
            n, px, rgb = views.hardware_pixels(it.name, h.kind, names)
            h.pieces, h.pixels = n, px
            h.measured = metal_color(rgb) if rgb is not None else ""
            if n < HW_MIN_PIECES.get(h.kind, 1):
                h.visible = False               # nothing of that kind sits on this item: not named
                it.hardware.remove(h)
                continue
            if h.color in ("gold", "silver", "black") and h.color != h.measured:
                h.color = CANT


def _build_items(names: list[str], crops: dict, views: Views, asker: Asker, form: PhotoForm, a: dict,
                 out: dict, extra: list[Req]) -> None:
    """Asks the item questions for each name (round two, then round three, which needs round two's answers), builds the
    Items, appends them to form.items and out. extra: other requests that can ride in the first batch."""
    second: list[Req] = list(extra)
    img = lambda n: crops[n] if crops.get(n) is not None else views.photo   # noqa: E731
    for n in names:
        second += stage_two_item(n, img(n), kind_of(n))
    _run(asker, second, form, a)
    third: list[Req] = []
    for n in names:
        k = kind_of(n)
        hw = hardware_kind(a[f"{n}|hw_which"][1]) if f"{n}|hw_which" in a else None
        first = {"pattern_yes": a.get(f"{n}|pattern", (0, 0))[1] >= YES_MIN, "hw_kind": hw,
                 "ties": a.get(f"{n}|ties", (None,))[0]}
        third += stage_three_item(n, img(n), k, first)
    _run(asker, third, form, a)
    for n in names:
        k = kind_of(n)
        it = Item(name=n, kind=k, located=crops.get(n) is not None, color=_color(a[f"{n}|color"][0]),
                  material=a[f"{n}|material"][0], surface=a[f"{n}|surface"][0] if f"{n}|surface" in a else CANT,
                  finish=a[f"{n}|finish"][0] if f"{n}|finish" in a else CANT)
        if k in ACCESSORY_KINDS:
            it.surface = it.finish = CANT
            form.items.append(it)
            out[n] = it
            continue
        swimwear_fix(it)
        it.surface = MATERIAL_SURFACE.get(it.material, it.surface)
        it.finish = MATERIAL_FINISH.get(it.material, it.finish)
        styles = {e: a[f"{n}|edge_{e}"][1] for e in EDGE_ASKED}      # each edge style has its own yes/no
        best = max(styles, key=lambda e: (styles[e], e))
        it.edges = best if styles[best] >= EDGE_YES else CANT
        it.p_pattern = round(a[f"{n}|pattern"][1], 3)
        if it.p_pattern >= YES_MIN and f"{n}|pattern_what" in a:
            it.pattern = a[f"{n}|pattern_what"][0]
        if f"{n}|hw_check" in a:
            p = a[f"{n}|hw_check"][1]
            which = a[f"{n}|hw_which"][1]
            kind = hardware_kind(which)
            text = next(t for t, kk in HARDWARE_WHICH if kk == kind)
            h = Hardware(kind=kind, visible=p >= YES_MIN, p_yes=round(p, 3), p_kind=round(which.get(text, 0.0), 3))
            if h.visible:
                for q in ("size", "shape", "shine", "color", "material"):
                    if f"{n}|hw_{q}" in a:
                        setattr(h, q, a[f"{n}|hw_{q}"][0])
                        h.probs[q] = {k_: round(v, 3) for k_, v in a[f"{n}|hw_{q}"][1].items()}
                if kind == "studs" and not _known(h.material):
                    h.material = "metal"        # the choice that found them was "small metal studs, rivets or beads"
                it.hardware.append(h)
        if f"{n}|ties" in a:
            it.ties.type = a[f"{n}|ties"][0]
            if f"{n}|ties_where" in a:
                it.ties.where = a[f"{n}|ties_where"][0]
                it.ties.p_knot = round(a[f"{n}|ties_knot"][1], 3)
                it.ties.knotted = it.ties.p_knot >= YES_MIN
        form.items.append(it)
        out[n] = it

"""The finder bot's second free check: when there's no face, is there a person? (Charles, 2026-12-04)

The face gate (bot/face_gate.py) only knows faces, so a back view, a side profile or a silhouette looked like food or a meme and
was refused. Now a picture with no face but a person in it is searched at the normal cost, and only a picture with neither
costs double. Charles: "can it do a person check. if there's a person we can still search for 1x".

How: CLIP ViT-B/32 (OpenAI, MIT licence) answers "is this a person" in zero-shot. Its image side runs here on the CPU, never the
card (the experiments share it), from the same weights file the quality scorers use, ./upscaler\\models\\eval\\ViT-B-32.pt
(read only). The text side was run once, offline, by tools/make_person_prompts.py: descriptions of people ("a photo of a woman from
behind", "a silhouette of a person against the sky", ...) and of everything else ("a screenshot of a video game", "a photo of food",
...) became unit vectors saved in bot/person_prompts.npz. A picture is scored against all of them; the score is the share of the
softmax that lands on the person descriptions, for the best of a few square crops (a tall picture is looked at top, middle and
bottom, so a person who isn't in the middle still counts).

Where the weights or the prompt file aren't there (the Mac), or anything fails, the gate is off or unsure: the caller treats that
as "no person", which costs double and never blocks a search.
"""

import io
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("TT_MODELS") or r"./upscaler\models")
WEIGHTS = MODELS / "eval" / "ViT-B-32.pt"
PROMPTS = HERE / "person_prompts.npz"
PERSON_SCORE = 0.6          # share of the softmax on the person descriptions that counts as a person (people score 0.9+, screenshots and scenery 0.35 or less)
LOGIT_SCALE = 100.0         # CLIP's own
THREADS = 2                 # a burst of 0.1 to 0.5 s, and GPU-HOST's CPU is shared
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


@dataclass
class PersonResult:
    on: bool                 # False when the gate couldn't run (no weights here, or it failed): treat as "no person"
    person: bool = False
    score: float = 0.0       # the best crop's share on the person descriptions, 0 to 1
    best: str = ""           # the description that scored highest, for the log


def views_of(im: Image.Image, size: int = 224) -> list[np.ndarray]:
    """The square crops CLIP looks at, as normalized 3xHxW arrays: a tall picture at its top, middle and bottom, a wide one at
    its left, middle and right, a square one once; plus the whole picture squeezed to a square."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    side = min(w, h)
    boxes = []
    if h > w * 1.15:
        boxes = [(0, o, w, o + side) for o in (0, (h - side) // 2, h - side)]
    elif w > h * 1.15:
        boxes = [(o, 0, o + side, h) for o in (0, (w - side) // 2, w - side)]
    else:
        boxes = [((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side)]
    crops = [im.crop(b) for b in boxes] + [im]
    out = []
    for c in crops:
        a = np.asarray(c.resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
        out.append(((a - MEAN) / STD).transpose(2, 0, 1))
    return out


# -- CLIP's image tower, from the OpenAI code (MIT), so the bot needs torch and nothing else ---------------

def _build_visual(torch):
    nn = torch.nn

    class QuickGELU(nn.Module):
        def forward(self, x):
            return x * torch.sigmoid(1.702 * x)

    class Block(nn.Module):
        def __init__(self, d, heads):
            super().__init__()
            self.attn = nn.MultiheadAttention(d, heads)
            self.ln_1 = nn.LayerNorm(d)
            self.mlp = nn.Sequential(OrderedDict([("c_fc", nn.Linear(d, d * 4)), ("gelu", QuickGELU()),
                                                  ("c_proj", nn.Linear(d * 4, d))]))
            self.ln_2 = nn.LayerNorm(d)

        def forward(self, x):
            y = self.ln_1(x)
            x = x + self.attn(y, y, y, need_weights=False)[0]
            return x + self.mlp(self.ln_2(x))

    class Transformer(nn.Module):
        def __init__(self, d, layers, heads):
            super().__init__()
            self.resblocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])

        def forward(self, x):
            return self.resblocks(x)

    class Visual(nn.Module):
        def __init__(self, resolution=224, patch=32, width=768, layers=12, heads=12, out=512):
            super().__init__()
            self.conv1 = nn.Conv2d(3, width, kernel_size=patch, stride=patch, bias=False)
            scale = width ** -0.5
            self.class_embedding = nn.Parameter(scale * torch.randn(width))
            self.positional_embedding = nn.Parameter(scale * torch.randn((resolution // patch) ** 2 + 1, width))
            self.ln_pre = nn.LayerNorm(width)
            self.transformer = Transformer(width, layers, heads)
            self.ln_post = nn.LayerNorm(width)
            self.proj = nn.Parameter(scale * torch.randn(width, out))

        def forward(self, x):
            x = self.conv1(x).reshape(x.shape[0], -1, (x.shape[2] // 32) * (x.shape[3] // 32)).permute(0, 2, 1)
            cls = self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype)
            x = self.ln_pre(torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype))
            x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
            return self.ln_post(x[:, 0, :]) @ self.proj

    return Visual()


class PersonGate:
    def __init__(self, weights: Path = WEIGHTS, prompts: Path = PROMPTS, threshold: float = PERSON_SCORE, log=print,
                 encoder=None):
        """`encoder`, for tests: a function from an (n, 3, 224, 224) float array to (n, 512) image vectors."""
        self.weights, self.prompts_file, self.threshold, self.log = Path(weights), Path(prompts), threshold, log
        self._encoder = encoder
        self._text = None
        self._labels: list[str] = []
        self._is_person: np.ndarray | None = None
        self.on = encoder is not None and self.prompts_file.is_file() or (
            encoder is None and self.weights.is_file() and self.prompts_file.is_file())
        if not self.on:
            log("person gate: off (no CLIP weights or prompt file here), so a picture with no face costs double")

    def _load(self):
        if self._text is not None:
            return
        z = np.load(self.prompts_file, allow_pickle=False)
        self._text = np.asarray(z["vectors"], dtype=np.float32)
        self._labels = [str(x) for x in z["labels"]]
        self._is_person = np.asarray(z["is_person"], dtype=bool)
        if self._encoder is None:
            import torch
            torch.set_num_threads(THREADS)
            visual = _build_visual(torch)
            state = torch.jit.load(str(self.weights), map_location="cpu").state_dict()   # a half-precision archive
            visual.load_state_dict({k[len("visual."):]: v.float() for k, v in state.items() if k.startswith("visual.")})
            visual.eval()

            def encode(x: np.ndarray) -> np.ndarray:
                with torch.inference_mode():
                    return visual(torch.from_numpy(x)).numpy()

            self._encoder = encode

    def score(self, im: Image.Image) -> tuple[float, str]:
        """(the best crop's share of the softmax on the person descriptions, the description that led)."""
        self._load()
        feats = np.asarray(self._encoder(np.stack(views_of(im))), dtype=np.float32)
        feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
        logits = LOGIT_SCALE * feats @ self._text.T
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        mass = p[:, self._is_person].sum(axis=1)
        best_view = int(mass.argmax())
        return float(mass[best_view]), self._labels[int(p[best_view].argmax())]

    def check(self, data: bytes) -> PersonResult:
        if not self.on:
            return PersonResult(False)
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                score, best = self.score(im)
        except Exception as e:  # noqa: BLE001  (never blocks a search: the caller treats it as "no person")
            self.log(f"person gate failed: {type(e).__name__}: {e}")
            return PersonResult(False)
        return PersonResult(True, score >= self.threshold, round(score, 3), best)

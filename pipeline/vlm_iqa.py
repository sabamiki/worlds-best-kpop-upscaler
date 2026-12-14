r"""A vision-language model as a pairwise judge for the quality pick (configs key `vlm`, off unless `enabled: true`).

The learned no-reference metrics in the quality pick (TOPIQ-NR, MUSIQ, NIQE) reward the things that look wrong
on these photos: SeedVR2's white fringes and crunchy mic mesh, v5.1's crosshatched eye, invented lashes. The hand
terms (shrink-back, overshoot) catch those, then let soft hair beat believable strands (docs/qpick.md, the
7-qpick README). This asks a vision-language model the question a person asks at 100%: of two restorations of
the same spot, which looks like the real photo, with the input blown up beside them for reference.

How it asks (docs/sr-research.md, "Scorer"):
- Three images: the input's crop at frame size (the compositor's input_up; the test tool blows it up with
  nearest neighbour), then
  restoration A, then restoration B, each the region's 400 px crop at 100%. One frozen prompt per region type.
- The answer is read off the next-token scores of "A" and "B" (no text is generated), so a call is one
  forward pass. P(A) = softmax over those two.
- Both orders are asked. A candidate's number is P(it beats ft): the mean of the two orders. When the two orders
  pick different winners (position bias, or the model can't tell), the pair counts as a tie (0.5).
- Every answer is cached by the sha1 of the three crops, the prompt version and the model, in
  data\vlm_iqa\cache.jsonl, so a rerun costs nothing.

As a qpick term (qpick.vlm_adjust, called by the compositor after the totals): each running candidate's
P(beats ft) becomes units, (p - 0.5) / scale clipped at the table's clip, and is added to its total times the
row's factor. ft scores 0 by definition. Only candidates that could still change the pick are asked: a candidate
whose total sits more than 2 x factor x clip under the best can't reach it.

Model: Qwen3.5-9B (models\vlm\qwen3.5-9b, Apache-2.0, already on disk for tools/vlm_check.py). On the card it
loads in 4-bit (nf4, bitsandbytes): the desktop takes 5.6 to 5.9 GB and the whole card must stay under 13 GB.
On the CPU it loads in 4-bit too by default (about 6 GB of RAM instead of 19), so tests run at the precision
the term would run at.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "vlm" / "qwen3.5-9b"
CACHE = ROOT / "data" / "vlm_iqa" / "cache.jsonl"
PROMPT_VERSION = "pair-v1"     # bump when any prompt text below changes (the cache keys on it)
SCORING = "fp32ab"            # A and B scored in float32 from the head's input (bf16 logits tied); in the cache key
CARD_CAP_GB = 13.0

# Frozen 2026-12-02 before the known-failure test ran. Nothing here was tuned on its results.
BASE_PROMPT = (
    "Image 1 is the damaged input photo, enlarged to the same size: it is the reference for what is really "
    "there. Images 2 and 3 are two restorations of exactly the same spot, shown at 100%. Call image 2 'A' and "
    "image 3 'B'. Which restoration looks more like a real, sharp photo of what image 1 shows? Judge it the way a "
    "photographer would, zoomed in. Penalise: bright or dark halos and rims along edges, white fringes, crunchy or "
    "gritty fake texture, scribbled or crosshatched lines, drawn-on lines that are not in image 1, smeared or "
    "waxy smooth patches where detail should be, and changes to the shapes in image 1. Real fine detail that fits "
    "image 1 is good, and so is natural softness where image 1 is soft or out of focus. {region}Answer with one "
    "letter, A or B."
)
REGION_LINE = {
    "hair": "This spot is hair: separate natural strands beat both a smooth painted mass and stiff, glossy or "
            "streaky strands. ",
    "eyes": "This spot is an eye: natural lashes and lid edges beat both a blurry eye and spiky drawn lashes, heavy "
            "drawn eyeliner or crosshatching. ",
    "mouth": "This spot is a mouth: the teeth and lips must keep their shapes from image 1. ",
    "face": "This spot is a face: real skin and features beat both wax and invented texture. ",
    "skin": "This spot is skin: fine natural skin texture beats both wax and scratches, blotches or red marks. ",
    "clothing": "This spot is clothing or a held object: real fabric, mesh or edges beat both mush and invented "
                "patterns, black blobs or jagged edges. ",
    "background": "This spot is background or an object at the edge of the person: clean, natural edges matter most. ",
    "bokeh": "This spot is meant to be out of focus: smooth, natural blur is right here. ",
}


def prompt_for(rtype: str) -> str:
    return BASE_PROMPT.format(region=REGION_LINE.get(rtype, ""))


def blow_up(ref: np.ndarray, side: int) -> np.ndarray:
    """The input's crop as uint8 at the candidates' crop size (nearest neighbour when it isn't there already)."""
    import cv2
    a = to_u8(ref)
    if a.shape[0] != side or a.shape[1] != side:
        a = cv2.resize(a, (side, side), interpolation=cv2.INTER_NEAREST)
    return a


def to_u8(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.uint16:
        return (a.astype(np.float32) / 257.0 + 0.5).astype(np.uint8)
    return (np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def crop_key(*crops: np.ndarray) -> str:
    h = hashlib.sha1()
    for c in crops:
        c = np.ascontiguousarray(to_u8(c))
        h.update(str(c.shape).encode())
        h.update(c.tobytes())
    return h.hexdigest()


class Judge:
    """Qwen3.5-9B answering "A or B" for three images. Loaded on first use."""

    def __init__(self, device: str = "cpu", quant: str = "4bit", model_dir: Path = MODEL_DIR, cache: Path = CACHE,
                 threads: int | None = None):
        self.device, self.quant, self.model_dir, self.cache_path = device, quant, Path(model_dir), Path(cache)
        self.threads = threads
        self.model = self.proc = None
        self._ids: tuple[int, int] | None = None
        self.cache = self._read_cache()
        self.calls = 0
        self.seconds = 0.0
        self.load_seconds = 0.0

    @property
    def model_id(self) -> str:
        return f"{self.model_dir.name}:{self.quant}"

    def _read_cache(self) -> dict:
        out = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    out[r["key"]] = r["p_a"]
                except (json.JSONDecodeError, KeyError):
                    continue
        return out

    def _write_cache(self, key: str, p_a: float, note: str) -> None:
        self.cache[key] = p_a
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "p_a": p_a, "model": self.model_id, "prompt": PROMPT_VERSION,
                                "note": note, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")

    def load(self) -> None:
        if self.model is not None:
            return
        t0 = time.time()
        self.model, self.proc = load_qwen(self.device, self.quant, self.threads, self.model_dir)
        tok = self.proc.tokenizer
        ids = []
        for letter in ("A", "B"):
            enc = tok.encode(letter, add_special_tokens=False)
            if len(enc) != 1:
                raise RuntimeError(f"{letter!r} is not one token for this tokenizer: {enc}")
            ids.append(enc[0])
        self._ids = (ids[0], ids[1])
        # The model's own logits are bf16, which rounds to 1/8 near the top (A and B tied at 23.75 on the Alpha
        # smoke), so the two letters are scored again in float32 from the hidden state going into the head.
        head = self.model.get_output_embeddings()
        self._ab = head.weight[list(self._ids)].detach().float().clone()
        self._ab_bias = head.bias[list(self._ids)].detach().float().clone() if getattr(head, "bias", None) is not None else None
        self._h = None
        head.register_forward_hook(lambda m, args, out: setattr(self, "_h", args[0][0, -1].detach().float()))
        self.load_seconds = time.time() - t0

    def p_first(self, ref: np.ndarray, a: np.ndarray, b: np.ndarray, rtype: str) -> float:
        """P(A better than B) with A shown second and B third, from the next-token scores of "A" and "B"."""
        key = crop_key(ref, a, b) + f":{PROMPT_VERSION}:{SCORING}:{rtype}:{self.model_id}"
        if key in self.cache:
            return self.cache[key]
        self.load()
        import torch
        from PIL import Image
        imgs = [Image.fromarray(np.ascontiguousarray(to_u8(x))) for x in (ref, a, b)]
        msgs = [{"role": "user", "content": [{"type": "image", "image": imgs[0]}, {"type": "image", "image": imgs[1]},
                                             {"type": "image", "image": imgs[2]},
                                             {"type": "text", "text": prompt_for(rtype)}]}]
        t0 = time.time()
        inp = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                            return_tensors="pt", enable_thinking=False)
        inp = inp.to(self.model.device)
        with torch.inference_mode():
            self.model(**inp)
            ab = self._ab.to(self._h.device) @ self._h
            if self._ab_bias is not None:
                ab = ab + self._ab_bias.to(ab.device)
        la, lb = float(ab[0]), float(ab[1])
        p = float(1.0 / (1.0 + np.exp(lb - la)))
        self.calls += 1
        self.seconds += time.time() - t0
        self._write_cache(key, round(p, 5), f"{rtype}")
        return self._round(p)

    @staticmethod
    def _round(p: float) -> float:
        return round(p, 5)

    def prefer(self, ref: np.ndarray, x: np.ndarray, y: np.ndarray, rtype: str) -> dict:
        """Both orders. p: P(x better than y), the mean of the two orders; a split counts as a tie (0.5)."""
        p1 = self.p_first(ref, x, y, rtype)          # x shown as A
        p2 = self.p_first(ref, y, x, rtype)          # y shown as A
        px = (p1 + (1.0 - p2)) / 2.0
        consistent = (p1 - 0.5) * ((1.0 - p2) - 0.5) > 0
        return {"p": round(px if consistent else 0.5, 4), "p_mean": round(px, 4), "x_as_A": p1, "y_as_A": p2,
                "consistent": bool(consistent)}


def load_qwen(device: str = "cpu", quant: str = "4bit", threads: int | None = None, model_dir: Path = MODEL_DIR):
    """Qwen3.5-9B and its processor, offline, shared by the judge here and tools/vlm_check.py.

    quant: "4bit" (nf4, double quant, bf16 compute), "8bit" or "bf16". On cuda, torch is capped so the whole card
    stays under CARD_CAP_GB with whatever is already on it (the desktop's 5 to 6 GB). On cpu, threads defaults to
    the cores minus two. Needs accelerate for the 4-bit and 8-bit paths (device_map)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(str(model_dir))
    kw: dict = {"dtype": torch.bfloat16}
    if quant in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True) if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(max(0.05, min(1.0, (CARD_CAP_GB - card_used_gb()) / total)))
        kw["device_map"] = {"": 0}
    else:
        torch.set_num_threads(threads or max(1, (os.cpu_count() or 8) - 2))
        if quant in ("4bit", "8bit"):
            kw["device_map"] = {"": "cpu"}
    return AutoModelForImageTextToText.from_pretrained(str(model_dir), **kw).eval(), proc


def card_used_gb() -> float:
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return float(r.stdout.strip().splitlines()[0]) / 1024.0
    except (OSError, ValueError, IndexError):
        return 6.0


_judge: Judge | None = None


def judge_for(cfg: dict) -> Judge:
    global _judge
    if _judge is None:
        _judge = Judge(device=cfg.get("device", "cpu"), quant=cfg.get("quant", "4bit"))
    return _judge


def adjust_totals(cfg: dict, rtype: str, totals: dict, crops: dict, ref: np.ndarray | None, faithful: str,
                  record: dict, judge: Judge | None = None) -> dict:
    """The totals with the VLM term added (a new dict), and what it did in record["vlm"].

    cfg: the table's `vlm` block: regions (region types it runs on), factor, scale, clip.
    crops: candidate -> its 400 px crop at the region's crop centre (the compositor's qcrops); ref: the input's
    crop at the same place. Candidates without a crop, and ft, keep their totals."""
    regions = cfg.get("regions")
    if regions is not None and rtype not in regions:
        record["vlm"] = {"skipped": f"region type {rtype} not in the vlm regions"}
        return dict(totals)
    if ref is None or faithful not in crops:
        record["vlm"] = {"skipped": "no input crop or no faithful crop"}
        return dict(totals)
    factor, scale, clip = float(cfg.get("factor", 1.0)), float(cfg.get("scale", 0.25)), float(cfg.get("clip", 3.0))
    others = [c for c in totals if c != faithful and c in crops]
    if not others:
        record["vlm"] = {"skipped": "no candidate besides the faithful frame"}
        return dict(totals)
    best = max(totals.values())
    reach = 2.0 * factor * clip
    asked = [c for c in others if totals[c] >= best - reach]
    judge = judge or judge_for(cfg)
    side = crops[faithful].shape[0]
    r = blow_up(ref, side)
    out = dict(totals)
    rec: dict = {"model": judge.model_id, "prompt": PROMPT_VERSION, "factor": factor, "scale": scale, "pairs": {},
                 "units": {}, "not_asked": [c for c in others if c not in asked]}
    t0 = time.time()
    for c in asked:
        res = judge.prefer(r, crops[c], crops[faithful], rtype)
        u = float(np.clip((res["p"] - 0.5) / scale, -clip, clip))
        rec["pairs"][c] = res
        rec["units"][c] = round(u, 3)
        out[c] = round(out[c] + factor * u, 3)
    rec["seconds"] = round(time.time() - t0, 1)
    record["vlm"] = rec
    return out

# The evals and taste gates: turning an eye test into code

When you're iterating fast across 524 commits in 12 days, the easiest trap in computer vision is fixing one defect on Tuesday while silently breaking three other things you already nailed on Monday. A sharper hair pass quietly shifts eye color; a cleaner skin pass quietly erases a real mole; a newer model raises LPIPS on paper while bleaching an arm white at 100% zoom.

So I treated visual taste the same way I treat production software: **every time my eyes caught a defect, it became a deterministic code gate, a calibrated threshold, or a regression test so that failure mode couldn't sneak back in.** By the end of the sprint, the pipeline carried **1,059 Python tests** alongside 52 JS tests for the early Apps Script prototype, all wired into a four-layer evaluation stack modeled around a 4KAgent-style rollback loop.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/evals-gates-dark.svg">
  <img alt="Four-layer evaluation stack covering input triage gates, identity and facial geometry locks, VLM prompt and judge discipline, and pixel-level regression gates feeding a 4KAgent rollback loop" src="figures/evals-gates-light.svg">
</picture>

---

## 1. Calibrating triage so clean photos don't get mangled

Most restoration bugs start before the first neural layer even runs, because feeding a clean 4K frame through an aggressive deblocking pass wrecks fine detail while feeding a disguised 2x blow-up through a gentle pass leaves it mushy. I didn't want arbitrary magic numbers, so I calibrated `pipeline/measure.py` and `pipeline/triage.py` straight off the real photo vault.

First, measuring whether an image is already a stretched blow-up via `detail_ratio` turned out to be annoyingly sensitive to pixel-grid alignment, where a single window swung all the way from `1.27` to `1.63` depending on where the resampling grid fell. Averaging across **12 one-pixel window shifts** stabilized the separation cleanly: at 2x, true blow-ups read `1.16-1.39` while native originals read `>= 1.47`, locking my cutoff at `1.42` with a human-review margin within `+0.05`.

Second, early routing kept getting fooled by fansite watermarks and captions stamped over blurry 2x enlargements, which inflated energy-pooled `loss(2)` from `0.062` up to `0.18`. Switching to the **median across the most detailed tiles** (`ROUTE_LOSS2_CUTOFF = 0.07`, with a `0.061-0.081` bits-per-pixel and JPEG-quality tiebreak band) stopped crisp logos from masking blurry photos. On top of that, full-size integer Laplacian noise estimation reads `0` on recompressed phone JPEGs even when shadows are visibly noisy, so the pipeline runs Immerkaer MAD-of-Laplacian on a 2x-downscaled copy (`noise_route >= 1.5` routes to Class B grainy, and `>= 0.25` triggers GaterV3 on soft Class C photos).

Third, heavily denoised and sharpened fansite uploads still fooled standard sharpness checks, because their edge halos stayed crisp even while skin and hair were plastic mush. Calibrating across **729 photos (725 with a face >= 120 px)** nailed the signature: when `skin_texture < 0.06` and `hair_texture < 0.115` - roughly the 5th and 25th percentiles - clean classes get rerouted to Class C, and `halo >= 0.06` trips the `processed` flag for `gentle-2x` with zero sharpening and optional 1x deringing.

---

## 2. Quantitative model bake-offs vs. the human eye test

Every time a new super-resolution model dropped in late 2026 - including **ScaleSR**, which I benchmarked literally 24 hours after its arXiv release - it ran through the same 20-photo real compression head-to-head measuring `LPIPS`, `DISTS`, `AdaFace identity`, and pairwise **FGResQ v2** verdicts in both orders. Then it printed 100% hair, face, skin, fabric, and text sheets with metrics stamped under every tile.

![Quantitative SR head-to-head hair comparison across compressed input, original, fine-tuned DAT2, TADSR, MVSR 2.0, and SwinIR-Full with LPIPS, DISTS, and identity scores](figures/05-sr-head-to-head.jpg)

Look at those numbers under the hair tiles, and notice **why metrics alone are never enough**.

| Model | Real LPIPS (lower better) | Real DISTS (lower better) | Identity (higher better) | What actually happened at 100% zoom |
| --- | --- | --- | --- | --- |
| **Fine-tuned DAT2 (`55k`)** | **0.0775** | **0.0764** | **0.9962** | Closest to ground truth everywhere; great faithful anchor, leaves hair soft |
| RealPLKSR fine-tune (`35k`) | 0.1046 | 0.0794 | 0.9976 | Fast and solid, cleanly beaten by DAT2 fine-tune |
| VOSR 2.0 (1.4B DiT) | 0.1395 | 0.1013 | 0.9960 | Sharper hair & text than DAT2, but invents crusty, flaky skin |
| Kandinsky ImageSR 2.0 (`c0`/`c4`) | 0.1699 / 0.2045 | 0.1312 / 0.1501 | 0.9856 / 0.9823 | Worse LPIPS than DAT2, yet **crushed everything visually** on hair, lashes, sequins, and text once gated by spotfix & bokeh masks |
| Upscayl Standard (Real-ESRGAN) | 0.2153 | 0.1383 | 0.9918 | Smooths skin flat; cannot fix focus or motion blur |
| ScaleSR-Full (8B pixel DiT) | 0.2157 | 0.1761 | 0.9855 | Turns hair into twigs/bark and jewelry into metal spikes |
| TADSR (`t=100..900`) | 0.2222-0.2676 | - | 0.9739-0.8991 | Wipes glitter, turns skin plastic, draws hair nets across skin |

If I'd picked strictly by LPIPS, I would've stopped at DAT2 and missed Kandinsky 2x twice completely. Conversely, if I'd picked strictly by gallery AdaFace likeness, I would've shipped my custom face-reference LoRA because it pushed gallery similarity from `0.6618` up to `0.7288`, even though it blurred lashes and dropped TOPIQ-face from `0.8618` down to `0.7764`. That's the judgment call I had to keep making across all 12 days: tight faithfulness gates are reassuring because they prove the resemblance didn't wander, yet tightening them too hard actively starved the image of believable pores, wet tooth highlights, and fine hair. Shifting the bar to **visually lossless photorealism** meant keeping the numbers as tripwires and sanity floors while letting full 100% tile grids reviewed by human eyes decide what actually ships.

---

## 3. Identity locks, 4KAgent rollback, and catching my own VLM judge's bias

To keep generative passes honest without choking microdetail, I stacked three verification layers across `pipeline/faces.py`, `pipeline/compositor.py`, and `pipeline/judge.py`.

### Dual identity locks and facial geometry

My gallery auto-sorter pairs **AdaFace IR-101** with **ArcFace (`w600k_r50`)** using top-`k=5` similarity floors (`0.4976` AdaFace, `0.4939` ArcFace, and a `0.25` margin above the max cross-subject imposter score). Across 5 held-out splits covering 223 faces and leave-one-subject-out stranger tests, that hit **100.0% accuracy with 0 false accepts**, compared to 7 false accepts when using single-centroid AdaFace alone. During restoration, every face gets checked against both the native input crop - targeting `0.95` to `0.99` AdaFace cosine with a `0.985` floor on faithful profiles - and the subject's gallery centroid, where a drop past `0.025` auto-fails and `> 0.01` flags.

On top of identity, every open eye (`openness >= 0.085`) runs the 106-point Otsu iris mask LAB match so iris color stays within `0.4 L` of the input. Meanwhile `pipeline/mouthcheck.py` compares HSV tooth area (`S <= 0.28`, `V >= 0.62`) and blob counts at `128 px` width, automatically rolling a hallucinated tooth bar back to a feathered faithful mouth.

### The 4KAgent candidate and rollback loop

After reading `taco-group/4KAgent` at commit `04179ffe`, I ported its best engineering ideas directly into `pipeline/compositor.py`: **per-region multi-candidate competition, rollback to the faithful base whenever a region trips a quality gate, compromise fallback when every tool fails, and a one-line `subtask@tool` toolchain ledger per photo.**

Where I broke from 4KAgent, though, was its quality picker. 4KAgent scores whole images using blind no-reference IQA (`HPSv2` plus the mean of `CLIPIQA+`, `MANIQA`, `MUSIQ/100`, and `1 - NIQE/10`), which systematically rewards sharpened bokeh and synthetic skin grit. My `pipeline/qpick.py` keeps the candidate-selection loop, but scores regions in context against my own locks.

### Auditing my own blind VLM judge - and quarantining it off skin

I wanted a fast automated second opinion for bake-offs, so I built `pipeline/judge.py` on **Gemini 4 Neon**, scrubbing file names, paths, and project strings from every prompt (unit-tested so no leak can bias a call) and capping spend at `$5` at roughly `$0.03` per call. Each comparison deterministically picks 6 high-pass pairwise diff patches at `512 px`, stacks **100% on the top row and a 200% zoom on the bottom row**, shuffles candidate letters, and asks **twice in 2 cyclic orders**, recording a call ONLY when both orders agree.

Well, before trusting it, I benchmarked the judge against my own blind human verdicts, and I'm glad I did because it had a huge bias. Showing the reference input actually *hurt* accuracy, dropping it to `9/19`, which is basically a coin flip, so I dropped reference-shown judging right away. Worse, across 32 of my own labeled patches, the judge went `19 right, 12 wrong, 1 no call`, and almost all the misses sat on skin. On smooth-skin comparisons it went **`0/6` against my picks**, and on Christmas shoulders it preferred noisy `CFG 4.0` "carpet" skin **`15/20` times**. Not great.

**The VLM judge had a systematic crispness bias on skin, mistaking crunchy artificial grain for high-resolution detail.** Instead of pretending an LLM judge is magic, I quarantined `TALLY_KINDS` permanently to `hair`, `clothing`, `hardware`, and `background`, barring it from ever ranking skin or faces.

### VLM prompt-form agreement

I brought that same skepticism to the vision tagger writing FLUX prompts. Reading the literature turned up two nasty failure modes: free-text captions invent phantom details while short yes/no questions catch invented objects with **94% precision** ([arXiv 2509.23236](https://arxiv.org/abs/2509.23236)), and asking models for raw bounding boxes is wildly fragile compared to [Set-of-Mark](https://arxiv.org/abs/2310.11441) and SAM 3 region masks.

So `pipeline/prompt_form.py` scores forced-choice lettered options directly from **float32 language-head logprobs** to avoid bf16 rounding bias, requires **3-run agreement** before any field reaches a prompt, and enforces a deterministic wet-hair guard so water has to be detected on the subject before `"wet"` or `"damp"` can ever be emitted. Across **40 ground-truth photos (312 fields)**, the four vision models split pretty cleanly:

| Vision Tagger | Right | Disagreement | Agreed & right | Wrong words reaching prompts | Speed / cost |
| --- | --- | --- | --- | --- | --- |
| **Gemini 4 Neon (3 runs)** | **96%** | 5% | **286 / 312** | **0** (1 damp filtered by wet rule) | 29 s/run (~$0.15) |
| Claude Sonnet (3 runs) | 92% | 12% | 265 / 312 | 2 | 12 s/run |
| Qwen4-35B local (1 run) | 89% | - | 279 / 312 | 11 (misses lens flare) | 22 s GPU (free) |
| Claude Haiku (3 runs) | 75% | 25% | 197 / 312 | 1 | 19 s/run |

Zero wrong words across 40 real photos, and the deterministic wet guard kept `30/30` real wet-hair cases while dropping `7/7` false ones. Pretty clean.

---

## 4. Pixel-by-pixel code gates: killing specks without erasing moles

The final layer is plain NumPy and OpenCV code that inspects the output pixels before anything ships. First, `pipeline/speck.py` and `spotfix --bright` measure dark and bright micro-dots per megapixel inside an eroded face-skin core, flagging dots `9.0` luma levels past the dilated input top-hat while filtering out elongated hair and skin creases by aspect ratio. On Kandinsky 2x twice, that knocked raw hallucinated face spots from **`184` down to `52`**, right back near the input's `23`, and cleared **`26,850` invented bright bumps** on the 97 MP beach frame while leaving real moles untouched through every pass. That's a pretty huge relief when you're running diffusion at 97 megapixels.

![Spot fix cutting 184 hallucinated Kandinsky face spots down to 52 while keeping a real mole intact across every stage](figures/06-spotfix-and-mole.jpg)

On top of speck gating, `tools/bar_check.py` enforces **zero-diff bar regression**: when refactoring my joint skin pass, `bar_gate` verified **0 pixel difference across all 1,109,605 redrawn skin pixels** against the approved 16-bit bar, and `0.27/255` mean (`60 dB` PSNR) across the fifth frame. Finally, `pipeline/whole_frame.py`, `pipeline/grade.py`, and `pipeline/ocr.py` block "beauty-filter" mismatches whenever face-vs-surround crispness passes `1.35x` or face/body grain differs by `> 2.5x`, verify PP-OCRv5 edge correlation on watermarks and jerseys, and cap OLED grade v2 toe lift so dark velvet grain stays at `1.03x` instead of `5.7x` with a glowing jaw rim.

Next up: how all of this actually runs live for 10+ people on one home PC in **[the service and single-GPU systems doc](the-service.md)**.

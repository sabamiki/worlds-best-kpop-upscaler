# worlds-best-kpop-upscaler

An identity-preserving photo triage, restoration, and upscaling pipeline, plus the live Discord service that lets 10+ people hammer it on a single personal RTX 4080 Super while the same card trains models, runs local LLMs, and plays games. **Twelve days from a stubborn OLED visual bar to a 10K+ (150-200 MP) multi-user restoration service.** That sounds a little unhinged, I know, but once you see the 100% crops it'll make sense.

![Original 2203x2748 input vs final 8812x10992 (97 MP) Kandinsky + whole-person FLUX 0.5 portrait and eye zoom](docs/figures/01-hero-beach-face.jpg)

Look closely at the bottom zoom. Stock upscalers turn crushed social and video shots into plastic AI strangers, wipe out real pores, and smear wispy hair across skin into blurry mud. That output on the right holds real eyelashes, individual brow hairs, forehead wisps, and natural skin texture at 97 megapixels while still looking unmistakably like the same person, and at normal viewing size you'd probably think it's just a razor-sharp original camera file. It isn't magic, though - it's just what happens when you stop letting one model do everything.

This repo is a curated, scrubbed showcase copy of the live setup I run every day, with private server configs, roast banks, personal paths, and one-off scratch scripts left out. Nobody's going to download 40 GB of diffusion checkpoints and custom weights just to upscale K-pop photos on their laptop, so the real value here is the visual proof, the literature-to-product walkthrough, and the readable, tested production modules underneath (`pipeline/`, `bot/`, and the CPU-safe test suite).

## Does she still look like her?

![Three panels at the same crop and scale: an 800x1200 stage still enlarged with a plain cubic resize, the one-pass "Test A: Direct Unified" result at 3200x4800, and an unrelated photo of the same member from a different shoot](docs/figures/12-face-order-hero.jpg)

On the left is an 800x1200 stage still enlarged to 3200x4800 with a plain cubic resize, and in the middle is the same crop after the pipeline's one-pass order, which draws the face together with the body. The photo on the right is the same member from a different shoot that the run didn't see, so you can check her eye shape and smile against it yourself.

The old order drew the face in its own pass, masked it out of the body pass, and pasted it back, which left a seam to hide, while on this photo the one-pass version came out with a sharper face (Laplacian sharpness 2174 against 1660) and kept every identity lock green. But it's one photo, so I'm calling it a first result for now. The test and the full table are in [the 12-day story](docs/the-story.md#day-15-does-the-face-need-its-own-pass).

## Why I built it

I run a Discord fan server for a 5-member K-pop girl group, and every so often we mint our own digital photocards (community photo collectibles) for the server. Sometimes the photos people submit are in rough shape - heavily recompressed, cropped from social feeds, or pulled straight off soft stage captures. When someone suggested running them through Upscayl or Topaz, I immediately pushed back, because I'd used both before and hated how they looked. Commercial tools like Topaz Wonder 3 or free baselines like Real-ESRGAN and Upscayl look fine on a phone thumbnail, sure, but the second you zoom in past 50%, they give themselves away. They turn real people into glossy AI doubles, invent uniform rows of fake teeth, sharpen out-of-focus bokeh into crunchy static, and warp fansite watermarks into gibberish. Not good enough.

So I offered to beat Upscayl and Topaz for free, which was the initial bar. Then I realized I could push way past that and build a fully automated pipeline, because unlike a generic consumer upscaler that only ever sees one blurry input, these are public figures with tens of thousands of sharp reference photos to build a dataset from. **A generic product only gets one damaged image, whereas this system starts with absurdly more information: real original-source retrieval, real-world mined compression pairs, tens of thousands of identity references, and per-region routing.** The goal escalated pretty fast from "beat Topaz" to taking a terrible upload and returning the highest-definition version of that photograph to ever exist - often pushing clean microdetail far past the native resolution of the camera that shot it.

At the same time, I'm a photographer, so I started from one stubborn visual bar: **at normal viewing size, a restored photo has to look like the original photograph, and zoomed all the way in to 100%, it has to look like a real high-resolution camera took it - real eyelashes, real pores, real fabric grain, and no identity drift.** Once the outputs started coming back, people on the server wanted to run their own photos through it, and I definitely didn't want to sit around upscaling requests by hand all day. So I exposed speed and quality tiers directly through a Discord bot running on my personal 16 GB RTX 4080 Super. That being said, I still use that PC every day for games and coding, so letting a background job freeze Windows wasn't an option either. **All of the engineering complexity in this repo grew directly out of defending two bars at the same time: uncompromising photorealism at 100% zoom, and zero UX regression on my own PC while 10+ people are queuing jobs on it.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pipeline-dark.svg">
  <img alt="End-to-end restoration pipeline from source upgrade and 4-class triage through native cleanup, protected 4x base, whole-person FLUX.2 4B, and multi-gate QA to 10K+ display output" src="docs/figures/pipeline-light.svg">
</picture>

## The walkalong

Twelve days, 524 commits on the main pipeline branch, and 70 more on the Discord service branch left a pretty wild paper trail. I split the story into three deep dives so you can jump straight to whichever side you're curious about.

- **[The 12-day story](docs/the-story.md)** walks through the research-to-product journey in order, with 100% visual comparison panels at every turning point. It covers the frontier CV literature reviews, upgrading squashed `q60` social copies before touching a pixel, 4-class triage, fixing raw FLUX's iris color shift, fighting patchy chicken-skin on the Christmas set, running head-to-head bake-offs across DAT2, SeedVR2, TADSR, VOSR 2.0, ScaleSR, FLUX.2, FLUX.3, and Kandinsky 2.0, and finally nailing whole-person FLUX at `0.5` scale.
- **[The evals and taste gates](docs/the-evals.md)** covers how I turned "fails my eye test" into enforceable software. That includes calibrating triage across 725 faces, dual AdaFace and ArcFace identity locks (`0.95` to `0.99`), porting 4KAgent's candidate and rollback loop, replacing free-text captions with float32 logprob VLM forms and 3-run agreement, catching my own blind VLM judge's skin-crispness bias and quarantining it off skin, plus pixel-by-pixel gates that verify zero drift across 1,109,605 redrawn skin pixels.
- **[The live service and single-GPU systems](docs/the-service.md)** digs into running a 10+ user Discord finder and upscaler on one personal 16 GB RTX 4080 Super without lagging my desktop or interrupting games. It walks through Basic 4K vs Ultra 10K+ tiering, zero-cost CPU pre-gates with SCRFD and CLIP, SIFT and tone-mapped same-frame verification, atomic file queues, process-per-job isolation, cooperative `gpu.lock` and checkpointed `gpu.promise` yielding, a 13 GB VRAM watchdog, game-aware CPU suspend, plus a bonus breakdown of the zero-LLM "Ultron" persona engine (2,894 offline-generated lines with shuffle bags, catchphrase cooldowns, and typing jitter) and multi-layer request caching.

## Key numbers

I'm not big on eyeballing magic constants, so nearly every threshold in this pipeline came out of running controlled bake-offs, reading primary papers, and measuring real photos. Some of these numbers probably look obsessive, but they're the reason the pipeline doesn't fall apart on weird inputs.

| What was measured | Result | Why it mattered |
| --- | --- | --- |
| Output resolution ceiling | **10K+ (150-200 MP)** | 4x pipeline scales from compressed social shots up to `10,240x15,360` (157 MP) and `12,288x16,384` (201 MP) |
| Source upgrading before any ML | **56 X origs + 113 web origs** | Fetching uncompressed originals up to 14x bigger than `q60` vault copies beats every upscaler before pixel 1 |
| Smeared-face triage calibration | **725 faces (>= 120 px)** | Catches fansite noise-reduction smear that fools standard sharpness metrics (`skin < 0.06` & `hair < 0.115`) |
| Fine-tuned DAT2 vs baselines (20 real pairs) | **LPIPS `0.0775`, ID `0.9962`** | Beat Upscayl (`0.2153`), VOSR 2.0 (`0.1395`), ScaleSR (`0.2157`), and TADSR (`0.2222-0.2676`) on faithfulness |
| Identity preservation & iris color lock | **AdaFace `0.95-0.99`, iris `<= 0.4 L`** | Per-eye 106-pt Otsu iris LAB match fixed raw FLUX shifting dark brown irises `4-7 L` lighter |
| VLM prompt form (3-run agreement, 40 pics) | **0 wrong words reaching prompts** | Forced-choice float32 logprobs + wet-hair guard killed the "wet bird's nest" hallucination bug cold |
| Bright/dark spot fix on 8812x10992 frame | **26,850 invented bumps removed** | Erases hallucinated Kandinsky dots (`184 -> 52` spots on small faces) while leaving real moles untouched |
| Regression bar gate (`bar_check.py`) | **0 px diff across 1,109,605 skin px** | Guarantees refactors reproduce the approved 16-bit bar bit-for-bit before anything ships |
| Live Discord service hardware | **10+ users on 1 RTX 4080 Super** | Cooperative GPU yielding, 13 GB watchdog, game-aware CPU suspend, and `fp32` CPU fallback keep the PC lag-free |
| One pass vs a separate face pass (1 stage still) | **Face sharpness `2174` vs `1660`, all identity locks green** | Drawing the face in the same pass as the body removed the paste seam and beat two early-anchor orders that both failed the gallery lock |

## What's in the repo

This mirror ships the real `pipeline/` modules, the scrubbed `bot/` service with `bot/config.example.json` and clean public default lines, core configs, the ComfyUI workflows, and the CPU-safe unit test suite. On that note, the six flagship files linked directly from the walkthrough docs - `pipeline/compositor.py`, `pipeline/judge.py`, `pipeline/triage.py`, `pipeline/gpu_lock.py`, `bot/gpu_share.py`, and `bot/upscale_worker.py` - also pass [plainspoken](https://github.com/sabamiki/plainspoken) with zero code or prose findings.

| Path | What it does |
| --- | --- |
| `pipeline/triage.py`, `measure.py`, `request_route.py` | 4-class damage routing, 12-shift stretch averaging, `loss(2)` median, and 725-face smeared-skin detection |
| `pipeline/compositor.py`, `qpick.py`, `mask_v2.py`, `onepass_masks.py` | Region-aware compositing, Depth Anything V2 + defocus bokeh masking, SAM 3 and ParseNet parsing, and 4KAgent-style rollback |
| `pipeline/request_v7.py`, `refs.py`, `mouth.py`, `mouthcheck.py`, `skin.py`, `prompt_form.py` | 3D pose/mouth reference picker with occlusion checks, reference-guided FLUX.2 face and mouth passes, 106-pt Otsu iris LAB match, joint skin redraw, and float32 logprob VLM prompt forms |
| `pipeline/judge.py`, `speck.py`, `whole_frame.py`, `ocr.py`, `tools/bar_check.py` | Blind VLM judge quarantined off skin, dual top-hat speck detector, bokeh and crispness locks, PP-OCRv5 checks, and 0-diff bar gate |
| `pipeline/gpu_lock.py`, `bot/gpu_share.py`, `bot/quiet.py` | Atomic `O_CREAT|O_EXCL` GPU lock, checkpointed `gpu.promise` yielding, 03:00-03:50 quiet window, and game-aware CPU suspend |
| `bot/finder_bot.py`, `finder_core.py`, `lines.py`, `history.py`, `basic.py`, `upscale_queue.py`, `upscale_worker.py` | Discord bot, Cloud Vision + SIFT/tone-mapped same-frame verification, versioned SHA cache, deterministic persona engine (`Lines` + `History`), CPU SCRFD and CLIP gates, atomic queue, process-per-job worker, and MP ETAs |

## Run the CPU-safe tests

You don't need a GPU, diffusion weights, or live Discord tokens to verify the core logic. Just run the CPU-safe unit suite from the repo root - it's the same suite GitHub Actions runs on every push:

```bash
pytest -q
```

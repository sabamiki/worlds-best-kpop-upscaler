# The 12-day story: from frontier papers to 10K+ photorealism

Everything in this project started on November 30, 2026, with a pretty straightforward dare. I run a Discord fan server for a 5-member K-pop girl group where we mint custom digital photocards (community photo collectibles), and a lot of the photos submitted to us arrive crushed, recompressed, or blurry straight from the source. Someone suggested throwing them into Upscayl or Topaz, and having used both before, I hated their plastic, generic-face look. So I said I could beat Upscayl and Topaz for free - and then realized that because these are public figures with tens of thousands of high-res reference photos online, I could build an automated pipeline that takes a terrible upload and returns the highest-definition version of that photo to ever exist, often pushing well past the resolution of the camera that originally shot it. **Twelve days later, that dare turned into a 524-commit PyTorch restoration pipeline hitting 10K+ (150-200 MP) and a live multi-tier Discord service on one personal GPU.**

What follows is the actual engineering path, including the literature rabbit holes, the dead ends I threw away, and the 100% zoom comparisons that forced every pivot.

![Original soft 2580x3840 Christmas stage video still vs final approved 2902x4320 bar with 100% eyes, microphone grille, hair, and forearm skin zooms](figures/10-hero-christmas-before-after.jpg)

That Christmas stage still shows the 12-day jump in one glance. At full-frame viewing size, the lighting, expression, and out-of-focus castle lights stay right where they started, while at 100% zoom the blurry video capture resolves into individual eyelashes, dark-brown iris catchlights, honeycomb microphone mesh, distinct hair strands, and fine forearm pores from the `CFG 3.2` skin pass.

> "You know that joke people use to make when an image/video quality is so pristine, they say 'this is taken with OP's own eyeball'?
>
> This is what that is pretty much"
>
> - a member of the Discord server

---

## Day 0: Going straight to the literature

Before writing a line of PyTorch, I didn't want to guess which upscaler was current in late 2026 or just trust Reddit folklore, so I ran four parallel literature reviews across super-resolution, reference-guided face restoration, degradation routing, and dataset tooling. Well, that first brief turned up three facts that shaped pretty much everything I built after it.

First, **no single SR model wins every kind of damage.** On the [LocalSR](https://herrei.github.io/localsr/compare/) benchmark, DAT2 photo models beat Upscayl's built-in models on noise (23 of 29), clean photos (23 of 29), and lettering (20 of 24), while a multiblur DAT2 won blur and Nomos2 HQ won clean inputs yet fell apart on damaged ones. Even more counterintuitive, LocalSR measured that a noise-trained DAT2 alone beat every denoise-first pipeline - NAFNet before DAT2 won 0 of 29 - so cleanup had to stay gated behind strict thresholds instead of blindly pre-blurring every photo.

Second, commercial baselines still lose on identity. In [Everypixel's 264-pair blind evaluation](https://research.everypixel.com/seedvr2-vs-topaz-wonder-3-a-264-pair-blind-evaluation-of-two-image-upscalers/), open-weights SeedVR2 nearly tied Topaz Wonder 3 on full frames, with Topaz pulling ahead on face naturalness. Topaz has no idea who the person actually is, though, and [RefIPFR](https://arxiv.org/html/2505.21905) showed why that's fatal under severe blur: blind face restorers collapse on identity, dropping CodeFormer to `0.370` and DiffBIR to `0.356` against `0.57-0.61` for reference-guided methods. So my edge was obvious - **per-photo damage routing, a fine-tuned base matched to real social compression, and face restoration anchored to real reference photos of each person.**

Third, never upscale a squashed repost if the original still exists online - and mine real damage instead of faking it. Almost every upscaler fine-tune trains on synthetic degradation (take a clean photo, blur it in code, and teach the model to invert that fake blur). When I inspected the first 56 matched pairs in the server's collection, though, I found a nasty surprise: every squashed vault copy read **JPEG `q60` with identical IJG quantization tables and 4:2:0 chroma subsampling**, and 15 of them had been Lanczos-shrunk to `0.54-0.90x` before that save. Before running any neural network, I built two source-upgrade passes that fetch native originals straight from X media IDs - 56 matched on the first pass, up to 14x bigger in file size - and run Google Cloud Vision Web Detection verified with SIFT affine matching, which replaced 113 squashed copies in training run 1 and 123 of 296 across the full vault. Finding the real original beats every AI upscaler on earth, and pairing those recovered originals with the squashed uploads gave me real-world compression pairs to train on.

---

## Stage 1: Triage, routing, and region-aware compositing

Once you're dealing with real photos from phones, fansites, reposts, and 4K video stills, running one recipe across all of them wrecks something every time. So `pipeline/measure.py` and `pipeline/triage.py` measure each image up front and sort it into **four damage classes**. Class A covers small phone or social reposts at or under `1.2 MP` that need JPEG cleanup before 4x enlargement; Class B catches high-res grainy photos with `noise_route >= 1.5` measured on a 2x-downscaled copy, because full-size integer Laplacian reads `0` on recompressed JPEGs; Class C catches soft or already blown-up high-res shots where the median `loss(2)` across the most detailed tiles falls under `0.07`; and Class D keeps clean high-res originals untouched except for faithful enlargement.

Across the first 485 photos, that split cleanly into 15 Class A, 55 Class B, 163 Class C, and 252 Class D shots. A later calibration across **725 faces** also caught a sneaky fifth problem: fansite "processed" photos that had been hit with heavy noise reduction and sharpening, leaving razor-sharp haloed edges that fooled `loss(2)` while skin and hair were smeared flat. Native cleanup never sharpens, because upscaling turns tiny halos into glowing outlines, so it routes heavy double-JPEG to **FBCNN** for non-aligned double compression, moderate JPEG to **1xDeJPG**, and residual grain to **GaterV3** after patching 52 broken `fp32` Cast nodes to `fp16` in memory.

That being said, even with clean inputs, running a generative upscaler across a whole frame immediately exposed a second problem: **it sharpened out-of-focus bokeh into ugly crunchy noise and turned crisp background text into alien glyphs.** So I built `pipeline/compositor.py`, combining **Laplacian defocus**, **Depth Anything V2 Small**, **ParseNet** for 19 face classes, **Sapiens v1** and **SAM 3** body masks, and **PP-OCRv5** text locks so each region only gets the model it actually deserves, wrapped in a **4KAgent-style candidate selection and rollback loop** studied straight from `taco-group/4KAgent`.

![Three-stage depth-of-field bokeh mask, region compositor overlay, and beach depth/focus protection map](figures/02-masks-and-depth-focus.jpg)

Look at that top row from my bokeh debugger: Laplacian focus edges on the left, Depth Anything V2 Small's 3D silhouette in the middle, and the clean binary protection mask on the right. Below it, the region compositor routes bokeh, outfit and body, and face separately, while the beach depth/focus map `M` locks the red ocean background out of aggressive redrawing so water bokeh stays naturally out of focus. It's a tiny detail at thumbnail size, sure, but once you've seen sharpened bokeh ruin a portrait, you can't unsee it.

---

## Stage 2: Eyes, mouths, teeth, and why "accurate" still failed my eye test

Stock upscalers and blind face restorers are notoriously awful on mouths and eyes. On my first smoke portrait, CodeFormer smoothed away freckles and dropped AdaFace identity from `0.995` down to `0.921`. Blind restorers also invent generic rows of porcelain teeth, turn a microphone held in front of a mouth into melted enamel, and subtly shift eye shapes until a close-up looks like a cousin instead of the actual person.

Fixing that took four stacked engineering passes, and honestly each one only happened because the previous one failed my eye test. First, the pipeline detects faces with both RetinaFace ResNet50 and SCRFD-10G, always cropping from native cleaned pixels rather than upscaled ones; removing an accidental `+0.5 * scale` offset in `facexlib` cut paste-back registration error from `1.3 px` down to **`0.02 px`**. Second, running **reference-guided FLUX.2 klein 4B** (`flux-restoration`) from noise with real reference photos of the subject gave me real lashes, eyelid glitter, and glossy wet teeth reflections - the moment my own design rule crystallized: **believable beats faithful at 100% zoom, as long as changes stay "visually lossless" at normal viewing size.** Whenever a mouth shows at least `2%` teeth area, a dedicated `768 px` mouth pass redraws inside the 106-point inner-lip line using 2 teeth-matched references, and I NEVER blend two renders' teeth together because blending ghosts tooth edges immediately.

Third, stock FLUX FaceIR looked awesome at a glance, but once you zoomed into dark brown eyes you'd notice it had lightened the irises by **4 to 7 L in LAB**, turning dark eyes washed-out hazel. Writing a per-eye 106-point Otsu iris mask LAB match snapped iris color right back within **`0.4 L` and `0.3 a*/b*`** while keeping every sharp eyelash intact. Fourth, early versions from `v5` through `v6.1` stitched high- and low-detail bands per facial region with `warpAffine`, which left subtle crosshatch seams and still struggled when a microphone overlapped the lips. So I moved to `request_v7.py`, drawing one axis-aligned crop `4.4 * IOD` wide up to `1152 px` native and pasting it through one LAB low-pass-matched rotated ellipse, which killed the seams and kept the real honeycomb microphone grille intact right in front of crisp teeth.

![Christmas eyes, 106-point Otsu iris color fix, glossy teeth reflections, and microphone-over-mouth rescue](figures/03-christmas-eyes-iris-and-mouth.jpg)

Picking *which* reference photo to hand FLUX mattered just as much as running FLUX at all, because feeding a front-on winking reference into a three-quarter profile makes the model fight the pose. So `pipeline/refs.py` ranks each member's sorted reference library by 3D `(yaw, pitch, roll)` in `15°` buckets, locking `prefer_turn=True` onto the same yaw side (`>= 8°`) before matching mouth state (`open` falling back to `teeth-smile`), exact pose distance, and quality, while skipping any candidate within `0.95` AdaFace cosine of one already picked so burst shots don't eat all slots. Before a candidate wins, `inspect_face()` inspects the aligned 512 face itself with ParseNet and 106-point landmarks to reject glasses (`>= 1500 px`, zero misses across 265 checked references), closed eyes and winks (ParseNet eye area over eye width squared `< 0.10`, catching all 12 labeled winks while passing all 9 narrow open eyes, since 106-point landmarks alone draw an open lid over a wink), and hands over the mouth or cheek via `a*, b*` Mahalanobis skin blobs - though ParseNet still fools the hand check when it labels a hand on a cheek as hair, because excluding hair breaks on blonde hair.

![Auto-picked 3D pose and expression references sorted by yaw alongside target inputs and FLUX.2 Otsu iris-locked outputs](figures/11-pose-matched-references.jpg)

I also trained a custom **face-reference LoRA** on 921 aligned pairs using [IConFace](https://arxiv.org/html/2605.02814v2)'s `0.75` flow-matching plus `0.30` AdaFace identity loss, since IConFace's paper didn't ship code. The numbers looked promising on paper, because gallery AdaFace climbed from `0.6618` to `0.7288` and LPIPS dropped by 52% from `0.1416` to `0.0686`. But **TOPIQ-face fell monotonically from `0.8618` down to `0.7764`**, and on 1024 px eye tests it softened lashes and blurred large faces, so I threw the LoRA away and kept the stock weights. Numbers don't override the eye test.

That was actually the core tension running through all 12 days: **technical accuracy versus what actually feels real to a photographer's eye.** Early on, I leaned heavily on tight pixel-faithfulness and identity gates because I wanted mathematical proof that the resemblance hadn't drifted. Those numbers were great as a safety net, sure, but I quickly ran into a wall where ultra-tight faithfulness gates were actively producing *worse* images - rejecting glossy teeth reflections, realistic pores, and crisp fabric weaves just because the blurry source pixels didn't contain that detail yet. So I made a deliberate call and moved the bar to **visually lossless photorealism**: keep the resemblance and overall look close enough that you'd have to peer really hard side-by-side to spot a tiny color or print shift, and let the model invent plausible microdetail at 100% zoom whenever it makes the frame feel like a real camera shot. Metrics became guardrails to catch drift, never a ceiling on craft.

*(Another dead end from the tiny-face literature review: testing [ReActor](https://github.com/Gourieff/ComfyUI-ReActor) `inswapper_128 + GPEN-BFR-512` on an 89 px head-down stage face sharpened it, sure, but forced her lowered eyes wide open and gave her someone else's face shape. Instant reject.)*

---

## Stage 3: Hair, outfit textures, and the Christmas skin war

Once the faces looked like real camera close-ups, the rest of the frame immediately looked wrong. A razor-sharp face sitting on top of a soft, denoised neck and arms reads like a cheap beauty filter, so the rule became **whole-frame consistency: never blur the face down to match a soft body; bring skin, hair, and fabric up to the face's level.**

Drawing body skin turned out to be way harder than drawing faces, and it took three straight iterations on the Christmas set to get right. On Dec 3, a generic body prompt at `CFG 4.0` drawn at 50% scale and enlarged 4x produced awful "chicken skin" texture and **951 to 2,503 invented brown freckles per megapixel** against just `10-63` in the original 4K stills. Moving to a full-size joint redraw at `CFG 2.5` on Dec 4-7 killed those freckles and goosebump carpets, sure, but left smooth arms and shoulders looking like dead-flat plastic wax. Finally, on Dec 8-9, drawing all bare skin in one shared full-size pass at **`CFG 3.2`** using **body-part-named prompts** ending in `"natural skin texture with very fine pores and faint peach fuzz"` plus matched body-part skin crops nailed it. You get sunlit, even pores along a shoulder or forearm that stay invisible at normal viewing size and look completely real at 100% zoom.

Where did those per-tile prompts come from? Not from me hand-writing prompts per photo. After reading KAIST's **Tiled Prompts** ([arXiv 2602.03342](https://arxiv.org/abs/2602.03342)), which names global-caption tiling bugs *"prompt misguidance"*, and ICCV 2025's **Text-Embedding Attribute Leakage** ([Mun et al.](https://openaccess.thecvf.com/content/ICCV2025/papers/Mun_Addressing_Text_Embedding_Leakage_in_Diffusion-based_Image_Editing_ICCV_2025_paper.pdf)), I built `pipeline/prompt_form.py`. A vision tagger fills out one fixed schema per photo using **forced-choice float32 option logprobs** rather than free text across lighting, top-3 backgrounds, hair lay and wetness, 11 body-part bare-skin flags, garment materials and hardware, and accessories, caching every answer in `answers.jsonl` so a finished photo rebuilds in under 3 seconds. Then `tile_prompt(holds, form)` reads SAM 3's pixel shares inside each tile and emits a clean `< 65`-token prompt for ONLY what sits in that tile. On that note, that system also killed my funniest hair bug: a local tagger had misread windblown dry hair as `"wet"` and `"clumped locks"`, turning strands into a crossing wire bird's nest until I added a deterministic yes/no gate requiring visible water on the subject before `"wet"` can ever reach a prompt.

![Shoulder and forearm skin evolution across composite, 2.5, and 3.2 plus FLUX.2 vs FLUX.3 upper-arm bake-off](figures/04-skin-and-model-bakeoff.jpg)

That bottom row shows why I also ran a 3-round bake-off when **FLUX.3 Image Klein (5.6B)** dropped on Dec 9. On paper it was newer and bigger, but at 100% zoom on a real upper arm, FLUX.3 base bleached skin up to **15.0 L brighter** against `0.17` mean drift on my FLUX.2 4B bar, FLUX.3 fast painted warm yellow blotches everywhere, and even adding a rank-32 Restore LoRA matted hair into wet ropes. Dropped on Dec 10.

---

## Stage 4: Super-resolution bake-offs and Kandinsky 2x twice

While FLUX.2 handled faces and skin, I still needed the sharpest possible 4x base for hair, clothing, jewelry, and surroundings. So I fine-tuned both **RealPLKSR** (`LPIPS 0.1046`) and **DAT2** (`4xRealWebPhoto_v4_dat2`, `55k` steps, hitting **`LPIPS 0.0775`, `DISTS 0.0764`, `ID 0.9962`**) on real compression pairs, and then threw the newest frontier one-step diffusion SR papers straight into a 20-photo head-to-head against my DAT2 fine-tune.

Most of the hype models failed the eye test pretty fast. **TADSR** (CVPR 2026, [arXiv 2508.16557](https://arxiv.org/abs/2508.16557)), swept across `t=100..900`, wiped glitter, turned skin plastic, and drew fine hair nets on bare skin. **VOSR 2.0** gave sharper hair and text than DAT2, but invented crusty, flaky skin and dotted pores. **ScaleSR-Full** ([arXiv 2612.01466](https://arxiv.org/abs/2612.01466), which I literally benchmarked the day after it dropped) turned hair into twigs and jewelry into metal spikes, while my early favorite **SeedVR2** darkened bright flyaways by 4-13 levels and etched deep under-eye lines at 3B.

None of them beat my DAT2 fine-tune cleanly until **Kandinsky ImageSR 2.0 (4B)** came out on Dec 10. On the very first 100% sheet, Kandinsky did something none of the others had managed: it resolved individual glass sequins on an evening gown, natural leather grain, brass eyelets, crisp eyelashes, and clean fansite watermarks without warping lettering or turning out-of-focus background people into horror-movie faces.

![Stage portrait DOF bokeh, beaded sequins, leather grain, and camera watermark protection](figures/07-dof-sequins-and-watermarks.jpg)

Better yet, running **Kandinsky 2x twice** - 4x total, 8-bit tiled to stay under 12.7 GB VRAM - beat a single 4x pass hands-down on lashes, brow hairs, and lip detail, especially once paired with FLUX's face and teeth pass on soft stage shots.

![Kandinsky 2x twice with FLUX face and teeth pass plus 4K eyelash and brow microdetail](figures/08-kandinsky-teeth-and-eyes.jpg)

Kandinsky 2x twice had one glaring flaw, though: raw passes hallucinated dark specks and tiny bright bumps all over skin, jumping from `23` face spots in an original small photo up to **`184` spots** raw. Well, adding a two-scale `spotfix --bright` gate between passes clamped invented dark and bright spots against the original photo while leaving real moles and specular glints alone, which knocked those `184` invented spots right back down to `52` and cleared **`26,850` invented bright bumps** on the full 97 MP beach frame!

---

## Stage 5: The Ultra breakthrough at `0.5` scale

Even with bright-fixed protected Kandinsky 2x twice and my approved FLUX face pass, running my Christmas `--only skin` recipe on the `8812x10992` beach frame still failed my eye test for three stubborn reasons. First, SAM 3's hair mask only captures the solid mass of hair, so fine wisps blowing across a shoulder fell inside the orange bare-skin mask and got smeared out by bare-skin prompts. Second, my `keep_out_grow: 0.006` margin - roughly 66 px wide at 8K - left a visible strip of grainy Kandinsky skin hugging a thin gold necklace right against smooth FLUX skin. Third, on an 8812 px wide frame, eye distance sat at **`872 px`**, over double the Christmas bar's `254-430 px`, so drawing `1024 px` tiles at `draw_scale 1.0` zoomed in so tightly that FLUX lost anatomical context and smoothed skin out again.

Once those three failure modes sat side by side on diagnostic tiles, the fix was actually absurdly clean: **stop drawing bare skin in isolation, and draw the whole person - hair, skin, and clothing together - on one shared canvas over the bright-fixed Kandinsky frame at `draw_scale 0.5`.** That put eye distance right back at `436 px`, cut the run to 52 tiles in ~35 minutes, lowered `keep_out_grow` from `0.006` to `0.0025`, and added `--hair-grow 0.025`.

![SAM 3 mask failure vs whole-person FLUX 0.5 fixing flyaways over skin and the grainy necklace halo](figures/09-whole-person-breakthrough.jpg)

Look at those two diagnostic rows from the actual run. Every wispy strand blowing across the shoulder stays razor-sharp and fades cleanly into the ocean, the grainy band around the gold chain disappears completely while every link stays crisp, and zooming all the way into the face gives you individual eyelashes, brow hairs, and real skin pores at 97 megapixels.

That became the final Ultra bar.

---

## Day 15: does the face need its own pass?

The pipeline had always drawn faces separately. A reference-guided FLUX pass redrew the face before it was masked out of the body pass and stitched back in with a soft paste, and I wasn't sure a separate face pass was really worth the seam, so I ran one stage still (800x1200 enlarged to 3200x4800) through three different orders with the same settings.

- **Test A, Direct Unified:** the Kandinsky base goes straight into one whole-person FLUX pass, which draws the face along with the body.
- **Test B, early face anchor:** a FLUX face goes onto the first Kandinsky pass before the second Kandinsky pass runs, and then the whole-person pass draws everything, face included.
- **Test C, 4K anchor:** a FLUX face is pasted onto the 4K base, and then the whole-person pass draws everything, face included.

| Run | Gallery cosine | ID vs base | Lock fails | Face sharpness (Laplacian) |
| --- | ---: | ---: | --- | ---: |
| Old baseline (separate face pass, masked out of the body pass) | 0.7000 | 0.9945 | none | 1660 |
| **A: one pass** | 0.6814 | 0.9818 | none | **2174** |
| B: early face anchor | 0.6613 | 0.9706 | gallery identity -0.037 | 1950 |
| C: 4K face anchor | 0.6706 | 0.9749 | gallery identity -0.028 | 1932 |

A was the only one of the three new orders to pass every lock, and its face actually came out the sharpest of all four, with no seam to hide either, because drawing the face in the same pass as the body leaves no paste edge. B and C both draw the face twice, and both slid past the `0.025` gallery auto-fail line. Sure, the old baseline does score a little higher on identity, which you'd expect from a pass that doesn't stray far from the base, but it gives up about a quarter of the face sharpness to get there.

![Three panels at the same crop and scale: an 800x1200 stage still enlarged with a plain cubic resize, the one-pass "Test A: Direct Unified" result at 3200x4800, and an unrelated photo of the same member from a different shoot](figures/12-face-order-hero.jpg)

Caveat though, this is one photo. Kandinsky had already held on to her likeness well before FLUX saw it, and I haven't tested a tiny or badly blurred face that Kandinsky loses first, where an early anchor might still help. One pass needs a hard-case A/B before it becomes the rule for every photo.

---

## Every model and recipe I experimented with

People sometimes assume an AI pipeline like this is just one prompt wrapped around one checkpoint, so here's the full scorecard of what I actually downloaded, trained, benchmarked, kept, or threw in the bin over those 12 days.

### The 6 recipe generations

1. **v1 (Single-pass baselines):** Plain Upscayl / Real-ESRGAN, stock DAT2, and blind CodeFormer. Fast, sure, but flattened skin, mangled teeth, and dropped AdaFace identity (`0.995 -> 0.921`).
2. **v2-v4 (Region compositor + SeedVR2):** Added ParseNet face masks, Depth Anything V2 + Laplacian bokeh locking, PP-OCRv5 text protection, and SeedVR2 (3B/7B int8) detail passes with 4KAgent-style rollback. Saved bokeh and logos, but SeedVR2 darkened bright hair flyaways and left body skin soft.
3. **v5-v6.1 (Band-stitched FLUX FaceIR):** Introduced reference-guided FLUX.2 klein 4B and a dedicated `768 px` mouth/teeth window, stitching high- and low-detail bands with `warpAffine`. Huge leap on teeth reflections and lashes, but band-stitching left faint crosshatch seams and struggled on mic-over-mouth shots.
4. **v7 (Whole-face ellipse + Otsu iris fix):** Replaced band-stitching with one axis-aligned `4.4 * IOD` face crop pasted through a low-pass-matched rotated ellipse, added the 106-point Otsu iris LAB match (within `0.4 L`), and built `refs_look` skin grain matching.
5. **Christmas Bar (Joint full-size skin + VLM prompt forms):** Added SAM 3 body parsing, forced-choice float32 logprob VLM forms (`pipeline/prompt_form.py`), and a joint full-size `CFG 3.2` skin redraw (`1024 px` tiles) naming each body part with fine pores and faint peach fuzz.
6. **Final Ultra Bar (Protected Kandinsky 2x twice + whole-person FLUX `0.5`):** Swapped the 4x base to 8-bit tiled Kandinsky ImageSR 2.0 run 2x twice with depth/focus map `M` and `spotfix --bright`, kept `v7` FLUX face/teeth, and drew hair, skin, and clothing together on one shared canvas at `draw_scale 0.5` (`--hair-grow 0.025`, `keep_out_grow 0.0025`).

### Full model scorecard (35+ models tested)

| Layer | Kept in production | Tested and cut (and why) |
| --- | --- | --- |
| **1x native cleanup** | `FBCNN` (non-aligned double JPEG), `1xDeJPG_realplksr_otf` + `_60`, `GaterV3 restore` (patched fp16 ONNX) | `SCUNet real_psnr`, `1xDeNoise`, `1xDeH264`, `GaterV3 sharpen` (sharpening pre-upscale bloated halos) |
| **Faithful 4x SR** | **Fine-tuned `4xRealWebPhoto_v4_dat2` (`55k`, LPIPS `0.0775`)** | `RealESRGAN_x4plus` / Upscayl (`0.2153`), `4x-UltraSharpV2`, `4xNomos2_hq_dat2`, `4xNomos2_hq_drct-l`, `4xBHI_dat2_*`, `4xNomosWebPhoto_RealPLKSR` fine-tune (`0.1046`, beaten by DAT2) |
| **Generative / 1-step SR** | **Kandinsky ImageSR 2.0 (4B, 2x twice + `spotfix --bright`)** | `SeedVR2` 3B & 7B int8 (darkened flyaways, deep under-eye lines), `TADSR` (plastic skin, hair nets), `VOSR 2.0` (crusty skin), `ScaleSR-Full` 8B (bark hair, spiked jewelry) |
| **Face & whole-person redraw** | **Stock `FLUX.2 klein 4B` (`flux-restoration`)** | `CodeFormer` (identity drop), `ReActor inswapper_128 + GPEN-BFR-512` (forced eyes open, wrong face shape), custom IConFace-loss face LoRA (softened lashes, TOPIQ fell `0.86 -> 0.78`), `FLUX.3 Image Klein` 5.6B full & fast + `ausboss` Restore LoRA (bleached arms `15 L`, yellow blotches, wet-rope hair) |
| **Masks, depth & OCR** | `RetinaFace` + `SCRFD-10G`, `ParseNet`, `SAM 3`, `Depth Anything V2 Small`, `PP-OCRv5 mobile` | `Sapiens v1` (needed awkward zoom-out padding ladder; replaced by SAM 3), `Sapiens2` (skipped on license) |
| **Evals, gating & tagging** | `AdaFace IR-101`, `ArcFace (w600k_r50)`, `CLIP ViT-B-32`, `FGResQ v2`, `Gemini 4 Neon` (3-run prompt tagger + blind VLM judge off skin), `Qwen4-35B` local fallback | `LVFace-B`, `eDifFIQA`, `UniFace`, `SSCD` (benchmark/utility checks), `Qwen3.5-9B` (9% error rate -> moved to 3-run backend), `Claude Haiku` (25% disagreement), reference-shown VLM judge (`9/19` coin flip) |

Next up: **[the evals and taste gates](the-evals.md)** that kept regressions from ever sneaking back in, and **[the live service](the-service.md)** that puts all of this in front of 10+ people on one home GPU.

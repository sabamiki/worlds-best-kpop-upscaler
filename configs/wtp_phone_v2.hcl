# wtp_dataset_destroyer config for issue 10: the phone chain, v2 ranges (pipeline/degrade.py), in wtp's real schema.
#
# Run it with tools/wtp_degrade.py in ./workspace\venv-wtp, not with wtp's destroyer.py:
#   - the runner seeds each photo from its file name, so a rerun gives the same LR;
#   - it adds two steps wtp can't express (types "smear" and "jpeg_grid", defined in the runner and
#     registered through wtp's own registry; wtp's code is not edited);
#   - it treats a step that returns nothing as a failure (wtp's steps catch their own errors and
#     return None, so destroyer.py would skip the photo with only a log line);
#   - it keeps the GT PNG as is and writes only the LR, which must come out exactly GT/4.
#     GT must be a multiple of 8 on each side: wtp's resize sizes to a multiple of scale with an
#     even quotient, and resizes (not crops) anything else.
#
# Ranges: wtp's randint leaves out the top value, so an integer range [a, b] here gives a to b-1.
# Order: research.md 4.3, the same as pipeline/degrade.py.
#
# Tuned 2026-12-01 against Han's real squashed copies (tools/degrade_vs_real.py --wtp);
# the numbers are in docs/issue-10-run.md.

input = "set by tools/wtp_degrade.py"
output = "set by tools/wtp_degrade.py"

# 1. random-kernel downscale by 4. chainner's filters are proper (antialiased) resamplers, unlike
#    OpenCV's linear and cubic at 4x, which skip pixels. alg_hq only sizes wtp's own HQ copy, which
#    the runner doesn't keep.
degradation {
  type = "resize"
  alg_lq = ["linear", "cubic_catrom", "lanczos"]
  alg_hq = ["box"]
  spread = [1]
  scale = 4
  color_fix = false
  gamma_correction = false
}

# 2. light grey noise on the luma channel. wtp's gauss noise is N(0, 0.25) times alpha, in BT.2020
#    YCbCr with legal range, so alpha = sigma(0-255 RGB) x 219/255 x 4/255 = sigma x 0.01347.
#    v2's sigma 0 to 1 is alpha 0 to 0.0135.
degradation {
  type = "noise"
  type_noise = ["gauss"]
  y_noise = 1
  uv_noise = 0
  alpha = [0.0, 0.0135, 0.0005]
  probability = 1
}

# 3. phone noise-reduction smear on 20% of photos, bilateral or chroma blur at even odds
#    (runner step; wtp's blur has no edge-keeping filter and no chroma-only blur).
degradation {
  type = "smear"
  probability = 0.2
  bilateral_share = 0.5
  bilateral_d = 5
  bilateral_sigma_color = [10.0, 20.0]
  bilateral_sigma_space = [1.0, 1.5]
  chroma_sigma = [1.0, 2.0]
}

# 4. unsharp-mask halo on 20% of photos (wtp's own; the runner clips after it).
degradation {
  type = "halo"
  type_halo = ["unsharp_mask"]
  kernel = [1.0, 1.5]
  amount = [0.05, 0.15]
  threshold = [0, 0]
  probability = 0.2
}

# 5. first JPEG, 4:2:0, its 8x8 grid shifted 1 to 7 px on 50% of photos (runner step; wtp's
#    "shift" moves colour channels, not the JPEG grid).
degradation {
  type = "jpeg_grid"
  quality = [80, 96]
  grid_shift_probability = 0.5
  grid_shift = [1, 8]
}

# 6. platform resize round trip on 20% of photos: down by 0.90 to 0.98 with box (OpenCV's area),
#    back up with Catmull-Rom cubic, to the same size.
degradation {
  type = "resize"
  alg_lq = ["down_up"]
  alg_hq = ["box"]
  spread = [1]
  scale = 1
  down_up = {
    down = [1.0204, 1.1111]
    alg_down = ["box"]
    alg_up = ["cubic_catrom"]
  }
  color_fix = false
  gamma_correction = false
  probability = 0.2
}

# 7. the repost: JPEG q50 to 70, 4:2:0, on the picture's own grid (wtp's own).
degradation {
  type = "compress"
  algorithm = ["jpeg"]
  jpeg_sampling = ["4:2:0"]
  compress = [50, 71]
  probability = 1
}

only_lq = true
real_name = true
out_clear = false

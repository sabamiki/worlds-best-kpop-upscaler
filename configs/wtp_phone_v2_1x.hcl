# wtp_dataset_destroyer config for the 1x real-damage cleanup run ("un-Han", docs/issue-10-1x.md): the v2
# phone chain of configs/wtp_phone_v2.hcl at 1x. Same steps and ranges, the same JPEG q50 to 70 repost,
# with the first step (the random-kernel downscale by 4) left out, so the LR comes out the GT's size.
#
# This is the chain tools/degrade_vs_real.py --wtp checked against Han's real copies: its pairs mode skips
# that resize when the copy is the original's size (41 of the 56 pairs), and the result passed the pass
# mark (docs/issue-10-run.md). Steps are numbered as in the v2 file.
#
# Run with tools/wtp_degrade.py --scale 1 in wtp's own venv (./workspace/venv-wtp). GT sides a
# multiple of 8.

input = "set by tools/wtp_degrade.py"
output = "set by tools/wtp_degrade.py"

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
